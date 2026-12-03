#include "swap/swap_server.h"

#include "swap/hardware_probe.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <sstream>
#include <thread>

#if defined(_WIN32)
#    include <winsock2.h>
#    include <ws2tcpip.h>
#else
#    include <arpa/inet.h>
#    include <netinet/in.h>
#    include <sys/socket.h>
#    include <unistd.h>
#endif

namespace xinfer::swap {
namespace {

using Json = nlohmann::json;

const char* state_name(BackendState s) noexcept {
    switch (s) {
    case BackendState::Idle:
        return "idle";
    case BackendState::Loading:
        return "loading";
    case BackendState::Ready:
        return "ready";
    case BackendState::Stopping:
        return "stopping";
    case BackendState::Error:
        return "error";
    }
    return "unknown";
}

void set_cors_headers(httplib::Response& res) {
    res.set_header("Access-Control-Allow-Origin", "*");
    res.set_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS");
    res.set_header("Access-Control-Allow-Headers",
                   "Content-Type, Authorization, x-api-key, anthropic-version");
}

void write_json(httplib::Response& res, int status, const Json& body) {
    res.status = status;
    set_cors_headers(res);
    res.set_content(body.dump(), "application/json");
}

void write_error(httplib::Response& res, int status, const std::string& message,
                 const std::string& type = "invalid_request_error") {
    write_json(res, status, {{"error", {{"message", message}, {"type", type}}}});
}

bool can_bind_loopback_port(std::uint16_t port) noexcept {
#if defined(_WIN32)
    SOCKET fd = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (fd == INVALID_SOCKET) return false;
#else
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return false;
#endif
    sockaddr_in addr{};
    addr.sin_family      = AF_INET;
    addr.sin_addr.s_addr = ::htonl(INADDR_LOOPBACK);
    addr.sin_port        = ::htons(port);
    const bool ok        = ::bind(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == 0;
#if defined(_WIN32)
    ::closesocket(fd);
#else
    ::close(fd);
#endif
    return ok;
}

std::string quote_shell(std::string_view arg) {
    std::string out = "\"";
    for (char ch : arg) {
        if (ch == '"') out += "\\\"";
        else out.push_back(ch);
    }
    out.push_back('"');
    return out;
}

std::string find_python_executable() {
    if (const char* env = std::getenv("XINFER_PYTHON"); env && *env) return env;
#if defined(_WIN32)
    if (const char* local = std::getenv("LOCALAPPDATA")) {
        const std::filesystem::path p =
            std::filesystem::path(local) / "Programs" / "Python" / "Python312" / "python.exe";
        if (std::filesystem::exists(p)) return p.string();
    }
#endif
    return "python";
}

bool is_sse_request(std::string_view body) {
    try {
        const auto parsed = Json::parse(body);
        return parsed.is_object() && parsed.value("stream", false);
    } catch (...) { return false; }
}

std::filesystem::path resolve_config_working_dir(const SwapConfig& cfg) {
    if (!cfg.repo_root.empty()) return cfg.repo_root;
    if (!cfg.serve_binary.empty() && !cfg.serve_binary.parent_path().empty()) {
        return cfg.serve_binary.parent_path();
    }
    return {};
}

} // namespace

SwapServer::SwapServer(SwapConfig config, std::filesystem::path config_file_path,
                       std::shared_ptr<spdlog::logger> logger)
    : config_(std::move(config)), config_file_path_(std::move(config_file_path)),
      logger_(std::move(logger)) {
    register_routes();
    watchdog_ = std::thread([this] { watchdog_loop(); });
}

SwapServer::~SwapServer() {
    stop();
    if (watchdog_.joinable()) watchdog_.join();
}

std::uint16_t SwapServer::allocate_backend_port() {
    for (int i = 0; i < 200; ++i) {
        const std::uint16_t candidate = next_port_++;
        if (next_port_ > 28000) next_port_ = 18200;
        if (candidate != config_.port && can_bind_loopback_port(candidate)) {
            return candidate;
        }
    }
    return next_port_++;
}

void SwapServer::unload_active_locked() {
    std::unique_ptr<ActiveBackend> victim;
    {
        std::lock_guard lock(state_mutex_);
        if (!active_) {
            state_ = BackendState::Idle;
            loading_model_id_.clear();
            return;
        }
        state_  = BackendState::Stopping;
        victim  = std::move(active_);
    }
    if (logger_) logger_->info("xinfer-swap: unloading model '{}'", victim->model_id);
    victim->supervisor.stop();
    {
        std::lock_guard lock(state_mutex_);
        state_ = BackendState::Idle;
        loading_model_id_.clear();
    }
}

bool SwapServer::ensure_model_ready(const std::string& requested_id, std::string& error_out) {
    std::lock_guard swap_lock(swap_mutex_);
    const SwapModelSpec* spec = nullptr;
    SwapConfig snapshot;
    {
        std::lock_guard lock(state_mutex_);
        snapshot = config_;
        spec     = resolve_model_spec(snapshot, requested_id);
        if (!spec && requested_id.empty() && !snapshot.models.empty()) {
            spec = active_ ? resolve_model_spec(snapshot, active_->model_id) : &snapshot.models.front();
        }
        if (spec && active_ && active_->model_id == spec->id && state_ == BackendState::Ready &&
            active_->supervisor.running()) {
            active_->last_used_at = std::chrono::steady_clock::now();
            return true;
        }
    }
    if (!spec) {
        error_out = "unknown model '" + requested_id + "' (not configured in xinfer-swap)";
        return false;
    }

    // Drain active in-flight HTTP requests before killing the active backend process.
    for (int wait = 0; wait < 300 && active_requests_.load() > 0; ++wait) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    unload_active_locked();

    const std::uint16_t backend_port = allocate_backend_port();
    const std::string cmd            = build_backend_command(*spec, snapshot, backend_port);
    const std::uint32_t ttl =
        spec->ttl_seconds ? spec->ttl_seconds : snapshot.ttl_seconds;
    const auto timeout = std::chrono::seconds(snapshot.health_timeout_seconds);

    if (logger_) {
        logger_->info("xinfer-swap: launching '{}' on internal port {} -> {}", spec->id,
                      backend_port, cmd);
    }

    auto backend         = std::make_unique<ActiveBackend>();
    backend->model_id    = spec->id;
    backend->port        = backend_port;
    backend->ttl_seconds = ttl;
    backend->started_at  = std::chrono::steady_clock::now();
    backend->last_used_at = backend->started_at;

    {
        std::lock_guard lock(state_mutex_);
        state_            = BackendState::Loading;
        loading_model_id_ = spec->id;
        last_error_.clear();
    }

    try {
        backend->supervisor.start(cmd, resolve_config_working_dir(snapshot), spec->env);
    } catch (const std::exception& err) {
        std::lock_guard lock(state_mutex_);
        state_      = BackendState::Error;
        last_error_ = err.what();
        loading_model_id_.clear();
        error_out = last_error_;
        return false;
    }

    {
        std::lock_guard lock(state_mutex_);
        active_ = std::move(backend);
    }

    httplib::Client probe("127.0.0.1", backend_port);
    probe.set_connection_timeout(1, 0);
    probe.set_read_timeout(2, 0);

    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (!stop_requested_.load() && std::chrono::steady_clock::now() < deadline) {
        {
            std::lock_guard lock(state_mutex_);
            if (!active_ || !active_->supervisor.running()) {
                state_      = BackendState::Error;
                last_error_ = "backend process exited during startup (code " +
                              std::to_string(active_ ? active_->supervisor.exit_code() : -1) + ")";
                loading_model_id_.clear();
                error_out = last_error_;
                return false;
            }
        }
        if (auto res = probe.Get("/health"); res && res->status == 200) {
            std::lock_guard lock(state_mutex_);
            if (active_) active_->last_used_at = std::chrono::steady_clock::now();
            state_ = BackendState::Ready;
            loading_model_id_.clear();
            if (logger_) logger_->info("xinfer-swap: model '{}' is ready", spec->id);
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
    }

    {
        std::lock_guard lock(state_mutex_);
        state_      = BackendState::Error;
        last_error_ = "timed out waiting for backend /health after " +
                      std::to_string(snapshot.health_timeout_seconds) + "s";
        loading_model_id_.clear();
        error_out = last_error_;
    }
    unload_active_locked();
    return false;
}

void SwapServer::watchdog_loop() {
    while (!stop_requested_.load()) {
        std::this_thread::sleep_for(std::chrono::seconds(2));
        if (stop_requested_.load()) break;

        bool should_unload = false;
        {
            std::lock_guard lock(state_mutex_);
            if (active_ && state_ == BackendState::Ready && active_->ttl_seconds > 0 &&
                active_requests_.load() == 0) {
                const auto idle = std::chrono::duration_cast<std::chrono::seconds>(
                    std::chrono::steady_clock::now() - active_->last_used_at);
                if (idle.count() >= active_->ttl_seconds) should_unload = true;
            }
        }
        if (should_unload) {
            if (swap_mutex_.try_lock()) {
                std::lock_guard adopt(swap_mutex_, std::adopt_lock);
                if (active_requests_.load() == 0) unload_active_locked();
            }
        }

        // Update finished status of background tasks.
        std::lock_guard tlock(tasks_mutex_);
        for (auto& task : tasks_) {
            if (task->status == "running" && task->process && !task->process->running()) {
                task->exit_code = task->process->exit_code();
                task->status    = task->exit_code == 0 ? "succeeded" : "failed";
            }
        }
    }
}

bool SwapServer::authorize(const httplib::Request& req, httplib::Response& res) const {
    if (config_.api_key.empty()) return true;
    const auto auth = req.get_header_value("Authorization");
    const auto xkey = req.get_header_value("x-api-key");
    if (auth == "Bearer " + config_.api_key || xkey == config_.api_key) return true;
    write_error(res, 401, "Invalid API key", "authentication_error");
    return false;
}

void SwapServer::register_routes() {
    server_.Options(R"(.*)", [](const httplib::Request&, httplib::Response& res) {
        set_cors_headers(res);
        res.status = 204;
    });

    server_.Get("/v1/models", [this](const httplib::Request& req, httplib::Response& res) {
        if (!authorize(req, res)) return;
        handle_models(req, res);
    });
    server_.Get(R"(/v1/models/(.+))",
                [this](const httplib::Request& req, httplib::Response& res) {
                    if (!authorize(req, res)) return;
                    handle_model_by_id(req, res);
                });

    for (const char* path : {"/v1/chat/completions", "/v1/responses", "/v1/responses/input_tokens",
                             "/v1/messages", "/v1/messages/count_tokens"}) {
        server_.Post(path, [this](const httplib::Request& req, httplib::Response& res) {
            if (!authorize(req, res)) return;
            handle_proxy_post(req, res);
        });
    }

    for (const char* path :
         {"/health", "/metrics", "/monitor/info", "/monitor/snapshot", "/monitor/events"}) {
        server_.Get(path, [this](const httplib::Request& req, httplib::Response& res) {
            handle_proxy_passthrough(req, res);
        });
    }
    server_.Get(R"(/v1/responses/([^/]+))",
                [this](const httplib::Request& req, httplib::Response& res) {
                    if (!authorize(req, res)) return;
                    handle_proxy_passthrough(req, res);
                });
    server_.Delete(R"(/v1/responses/([^/]+))",
                   [this](const httplib::Request& req, httplib::Response& res) {
                       if (!authorize(req, res)) return;
                       handle_proxy_passthrough(req, res);
                   });
    server_.Get(R"(/v1/responses/([^/]+)/input_items)",
                [this](const httplib::Request& req, httplib::Response& res) {
                    if (!authorize(req, res)) return;
                    handle_proxy_passthrough(req, res);
                });

    server_.Get("/swap/status", [this](const httplib::Request& req, httplib::Response& res) {
        handle_swap_status(req, res);
    });
    server_.Get("/swap/models", [this](const httplib::Request& req, httplib::Response& res) {
        handle_models(req, res);
    });
    server_.Post("/swap/models", [this](const httplib::Request& req, httplib::Response& res) {
        if (!authorize(req, res)) return;
        handle_swap_upsert_model(req, res);
    });
    server_.Delete(R"(/swap/models/(.+))",
                   [this](const httplib::Request& req, httplib::Response& res) {
                       if (!authorize(req, res)) return;
                       handle_swap_delete_model(req, res);
                   });
    server_.Post("/swap/load", [this](const httplib::Request& req, httplib::Response& res) {
        if (!authorize(req, res)) return;
        handle_swap_load(req, res);
    });
    server_.Post("/swap/unload", [this](const httplib::Request& req, httplib::Response& res) {
        if (!authorize(req, res)) return;
        handle_swap_unload(req, res);
    });
    server_.Get("/swap/logs", [this](const httplib::Request&, httplib::Response& res) {
        std::lock_guard lock(state_mutex_);
        Json lines = active_ ? Json(active_->supervisor.recent_logs(200)) : Json::array();
        write_json(res, 200, {{"lines", std::move(lines)}});
    });

    server_.Get("/api/hardware", [this](const httplib::Request& req, httplib::Response& res) {
        handle_hardware(req, res);
    });
    server_.Post("/api/scan-models", [this](const httplib::Request& req, httplib::Response& res) {
        handle_scan_models(req, res);
    });
    server_.Get("/api/tasks", [this](const httplib::Request& req, httplib::Response& res) {
        handle_list_tasks(req, res);
    });
    server_.Post("/api/tasks", [this](const httplib::Request& req, httplib::Response& res) {
        if (!authorize(req, res)) return;
        handle_create_task(req, res);
    });
}

void SwapServer::handle_models(const httplib::Request&, httplib::Response& res) {
    std::lock_guard lock(state_mutex_);
    const std::string loaded_id = (active_ && state_ == BackendState::Ready) ? active_->model_id : "";
    Json data = Json::array();
    for (const auto& m : config_.models) {
        data.push_back({
            {"id", m.id},
            {"object", "model"},
            {"owned_by", "xinfer"},
            {"loaded", m.id == loaded_id},
            {"model_path", m.model_path.string()},
            {"config_path", m.config_path.string()},
            {"preset", m.preset},
            {"uncensored", m.uncensored},
            {"aliases", m.aliases},
            {"extra_args", m.extra_args},
            {"ttl_seconds", m.ttl_seconds},
        });
    }
    write_json(res, 200, {{"object", "list"}, {"data", std::move(data)}});
}

void SwapServer::handle_model_by_id(const httplib::Request& req, httplib::Response& res) {
    const std::string id = req.matches.size() > 1 ? req.matches[1].str() : "";
    std::lock_guard lock(state_mutex_);
    const SwapModelSpec* spec = resolve_model_spec(config_, id);
    if (!spec) {
        write_error(res, 404, "Model not found: " + id);
        return;
    }
    const bool loaded = active_ && active_->model_id == spec->id && state_ == BackendState::Ready;
    write_json(res, 200,
               {{"id", spec->id},
                {"object", "model"},
                {"owned_by", "xinfer"},
                {"loaded", loaded},
                {"preset", spec->preset},
                {"uncensored", spec->uncensored}});
}

void SwapServer::handle_proxy_post(const httplib::Request& req, httplib::Response& res) {
    const auto requested = extract_requested_model(req.body);
    std::string error;
    if (!ensure_model_ready(requested.value_or(""), error)) {
        write_error(res, 503, error, "server_error");
        return;
    }

    std::uint16_t backend_port = 0;
    {
        std::lock_guard lock(state_mutex_);
        if (!active_ || state_ != BackendState::Ready) {
            write_error(res, 503, "Backend is not ready", "server_error");
            return;
        }
        backend_port = active_->port;
    }

    active_requests_.fetch_add(1);
    struct ActiveGuard {
        std::atomic<std::uint64_t>& count;
        ~ActiveGuard() { count.fetch_sub(1); }
    } guard{active_requests_};

    const bool stream       = is_sse_request(req.body);
    const std::string path  = req.path;
    const std::string body  = req.body;
    const std::string ctype =
        req.has_header("Content-Type") ? req.get_header_value("Content-Type") : "application/json";

    if (!stream) {
        httplib::Client client("127.0.0.1", backend_port);
        client.set_connection_timeout(5, 0);
        client.set_read_timeout(600, 0);
        auto upstream = client.Post(path, body, ctype);
        {
            std::lock_guard lock(state_mutex_);
            if (active_) active_->last_used_at = std::chrono::steady_clock::now();
        }
        if (!upstream) {
            write_error(res, 502, "Failed to reach active xinfer-serve backend", "server_error");
            return;
        }
        set_cors_headers(res);
        res.status = upstream->status;
        res.set_content(upstream->body,
                        upstream->has_header("Content-Type")
                            ? upstream->get_header_value("Content-Type")
                            : "application/json");
        return;
    }

    set_cors_headers(res);
    res.set_header("Cache-Control", "no-cache");
    res.set_header("X-Accel-Buffering", "no");
    res.status = 200;
    res.set_chunked_content_provider(
        "text/event-stream", [this, backend_port, path, body, ctype](std::size_t, httplib::DataSink& sink) {
            httplib::Client client("127.0.0.1", backend_port);
            client.set_connection_timeout(5, 0);
            client.set_read_timeout(600, 0);
            httplib::Request up_req;
            up_req.method = "POST";
            up_req.path   = path;
            up_req.body   = body;
            up_req.set_header("Content-Type", ctype);
            up_req.content_receiver = [&sink](const char* data, std::size_t len, std::uint64_t,
                                              std::uint64_t) {
                return sink.is_writable() ? sink.write(data, len) : false;
            };
            (void)client.send(up_req);
            std::lock_guard lock(state_mutex_);
            if (active_) active_->last_used_at = std::chrono::steady_clock::now();
            sink.done();
            return true;
        });
}

void SwapServer::handle_proxy_passthrough(const httplib::Request& req, httplib::Response& res) {
    std::uint16_t backend_port = 0;
    BackendState cur_state     = BackendState::Idle;
    {
        std::lock_guard lock(state_mutex_);
        cur_state    = state_;
        backend_port = active_ ? active_->port : 0;
    }
    if (backend_port == 0 || cur_state != BackendState::Ready) {
        if (req.path == "/health") {
            write_json(res, 200, {{"status", state_name(cur_state)}, {"proxy", "xinfer-swap"}});
            return;
        }
        write_error(res, 503, "No active model loaded");
        return;
    }
    httplib::Client client("127.0.0.1", backend_port);
    client.set_connection_timeout(2, 0);
    client.set_read_timeout(30, 0);
    auto upstream = req.method == "DELETE" ? client.Delete(req.path) : client.Get(req.path);
    if (!upstream) {
        write_error(res, 502, "Backend unreachable", "server_error");
        return;
    }
    set_cors_headers(res);
    res.status = upstream->status;
    res.set_content(upstream->body,
                    upstream->has_header("Content-Type")
                        ? upstream->get_header_value("Content-Type")
                        : "application/json");
}

void SwapServer::handle_swap_status(const httplib::Request&, httplib::Response& res) {
    std::lock_guard lock(state_mutex_);
    Json out = {
        {"state", state_name(state_)},
        {"active_model", active_ ? active_->model_id : ""},
        {"loading_model", loading_model_id_},
        {"backend_port", active_ ? active_->port : 0},
        {"active_requests", active_requests_.load()},
        {"last_error", last_error_},
        {"ttl_seconds", config_.ttl_seconds},
        {"models_dir", config_.models_dir.string()},
        {"wcache_dir", config_.wcache_dir.string()},
        {"disk_kv_dir", config_.disk_kv_dir.string()},
    };
    if (active_) {
        const auto idle = std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::steady_clock::now() - active_->last_used_at);
        out["idle_seconds"] = idle.count();
    }
    write_json(res, 200, out);
}

void SwapServer::handle_swap_load(const httplib::Request& req, httplib::Response& res) {
    std::string model_id;
    try {
        model_id = Json::parse(req.body).value("model", std::string{});
    } catch (...) {}
    std::string error;
    if (!ensure_model_ready(model_id, error)) {
        write_error(res, 500, error, "server_error");
        return;
    }
    write_json(res, 200, {{"status", "ready"}, {"active_model", active_model_id()}});
}

void SwapServer::handle_swap_unload(const httplib::Request&, httplib::Response& res) {
    std::lock_guard swap_lock(swap_mutex_);
    unload_active_locked();
    write_json(res, 200, {{"status", "idle"}});
}

void SwapServer::handle_swap_upsert_model(const httplib::Request& req, httplib::Response& res) {
    try {
        const Json body = Json::parse(req.body);
        SwapModelSpec spec;
        spec.id          = body.at("id").get<std::string>();
        spec.model_path  = body.value("model_path", std::string{});
        spec.config_path = body.value("config_path", std::string{});
        spec.cmd         = body.value("cmd", std::string{});
        spec.preset      = body.value("preset", std::string{});
        spec.uncensored  = body.value("uncensored", false);
        spec.ttl_seconds = body.value("ttl_seconds", 0U);
        if (body.contains("aliases") && body["aliases"].is_array()) {
            for (const auto& a : body["aliases"]) spec.aliases.push_back(a.get<std::string>());
        }
        if (body.contains("extra_args") && body["extra_args"].is_array()) {
            for (const auto& a : body["extra_args"]) spec.extra_args.push_back(a.get<std::string>());
        }

        std::lock_guard lock(state_mutex_);
        auto it = std::find_if(config_.models.begin(), config_.models.end(),
                               [&](const auto& m) { return m.id == spec.id; });
        if (it != config_.models.end())
            *it = spec;
        else
            config_.models.push_back(spec);
        if (!config_file_path_.empty() && config_file_path_.extension() == ".json") {
            save_swap_config_json(config_file_path_, config_);
        }
        write_json(res, 200, {{"saved", spec.id}});
    } catch (const std::exception& err) { write_error(res, 400, err.what()); }
}

void SwapServer::handle_swap_delete_model(const httplib::Request& req, httplib::Response& res) {
    const std::string id = req.matches.size() > 1 ? req.matches[1].str() : "";
    std::lock_guard lock(state_mutex_);
    const auto old_sz = config_.models.size();
    std::erase_if(config_.models, [&](const auto& m) { return m.id == id; });
    if (config_.models.size() == old_sz) {
        write_error(res, 404, "Model not found: " + id);
        return;
    }
    if (!config_file_path_.empty() && config_file_path_.extension() == ".json") {
        save_swap_config_json(config_file_path_, config_);
    }
    write_json(res, 200, {{"deleted", id}});
}

void SwapServer::handle_hardware(const httplib::Request&, httplib::Response& res) {
    write_json(res, 200, probe_hardware_json());
}

void SwapServer::handle_scan_models(const httplib::Request& req, httplib::Response& res) {
    std::filesystem::path dir;
    try {
        const auto body = Json::parse(req.body);
        dir             = body.value("directory", std::string{});
    } catch (...) {}
    if (dir.empty()) {
        std::lock_guard lock(state_mutex_);
        dir = config_.models_dir;
    }
    Json arr = Json::array();
    for (const auto& item : scan_ninfer_directory(dir)) {
        arr.push_back({
            {"filename", item.filename},
            {"path", item.path.string()},
            {"bytes", item.bytes},
            {"version", item.version},
            {"model_name", item.model_name},
            {"architecture", item.architecture},
            {"components", item.components},
            {"recommended_preset", item.recommended_preset},
            {"compatible_16gb", item.compatible_16gb},
            {"valid", item.valid},
            {"error", item.error},
        });
    }
    write_json(res, 200, {{"directory", dir.string()}, {"artifacts", std::move(arr)}});
}

void SwapServer::handle_list_tasks(const httplib::Request&, httplib::Response& res) {
    std::lock_guard lock(tasks_mutex_);
    Json arr = Json::array();
    for (const auto& t : tasks_) {
        if (t->status == "running" && t->process && !t->process->running()) {
            t->exit_code = t->process->exit_code();
            t->status    = t->exit_code == 0 ? "succeeded" : "failed";
        }
        arr.push_back({
            {"id", t->id},
            {"kind", t->kind},
            {"label", t->label},
            {"status", t->status},
            {"exit_code", t->exit_code},
            {"logs", t->process ? Json(t->process->recent_logs(60)) : Json::array()},
        });
    }
    write_json(res, 200, {{"tasks", std::move(arr)}});
}

void SwapServer::handle_create_task(const httplib::Request& req, httplib::Response& res) {
    try {
        const Json body        = Json::parse(req.body);
        const std::string kind = body.at("kind").get<std::string>();
        const std::string py   = find_python_executable();
        const auto repo        = resolve_config_working_dir(config_);

        std::string cmd;
        std::string label;
        if (kind == "upgrade_v2") {
            const auto src = body.at("source").get<std::string>();
            const auto dst = body.at("output").get<std::string>();
            label          = "Upgrade v2 -> v3: " + std::filesystem::path(src).filename().string();
            cmd            = quote_shell(py) + " " +
                  quote_shell((repo / "tools" / "upgrade_ninfer_v2_to_v3.py").string()) + " " +
                  quote_shell(src) + " " + quote_shell(dst);
        } else if (kind == "convert") {
            const auto model_dir = body.at("model_dir").get<std::string>();
            const auto recipe    = body.at("recipe").get<std::string>();
            const auto name      = body.at("name").get<std::string>();
            const auto out       = body.at("output").get<std::string>();
            const auto comps     = body.value("components", std::string("text,mtp"));
            const auto tpl       = body.value("chat_template", std::string{});
            label                = "Convert " + name + " (" + recipe + ")";
            cmd                  = quote_shell(py) + " -m tools.convert --model " + quote_shell(model_dir) +
                  " --recipe " + quote_shell(recipe) + " --components " + quote_shell(comps) +
                  " --proposal --name " + quote_shell(name) + " --out " + quote_shell(out);
            if (!tpl.empty()) cmd += " --resource chat_template.jinja=" + quote_shell(tpl);
        } else if (kind == "download") {
            const auto hf_repo = body.at("hf_repo").get<std::string>();
            const auto out_dir = body.at("output_dir").get<std::string>();
            const auto include = body.value("include", std::string{});
            label              = "Download " + hf_repo;
            cmd                = "hf download " + quote_shell(hf_repo) + " --local-dir " + quote_shell(out_dir);
            if (!include.empty()) cmd += " --include " + quote_shell(include);
        } else {
            write_error(res, 400, "Unsupported task kind: " + kind);
            return;
        }

        auto task     = std::make_unique<BackgroundTask>();
        task->id      = "task-" + std::to_string(next_task_seq_++);
        task->kind    = kind;
        task->label   = label;
        task->process = std::make_unique<ProcessSupervisor>();
        task->process->start(cmd, repo, {});

        const std::string created_id = task->id;
        {
            std::lock_guard lock(tasks_mutex_);
            tasks_.push_back(std::move(task));
        }
        write_json(res, 202, {{"id", created_id}, {"label", label}, {"status", "running"}});
    } catch (const std::exception& err) { write_error(res, 400, err.what()); }
}

bool SwapServer::bind() {
    if (config_.port == 0) {
        const std::uint16_t candidate = allocate_backend_port();
        if (!server_.bind_to_port(config_.host, candidate)) return false;
        bound_port_ = candidate;
        return true;
    }
    if (!server_.bind_to_port(config_.host, config_.port)) return false;
    bound_port_ = config_.port;
    return true;
}

bool SwapServer::listen() { return server_.listen_after_bind(); }

void SwapServer::stop() {
    stop_requested_.store(true);
    server_.stop();
    std::lock_guard swap_lock(swap_mutex_);
    unload_active_locked();
}

std::string SwapServer::active_model_id() const {
    std::lock_guard lock(state_mutex_);
    return active_ ? active_->model_id : std::string{};
}

BackendState SwapServer::state() const {
    std::lock_guard lock(state_mutex_);
    return state_;
}

} // namespace xinfer::swap
