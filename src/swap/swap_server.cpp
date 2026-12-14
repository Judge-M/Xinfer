#include "swap/swap_server.h"

#include "swap/hardware_probe.h"
#include "swap/hf_downloader.h"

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
    const auto env = probe_converter_env();
    if (!env.python_executable.empty()) return env.python_executable;
    return "python";
}

bool is_sse_request(std::string_view body) {
    try {
        const auto parsed = Json::parse(body);
        return parsed.is_object() && parsed.value("stream", false);
    } catch (...) { return false; }
}

std::filesystem::path resolve_config_working_dir(const SwapConfig& cfg) {
    std::error_code ec;
    const auto has_tools = [&](const std::filesystem::path& p) {
        return !p.empty() && std::filesystem::is_directory(p / "tools", ec);
    };
    if (has_tools(cfg.repo_root)) return cfg.repo_root;
    if (!cfg.serve_binary.empty()) {
        if (has_tools(cfg.serve_binary.parent_path())) return cfg.serve_binary.parent_path();
        if (has_tools(cfg.serve_binary.parent_path().parent_path())) {
            return cfg.serve_binary.parent_path().parent_path();
        }
    }
    const auto cwd = std::filesystem::current_path(ec);
    if (has_tools(cwd)) return cwd;
    if (has_tools(cwd.parent_path())) return cwd.parent_path();
    if (!cfg.repo_root.empty()) return cfg.repo_root;
    return cwd;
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
    std::vector<std::unique_ptr<BackgroundTask>> joined;
    {
        std::lock_guard lock(tasks_mutex_);
        joined.swap(tasks_);
    }
    for (auto& t : joined) {
        t->cancel.store(true);
        {
            std::lock_guard lock(t->mutex);
            if (t->process) t->process->stop();
        }
        if (t->worker.joinable()) t->worker.join();
    }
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
                             "/v1/messages", "/v1/messages/count_tokens", "/v1/vram"}) {
        server_.Post(path, [this](const httplib::Request& req, httplib::Response& res) {
            if (!authorize(req, res)) return;
            handle_proxy_post(req, res);
        });
    }

    for (const char* path : {"/health", "/metrics", "/monitor/info", "/monitor/snapshot",
                             "/monitor/events", "/v1/vram"}) {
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

    server_.Get("/v1/mcp", [this](const httplib::Request& req, httplib::Response& res) {
        if (!authorize(req, res)) return;
        handle_mcp_info(req, res);
    });
    server_.Post("/api/connect-check",
                 [this](const httplib::Request& req, httplib::Response& res) {
                     if (!authorize(req, res)) return;
                     handle_connect_check(req, res);
                 });
    server_.Get("/api/hardware", [this](const httplib::Request& req, httplib::Response& res) {
        handle_hardware(req, res);
    });
    server_.Get("/api/converter-status",
                [this](const httplib::Request& req, httplib::Response& res) {
                    handle_converter_status(req, res);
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

void SwapServer::handle_mcp_info(const httplib::Request&, httplib::Response& res) {
    std::lock_guard lock(state_mutex_);
    const std::string base = "http://127.0.0.1:" + std::to_string(bound_port_ ? bound_port_ : config_.port);
    const auto repo = resolve_config_working_dir(config_);
    write_json(res, 200,
               {{"protocol", "mcp-2024-11-05"},
                {"transport", "stdio"},
                {"command", "python"},
                {"args", Json::array({(repo / "tools" / "xinfer_mcp.py").string(), "--url", base})},
                {"base_url", base},
                {"openai_base_url", base + "/v1"},
                {"anthropic_base_url", base},
                {"state", state_name(state_)},
                {"active_model", (active_ && state_ == BackendState::Ready) ? active_->model_id : ""},
                {"models_count", config_.models.size()},
                {"tools",
                 Json::array({"xinfer_list_models", "xinfer_vram_status", "xinfer_load_model",
                              "xinfer_chat"})}});
}

void SwapServer::handle_connect_check(const httplib::Request& req, httplib::Response& res) {
    std::string requested_model;
    try {
        if (!req.body.empty()) {
            requested_model = Json::parse(req.body).value("model", std::string{});
        }
    } catch (...) {}

    const auto start = std::chrono::steady_clock::now();
    std::uint16_t backend_port = 0;
    std::string active_id;
    BackendState cur_state = BackendState::Idle;
    {
        std::lock_guard lock(state_mutex_);
        cur_state    = state_;
        backend_port = active_ ? active_->port : 0;
        active_id    = active_ ? active_->model_id : "";
    }

    if ((cur_state != BackendState::Ready || backend_port == 0) && !requested_model.empty()) {
        std::string err;
        if (!ensure_model_ready(requested_model, err)) {
            write_error(res, 503, err, "server_error");
            return;
        }
        std::lock_guard lock(state_mutex_);
        cur_state    = state_;
        backend_port = active_ ? active_->port : 0;
        active_id    = active_ ? active_->model_id : "";
    }

    if (cur_state != BackendState::Ready || backend_port == 0) {
        write_json(res, 200,
                   {{"ok", true},
                    {"proxy_ready", true},
                    {"inference_tested", false},
                    {"state", state_name(cur_state)},
                    {"active_model", ""},
                    {"message", "xinfer-swap API & MCP proxy online (load a model to verify live chat roundtrip)"}});
        return;
    }

    const Json probe_body = {
        {"model", requested_model.empty() ? active_id : requested_model},
        {"messages", Json::array({{{"role", "user"}, {"content", "Reply with only the word OK."}}})},
        {"max_tokens", 8},
        {"temperature", 0.0},
        {"stream", false},
    };
    httplib::Client client("127.0.0.1", backend_port);
    client.set_connection_timeout(5, 0);
    client.set_read_timeout(60, 0);
    auto upstream = client.Post("/v1/chat/completions", probe_body.dump(), "application/json");
    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - start).count();
    if (!upstream || upstream->status != 200) {
        write_json(res, 502,
                   {{"ok", false},
                    {"proxy_ready", true},
                    {"inference_tested", true},
                    {"active_model", active_id},
                    {"latency_ms", elapsed_ms},
                    {"error", upstream ? upstream->body : "Active backend unreachable"}});
        return;
    }
    std::string reply_preview;
    try {
        const auto parsed = Json::parse(upstream->body);
        if (parsed.contains("choices") && !parsed["choices"].empty()) {
            reply_preview = parsed["choices"][0]["message"].value("content", std::string{});
        }
    } catch (...) {}
    write_json(res, 200,
               {{"ok", true},
                {"proxy_ready", true},
                {"inference_tested", true},
                {"state", "ready"},
                {"active_model", active_id},
                {"latency_ms", elapsed_ms},
                {"reply", reply_preview}});
}

void SwapServer::upsert_model_spec(SwapModelSpec spec) {
    std::lock_guard lock(state_mutex_);
    auto it = std::find_if(config_.models.begin(), config_.models.end(),
                           [&](const auto& m) { return m.id == spec.id; });
    if (it != config_.models.end())
        *it = std::move(spec);
    else
        config_.models.push_back(std::move(spec));
    if (!config_file_path_.empty() && config_file_path_.extension() == ".json") {
        save_swap_config_json(config_file_path_, config_);
    }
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

        const std::string saved_id = spec.id;
        upsert_model_spec(std::move(spec));
        write_json(res, 200, {{"saved", saved_id}});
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
            {"format", item.format},
            {"model_name", item.model_name},
            {"architecture", item.architecture},
            {"components", item.components},
            {"recommended_preset", item.recommended_preset},
            {"extra_args", item.extra_args},
            {"compatible_16gb", item.compatible_16gb},
            {"valid", item.valid},
            {"error", item.error},
        });
    }
    write_json(res, 200, {{"directory", dir.string()}, {"artifacts", std::move(arr)}});
}

void SwapServer::handle_converter_status(const httplib::Request&, httplib::Response& res) {
    const auto env = probe_converter_env();
    write_json(res, 200,
               {{"python_found", env.python_found},
                {"ready", env.ready},
                {"cuda_available", env.cuda_available},
                {"in_xinfer_venv", env.in_xinfer_venv},
                {"python_executable", env.python_executable},
                {"venv_dir", env.venv_dir.string()},
                {"message", env.message}});
}

void SwapServer::handle_list_tasks(const httplib::Request&, httplib::Response& res) {
    std::lock_guard lock(tasks_mutex_);
    Json arr = Json::array();
    for (const auto& t : tasks_) {
        std::lock_guard tlock(t->mutex);
        std::vector<std::string> combined_logs(t->logs.begin(), t->logs.end());
        if (t->process) {
            for (auto& line : t->process->recent_logs(60)) {
                combined_logs.push_back(std::move(line));
            }
        }
        if (combined_logs.size() > 80) {
            combined_logs.erase(combined_logs.begin(),
                                combined_logs.end() - static_cast<std::ptrdiff_t>(80));
        }
        arr.push_back({
            {"id", t->id},
            {"kind", t->kind},
            {"label", t->label},
            {"status", t->status},
            {"phase", t->phase},
            {"exit_code", t->exit_code},
            {"progress_percent", t->progress_percent},
            {"bytes_downloaded", t->bytes_downloaded},
            {"bytes_total", t->bytes_total},
            {"files_done", t->files_done},
            {"files_total", t->files_total},
            {"speed_bytes_per_sec", t->speed_bytes_per_sec},
            {"current_file", t->current_file},
            {"registered_model_id", t->registered_model_id},
            {"logs", std::move(combined_logs)},
        });
    }
    write_json(res, 200, {{"tasks", std::move(arr)}});
}

void SwapServer::handle_create_task(const httplib::Request& req, httplib::Response& res) {
    try {
        const Json body        = Json::parse(req.body);
        const std::string kind = body.at("kind").get<std::string>();
        const auto repo        = resolve_config_working_dir(config_);

        const auto find_running_task = [this](const std::string& tkind,
                                              const std::string& tlabel) -> std::string {
            std::lock_guard lock(tasks_mutex_);
            for (const auto& existing : tasks_) {
                std::lock_guard tlock(existing->mutex);
                if (existing->status == "running" && existing->kind == tkind &&
                    existing->label == tlabel) {
                    return existing->id;
                }
            }
            return {};
        };

        auto task  = std::make_unique<BackgroundTask>();
        task->id   = "task-" + std::to_string(next_task_seq_++);
        task->kind = kind;

        const auto run_subprocess = [](BackgroundTask* raw, const std::string& cmd,
                                       const std::filesystem::path& cwd) -> int {
            auto proc = std::make_unique<ProcessSupervisor>();
            proc->start(cmd, cwd, {});
            ProcessSupervisor* proc_ptr = proc.get();
            {
                std::lock_guard tlock(raw->mutex);
                raw->process = std::move(proc);
            }
            while (!raw->cancel.load() && proc_ptr->running()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(250));
            }
            if (raw->cancel.load() && proc_ptr->running()) {
                proc_ptr->stop();
            }
            const int rc = proc_ptr->exit_code();
            for (auto& l : proc_ptr->recent_logs(120)) raw->append_log(l);
            {
                std::lock_guard tlock(raw->mutex);
                raw->process.reset();
            }
            return rc;
        };

        SwapModelSpec base_spec;
        base_spec.preset     = body.value("preset", std::string{});
        base_spec.uncensored = body.value("uncensored", false);
        if (body.contains("extra_args") && body["extra_args"].is_array()) {
            for (const auto& a : body["extra_args"]) {
                base_spec.extra_args.push_back(a.get<std::string>());
            }
        }

        BackgroundTask* raw_task = task.get();
        if (kind == "setup_converter") {
            task->label = "Setup Python + PyTorch Converter Runtime";
            if (const auto dup_id = find_running_task(kind, task->label); !dup_id.empty()) {
                write_json(res, 202,
                           {{"id", dup_id}, {"label", task->label}, {"status", "running"}, {"already_running", true}});
                return;
            }
            task->worker = std::thread([raw_task, repo, run_subprocess] {
                {
                    std::lock_guard lock(raw_task->mutex);
                    raw_task->phase = "installing_runtime";
                }
                raw_task->append_log("Checking / installing Python + PyTorch converter runtime...");
                const int rc = run_subprocess(raw_task, build_converter_setup_command(), repo);
                const auto env = probe_converter_env();
                std::lock_guard lock(raw_task->mutex);
                raw_task->exit_code        = (rc == 0 && env.ready) ? 0 : (rc != 0 ? rc : 1);
                raw_task->status           = raw_task->exit_code == 0 ? "succeeded" : "failed";
                raw_task->phase            = raw_task->exit_code == 0 ? "done" : "error";
                raw_task->progress_percent = raw_task->exit_code == 0 ? 100.0 : raw_task->progress_percent;
            });
        } else if (kind == "upgrade_v2") {
            const auto src        = body.at("source").get<std::string>();
            const auto dst        = body.at("output").get<std::string>();
            const bool auto_reg   = body.value("auto_register", true);
            const auto reg_id     = body.value("model_id", std::filesystem::path(dst).stem().string());
            const auto py         = find_python_executable();
            task->label           = "Upgrade v2 -> v3: " + std::filesystem::path(src).filename().string();
            const std::string cmd = quote_shell(py) + " " +
                                    quote_shell((repo / "tools" / "upgrade_ninfer_v2_to_v3.py").string()) +
                                    " " + quote_shell(src) + " " + quote_shell(dst);
            SwapModelSpec spec = base_spec;
            spec.id            = reg_id;
            spec.model_path    = dst;
            task->worker = std::thread([this, raw_task, cmd, repo, run_subprocess, auto_reg, reg_id, spec] {
                {
                    std::lock_guard lock(raw_task->mutex);
                    raw_task->phase = "upgrading";
                }
                const int rc = run_subprocess(raw_task, cmd, repo);
                if (rc == 0 && auto_reg) {
                    upsert_model_spec(spec);
                    std::lock_guard lock(raw_task->mutex);
                    raw_task->registered_model_id = reg_id;
                }
                std::lock_guard lock(raw_task->mutex);
                raw_task->exit_code        = rc;
                raw_task->status           = rc == 0 ? "succeeded" : "failed";
                raw_task->phase            = rc == 0 ? "done" : "error";
                raw_task->progress_percent = rc == 0 ? 100.0 : raw_task->progress_percent;
            });
        } else if (kind == "convert") {
            const auto model_dir   = body.at("model_dir").get<std::string>();
            const auto recipe      = body.at("recipe").get<std::string>();
            const auto name        = body.at("name").get<std::string>();
            const auto out         = body.at("output").get<std::string>();
            const auto comps       = body.value("components", std::string("text,mtp"));
            const auto tpl         = body.value("chat_template", std::string{});
            const auto comp_dir    = body.value("companion_dir", std::string{});
            const auto comp_role   = body.value("companion_role", std::string("nvidia"));
            const bool auto_reg    = body.value("auto_register", true);
            const auto env         = probe_converter_env();
            const std::string py   = !env.python_executable.empty() ? env.python_executable : "python";
            const std::string dev  = env.cuda_available ? "cuda" : "cpu";
            task->label            = "Convert " + name + " (" + recipe + ")";
            std::string cmd = quote_shell(py) + " -m tools.convert --model " + quote_shell(model_dir) +
                              " --recipe " + quote_shell(recipe) + " --components " +
                              quote_shell(comps) + " --device " + dev + " --proposal --name " +
                              quote_shell(name) + " --out " + quote_shell(out);
            if (!tpl.empty()) cmd += " --resource chat_template.jinja=" + quote_shell(tpl);
            if (!comp_dir.empty()) cmd += " --source " + comp_role + "=" + quote_shell(comp_dir);
            SwapModelSpec spec = base_spec;
            spec.id            = name;
            spec.model_path    = out;
            task->worker = std::thread([this, raw_task, cmd, repo, run_subprocess, env_ready = env.ready,
                                        auto_reg, name, spec] {
                if (!env_ready) {
                    raw_task->append_log("ERROR: PyTorch converter runtime is not installed. Click 'Setup Converter Runtime' first.");
                    std::lock_guard lock(raw_task->mutex);
                    raw_task->exit_code = 1;
                    raw_task->status    = "failed";
                    raw_task->phase     = "error";
                    return;
                }
                {
                    std::lock_guard lock(raw_task->mutex);
                    raw_task->phase = "converting";
                }
                const int rc = run_subprocess(raw_task, cmd, repo);
                if (rc == 0 && auto_reg) {
                    upsert_model_spec(spec);
                    std::lock_guard lock(raw_task->mutex);
                    raw_task->registered_model_id = name;
                }
                std::lock_guard lock(raw_task->mutex);
                raw_task->exit_code        = rc;
                raw_task->status           = rc == 0 ? "succeeded" : "failed";
                raw_task->phase            = rc == 0 ? "done" : "error";
                raw_task->progress_percent = rc == 0 ? 100.0 : raw_task->progress_percent;
            });
        } else if (kind == "download" || kind == "install") {
            const auto hf_repo       = body.at("hf_repo").get<std::string>();
            const auto out_dir_str   = body.value("output_dir", config_.models_dir.string());
            const auto include       = body.value("include", std::string{});
            const auto hf_token      = body.value("hf_token", std::string{});
            const auto install_kind  = body.value("install_kind",
                                                  include.find(".ninfer") != std::string::npos ? std::string("ninfer")
                                                                                               : std::string("download"));
            const auto model_id      = body.value("model_id", std::string{});
            const auto recipe        = body.value("recipe", std::string{});
            const auto comps         = body.value("components", std::string("text,mtp"));
            const auto tpl           = body.value("chat_template", std::string{});
            const auto comp_repo     = body.value("companion_hf_repo", std::string{});
            const auto comp_role     = body.value("companion_role", std::string("nvidia"));
            const bool only_ninfer   = (install_kind == "ninfer") || body.value("only_ninfer", false);

            task->label = (kind == "install" ? "Install " : "Download ") +
                          (model_id.empty() ? hf_repo : model_id);
            if (const auto dup_id = find_running_task(kind, task->label); !dup_id.empty()) {
                write_json(res, 202,
                           {{"id", dup_id}, {"label", task->label}, {"status", "running"}, {"already_running", true}});
                return;
            }

            const auto base_models_dir = std::filesystem::path(out_dir_str.empty() ? "C:\\AI\\models" : out_dir_str);
            const auto out_dir =
                (kind == "install" && !only_ninfer && !model_id.empty())
                    ? (base_models_dir / ("hf-" + model_id))
                    : base_models_dir;

            task->worker = std::thread([this, raw_task, repo, run_subprocess, base_spec,
                                        kind, install_kind, hf_repo, out_dir, base_models_dir,
                                        hf_token, only_ninfer, model_id, recipe, comps, tpl,
                                        comp_repo, comp_role] {
                const auto progress_cb = [raw_task](const HfDownloadProgress& p) {
                    std::lock_guard lock(raw_task->mutex);
                    if (!p.current_file.empty()) raw_task->current_file = p.current_file;
                    if (p.files_total > 0) {
                        raw_task->files_done  = p.files_done;
                        raw_task->files_total = p.files_total;
                    }
                    if (p.bytes_total > 0) {
                        raw_task->bytes_downloaded = p.bytes_done;
                        raw_task->bytes_total      = p.bytes_total;
                        raw_task->progress_percent = p.percent;
                    }
                    raw_task->speed_bytes_per_sec = p.speed_bytes_per_sec;
                    if (!p.log_line.empty()) {
                        raw_task->logs.push_back(p.log_line);
                        while (raw_task->logs.size() > 120) raw_task->logs.pop_front();
                    }
                };

                ConverterEnvStatus env;
                if (kind == "install" && install_kind == "convert") {
                    env = probe_converter_env();
                    if (!env.ready) {
                        {
                            std::lock_guard lock(raw_task->mutex);
                            raw_task->phase = "installing_runtime";
                        }
                        raw_task->append_log("Converter runtime missing PyTorch — installing Python/PyTorch venv first...");
                        const int setup_rc = run_subprocess(raw_task, build_converter_setup_command(), repo);
                        env                = probe_converter_env();
                        if (setup_rc != 0 || !env.ready) {
                            raw_task->append_log("Failed to bootstrap Python + PyTorch runtime.");
                            std::lock_guard lock(raw_task->mutex);
                            raw_task->exit_code = setup_rc != 0 ? setup_rc : 1;
                            raw_task->status    = "failed";
                            raw_task->phase     = "error";
                            return;
                        }
                    }
                }

                {
                    std::lock_guard lock(raw_task->mutex);
                    raw_task->phase = "downloading";
                }
                const auto dl = download_hf_repo(
                    {.repo_id = hf_repo, .output_dir = out_dir, .only_ninfer = only_ninfer, .hf_token = hf_token},
                    progress_cb, raw_task->cancel);
                if (!dl.ok) {
                    raw_task->append_log("ERROR: " + dl.error);
                    std::lock_guard lock(raw_task->mutex);
                    raw_task->exit_code = 1;
                    raw_task->status    = "failed";
                    raw_task->phase     = "error";
                    return;
                }

                if (only_ninfer) {
                    if (kind == "install" && !model_id.empty() && !dl.primary_ninfer_file.empty()) {
                        {
                            std::lock_guard lock(raw_task->mutex);
                            raw_task->phase = "registering";
                        }
                        SwapModelSpec spec = base_spec;
                        spec.id            = model_id;
                        spec.model_path    = dl.primary_ninfer_file;
                        upsert_model_spec(std::move(spec));
                        raw_task->append_log("Registered " + model_id + " -> " +
                                             dl.primary_ninfer_file.string());
                        std::lock_guard lock(raw_task->mutex);
                        raw_task->registered_model_id = model_id;
                    }
                    std::lock_guard lock(raw_task->mutex);
                    raw_task->exit_code        = 0;
                    raw_task->status           = "succeeded";
                    raw_task->phase            = "done";
                    raw_task->progress_percent = 100.0;
                    return;
                }

                if (kind == "download") {
                    std::lock_guard lock(raw_task->mutex);
                    raw_task->exit_code        = 0;
                    raw_task->status           = "succeeded";
                    raw_task->phase            = "done";
                    raw_task->progress_percent = 100.0;
                    return;
                }

                std::filesystem::path companion_dir;
                if (!comp_repo.empty()) {
                    {
                        std::lock_guard lock(raw_task->mutex);
                        raw_task->phase = "downloading_companion";
                    }
                    companion_dir = base_models_dir / ("hf-" + model_id + "-companion");
                    const auto cdl = download_hf_repo(
                        {.repo_id = comp_repo, .output_dir = companion_dir, .only_ninfer = false, .hf_token = hf_token},
                        progress_cb, raw_task->cancel);
                    if (!cdl.ok) {
                        raw_task->append_log("ERROR companion download: " + cdl.error);
                        std::lock_guard lock(raw_task->mutex);
                        raw_task->exit_code = 1;
                        raw_task->status    = "failed";
                        raw_task->phase     = "error";
                        return;
                    }
                }

                {
                    std::lock_guard lock(raw_task->mutex);
                    raw_task->phase        = "converting";
                    raw_task->current_file = "tools.convert (" + recipe + ")";
                }
                const auto out_raw    = base_models_dir / (model_id + ".raw.ninfer");
                const auto out_xinfer = base_models_dir / (model_id + ".xinfer");
                const auto out_ninfer = base_models_dir / (model_id + ".ninfer");
                std::filesystem::path packer;
                if (!config_.serve_binary.empty()) {
                    const auto candidate = config_.serve_binary.parent_path() / "xinfer-pack.exe";
                    std::error_code pec;
                    if (std::filesystem::is_regular_file(candidate, pec)) packer = candidate;
                }
                const std::filesystem::path conv_target = packer.empty() ? out_ninfer : out_raw;
                const std::string dev  = env.cuda_available ? "cuda" : "cpu";
                std::string conv_cmd   = quote_shell(env.python_executable) +
                                       " -m tools.convert --model " + quote_shell(out_dir.string()) +
                                       " --recipe " + quote_shell(recipe) + " --components " +
                                       quote_shell(comps) + " --device " + dev + " --proposal --name " +
                                       quote_shell(model_id) + " --out " + quote_shell(conv_target.string());
                if (!tpl.empty()) conv_cmd += " --resource chat_template.jinja=" + quote_shell(tpl);
                if (!companion_dir.empty()) {
                    conv_cmd += " --source " + comp_role + "=" + quote_shell(companion_dir.string());
                }
                raw_task->append_log("Running conversion (" + dev + "): " + recipe);
                const int rc = run_subprocess(raw_task, conv_cmd, repo);
                if (rc != 0) {
                    std::lock_guard lock(raw_task->mutex);
                    raw_task->exit_code = rc;
                    raw_task->status    = "failed";
                    raw_task->phase     = "error";
                    return;
                }

                std::filesystem::path final_artifact = conv_target;
                if (!packer.empty()) {
                    {
                        std::lock_guard lock(raw_task->mutex);
                        raw_task->phase        = "packing_xinfer";
                        raw_task->current_file = out_xinfer.filename().string();
                    }
                    std::string pack_cmd = quote_shell(packer.string()) + " " +
                                           quote_shell(out_raw.string()) + " " +
                                           quote_shell(out_xinfer.string());
                    if (!base_spec.preset.empty()) {
                        pack_cmd += " --preset " + quote_shell(base_spec.preset);
                    }
                    for (const auto& ea : base_spec.extra_args) {
                        pack_cmd += " --extra-arg " + quote_shell(ea);
                    }
                    raw_task->append_log("Packing DirectStorage 1.4.0 Zstd .xinfer package...");
                    const int pk_rc = run_subprocess(raw_task, pack_cmd, repo);
                    if (pk_rc == 0 && std::filesystem::exists(out_xinfer)) {
                        std::error_code rm_ec;
                        std::filesystem::remove(out_raw, rm_ec);
                        final_artifact = out_xinfer;
                    } else {
                        std::error_code mv_ec;
                        std::filesystem::rename(out_raw, out_ninfer, mv_ec);
                        final_artifact = mv_ec ? out_raw : out_ninfer;
                        raw_task->append_log("Warning: xinfer-pack fell back to uncompressed artifact.");
                    }
                }

                {
                    std::lock_guard lock(raw_task->mutex);
                    raw_task->phase = "registering";
                }
                SwapModelSpec spec = base_spec;
                spec.id            = model_id;
                spec.model_path    = final_artifact;
                upsert_model_spec(std::move(spec));
                raw_task->append_log("Registered " + model_id + " -> " + final_artifact.string());
                std::lock_guard lock(raw_task->mutex);
                raw_task->registered_model_id = model_id;
                raw_task->exit_code           = 0;
                raw_task->status              = "succeeded";
                raw_task->phase               = "done";
                raw_task->progress_percent    = 100.0;
            });
        } else {
            write_error(res, 400, "Unsupported task kind: " + kind);
            return;
        }

        const std::string created_id = task->id;
        {
            std::lock_guard lock(tasks_mutex_);
            tasks_.push_back(std::move(task));
        }
        write_json(res, 202, {{"id", created_id}, {"label", raw_task->label}, {"status", "running"}});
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
