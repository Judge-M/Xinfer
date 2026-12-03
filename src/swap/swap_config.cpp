#include "swap/swap_config.h"

#include <nlohmann/json.hpp>
#include <toml.hpp>

#include <algorithm>
#include <fstream>
#include <stdexcept>

namespace xinfer::swap {
namespace {

using Json = nlohmann::json;

std::string quote_arg(std::string_view arg) {
    bool needs_quotes = arg.empty();
    for (char ch : arg) {
        if (ch == ' ' || ch == '\t' || ch == '"') {
            needs_quotes = true;
            break;
        }
    }
    if (!needs_quotes) return std::string(arg);
    std::string out;
    out.reserve(arg.size() + 4);
    out.push_back('"');
    for (char ch : arg) {
        if (ch == '"') out.push_back('\\');
        out.push_back(ch);
    }
    out.push_back('"');
    return out;
}

std::string replace_port_placeholder(std::string cmd, std::uint16_t port) {
    const std::string port_str = std::to_string(port);
    for (const std::string_view token : {"${PORT}", "{PORT}", "$PORT"}) {
        std::size_t pos = 0;
        while ((pos = cmd.find(token, pos)) != std::string::npos) {
            cmd.replace(pos, token.size(), port_str);
            pos += port_str.size();
        }
    }
    return cmd;
}

SwapModelSpec parse_model_json(const Json& item) {
    SwapModelSpec spec;
    spec.id = item.value("id", std::string{});
    if (spec.id.empty()) throw std::invalid_argument("swap model entry is missing 'id'");
    if (item.contains("aliases") && item["aliases"].is_array()) {
        for (const auto& alias : item["aliases"]) {
            if (alias.is_string()) spec.aliases.push_back(alias.get<std::string>());
        }
    }
    spec.model_path  = item.value("model_path", std::string{});
    spec.config_path = item.value("config_path", std::string{});
    spec.cmd         = item.value("cmd", std::string{});
    spec.preset      = item.value("preset", std::string{});
    spec.uncensored  = item.value("uncensored", false);
    spec.ttl_seconds = item.value("ttl_seconds", 0U);
    if (item.contains("extra_args") && item["extra_args"].is_array()) {
        for (const auto& arg : item["extra_args"]) {
            if (arg.is_string()) spec.extra_args.push_back(arg.get<std::string>());
        }
    }
    if (item.contains("env") && item["env"].is_object()) {
        for (const auto& [k, v] : item["env"].items()) {
            if (v.is_string()) spec.env.emplace(k, v.get<std::string>());
        }
    }
    return spec;
}

SwapConfig load_json_config(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("failed to open swap JSON config: " + path.string());
    const Json root = Json::parse(in);
    SwapConfig cfg;
    cfg.host                   = root.value("host", cfg.host);
    cfg.port                   = static_cast<std::uint16_t>(root.value("port", std::uint32_t{cfg.port}));
    cfg.api_key                = root.value("api_key", cfg.api_key);
    cfg.serve_binary           = root.value("serve_binary", std::string{});
    cfg.models_dir             = root.value("models_dir", std::string{});
    cfg.wcache_dir             = root.value("wcache_dir", std::string{});
    cfg.disk_kv_dir            = root.value("disk_kv_dir", std::string{});
    cfg.repo_root              = root.value("repo_root", std::string{});
    cfg.ttl_seconds            = root.value("ttl_seconds", cfg.ttl_seconds);
    cfg.health_timeout_seconds = root.value("health_timeout_seconds", cfg.health_timeout_seconds);
    if (root.contains("models") && root["models"].is_array()) {
        for (const auto& item : root["models"]) { cfg.models.push_back(parse_model_json(item)); }
    }
    return cfg;
}

SwapConfig load_toml_config(const std::filesystem::path& path) {
    toml::table root;
    try {
        root = toml::parse_file(path.string());
    } catch (const toml::parse_error& err) {
        throw std::runtime_error("failed to parse swap TOML config " + path.string() + ": " +
                                 std::string(err.description()));
    }
    SwapConfig cfg;
    if (const auto* srv = root["server"].as_table()) {
        if (const auto v = (*srv)["host"].value<std::string>()) cfg.host = *v;
        if (const auto v = (*srv)["port"].value<std::int64_t>())
            cfg.port = static_cast<std::uint16_t>(*v);
        if (const auto v = (*srv)["api_key"].value<std::string>()) cfg.api_key = *v;
        if (const auto v = (*srv)["serve_binary"].value<std::string>()) cfg.serve_binary = *v;
        if (const auto v = (*srv)["models_dir"].value<std::string>()) cfg.models_dir = *v;
        if (const auto v = (*srv)["wcache_dir"].value<std::string>()) cfg.wcache_dir = *v;
        if (const auto v = (*srv)["disk_kv_dir"].value<std::string>()) cfg.disk_kv_dir = *v;
        if (const auto v = (*srv)["repo_root"].value<std::string>()) cfg.repo_root = *v;
        if (const auto v = (*srv)["ttl_seconds"].value<std::int64_t>())
            cfg.ttl_seconds = static_cast<std::uint32_t>(std::max<std::int64_t>(0, *v));
        if (const auto v = (*srv)["health_timeout_seconds"].value<std::int64_t>())
            cfg.health_timeout_seconds =
                static_cast<std::uint32_t>(std::max<std::int64_t>(1, *v));
    }
    if (const auto* models = root["models"].as_table()) {
        for (const auto& [k, node] : *models) {
            const auto* tbl = node.as_table();
            if (!tbl) continue;
            SwapModelSpec spec;
            spec.id = std::string(k.str());
            if (const auto v = (*tbl)["model_path"].value<std::string>()) spec.model_path = *v;
            if (const auto v = (*tbl)["path"].value<std::string>()) spec.model_path = *v;
            if (const auto v = (*tbl)["config_path"].value<std::string>()) spec.config_path = *v;
            if (const auto v = (*tbl)["config"].value<std::string>()) spec.config_path = *v;
            if (const auto v = (*tbl)["cmd"].value<std::string>()) spec.cmd = *v;
            if (const auto v = (*tbl)["preset"].value<std::string>()) spec.preset = *v;
            if (const auto v = (*tbl)["uncensored"].value<bool>()) spec.uncensored = *v;
            if (const auto v = (*tbl)["ttl_seconds"].value<std::int64_t>())
                spec.ttl_seconds = static_cast<std::uint32_t>(std::max<std::int64_t>(0, *v));
            if (const auto* arr = (*tbl)["aliases"].as_array()) {
                for (const auto& a : *arr) {
                    if (const auto s = a.value<std::string>()) spec.aliases.push_back(*s);
                }
            }
            if (const auto* arr = (*tbl)["extra_args"].as_array()) {
                for (const auto& a : *arr) {
                    if (const auto s = a.value<std::string>()) spec.extra_args.push_back(*s);
                }
            }
            if (const auto* env = (*tbl)["env"].as_table()) {
                for (const auto& [ek, ev] : *env) {
                    if (const auto sv = ev.value<std::string>()) {
                        spec.env.emplace(std::string(ek.str()), *sv);
                    }
                }
            }
            cfg.models.push_back(std::move(spec));
        }
    }
    return cfg;
}

} // namespace

SwapConfig load_swap_config(const std::filesystem::path& path) {
    if (path.extension() == ".json") return load_json_config(path);
    return load_toml_config(path);
}

void save_swap_config_json(const std::filesystem::path& path, const SwapConfig& config) {
    if (!path.parent_path().empty()) {
        std::filesystem::create_directories(path.parent_path());
    }
    Json root;
    root["host"]                   = config.host;
    root["port"]                   = config.port;
    root["api_key"]                = config.api_key;
    root["serve_binary"]           = config.serve_binary.string();
    root["models_dir"]             = config.models_dir.string();
    root["wcache_dir"]             = config.wcache_dir.string();
    root["disk_kv_dir"]            = config.disk_kv_dir.string();
    root["repo_root"]              = config.repo_root.string();
    root["ttl_seconds"]            = config.ttl_seconds;
    root["health_timeout_seconds"] = config.health_timeout_seconds;
    Json models                    = Json::array();
    for (const auto& m : config.models) {
        models.push_back({
            {"id", m.id},
            {"aliases", m.aliases},
            {"model_path", m.model_path.string()},
            {"config_path", m.config_path.string()},
            {"cmd", m.cmd},
            {"extra_args", m.extra_args},
            {"preset", m.preset},
            {"uncensored", m.uncensored},
            {"ttl_seconds", m.ttl_seconds},
            {"env", m.env},
        });
    }
    root["models"] = std::move(models);
    const std::filesystem::path tmp(path.string() + ".tmp");
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("failed to write swap config: " + path.string());
        out << root.dump(2) << '\n';
        if (!out) throw std::runtime_error("failed to flush swap config: " + path.string());
    }
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    if (ec) throw std::runtime_error("failed to replace swap config: " + ec.message());
}

const SwapModelSpec* resolve_model_spec(const SwapConfig& config, std::string_view requested_id) {
    for (const auto& m : config.models) {
        if (m.id == requested_id) return &m;
        for (const auto& alias : m.aliases) {
            if (alias == requested_id) return &m;
        }
    }
    return nullptr;
}

std::string build_backend_command(const SwapModelSpec& spec, const SwapConfig& config,
                                  std::uint16_t backend_port) {
    if (!spec.cmd.empty()) {
        return replace_port_placeholder(spec.cmd, backend_port);
    }
    const std::string exe =
        config.serve_binary.empty() ? "xinfer-serve" : config.serve_binary.string();
    std::string cmd = quote_arg(exe);
    if (!spec.config_path.empty()) {
        cmd += " --config " + quote_arg(spec.config_path.string());
    }
    if (!spec.model_path.empty()) {
        cmd += " " + quote_arg(spec.model_path.string());
    }
    cmd += " --host 127.0.0.1 --port " + std::to_string(backend_port);
    cmd += " --model-id " + quote_arg(spec.id);
    for (const auto& arg : spec.extra_args) {
        cmd += " " + quote_arg(arg);
    }
    return cmd;
}

std::optional<std::string> extract_requested_model(std::string_view json_body) {
    if (json_body.empty()) return std::nullopt;
    try {
        const auto parsed = Json::parse(json_body);
        if (!parsed.is_object() || !parsed.contains("model") || !parsed["model"].is_string()) {
            return std::nullopt;
        }
        auto model = parsed["model"].get<std::string>();
        if (model.empty()) return std::nullopt;
        return model;
    } catch (...) { return std::nullopt; }
}

} // namespace xinfer::swap
