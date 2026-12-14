#include "core/cpu/system.h"
#include "product/logging/logging.h"
#include "swap/swap_config.h"
#include "swap/swap_server.h"

#include <atomic>
#include <chrono>
#include <csignal>
#include <exception>
#include <filesystem>
#include <iostream>
#include <string>
#include <string_view>
#include <thread>

namespace {

std::atomic<bool> g_stop_requested{false};
void handle_signal(int) { g_stop_requested.store(true, std::memory_order_relaxed); }

std::filesystem::path executable_dir(const char* argv0) {
    if (!argv0 || !*argv0) return {};
    std::error_code ec;
    const auto full = std::filesystem::weakly_canonical(argv0, ec);
    return ec ? std::filesystem::path(argv0).parent_path() : full.parent_path();
}

void print_usage() {
    std::cout << "usage: xinfer-swap [--config FILE] [options]\n\n"
              << "On-demand model-switching OpenAI/Anthropic reverse proxy for Xinfer\n"
              << "(inspired by mostlygeek/llama-swap).\n\n"
              << "  --config FILE       Path to xinfer-swap.toml or xinfer-models.json\n"
              << "  --host IP           Listen host (default 127.0.0.1)\n"
              << "  --port PORT         Listen port (default 8080)\n"
              << "  --api-key KEY       Optional Bearer / x-api-key auth token\n"
              << "  --models-dir DIR    Default model scan directory for GUI\n"
              << "  --ttl SECONDS       Auto-unload idle model after N seconds (default 900, 0=off)\n"
              << "  --serve-bin FILE    Path to xinfer-serve executable\n"
              << "  --repo-root DIR     Working repository root for tools.convert scripts\n"
              << "  --help, -h          Show this help message\n";
}

} // namespace

int main(int argc, char** argv) {
    (void)ninfer::exempt_process_from_power_throttling();
    xinfer::swap::SwapConfig config;
    std::filesystem::path config_path;
    std::string host_override;
    int port_override     = -1;
    int ttl_override      = -1;
    std::string key_override;
    std::filesystem::path models_dir_override;
    std::filesystem::path serve_bin_override;
    std::filesystem::path repo_root_override;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        const auto next            = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument(std::string(flag) + " requires a value");
            return argv[++i];
        };
        try {
            if (arg == "--help" || arg == "-h") {
                print_usage();
                return 0;
            } else if (arg == "--config") {
                config_path = next("--config");
            } else if (arg == "--host") {
                host_override = next("--host");
            } else if (arg == "--port") {
                port_override = std::stoi(next("--port"));
            } else if (arg == "--api-key") {
                key_override = next("--api-key");
            } else if (arg == "--models-dir") {
                models_dir_override = next("--models-dir");
            } else if (arg == "--ttl") {
                ttl_override = std::stoi(next("--ttl"));
            } else if (arg == "--serve-bin") {
                serve_bin_override = next("--serve-bin");
            } else if (arg == "--repo-root") {
                repo_root_override = next("--repo-root");
            } else {
                std::cerr << "xinfer-swap: unknown option: " << arg << '\n';
                return 1;
            }
        } catch (const std::exception& err) {
            std::cerr << "xinfer-swap: " << err.what() << '\n';
            return 1;
        }
    }

    try {
        if (!config_path.empty() && std::filesystem::exists(config_path)) {
            config = xinfer::swap::load_swap_config(config_path);
        } else if (!config_path.empty() && config_path.extension() == ".json") {
            xinfer::swap::save_swap_config_json(config_path, config);
        } else if (!config_path.empty()) {
            std::cerr << "xinfer-swap: config file not found: " << config_path.string() << '\n';
            return 1;
        }
    } catch (const std::exception& err) {
        std::cerr << "xinfer-swap: " << err.what() << '\n';
        return 1;
    }

    if (!host_override.empty()) config.host = host_override;
    if (port_override >= 0) config.port = static_cast<std::uint16_t>(port_override);
    if (ttl_override >= 0) config.ttl_seconds = static_cast<std::uint32_t>(ttl_override);
    if (!key_override.empty()) config.api_key = key_override;
    if (!models_dir_override.empty()) config.models_dir = models_dir_override;
    if (!serve_bin_override.empty()) config.serve_binary = serve_bin_override;
    if (!repo_root_override.empty()) config.repo_root = repo_root_override;

    if (config.serve_binary.empty()) {
        const auto exe_dir = executable_dir(argv[0]);
#if defined(_WIN32)
        const auto sibling = exe_dir / "xinfer-serve.exe";
#else
        const auto sibling = exe_dir / "xinfer-serve";
#endif
        if (!exe_dir.empty() && std::filesystem::exists(sibling)) {
            config.serve_binary = sibling;
        }
    }

    ninfer::product::LoggingRuntime logging(
        {.logger_name  = "xinfer-swap",
         .level        = ninfer::product::LogLevel::Info,
         .presentation = ninfer::product::LogPresentation::Service});
    const auto logger = logging.logger();

    xinfer::swap::SwapServer server(std::move(config), config_path, logger);
    if (!server.bind()) {
        logger->error("xinfer-swap: failed to bind {}:{}", host_override.empty() ? "127.0.0.1" : host_override,
                      port_override >= 0 ? port_override : 8080);
        return 1;
    }

    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    std::jthread stop_watch([&server](std::stop_token token) {
        while (!token.stop_requested()) {
            if (g_stop_requested.load(std::memory_order_relaxed)) {
                server.stop();
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
    });

    logger->info("xinfer-swap listening on http://127.0.0.1:{}", server.bound_port());
    if (!server.listen()) {
        logger->error("xinfer-swap server stopped unexpectedly");
        return 1;
    }
    return 0;
}
