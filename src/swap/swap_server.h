#pragma once

#include "swap/process_supervisor.h"
#include "swap/swap_config.h"

#include <httplib.h>
#include <spdlog/logger.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace xinfer::swap {

enum class BackendState {
    Idle,
    Loading,
    Ready,
    Stopping,
    Error,
};

struct BackgroundTask {
    std::string id;
    std::string kind;
    std::string label;
    std::atomic<bool> cancel{false};

    mutable std::mutex mutex;
    std::string status = "running"; // running | succeeded | failed
    std::string phase  = "queued";
    int exit_code      = 0;
    double progress_percent        = 0.0;
    std::uint64_t bytes_downloaded = 0;
    std::uint64_t bytes_total      = 0;
    std::size_t files_done         = 0;
    std::size_t files_total        = 0;
    double speed_bytes_per_sec     = 0.0;
    std::string current_file;
    std::string registered_model_id;
    std::deque<std::string> logs;
    std::unique_ptr<ProcessSupervisor> process;
    std::thread worker;

    void append_log(const std::string& line) {
        if (line.empty()) return;
        std::lock_guard lock(mutex);
        logs.push_back(line);
        while (logs.size() > 120) logs.pop_front();
    }
};

class SwapServer {
public:
    SwapServer(SwapConfig config, std::filesystem::path config_file_path,
               std::shared_ptr<spdlog::logger> logger);
    ~SwapServer();

    SwapServer(const SwapServer&)            = delete;
    SwapServer& operator=(const SwapServer&) = delete;

    [[nodiscard]] bool bind();
    bool listen();
    void wait_until_ready() const { server_.wait_until_ready(); }
    void stop();

    [[nodiscard]] std::uint16_t bound_port() const noexcept { return bound_port_; }
    [[nodiscard]] std::string active_model_id() const;
    [[nodiscard]] BackendState state() const;

private:
    struct ActiveBackend {
        std::string model_id;
        std::uint16_t port = 0;
        std::chrono::steady_clock::time_point started_at;
        std::chrono::steady_clock::time_point last_used_at;
        std::uint32_t ttl_seconds = 900;
        ProcessSupervisor supervisor;
    };

    void register_routes();
    bool authorize(const httplib::Request& req, httplib::Response& res) const;
    std::uint16_t allocate_backend_port();
    bool ensure_model_ready(const std::string& requested_id, std::string& error_out);
    void unload_active_locked();
    void watchdog_loop();

    void handle_models(const httplib::Request& req, httplib::Response& res);
    void handle_model_by_id(const httplib::Request& req, httplib::Response& res);
    void handle_proxy_post(const httplib::Request& req, httplib::Response& res);
    void handle_proxy_passthrough(const httplib::Request& req, httplib::Response& res);
    void handle_swap_status(const httplib::Request& req, httplib::Response& res);
    void handle_swap_load(const httplib::Request& req, httplib::Response& res);
    void handle_swap_unload(const httplib::Request& req, httplib::Response& res);
    void handle_mcp_info(const httplib::Request& req, httplib::Response& res);
    void handle_connect_check(const httplib::Request& req, httplib::Response& res);
    void handle_swap_upsert_model(const httplib::Request& req, httplib::Response& res);
    void handle_swap_delete_model(const httplib::Request& req, httplib::Response& res);
    void handle_hardware(const httplib::Request& req, httplib::Response& res);
    void handle_scan_models(const httplib::Request& req, httplib::Response& res);
    void handle_converter_status(const httplib::Request& req, httplib::Response& res);
    void handle_list_tasks(const httplib::Request& req, httplib::Response& res);
    void handle_create_task(const httplib::Request& req, httplib::Response& res);

    void upsert_model_spec(SwapModelSpec spec);

    SwapConfig config_;
    std::filesystem::path config_file_path_;
    std::shared_ptr<spdlog::logger> logger_;

    httplib::Server server_;
    std::uint16_t bound_port_ = 0;
    std::uint16_t next_port_  = 18200;

    mutable std::mutex state_mutex_;
    std::mutex swap_mutex_;
    std::unique_ptr<ActiveBackend> active_;
    BackendState state_ = BackendState::Idle;
    std::string loading_model_id_;
    std::string last_error_;
    std::atomic<std::uint64_t> active_requests_{0};

    std::mutex tasks_mutex_;
    std::vector<std::unique_ptr<BackgroundTask>> tasks_;
    std::uint64_t next_task_seq_ = 1;

    std::atomic<bool> stop_requested_{false};
    std::thread watchdog_;
};

} // namespace xinfer::swap
