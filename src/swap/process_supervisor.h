#pragma once

#include <chrono>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace xinfer::swap {

// Manages a single active backend server child process and guarantees cleanup via a Windows
// Job Object (or POSIX process group) so 16 GiB VRAM is freed deterministically on swap/exit.
class ProcessSupervisor {
public:
    ProcessSupervisor() = default;
    ~ProcessSupervisor();

    ProcessSupervisor(const ProcessSupervisor&)            = delete;
    ProcessSupervisor& operator=(const ProcessSupervisor&) = delete;

    void start(const std::string& command_line, const std::filesystem::path& working_dir,
               const std::unordered_map<std::string, std::string>& env_overrides);

    void stop(std::chrono::milliseconds grace_timeout = std::chrono::milliseconds(4000));

    [[nodiscard]] bool running() const;
    [[nodiscard]] int exit_code() const;
    [[nodiscard]] std::vector<std::string> recent_logs(std::size_t max_lines = 120) const;

private:
    void append_logs(std::string_view chunk);
    void reader_loop();

    mutable std::mutex mutex_;
    std::deque<std::string> log_lines_;
    std::string partial_line_;

#if defined(_WIN32)
    void* job_handle_     = nullptr;
    void* process_handle_ = nullptr;
    void* pipe_read_      = nullptr;
#else
    long child_pid_ = -1;
    int pipe_fd_    = -1;
#endif
    std::thread reader_thread_;
    mutable bool exited_      = false;
    mutable int exit_code_    = 0;
};

} // namespace xinfer::swap
