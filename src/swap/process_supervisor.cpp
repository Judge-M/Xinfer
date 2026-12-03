#include "swap/process_supervisor.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string_view>

#if defined(_WIN32)
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#else
#    include <cerrno>
#    include <csignal>
#    include <cstring>
#    include <fcntl.h>
#    include <sys/types.h>
#    include <sys/wait.h>
#    include <unistd.h>
#endif

namespace xinfer::swap {
namespace {

constexpr std::size_t kMaxLogLines = 500;

#if defined(_WIN32)
std::wstring to_wide(std::string_view text) {
    if (text.empty()) return {};
    const int len =
        ::MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), nullptr, 0);
    if (len <= 0) return {};
    std::wstring out(static_cast<std::size_t>(len), L'\0');
    ::MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), out.data(), len);
    return out;
}

std::vector<wchar_t> build_env_block(const std::unordered_map<std::string, std::string>& extra) {
    if (extra.empty()) return {};
    std::unordered_map<std::wstring, std::wstring> merged;
    LPWCH raw_env = ::GetEnvironmentStringsW();
    if (raw_env) {
        const wchar_t* cur = raw_env;
        while (*cur) {
            const std::wstring entry(cur);
            cur += entry.size() + 1;
            const auto eq = entry.find(L'=');
            if (eq != std::wstring::npos && eq > 0) {
                merged[entry.substr(0, eq)] = entry.substr(eq + 1);
            }
        }
        ::FreeEnvironmentStringsW(raw_env);
    }
    for (const auto& [k, v] : extra) {
        merged[to_wide(k)] = to_wide(v);
    }
    std::vector<wchar_t> block;
    for (const auto& [k, v] : merged) {
        block.insert(block.end(), k.begin(), k.end());
        block.push_back(L'=');
        block.insert(block.end(), v.begin(), v.end());
        block.push_back(L'\0');
    }
    block.push_back(L'\0');
    return block;
}
#endif

} // namespace

ProcessSupervisor::~ProcessSupervisor() { stop(std::chrono::milliseconds(2000)); }

void ProcessSupervisor::append_logs(std::string_view chunk) {
    std::lock_guard lock(mutex_);
    for (char ch : chunk) {
        if (ch == '\r') continue;
        if (ch == '\n') {
            log_lines_.push_back(std::move(partial_line_));
            partial_line_.clear();
            while (log_lines_.size() > kMaxLogLines) log_lines_.pop_front();
        } else {
            partial_line_.push_back(ch);
        }
    }
}

void ProcessSupervisor::reader_loop() {
#if defined(_WIN32)
    HANDLE pipe = reinterpret_cast<HANDLE>(pipe_read_);
    std::array<char, 4096> buf{};
    DWORD read_bytes = 0;
    while (pipe && ::ReadFile(pipe, buf.data(), static_cast<DWORD>(buf.size()), &read_bytes,
                              nullptr) &&
           read_bytes > 0) {
        append_logs({buf.data(), read_bytes});
    }
#else
    std::array<char, 4096> buf{};
    while (pipe_fd_ >= 0) {
        const ssize_t n = ::read(pipe_fd_, buf.data(), buf.size());
        if (n <= 0) break;
        append_logs({buf.data(), static_cast<std::size_t>(n)});
    }
#endif
}

void ProcessSupervisor::start(const std::string& command_line,
                              const std::filesystem::path& working_dir,
                              const std::unordered_map<std::string, std::string>& env_overrides) {
    stop(std::chrono::milliseconds(2000));
    {
        std::lock_guard lock(mutex_);
        log_lines_.clear();
        partial_line_.clear();
        exited_    = false;
        exit_code_ = 0;
    }

#if defined(_WIN32)
    HANDLE job = ::CreateJobObjectW(nullptr, nullptr);
    if (!job) throw std::runtime_error("CreateJobObjectW failed");
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION jeli{};
    jeli.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (!::SetInformationJobObject(job, JobObjectExtendedLimitInformation, &jeli, sizeof(jeli))) {
        ::CloseHandle(job);
        throw std::runtime_error("SetInformationJobObject failed");
    }

    SECURITY_ATTRIBUTES sa{};
    sa.nLength              = sizeof(sa);
    sa.bInheritHandle       = TRUE;
    HANDLE pipe_r           = nullptr;
    HANDLE pipe_w           = nullptr;
    if (!::CreatePipe(&pipe_r, &pipe_w, &sa, 0)) {
        ::CloseHandle(job);
        throw std::runtime_error("CreatePipe failed");
    }
    ::SetHandleInformation(pipe_r, HANDLE_FLAG_INHERIT, 0);

    STARTUPINFOW si{};
    si.cb         = sizeof(si);
    si.dwFlags    = STARTF_USESTDHANDLES;
    si.hStdOutput = pipe_w;
    si.hStdError  = pipe_w;
    si.hStdInput  = ::GetStdHandle(STD_INPUT_HANDLE);

    PROCESS_INFORMATION pi{};
    std::wstring wcmd = to_wide(command_line);
    std::wstring wdir = working_dir.empty() ? std::wstring{} : working_dir.wstring();
    auto env_block    = build_env_block(env_overrides);

    const DWORD flags = CREATE_NO_WINDOW | CREATE_SUSPENDED |
                        (env_block.empty() ? 0U : CREATE_UNICODE_ENVIRONMENT);
    const BOOL ok = ::CreateProcessW(
        nullptr, wcmd.data(), nullptr, nullptr, TRUE, flags,
        env_block.empty() ? nullptr : env_block.data(),
        wdir.empty() ? nullptr : wdir.c_str(), &si, &pi);
    ::CloseHandle(pipe_w);
    if (!ok) {
        const DWORD err = ::GetLastError();
        ::CloseHandle(pipe_r);
        ::CloseHandle(job);
        throw std::runtime_error("CreateProcessW failed (" + std::to_string(err) +
                                 "): " + command_line);
    }

    ::AssignProcessToJobObject(job, pi.hProcess);
    ::ResumeThread(pi.hThread);
    ::CloseHandle(pi.hThread);

    job_handle_     = reinterpret_cast<void*>(job);
    process_handle_ = reinterpret_cast<void*>(pi.hProcess);
    pipe_read_      = reinterpret_cast<void*>(pipe_r);
    reader_thread_  = std::thread([this] { reader_loop(); });
#else
    int pipe_fds[2]{-1, -1};
    if (::pipe(pipe_fds) != 0) throw std::runtime_error("pipe() failed");
    const pid_t pid = ::fork();
    if (pid < 0) {
        ::close(pipe_fds[0]);
        ::close(pipe_fds[1]);
        throw std::runtime_error("fork() failed");
    }
    if (pid == 0) {
        ::close(pipe_fds[0]);
        ::dup2(pipe_fds[1], STDOUT_FILENO);
        ::dup2(pipe_fds[1], STDERR_FILENO);
        ::close(pipe_fds[1]);
        ::setpgid(0, 0);
        if (!working_dir.empty()) (void)::chdir(working_dir.c_str());
        for (const auto& [k, v] : env_overrides) ::setenv(k.c_str(), v.c_str(), 1);
        ::execl("/bin/sh", "sh", "-c", command_line.c_str(), nullptr);
        ::_exit(127);
    }
    ::close(pipe_fds[1]);
    child_pid_     = static_cast<long>(pid);
    pipe_fd_       = pipe_fds[0];
    reader_thread_ = std::thread([this] { reader_loop(); });
#endif
}

void ProcessSupervisor::stop(std::chrono::milliseconds grace_timeout) {
#if defined(_WIN32)
    HANDLE job     = reinterpret_cast<HANDLE>(job_handle_);
    HANDLE process = reinterpret_cast<HANDLE>(process_handle_);
    HANDLE pipe    = reinterpret_cast<HANDLE>(pipe_read_);
    if (job) {
        ::TerminateJobObject(job, 0);
    }
    if (process) {
        ::WaitForSingleObject(process, static_cast<DWORD>(grace_timeout.count()));
        DWORD code = 0;
        if (::GetExitCodeProcess(process, &code)) {
            std::lock_guard lock(mutex_);
            exited_    = true;
            exit_code_ = static_cast<int>(code);
        }
        ::CloseHandle(process);
        process_handle_ = nullptr;
    }
    if (job) {
        ::CloseHandle(job);
        job_handle_ = nullptr;
    }
    if (pipe) {
        ::CloseHandle(pipe);
        pipe_read_ = nullptr;
    }
    if (reader_thread_.joinable()) reader_thread_.join();
#else
    if (child_pid_ > 0) {
        ::kill(-static_cast<pid_t>(child_pid_), SIGTERM);
        int status = 0;
        for (int i = 0; i < 40; ++i) {
            if (::waitpid(static_cast<pid_t>(child_pid_), &status, WNOHANG) > 0) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        ::kill(-static_cast<pid_t>(child_pid_), SIGKILL);
        ::waitpid(static_cast<pid_t>(child_pid_), &status, 0);
        child_pid_ = -1;
        std::lock_guard lock(mutex_);
        exited_    = true;
        exit_code_ = WIFEXITED(status) ? WEXITSTATUS(status) : 1;
    }
    if (pipe_fd_ >= 0) {
        ::close(pipe_fd_);
        pipe_fd_ = -1;
    }
    if (reader_thread_.joinable()) reader_thread_.join();
#endif
}

bool ProcessSupervisor::running() const {
#if defined(_WIN32)
    HANDLE process = reinterpret_cast<HANDLE>(process_handle_);
    if (!process) return false;
    const DWORD wait = ::WaitForSingleObject(process, 0);
    if (wait == WAIT_TIMEOUT) return true;
    DWORD code = 0;
    if (::GetExitCodeProcess(process, &code)) {
        std::lock_guard lock(mutex_);
        exited_    = true;
        exit_code_ = static_cast<int>(code);
    }
    return false;
#else
    if (child_pid_ <= 0) return false;
    int status     = 0;
    const pid_t rv = ::waitpid(static_cast<pid_t>(child_pid_), &status, WNOHANG);
    if (rv == 0) return true;
    if (rv > 0) {
        std::lock_guard lock(mutex_);
        exited_    = true;
        exit_code_ = WIFEXITED(status) ? WEXITSTATUS(status) : 1;
    }
    return false;
#endif
}

int ProcessSupervisor::exit_code() const {
    std::lock_guard lock(mutex_);
    return exit_code_;
}

std::vector<std::string> ProcessSupervisor::recent_logs(std::size_t max_lines) const {
    std::lock_guard lock(mutex_);
    const std::size_t start =
        log_lines_.size() > max_lines ? log_lines_.size() - max_lines : 0;
    return {log_lines_.begin() + static_cast<std::ptrdiff_t>(start), log_lines_.end()};
}

} // namespace xinfer::swap
