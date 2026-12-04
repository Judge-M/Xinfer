#include "swap/hf_downloader.h"

#include <curl/curl.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <sstream>
#include <thread>

#if defined(_WIN32)
#    include <windows.h>
#endif

namespace xinfer::swap {
namespace {

using Json = nlohmann::json;

void ensure_curl_global_init() {
    static std::once_flag once;
    std::call_once(once, [] { curl_global_init(CURL_GLOBAL_DEFAULT); });
}

bool ends_with_ci(std::string_view value, std::string_view suffix) {
    if (value.size() < suffix.size()) return false;
    const auto offset = value.size() - suffix.size();
    for (std::size_t i = 0; i < suffix.size(); ++i) {
        const char a = static_cast<char>(std::tolower(static_cast<unsigned char>(value[offset + i])));
        const char b = static_cast<char>(std::tolower(static_cast<unsigned char>(suffix[i])));
        if (a != b) return false;
    }
    return true;
}

bool should_download_repo_file(std::string_view rel_path, bool only_ninfer) {
    if (rel_path.empty() || rel_path.starts_with(".git")) return false;
    if (only_ninfer) {
        return ends_with_ci(rel_path, ".xinfer") ||
               rel_path.find(".xinfer.part-") != std::string_view::npos ||
               ends_with_ci(rel_path, ".ninfer") ||
               rel_path.find(".ninfer.part-") != std::string_view::npos;
    }
    if (ends_with_ci(rel_path, ".gguf") || ends_with_ci(rel_path, ".png") ||
        ends_with_ci(rel_path, ".jpg") || ends_with_ci(rel_path, ".svg") ||
        ends_with_ci(rel_path, ".md") || ends_with_ci(rel_path, ".py")) {
        return false;
    }
    return ends_with_ci(rel_path, ".safetensors") || ends_with_ci(rel_path, ".json") ||
           ends_with_ci(rel_path, ".jinja") || ends_with_ci(rel_path, ".model") ||
           ends_with_ci(rel_path, ".txt");
}

struct CurlStringSink {
    std::string data;
};

size_t write_string_cb(char* ptr, size_t size, size_t nmemb, void* userdata) {
    const size_t total = size * nmemb;
    auto* sink         = static_cast<CurlStringSink*>(userdata);
    sink->data.append(ptr, total);
    return total;
}

std::string resolve_hf_token(const std::string& explicit_token) {
    if (!explicit_token.empty()) return explicit_token;
    if (const char* t = std::getenv("HF_TOKEN"); t && *t) return t;
    if (const char* t = std::getenv("HUGGING_FACE_HUB_TOKEN"); t && *t) return t;
    return {};
}

bool http_get_string(const std::string& url, const std::string& token, std::string& body_out,
                     std::string& error_out) {
    ensure_curl_global_init();
    CURL* curl = curl_easy_init();
    if (!curl) {
        error_out = "curl_easy_init failed";
        return false;
    }
    CurlStringSink sink;
    curl_slist* headers = nullptr;
    headers             = curl_slist_append(headers, "User-Agent: Xinfer/0.1");
    if (!token.empty()) {
        headers = curl_slist_append(headers, ("Authorization: Bearer " + token).c_str());
    }
    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 20L);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, 60L);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, write_string_cb);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &sink);

    const CURLcode rc = curl_easy_perform(curl);
    long status       = 0;
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &status);
    curl_slist_free_all(headers);
    curl_easy_cleanup(curl);

    if (rc != CURLE_OK) {
        error_out = std::string("HTTP GET failed: ") + curl_easy_strerror(rc);
        return false;
    }
    if (status < 200 || status >= 300) {
        error_out = "HTTP " + std::to_string(status) + " for " + url;
        return false;
    }
    body_out = std::move(sink.data);
    return true;
}

struct FileDownloadContext {
    std::ofstream* stream = nullptr;
    const std::atomic<bool>* cancel = nullptr;
    std::uint64_t bytes_before_file = 0;
    std::uint64_t initial_part_bytes = 0;
    std::uint64_t total_repo_bytes  = 0;
    std::size_t files_done          = 0;
    std::size_t files_total         = 0;
    std::string current_file;
    std::chrono::steady_clock::time_point started;
    std::chrono::steady_clock::time_point last_emit;
    const HfProgressCallback* on_progress = nullptr;
};

size_t write_file_cb(char* ptr, size_t size, size_t nmemb, void* userdata) {
    auto* ctx          = static_cast<FileDownloadContext*>(userdata);
    const size_t total = size * nmemb;
    if (ctx->cancel && ctx->cancel->load()) return 0;
    ctx->stream->write(ptr, static_cast<std::streamsize>(total));
    if (!ctx->stream->good()) return 0;
    return total;
}

int progress_cb(void* clientp, curl_off_t /*dltotal*/, curl_off_t dlnow, curl_off_t /*ultotal*/,
                curl_off_t /*ulnow*/) {
    auto* ctx = static_cast<FileDownloadContext*>(clientp);
    if (ctx->cancel && ctx->cancel->load()) return 1;
    const auto now = std::chrono::steady_clock::now();
    if (ctx->on_progress && *ctx->on_progress &&
        now - ctx->last_emit >= std::chrono::milliseconds(350)) {
        ctx->last_emit = now;
        const std::uint64_t done =
            ctx->bytes_before_file + ctx->initial_part_bytes + static_cast<std::uint64_t>(std::max<curl_off_t>(0, dlnow));
        const double elapsed =
            std::chrono::duration<double>(now - ctx->started).count();
        const double speed = elapsed > 0.1
                                 ? static_cast<double>(std::max<curl_off_t>(0, dlnow)) / elapsed
                                 : 0.0;
        const double pct = ctx->total_repo_bytes > 0
                               ? std::min(100.0, 100.0 * static_cast<double>(done) /
                                                     static_cast<double>(ctx->total_repo_bytes))
                               : 0.0;
        (*ctx->on_progress)(HfDownloadProgress{
            .current_file        = ctx->current_file,
            .files_done          = ctx->files_done,
            .files_total         = ctx->files_total,
            .bytes_done          = done,
            .bytes_total         = ctx->total_repo_bytes,
            .speed_bytes_per_sec = speed,
            .percent             = pct,
            .log_line            = "",
        });
    }
    return 0;
}

bool download_file_resumable(const std::string& url, const std::filesystem::path& dest,
                             std::uint64_t expected_size, const std::string& token,
                             FileDownloadContext& ctx, std::string& error_out) {
    std::error_code ec;
    if (std::filesystem::is_regular_file(dest, ec) &&
        (expected_size == 0 || std::filesystem::file_size(dest, ec) == expected_size)) {
        return true;
    }

    const auto finalize_part = [&](const std::filesystem::path& src_part) -> bool {
        // Windows Defender / Search Indexer often holds a brief scan lock on large newly closed .part files.
        for (int attempt = 0; attempt < 30; ++attempt) {
            std::error_code rm_ec;
            if (std::filesystem::exists(dest, rm_ec)) {
                std::filesystem::remove(dest, rm_ec);
            }
            ec.clear();
            std::filesystem::rename(src_part, dest, ec);
            if (!ec) return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(400));
        }
        error_out = "Failed to finalize " + dest.string() + ": " + ec.message();
        return false;
    };

    std::filesystem::create_directories(dest.parent_path(), ec);
    const std::filesystem::path part = dest.string() + ".part";
    std::uint64_t resume_from        = 0;
    if (std::filesystem::is_regular_file(part, ec)) {
        resume_from = std::filesystem::file_size(part, ec);
        if (expected_size > 0 && resume_from == expected_size) {
            return finalize_part(part);
        }
        if (expected_size > 0 && resume_from >= expected_size) {
            std::filesystem::remove(part, ec);
            resume_from = 0;
        }
    }

    ensure_curl_global_init();
    CURL* curl = curl_easy_init();
    if (!curl) {
        error_out = "curl_easy_init failed";
        return false;
    }

    std::ofstream out(part, std::ios::binary | (resume_from > 0 ? std::ios::app : std::ios::trunc));
    if (!out.is_open()) {
        curl_easy_cleanup(curl);
        error_out = "Cannot open file for writing: " + part.string();
        return false;
    }

    ctx.stream             = &out;
    ctx.initial_part_bytes = resume_from;
    ctx.started            = std::chrono::steady_clock::now();
    ctx.last_emit          = ctx.started - std::chrono::seconds(1);

    curl_slist* headers = nullptr;
    headers             = curl_slist_append(headers, "User-Agent: Xinfer/0.1");
    if (!token.empty()) {
        headers = curl_slist_append(headers, ("Authorization: Bearer " + token).c_str());
    }
    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 20L);
    curl_easy_setopt(curl, CURLOPT_LOW_SPEED_LIMIT, 1024L);
    curl_easy_setopt(curl, CURLOPT_LOW_SPEED_TIME, 45L);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, write_file_cb);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &ctx);
    curl_easy_setopt(curl, CURLOPT_XFERINFOFUNCTION, progress_cb);
    curl_easy_setopt(curl, CURLOPT_XFERINFODATA, &ctx);
    curl_easy_setopt(curl, CURLOPT_NOPROGRESS, 0L);
    if (resume_from > 0) {
        curl_easy_setopt(curl, CURLOPT_RESUME_FROM_LARGE, static_cast<curl_off_t>(resume_from));
    }

    const CURLcode rc = curl_easy_perform(curl);
    long status       = 0;
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &status);
    curl_slist_free_all(headers);
    curl_easy_cleanup(curl);
    out.flush();
    out.close();

    if (rc != CURLE_OK) {
        error_out = std::string("Download failed for ") + ctx.current_file + ": " +
                    curl_easy_strerror(rc);
        return false;
    }
    if (status != 200 && status != 206) {
        error_out = "HTTP " + std::to_string(status) + " downloading " + ctx.current_file;
        return false;
    }
    return finalize_part(part);
}

bool run_capture_silent(const std::string& command, std::string& output_out, int& exit_code_out) {
#if defined(_WIN32)
    SECURITY_ATTRIBUTES sa{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    HANDLE pipe_r = nullptr;
    HANDLE pipe_w = nullptr;
    if (!CreatePipe(&pipe_r, &pipe_w, &sa, 0)) return false;
    SetHandleInformation(pipe_r, HANDLE_FLAG_INHERIT, 0);

    STARTUPINFOA si{};
    si.cb         = sizeof(STARTUPINFOA);
    si.dwFlags    = STARTF_USESTDHANDLES;
    si.hStdOutput = pipe_w;
    si.hStdError  = pipe_w;
    PROCESS_INFORMATION pi{};
    std::string mutable_cmd = command;
    const BOOL ok           = CreateProcessA(nullptr, mutable_cmd.data(), nullptr, nullptr, TRUE,
                                             CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
    CloseHandle(pipe_w);
    if (!ok) {
        CloseHandle(pipe_r);
        return false;
    }
    output_out.clear();
    char buf[1024];
    DWORD bytes = 0;
    while (ReadFile(pipe_r, buf, sizeof(buf), &bytes, nullptr) && bytes > 0) {
        output_out.append(buf, bytes);
    }
    CloseHandle(pipe_r);
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
    exit_code_out = static_cast<int>(code);
    return true;
#else
    FILE* f = ::popen(command.c_str(), "r");
    if (!f) return false;
    output_out.clear();
    char buf[1024];
    while (const size_t n = std::fread(buf, 1, sizeof(buf), f)) {
        output_out.append(buf, n);
    }
    exit_code_out = ::pclose(f);
    return true;
#endif
}

} // namespace

HfDownloadResult download_hf_repo(const HfDownloadOptions& options,
                                  const HfProgressCallback& on_progress,
                                  const std::atomic<bool>& cancel_flag) {
    HfDownloadResult result;
    result.output_dir = options.output_dir;

    const std::string token = resolve_hf_token(options.hf_token);
    const std::string tree_url =
        "https://huggingface.co/api/models/" + options.repo_id + "/tree/main?recursive=1";

    if (on_progress) {
        on_progress(HfDownloadProgress{
            .log_line = "Fetching Hugging Face file manifest for " + options.repo_id + "...",
        });
    }

    std::string tree_json;
    if (!http_get_string(tree_url, token, tree_json, result.error)) return result;

    Json items;
    try {
        items = Json::parse(tree_json);
        if (!items.is_array()) {
            result.error = "Unexpected Hugging Face tree response format";
            return result;
        }
    } catch (const std::exception& e) {
        result.error = std::string("Failed to parse Hugging Face tree JSON: ") + e.what();
        return result;
    }

    struct Entry {
        std::string rel_path;
        std::uint64_t size = 0;
    };
    std::vector<Entry> targets;
    std::uint64_t total_bytes = 0;
    for (const auto& item : items) {
        if (item.value("type", "") != "file") continue;
        const std::string rel = item.value("path", "");
        if (!should_download_repo_file(rel, options.only_ninfer)) continue;
        std::uint64_t sz = item.value("size", 0ULL);
        if (item.contains("lfs") && item["lfs"].is_object()) {
            sz = item["lfs"].value("size", sz);
        }
        targets.push_back({rel, sz});
        total_bytes += sz;
    }

    if (targets.empty()) {
        result.error = "No matching downloadable model files found in " + options.repo_id;
        return result;
    }

    std::error_code ec;
    std::filesystem::create_directories(options.output_dir, ec);

    std::uint64_t bytes_done_before = 0;
    for (std::size_t idx = 0; idx < targets.size(); ++idx) {
        if (cancel_flag.load()) {
            result.error = "Download cancelled";
            return result;
        }
        const auto& t                = targets[idx];
        const auto dest              = options.output_dir / std::filesystem::path(t.rel_path);
        const std::string file_url   = "https://huggingface.co/" + options.repo_id + "/resolve/main/" + t.rel_path;

        if (on_progress) {
            on_progress(HfDownloadProgress{
                .current_file = t.rel_path,
                .files_done   = idx,
                .files_total  = targets.size(),
                .bytes_done   = bytes_done_before,
                .bytes_total  = total_bytes,
                .percent      = total_bytes > 0 ? 100.0 * static_cast<double>(bytes_done_before) /
                                                 static_cast<double>(total_bytes)
                                         : 0.0,
                .log_line     = "Downloading [" + std::to_string(idx + 1) + "/" +
                            std::to_string(targets.size()) + "] " + t.rel_path,
            });
        }

        FileDownloadContext ctx{
            .cancel            = &cancel_flag,
            .bytes_before_file = bytes_done_before,
            .total_repo_bytes  = total_bytes,
            .files_done        = idx,
            .files_total       = targets.size(),
            .current_file      = t.rel_path,
            .on_progress       = &on_progress,
        };
        if (!download_file_resumable(file_url, dest, t.size, token, ctx, result.error)) {
            return result;
        }

        bytes_done_before += t.size;
        result.files.push_back(dest);
        if (ends_with_ci(t.rel_path, ".xinfer")) {
            result.primary_ninfer_file = dest;
        } else if (ends_with_ci(t.rel_path, ".ninfer") && result.primary_ninfer_file.empty()) {
            result.primary_ninfer_file = dest;
        }
    }

    if (on_progress) {
        on_progress(HfDownloadProgress{
            .current_file = "",
            .files_done   = targets.size(),
            .files_total  = targets.size(),
            .bytes_done   = total_bytes,
            .bytes_total  = total_bytes,
            .percent      = 100.0,
            .log_line     = "Download complete (" + std::to_string(targets.size()) + " files)",
        });
    }
    result.ok = true;
    return result;
}

std::filesystem::path default_xinfer_venv_dir() {
#if defined(_WIN32)
    if (const char* local = std::getenv("LOCALAPPDATA"); local && *local) {
        return std::filesystem::path(local) / "Xinfer" / "venv";
    }
    return std::filesystem::path(".xinfer") / "venv";
#else
    if (const char* home = std::getenv("HOME"); home && *home) {
        return std::filesystem::path(home) / ".xinfer" / "venv";
    }
    return std::filesystem::path(".xinfer") / "venv";
#endif
}

ConverterEnvStatus probe_converter_env() {
    ConverterEnvStatus status;
    status.venv_dir = default_xinfer_venv_dir();

    std::vector<std::pair<std::string, bool>> candidates;
#if defined(_WIN32)
    const auto venv_py = status.venv_dir / "Scripts" / "python.exe";
    if (std::filesystem::is_regular_file(venv_py)) candidates.push_back({venv_py.string(), true});
    if (const char* env = std::getenv("XINFER_PYTHON"); env && *env) {
        candidates.push_back({env, false});
    }
    if (const char* local = std::getenv("LOCALAPPDATA"); local && *local) {
        for (const char* ver : {"Python312", "Python311", "Python313"}) {
            const auto p = std::filesystem::path(local) / "Programs" / "Python" / ver / "python.exe";
            if (std::filesystem::is_regular_file(p)) candidates.push_back({p.string(), false});
        }
    }
    candidates.push_back({"python.exe", false});
#else
    const auto venv_py = status.venv_dir / "bin" / "python";
    if (std::filesystem::is_regular_file(venv_py)) candidates.push_back({venv_py.string(), true});
    if (const char* env = std::getenv("XINFER_PYTHON"); env && *env) {
        candidates.push_back({env, false});
    }
    candidates.push_back({"python3", false});
#endif

    for (const auto& [exe, is_venv] : candidates) {
        std::string out;
        int rc = 1;
        const std::string cmd =
            "\"" + exe +
            "\" -c \"import importlib.util as u; "
            "t=u.find_spec('torch') is not None; "
            "n=u.find_spec('numpy') is not None; "
            "s=u.find_spec('safetensors') is not None; "
            "c=(__import__('torch').cuda.is_available() if t else False); "
            "print(f'PYOK|{int(t)}|{int(n)}|{int(s)}|{int(c)}')\"";
        if (!run_capture_silent(cmd, out, rc) || rc != 0) continue;
        const auto pos = out.find("PYOK|");
        if (pos == std::string::npos) continue;

        status.python_found      = true;
        status.python_executable = exe;
        status.in_xinfer_venv    = is_venv;
        const std::string tail   = out.substr(pos + 5);
        const bool t_ok          = tail.size() >= 1 && tail[0] == '1';
        const bool n_ok          = tail.size() >= 3 && tail[2] == '1';
        const bool s_ok          = tail.size() >= 5 && tail[4] == '1';
        const bool c_ok          = tail.size() >= 7 && tail[6] == '1';
        status.cuda_available    = c_ok;
        status.ready             = t_ok && n_ok && s_ok;
        if (status.ready) {
            status.message = status.cuda_available
                                 ? "Ready (CUDA PyTorch converter runtime detected)"
                                 : "Ready (CPU PyTorch converter runtime detected)";
            return status;
        }
        status.message = "Python found without PyTorch/safetensors — click 'Setup Converter Runtime' to install automatically.";
        // Keep checking other candidates in case a venv below exists; if first venv wasn't ready, try next
    }

    if (!status.python_found) {
        status.message = "Python + PyTorch not found yet — click 'Setup Converter Runtime' for 1-click installation (only needed for Safetensors models).";
    }
    return status;
}

std::string build_converter_setup_command() {
    const auto venv_dir = default_xinfer_venv_dir();
#if defined(_WIN32)
    std::ostringstream oss;
    oss << "powershell -NoProfile -ExecutionPolicy Bypass -Command \""
        << "$ErrorActionPreference='Stop'; "
        << "$py = @($env:LOCALAPPDATA+'\\Programs\\Python\\Python312\\python.exe', "
        << "$env:LOCALAPPDATA+'\\Programs\\Python\\Python311\\python.exe', "
        << "(Get-Command python -ErrorAction SilentlyContinue).Source) | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1; "
        << "if (-not $py) { Write-Output 'Installing Python 3.12 via winget...'; "
        << "winget install -e --id Python.Python.3.12 --silent --accept-package-agreements --accept-source-agreements; "
        << "$py = $env:LOCALAPPDATA+'\\Programs\\Python\\Python312\\python.exe' }; "
        << "if (-not (Test-Path $py)) { throw 'Python installation failed. Install Python 3.12 and retry.' }; "
        << "$venv = '" << venv_dir.string() << "'; "
        << "if (-not (Test-Path ($venv+'\\Scripts\\python.exe'))) { Write-Output 'Creating Xinfer converter venv...'; & $py -m venv $venv }; "
        << "$vpy = $venv+'\\Scripts\\python.exe'; "
        << "& $vpy -m pip install --upgrade pip; "
        << "$hasGpu = $null -ne (Get-Command nvidia-smi -ErrorAction SilentlyContinue); "
        << "if ($hasGpu) { Write-Output 'Installing PyTorch CUDA (cu128) into Xinfer venv...'; "
        << "& $vpy -m pip install --index-url https://download.pytorch.org/whl/cu128 torch; "
        << "if ($LASTEXITCODE -ne 0) { Write-Output 'Falling back to PyTorch CUDA (cu126)...'; "
        << "& $vpy -m pip install --index-url https://download.pytorch.org/whl/cu126 torch }; "
        << "if ($LASTEXITCODE -ne 0) { throw 'Failed to install PyTorch CUDA.' }; "
        << "Write-Output 'Installing numpy and safetensors...'; "
        << "& $vpy -m pip install numpy safetensors; "
        << "if ($LASTEXITCODE -ne 0) { throw 'Failed to install numpy and safetensors.' } } "
        << "else { Write-Output 'Installing PyTorch CPU + numpy + safetensors...'; "
        << "& $vpy -m pip install torch numpy safetensors; "
        << "if ($LASTEXITCODE -ne 0) { throw 'Failed to install CPU PyTorch dependencies.' } }; "
        << "Write-Output 'Xinfer converter runtime ready.'"
        << "\"";
    return oss.str();
#else
    return "python3 -m venv \"" + venv_dir.string() + "\" && \"" + (venv_dir / "bin" / "pip").string() +
           "\" install torch numpy safetensors";
#endif
}

} // namespace xinfer::swap
