#include "swap/swap_config.h"
#include "swap/swap_server.h"

#include "product/logging/logging.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <thread>
#ifdef _WIN32
#include <windows.h>
#endif

namespace {

int check(bool condition, const char* label) {
    if (!condition) {
        std::cerr << "FAILED: " << label << '\n';
        return 1;
    }
    return 0;
}

int run_mock_backend(std::uint16_t port, const std::string& model_name) {
    httplib::Server srv;
    srv.Get("/health", [](const httplib::Request&, httplib::Response& res) {
        res.status = 200;
        res.set_content(R"({"status":"ok"})", "application/json");
    });
    srv.Post("/v1/chat/completions", [model_name](const httplib::Request&, httplib::Response& res) {
        res.status = 200;
        nlohmann::json body = {
            {"id", "mock-chat-1"},
            {"object", "chat.completion"},
            {"model", model_name},
            {"choices", nlohmann::json::array({
                {{"index", 0}, {"message", {{"role", "assistant"}, {"content", "hello from " + model_name}}}, {"finish_reason", "stop"}}
            })}
        };
        res.set_content(body.dump(), "application/json");
    });
    srv.listen("127.0.0.1", port);
    return 0;
}

std::string current_exe_path() {
#ifdef _WIN32
    char buf[MAX_PATH]{};
    DWORD len = GetModuleFileNameA(nullptr, buf, MAX_PATH);
    return std::string(buf, len);
#else
    return "";
#endif
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 4 && std::strcmp(argv[1], "--mock-backend") == 0) {
        const auto port = static_cast<std::uint16_t>(std::stoi(argv[2]));
        return run_mock_backend(port, argv[3]);
    }
    int failures = 0;

    // 1. Config JSON round-trip and command generation.
    xinfer::swap::SwapConfig cfg;
    cfg.host        = "127.0.0.1";
    cfg.port        = 0;
    cfg.ttl_seconds = 600;
    cfg.models.push_back({
        .id          = "qwen3.8-27b",
        .aliases     = {"qwen-27b"},
        .model_path  = "C:/AI/models/qwen3_8_27b_5080_v3.ninfer",
        .extra_args  = {"--embedding-host", "--kv-dtype", "nvfp4"},
        .preset      = "16GB Blackwell Dense 27B",
        .uncensored  = false,
    });
    cfg.models.push_back({
        .id  = "custom-cmd",
        .cmd = "xinfer-serve --port ${PORT} --model-id custom-cmd",
    });

    const auto tmp_json = std::filesystem::temp_directory_path() / "xinfer_swap_test_cfg.json";
    std::filesystem::remove(tmp_json);
    xinfer::swap::save_swap_config_json(tmp_json, cfg);
    const auto reloaded = xinfer::swap::load_swap_config(tmp_json);
    std::filesystem::remove(tmp_json);

    failures += check(reloaded.models.size() == 2, "round-trip model count");
    failures += check(xinfer::swap::resolve_model_spec(reloaded, "qwen-27b") != nullptr,
                      "alias resolution");
    const auto cmd1 = xinfer::swap::build_backend_command(reloaded.models[0], reloaded, 18255);
    failures += check(cmd1.find("--port 18255") != std::string::npos, "generated port flag");
    failures += check(cmd1.find("--embedding-host") != std::string::npos, "extra args preserved");
    const auto cmd2 = xinfer::swap::build_backend_command(reloaded.models[1], reloaded, 18256);
    failures += check(cmd2 == "xinfer-serve --port 18256 --model-id custom-cmd",
                      "${PORT} replacement matches llama-swap style");

    const auto extracted =
        xinfer::swap::extract_requested_model(R"({"model":"qwen-27b","messages":[]})");
    failures += check(extracted && *extracted == "qwen-27b", "extract requested model from JSON");

    // 2. Live loopback HTTP control API check with port == 0 (ephemeral allocation).
    cfg.port = 0;
    const std::string self_exe = current_exe_path();
    if (!self_exe.empty()) {
        cfg.models.push_back({
            .id  = "mock-a",
            .cmd = "\"" + self_exe + "\" --mock-backend ${PORT} mock-a",
        });
        cfg.models.push_back({
            .id  = "mock-b",
            .cmd = "\"" + self_exe + "\" --mock-backend ${PORT} mock-b",
        });
    }
    ninfer::product::LoggingRuntime logging({.logger_name = "xinfer_swap_test"});
    xinfer::swap::SwapServer server(cfg, {}, logging.logger());
    failures += check(server.bind(), "server binds loopback port");
    const std::uint16_t port = server.bound_port();
    std::atomic<bool> listen_done{false};
    std::atomic<bool> listen_ok{false};
    std::jthread server_thread([&server, &listen_done, &listen_ok] {
        listen_ok   = server.listen();
        listen_done = true;
    });
    server.wait_until_ready();

    httplib::Client cli("127.0.0.1", port);
    cli.set_connection_timeout(2, 0);
    cli.set_read_timeout(5, 0);
    const auto models_res = cli.Get("/v1/models");
    if (!models_res) {
        std::cerr << "GET /v1/models httplib error: " << httplib::to_string(models_res.error())
                  << " valid=" << cli.is_valid() << " done=" << listen_done.load()
                  << " ok=" << listen_ok.load() << '\n';
    }
    failures += check(models_res && models_res->status == 200, "GET /v1/models 200");
    const size_t initial_models = self_exe.empty() ? 2 : 4;
    if (models_res) {
        const auto j = nlohmann::json::parse(models_res->body);
        failures += check(j["data"].size() == initial_models, "/v1/models returns configured models");
        failures += check(j["data"][0]["loaded"] == false, "cold model initially unloaded");
    }

    const auto status_res = cli.Get("/swap/status");
    failures += check(status_res && status_res->status == 200, "GET /swap/status 200");
    if (status_res) {
        const auto j = nlohmann::json::parse(status_res->body);
        failures += check(j["state"] == "idle", "initial swap state is idle");
    }

    const auto hw_res = cli.Get("/api/hardware");
    failures += check(hw_res && hw_res->status == 200, "GET /api/hardware 200");

    const auto conv_res = cli.Get("/api/converter-status");
    failures += check(conv_res && conv_res->status == 200, "GET /api/converter-status 200");
    if (conv_res) {
        const auto j = nlohmann::json::parse(conv_res->body);
        failures += check(j.contains("ready") && j.contains("python_found") && j.contains("message"),
                          "/api/converter-status returns expected fields");
    }

    const auto bad_task = cli.Post("/api/tasks", R"({"kind":"nonexistent"})", "application/json");
    failures += check(bad_task && bad_task->status == 400, "POST /api/tasks invalid kind returns 400");

    const auto upsert_res = cli.Post(
        "/swap/models",
        R"({"id":"qwen3.6-35b-a3b","model_path":"C:/AI/models/qwen3_6_35b_a3b.ninfer","uncensored":true})",
        "application/json");
    failures += check(upsert_res && upsert_res->status == 200, "POST /swap/models 200");
    const auto models_after = cli.Get("/v1/models");
    failures += check(models_after && nlohmann::json::parse(models_after->body)["data"].size() == initial_models + 1,
                      "/v1/models reflects upserted model");

    if (!self_exe.empty()) {
        // 3. End-to-end model load + auto-switch + unload via ProcessSupervisor.
        const auto chat_a = cli.Post(
            "/v1/chat/completions",
            R"({"model":"mock-a","messages":[{"role":"user","content":"hi"}]})",
            "application/json");
        failures += check(chat_a && chat_a->status == 200, "POST /v1/chat/completions loads mock-a");
        if (chat_a) {
            const auto j = nlohmann::json::parse(chat_a->body);
            failures += check(j["choices"][0]["message"]["content"] == "hello from mock-a",
                              "mock-a handled chat completion");
        }

        const auto chat_b = cli.Post(
            "/v1/chat/completions",
            R"({"model":"mock-b","messages":[{"role":"user","content":"hi"}]})",
            "application/json");
        failures += check(chat_b && chat_b->status == 200, "POST /v1/chat/completions swaps to mock-b");
        if (chat_b) {
            const auto j = nlohmann::json::parse(chat_b->body);
            failures += check(j["choices"][0]["message"]["content"] == "hello from mock-b",
                              "mock-b handled chat completion after swap");
        }

        const auto mcp_res = cli.Get("/v1/mcp");
        failures += check(mcp_res && mcp_res->status == 200, "GET /v1/mcp 200");
        if (mcp_res) {
            const auto j = nlohmann::json::parse(mcp_res->body);
            failures += check(j["protocol"] == "mcp-2024-11-05" && j["active_model"] == "mock-b",
                              "/v1/mcp reports active model");
        }

        const auto check_res = cli.Post("/api/connect-check", "{}", "application/json");
        failures += check(check_res && check_res->status == 200, "POST /api/connect-check 200");
        if (check_res) {
            const auto j = nlohmann::json::parse(check_res->body);
            failures += check(j["ok"] == true && j["inference_tested"] == true &&
                                  j["reply"] == "hello from mock-b",
                              "/api/connect-check executed chat roundtrip");
        }

        const auto unload_res = cli.Post("/swap/unload", "{}", "application/json");
        failures += check(unload_res && unload_res->status == 200, "POST /swap/unload 200");
        const auto status_after = cli.Get("/swap/status");
        failures += check(status_after && nlohmann::json::parse(status_after->body)["state"] == "idle",
                          "swap state returns to idle after unload");
    }

    server.stop();
    if (failures == 0) std::cout << "ALL XINFER-SWAP TESTS PASSED\n";
    return failures == 0 ? 0 : 1;
}
