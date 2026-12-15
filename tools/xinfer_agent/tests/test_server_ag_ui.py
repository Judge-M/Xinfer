"""End-to-end FastAPI Host Control Plane + AG-UI + Bridge integration tests."""

from __future__ import annotations

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from xinfer_agent.bridge import create_host_bridge_app
from xinfer_agent.memory_store import WorkingMemoryStore
from xinfer_agent.obsidian_mcp import ObsidianConfig, ObsidianVaultManager
from xinfer_agent.server import create_host_agent_app


def _start_mock_xinfer_swap():
    captured_requests: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            if self.path == "/swap/models":
                body = json.dumps({"data": [{"id": "qwen4-local", "loaded": True}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            if self.path == "/v1/chat/completions":
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8")
                req_json = json.loads(raw)
                captured_requests.append(req_json)

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()

                chunks = [
                    {
                        "id": "chatcmpl-1",
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": req_json.get("model", "qwen4-local"),
                        "choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": "Thinking cleanly..."}, "finish_reason": None}],
                    },
                    {
                        "id": "chatcmpl-1",
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": req_json.get("model", "qwen4-local"),
                        "choices": [{"index": 0, "delta": {"content": "Hello from Xinfer!"}, "finish_reason": None}],
                    },
                    {
                        "id": "chatcmpl-1",
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": req_json.get("model", "qwen4-local"),
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 18, "completion_tokens": 6},
                        "timings": {"prompt_per_second": 420.5, "predicted_per_second": 88.2, "cache_n": 10},
                    },
                ]
                for c in chunks:
                    self.wfile.write(f"data: {json.dumps(c)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return
            self.send_response(404)
            self.end_headers()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{port}", captured_requests


def test_host_server_auth_threads_config_and_ag_ui_local_stream(tmp_path: Path) -> None:
    srv, swap_url, captured = _start_mock_xinfer_swap()
    try:
        app = create_host_agent_app(
            swap_url=swap_url,
            auth_token="secret-session-tok",
            data_dir=tmp_path / "agent",
            memory_dir=tmp_path / "mem",
        )
        client = TestClient(app)

        # Health open; protected routes require bearer token
        assert client.get("/health").status_code == 200
        assert client.get("/api/config").status_code == 401

        hdr = {"Authorization": "Bearer secret-session-tok"}

        # BYOK secret masking on PUT/GET /api/config
        put_res = client.put(
            "/api/config",
            headers=hdr,
            json={
                "byok_providers": {
                    "openai": {"enabled": True, "api_key": "sk-test-1234567890", "models": ["gpt-4o"]},
                }
            },
        )
        assert put_res.status_code == 200
        cfg = put_res.json()["config"]
        assert cfg["byok_providers"]["openai"]["has_key"] is True
        assert cfg["byok_providers"]["openai"]["api_key"] == "sk-t...7890"

        models_res = client.get("/api/models", headers=hdr)
        assert models_res.status_code == 200
        mjson = models_res.json()
        assert mjson["local"][0]["id"] == "qwen4-local"
        assert mjson["byok"][0]["id"] == "openai:gpt-4o"

        # Migrate legacy xinfer.chats.v1 sessions
        mig = client.post(
            "/api/migrate-legacy-chats",
            headers=hdr,
            json={
                "sessions": [
                    {"id": "legacy-1", "title": "Old Chat", "modelId": "qwen4-local", "messages": [{"role": "user", "content": "hi"}]}
                ]
            },
        )
        assert mig.status_code == 200 and mig.json()["imported"] == 1
        assert len(client.get("/api/threads", headers=hdr).json()["threads"]) == 1

        # AG-UI /chat-endpoint Local Mode streaming with Xinfer extensions & reasoning
        ag_ui_req = {
            "threadId": "legacy-1",
            "runId": "run-1",
            "state": {},
            "messages": [{"id": "u1", "role": "user", "content": "Say hello"}],
            "tools": [],
            "context": [],
            "forwardedProps": {
                "mode": "local",
                "model": "qwen4-local",
                "provider": "xinfer",
                "systemPrompt": "Be super brief.",
                "params": {
                    "thinking": "on",
                    "reasoningEffort": "high",
                    "useCustomSampling": True,
                    "temperature": 0.4,
                    "topP": 0.85,
                    "topK": 24,
                    "minP": 0.02,
                    "maxTokens": 512,
                    "seed": "7",
                },
            },
        }
        with client.stream("POST", "/chat-endpoint", headers=hdr, json=ag_ui_req) as resp:
            assert resp.status_code == 200
            raw_events = b"".join(resp.iter_bytes()).decode("utf-8")

        events = []
        for line in raw_events.splitlines():
            if line.startswith("data:"):
                raw = line[5:].strip()
                if raw:
                    events.append(json.loads(raw))

        etypes = [e.get("type") for e in events]
        assert "RUN_STARTED" in etypes
        assert "REASONING_MESSAGE_CONTENT" in etypes
        assert "TEXT_MESSAGE_CONTENT" in etypes
        assert "CUSTOM" in etypes
        assert "RUN_FINISHED" in etypes
        assert etypes.index("CUSTOM") < etypes.index("RUN_FINISHED")

        custom_ev = next(e for e in events if e.get("type") == "CUSTOM" and e.get("name") == "xinfer_timings")
        assert custom_ev["value"]["timings"]["predicted_per_second"] == 88.2

        # Verify request sent to mock xinfer-swap was sanitized + had Xinfer params
        assert len(captured) == 1
        sent = captured[0]
        assert sent["enable_thinking"] is True
        assert sent["reasoning_effort"] == "high"
        assert sent["top_k"] == 24
        assert sent["min_p"] == 0.02
        assert sent["timings_per_token"] is True
        assert "store" not in sent
    finally:
        srv.shutdown()


def test_host_bridge_auth_and_allowlist(tmp_path: Path) -> None:
    mem = WorkingMemoryStore(tmp_path / "mem")
    obs = ObsidianVaultManager(ObsidianConfig(vault_path="", policy="disabled"))
    app = create_host_bridge_app(
        swap_url_getter=lambda: "http://127.0.0.1:8080",
        bridge_token="bridge-tok",
        memory_store=mem,
        obsidian_manager=obs,
    )
    client = TestClient(app)
    assert client.get("/health").status_code == 401
    assert client.get("/health", headers={"Authorization": "Bearer bridge-tok"}).status_code == 200
    assert client.get("/v1/swap/admin", headers={"Authorization": "Bearer bridge-tok"}).status_code == 403


def test_local_mode_tool_approval_interrupt(tmp_path: Path) -> None:
    """Verify run_shell in Local Mode triggers AG-UI approval interrupt instead of auto-executing."""
    import secrets
    call_count = [0]

    class ApprovalHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            call_count[0] += 1
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            chunks = [
                {
                    "id": "chatcmpl-tool",
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": "qwen4-local",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "role": "assistant",
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_shell_1",
                                        "type": "function",
                                        "function": {"name": "run_shell", "arguments": '{"command":"echo hi"}'},
                                    }
                                ],
                            },
                            "finish_reason": None,
                        }
                    ],
                },
                {
                    "id": "chatcmpl-tool",
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": "qwen4-local",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                },
            ]
            for c in chunks:
                self.wfile.write(f"data: {json.dumps(c)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), ApprovalHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        tok = secrets.token_urlsafe(12)
        app = create_host_agent_app(
            swap_url=f"http://127.0.0.1:{srv.server_address[1]}",
            auth_token=tok,
            data_dir=tmp_path / "agent",
            memory_dir=tmp_path / "mem",
        )
        client = TestClient(app)
        hdr = {"Authorization": f"Bearer {tok}"}
        req = {
            "threadId": "thr-hitl",
            "runId": "run-hitl",
            "state": {},
            "messages": [{"id": "u1", "role": "user", "content": "Run echo hi"}],
            "tools": [],
            "context": [],
            "forwardedProps": {"mode": "local", "model": "qwen4-local", "provider": "xinfer"},
        }
        with client.stream("POST", "/chat-endpoint", headers=hdr, json=req) as resp:
            assert resp.status_code == 200
            raw_events = b"".join(resp.iter_bytes()).decode("utf-8")

        events = [
            json.loads(line[5:].strip())
            for line in raw_events.splitlines()
            if line.startswith("data:") and line[5:].strip()
        ]
        # Agent Framework AG-UI emits confirm_changes / approval interrupt & does NOT execute run_shell unapproved
        raw_str = json.dumps(events)
        assert "call_shell_1" in raw_str or "confirm_changes" in raw_str
        assert call_count[0] == 1
    finally:
        srv.shutdown()
