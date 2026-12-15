"""Host Control Plane FastAPI server for Xinfer Agent Workbench (Microsoft Agent Framework + AG-UI)."""

from __future__ import annotations

import argparse
import hmac
import json
import os
import secrets
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from agent_framework import MCPStdioTool, MCPStreamableHTTPTool
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.middleware.base import BaseHTTPMiddleware

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from xinfer_agent.agent_runtime import (
    apply_forwarded_context,
    inject_timings_before_run_finished,
    mount_ag_ui_agent,
    reset_context_tokens,
)
from xinfer_agent.bridge import HostBridgeServer
from xinfer_agent.client_adapter import ModelTargetConfig, current_timings_sink
from xinfer_agent.docker_runtime import DockerSandboxManager
from xinfer_agent.mcp_registry import BUILTIN_PRESETS, test_mcp_server_config
from xinfer_agent.memory_store import WorkingMemoryStore
from xinfer_agent.obsidian_mcp import ObsidianConfig, ObsidianVaultManager
from xinfer_agent.storage import AgentConfigStore, ThreadStore


def _resolve_model_target_from_config(cfg: dict[str, Any], forwarded: dict[str, Any], swap_url: str) -> ModelTargetConfig:
    raw_model = str(forwarded.get("model") or "").strip()
    provider = str(forwarded.get("provider") or "").strip().lower()

    # Model ids may arrive encoded as "<provider>:<model>" (e.g. "openai:gpt-4o" or "anthropic:claude-...")
    if ":" in raw_model and not provider:
        prefix, rest = raw_model.split(":", 1)
        if prefix in {"xinfer", "openai", "anthropic", "gemini", "custom"}:
            provider = prefix
            raw_model = rest
    elif ":" in raw_model and provider and raw_model.startswith(f"{provider}:"):
        raw_model = raw_model.split(":", 1)[1]

    if not provider:
        provider = "xinfer"

    if provider == "xinfer":
        base = swap_url.rstrip("/")
        if not base.endswith("/v1"):
            base = f"{base}/v1"
        return ModelTargetConfig(provider="xinfer", model=raw_model or "default", base_url=base, api_key="xinfer-local")

    pcfg = (cfg.get("byok_providers") or {}).get(provider) or {}
    return ModelTargetConfig(
        provider=provider,
        model=raw_model,
        base_url=str(pcfg.get("base_url") or ""),
        api_key=str(pcfg.get("api_key") or ""),
    )


def _build_configured_mcp_tools(cfg: dict[str, Any]) -> list[Any]:
    tools: list[Any] = []
    for entry in cfg.get("mcp_servers") or []:
        if not isinstance(entry, dict) or not entry.get("enabled"):
            continue
        transport = str(entry.get("transport") or "stdio").lower()
        name = str(entry.get("name") or entry.get("id") or "mcp")
        if transport == "stdio" and entry.get("command"):
            tools.append(
                MCPStdioTool(
                    name=name,
                    command=str(entry["command"]),
                    args=[str(a) for a in (entry.get("args") or [])],
                    env={str(k): str(v) for k, v in (entry.get("env") or {}).items()} or None,
                    approval_mode="always_require",
                    load_prompts=False,
                )
            )
        elif transport in {"http", "streamable_http", "sse"} and entry.get("url"):
            headers = {str(k): str(v) for k, v in (entry.get("headers") or {}).items()}
            tools.append(
                MCPStreamableHTTPTool(
                    name=name,
                    url=str(entry["url"]),
                    static_headers=headers or None,
                    approval_mode="always_require",
                    load_prompts=False,
                )
            )
    return tools


def create_host_agent_app(
    *,
    swap_url: str = "http://127.0.0.1:8080",
    auth_token: str = "",
    data_dir: Path | str | None = None,
    memory_dir: Path | str | None = None,
) -> FastAPI:
    """Create the Host Control Plane FastAPI app."""
    cfg_store = AgentConfigStore(data_dir)
    thread_store = ThreadStore(data_dir)
    memory_store = WorkingMemoryStore(memory_dir)

    initial_obs = cfg_store.get_raw().get("obsidian") or {}
    obsidian_mgr = ObsidianVaultManager(
        ObsidianConfig(
            vault_path=str(initial_obs.get("vault_path") or ""),
            policy=str(initial_obs.get("policy") or "read_only"),
        )
    )
    bridge_token = secrets.token_urlsafe(24)
    bridge_server = HostBridgeServer(
        swap_url_getter=lambda: swap_url,
        bridge_token=bridge_token,
        memory_store=memory_store,
        obsidian_manager=obsidian_mgr,
    )
    docker_mgr = DockerSandboxManager(
        image_name=str(cfg_store.get_raw().get("execution", {}).get("docker_image") or "xinfer-agent-sandbox:latest")
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        try:
            yield
        finally:
            docker_mgr.stop_all()
            bridge_server.stop()

    app = FastAPI(title="Xinfer Agent Host Control Plane", lifespan=lifespan)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:1420",
            "http://127.0.0.1:1420",
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "tauri://localhost",
            "http://tauri.localhost",
            "https://tauri.localhost",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if auth_token:
        class _HostAuthMiddleware(BaseHTTPMiddleware):
            async def dispatch(self, request: Request, call_next: Any) -> Response:
                if request.method == "OPTIONS" or request.url.path == "/health":
                    return await call_next(request)
                auth = request.headers.get("authorization", "")
                if not hmac.compare_digest(auth, f"Bearer {auth_token}"):
                    return JSONResponse({"error": "Unauthorized"}, status_code=401)
                return await call_next(request)

        app.add_middleware(_HostAuthMiddleware)

    # Local Mode tools (with inline confirmation on shell / host writes)
    from xinfer_agent.workspace_tools import build_host_memory_and_obsidian_tools, build_workspace_tools

    local_tools = [
        *build_workspace_tools(in_container=False),
        *build_host_memory_and_obsidian_tools(memory_store, obsidian_mgr),
    ]
    mount_ag_ui_agent(
        app,
        local_xinfer_v1_url_getter=lambda: f"{swap_url.rstrip('/')}/v1",
        local_bearer_getter=lambda: "xinfer-local",
        base_tools=local_tools,
        in_container=False,
        path="/_local-chat-endpoint",
    )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"ok": True, "service": "xinfer-agent-host", "swap_url": swap_url}

    @app.post("/chat-endpoint")
    async def chat_endpoint(request: Request) -> Response:
        raw_body = await request.body()
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc

        fp = payload.get("forwardedProps") or payload.get("forwarded_props") or {}
        if not isinstance(fp, dict):
            fp = {}
        cfg = cfg_store.get_raw()
        mode = str(fp.get("mode") or cfg.get("execution", {}).get("default_mode") or "container").lower()
        if mode not in {"container", "local"}:
            mode = "container"
        workspace_dir = str(fp.get("workspaceDir") or cfg.get("execution", {}).get("workspace_dir") or "").strip()
        target = _resolve_model_target_from_config(cfg, fp, swap_url)

        if mode == "container":
            st = docker_mgr.status()
            if not st.get("docker_running"):
                return JSONResponse(
                    {
                        "code": "DOCKER_UNAVAILABLE",
                        "message": st.get("error") or "Docker Desktop is not running.",
                        "docker": st,
                    },
                    status_code=503,
                )

            bridge_port = bridge_server.ensure_started()
            try:
                sandbox = docker_mgr.ensure_sandbox(
                    workspace_dir=workspace_dir,
                    bridge_port=bridge_port,
                    bridge_token=bridge_token,
                    auto_build=True,
                )
            except Exception as exc:
                return JSONResponse(
                    {"code": "CONTAINER_START_FAILED", "message": str(exc)},
                    status_code=503,
                )

            # Inject resolved credentials & host MEMORY.md into forwardedProps sent ONLY to local sandbox
            enriched_fp = {
                **fp,
                "mode": "container",
                "scratchpad": memory_store.read_scratchpad(),
                "_resolvedTarget": {
                    "provider": target.provider,
                    "model": target.model,
                    "base_url": target.base_url,
                    "api_key": target.api_key,
                },
            }
            payload["forwardedProps"] = enriched_fp
            fwd_bytes = json.dumps(payload).encode("utf-8")

            client = httpx.AsyncClient(timeout=httpx.Timeout(connect=10.0, read=600.0, write=30.0, pool=10.0))
            req = client.build_request(
                "POST",
                f"{sandbox.base_url}/chat-endpoint",
                content=fwd_bytes,
                headers={
                    "Content-Type": "application/json",
                    "Accept": request.headers.get("accept", "text/event-stream"),
                    "Authorization": f"Bearer {sandbox.container_token}",
                },
            )
            upstream = await client.send(req, stream=True)

            async def _proxy_sse():
                try:
                    async for chunk in upstream.aiter_bytes():
                        yield chunk
                finally:
                    await upstream.aclose()
                    await client.aclose()

            return StreamingResponse(
                _proxy_sse(),
                status_code=upstream.status_code,
                media_type=upstream.headers.get("content-type", "text/event-stream"),
            )

        # Local Mode: run in-process Agent Framework AG-UI endpoint via ASGI call
        extra_mcp = _build_configured_mcp_tools(cfg)
        tokens = apply_forwarded_context(
            fp,
            resolve_model_target=lambda _: target,
            scratchpad_loader=memory_store.read_scratchpad,
            workspace_override=workspace_dir,
            extra_tools=extra_mcp,
        )

        async def _local_call() -> Response:
            asgi_client = httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://local-agent",
                timeout=600.0,
            )
            req = asgi_client.build_request(
                "POST",
                "/_local-chat-endpoint",
                content=raw_body,
                headers={
                    "Content-Type": "application/json",
                    "Accept": request.headers.get("accept", "text/event-stream"),
                    **({"Authorization": f"Bearer {auth_token}"} if auth_token else {}),
                },
            )
            resp = await asgi_client.send(req, stream=True)
            emitted = [False]
            captured_sink = current_timings_sink.get()

            async def _stream():
                try:
                    async for chunk in resp.aiter_bytes():
                        yield inject_timings_before_run_finished(chunk, captured_sink, emitted)
                finally:
                    await resp.aclose()
                    await asgi_client.aclose()
                    reset_context_tokens(tokens)

            return StreamingResponse(
                _stream(),
                status_code=resp.status_code,
                media_type=resp.headers.get("content-type", "text/event-stream"),
            )

        try:
            return await _local_call()
        except Exception:
            reset_context_tokens(tokens)
            raise

    # --- Thread Persistence & Migration ---
    @app.get("/api/threads")
    async def list_threads() -> dict[str, Any]:
        return {"threads": thread_store.list_threads()}

    @app.get("/api/threads/{thread_id}")
    async def get_thread(thread_id: str) -> dict[str, Any]:
        t = thread_store.get_thread(thread_id)
        if t is None:
            raise HTTPException(status_code=404, detail="Thread not found")
        return {"thread": t}

    @app.put("/api/threads/{thread_id}")
    async def put_thread(thread_id: str, request: Request) -> dict[str, Any]:
        body = await request.json()
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="JSON object expected")
        body["id"] = thread_id
        return {"thread": thread_store.upsert_thread(body)}

    @app.delete("/api/threads/{thread_id}")
    async def delete_thread(thread_id: str) -> dict[str, Any]:
        return {"deleted": thread_store.delete_thread(thread_id)}

    @app.post("/api/migrate-legacy-chats")
    async def migrate_legacy_chats(request: Request) -> dict[str, Any]:
        body = await request.json()
        sessions = body.get("sessions") if isinstance(body, dict) else []
        if not isinstance(sessions, list):
            raise HTTPException(status_code=400, detail="Expected {sessions: [...]}")
        count = thread_store.import_legacy_sessions(sessions)
        return {"imported": count}

    # --- Configuration, BYOK Models, Docker ---
    @app.get("/api/config")
    async def get_config() -> dict[str, Any]:
        return {"config": cfg_store.get_redacted()}

    @app.put("/api/config")
    async def put_config(request: Request) -> dict[str, Any]:
        patch = await request.json()
        if not isinstance(patch, dict):
            raise HTTPException(status_code=400, detail="JSON object expected")
        try:
            updated = cfg_store.update(patch)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        raw = cfg_store.get_raw()
        obs = raw.get("obsidian") or {}
        obsidian_mgr.update_config(vault_path=str(obs.get("vault_path") or ""), policy=str(obs.get("policy") or "read_only"))
        return {"config": updated}

    @app.get("/api/models")
    async def list_all_models() -> dict[str, Any]:
        local_models: list[dict[str, Any]] = []
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                r = await client.get(f"{swap_url.rstrip('/')}/swap/models")
                if r.status_code == 200:
                    local_models = (r.json() or {}).get("data") or []
        except Exception:
            pass
        return {
            "local": local_models,
            "byok": cfg_store.list_public_byok_models(),
        }

    @app.get("/api/docker/status")
    async def docker_status() -> dict[str, Any]:
        return docker_mgr.status()

    @app.post("/api/docker/build")
    async def docker_build() -> dict[str, Any]:
        return docker_mgr.build_image()

    # --- Tier 1 Memory APIs ---
    @app.get("/api/memory")
    async def get_memory_overview() -> dict[str, Any]:
        return {
            "stats": memory_store.stats(),
            "scratchpad": memory_store.read_scratchpad(),
            "recent": memory_store.list_recent(limit=40),
        }

    @app.put("/api/memory/scratchpad")
    async def put_scratchpad(request: Request) -> dict[str, Any]:
        body = await request.json()
        content = str((body or {}).get("content") or "")
        mode = str((body or {}).get("mode") or "replace")
        res = memory_store.update_scratchpad(content=content, mode=mode)
        return {
            "path": res.path,
            "bytes_used": res.bytes_used,
            "cap_bytes": res.cap_bytes,
            "truncated": res.truncated,
            "scratchpad": memory_store.read_scratchpad(),
        }

    @app.post("/api/memory/facts")
    async def add_memory_fact(request: Request) -> dict[str, Any]:
        body = await request.json()
        try:
            saved = memory_store.save_memory(
                content=str((body or {}).get("content") or ""),
                category=str((body or {}).get("category") or "general"),
                tags=(body or {}).get("tags"),
            )
            return {"saved": saved}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/memory/facts/{fact_id}")
    async def remove_memory_fact(fact_id: int) -> dict[str, Any]:
        return {"deleted": memory_store.delete_memory(fact_id)}

    @app.get("/api/memory/recall")
    async def recall_memory_api(q: str = "", limit: int = 10) -> dict[str, Any]:
        return {"results": memory_store.recall_memory(query=q, limit=limit)}

    # --- Tier 2 Obsidian (QMD) APIs ---
    @app.get("/api/obsidian/status")
    async def obsidian_status() -> dict[str, Any]:
        return obsidian_mgr.status()

    @app.post("/api/obsidian/reindex")
    async def obsidian_reindex(request: Request) -> dict[str, Any]:
        body = {}
        try:
            body = await request.json()
        except Exception:
            pass
        embed = bool((body or {}).get("embed", False))
        try:
            return obsidian_mgr.reindex(embed=embed)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/obsidian/search")
    async def obsidian_search(q: str = "", limit: int = 8) -> dict[str, Any]:
        try:
            return obsidian_mgr.search_vault(query=q, limit=limit)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/obsidian/note")
    async def obsidian_read(path: str) -> dict[str, Any]:
        try:
            return obsidian_mgr.read_note(relative_path=path)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/obsidian/inbox")
    async def obsidian_write_inbox(request: Request) -> dict[str, Any]:
        body = await request.json()
        try:
            return obsidian_mgr.write_inbox_note(
                filename=str((body or {}).get("filename") or ""),
                content=str((body or {}).get("content") or ""),
                overwrite=bool((body or {}).get("overwrite", False)),
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileExistsError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # --- MCP Registry APIs ---
    @app.get("/api/mcp/presets")
    async def mcp_presets() -> dict[str, Any]:
        return {"presets": BUILTIN_PRESETS}

    @app.post("/api/mcp/test")
    async def mcp_test(request: Request) -> dict[str, Any]:
        body = await request.json()
        try:
            return test_mcp_server_config(body if isinstance(body, dict) else {})
        except Exception as exc:
            return {"ok": False, "detail": str(exc)}

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Xinfer Agent Host Control Plane")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--swap-url", default="http://127.0.0.1:8080")
    parser.add_argument("--token", default=os.environ.get("XINFER_AGENT_TOKEN", ""))
    args = parser.parse_args()

    app = create_host_agent_app(swap_url=args.swap_url, auth_token=args.token)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
