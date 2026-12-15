"""Agent server entrypoint executed inside the Docker sandbox container."""

from __future__ import annotations

import hmac
import json
import os
from typing import Any

import httpx
import uvicorn
from agent_framework import MCPStreamableHTTPTool
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

from xinfer_agent.agent_runtime import (
    apply_forwarded_context,
    inject_timings_before_run_finished,
    mount_ag_ui_agent,
    reset_context_tokens,
)
from xinfer_agent.client_adapter import ModelTargetConfig, current_timings_sink
from xinfer_agent.workspace_tools import build_workspace_tools

CONTAINER_PORT = int(os.environ.get("XINFER_CONTAINER_PORT", "8099"))
BRIDGE_URL = os.environ.get("XINFER_HOST_BRIDGE_URL", "http://host.docker.internal:18081").rstrip("/")
BRIDGE_TOKEN = os.environ.get("XINFER_BRIDGE_TOKEN", "")
CONTAINER_AUTH_TOKEN = os.environ.get("XINFER_CONTAINER_TOKEN", "")
WORKSPACE_DIR = os.environ.get("XINFER_CONTAINER_WORKSPACE", "/workspace")


def create_container_app() -> FastAPI:
    app = FastAPI(title="Xinfer Containerized Agent Sandbox")

    tools: list[Any] = build_workspace_tools(in_container=True)
    if BRIDGE_TOKEN and BRIDGE_URL:
        mcp_http = httpx.AsyncClient(
            headers={"Authorization": f"Bearer {BRIDGE_TOKEN}"},
            timeout=30.0,
        )
        host_mcp = MCPStreamableHTTPTool(
            name="xinfer-host-memory",
            url=f"{BRIDGE_URL}/host-mcp/mcp",
            http_client=mcp_http,
            approval_mode="never_require",
            load_prompts=False,
        )
        tools.append(host_mcp)

    mount_ag_ui_agent(
        app,
        local_xinfer_v1_url_getter=lambda: f"{BRIDGE_URL}/v1",
        local_bearer_getter=lambda: BRIDGE_TOKEN,
        base_tools=tools,
        in_container=True,
        path="/chat-endpoint",
    )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"ok": True, "mode": "container", "workspace": WORKSPACE_DIR}

    @app.middleware("http")
    async def container_context_middleware(request: Request, call_next: Any) -> Response:
        if CONTAINER_AUTH_TOKEN and request.url.path != "/health":
            auth = request.headers.get("authorization", "")
            if not hmac.compare_digest(auth, f"Bearer {CONTAINER_AUTH_TOKEN}"):
                return JSONResponse({"error": "Unauthorized container call"}, status_code=401)

        if request.method == "POST" and request.url.path == "/chat-endpoint":
            body_bytes = await request.body()
            request._body = body_bytes  # Preserve for FastAPI body parsing
            fp: dict[str, Any] = {}
            try:
                parsed = json.loads(body_bytes.decode("utf-8"))
                if isinstance(parsed, dict):
                    raw_fp = parsed.get("forwardedProps") or parsed.get("forwarded_props")
                    if isinstance(raw_fp, dict):
                        fp = raw_fp
            except Exception:
                pass

            def _resolve_target(f: dict[str, Any]) -> ModelTargetConfig:
                resolved = f.get("_resolvedTarget") if isinstance(f.get("_resolvedTarget"), dict) else {}
                prov = str(resolved.get("provider") or f.get("provider") or "xinfer")
                model = str(resolved.get("model") or f.get("model") or "default")
                base_url = str(resolved.get("base_url") or "")
                api_key = str(resolved.get("api_key") or "")
                if prov == "xinfer":
                    base_url = f"{BRIDGE_URL}/v1"
                    api_key = BRIDGE_TOKEN
                return ModelTargetConfig(provider=prov, model=model, base_url=base_url, api_key=api_key)

            tokens = apply_forwarded_context(
                fp,
                resolve_model_target=_resolve_target,
                workspace_override=WORKSPACE_DIR,
            )
            try:
                response = await call_next(request)
                sink = current_timings_sink.get()
                if sink is not None and getattr(response, "body_iterator", None) is not None:
                    orig_iter = response.body_iterator
                    emitted = [False]

                    async def _wrap_sse():
                        async for chunk in orig_iter:
                            yield inject_timings_before_run_finished(chunk, sink, emitted)

                    response.body_iterator = _wrap_sse()
                return response
            finally:
                reset_context_tokens(tokens)

        return await call_next(request)

    return app


app = create_container_app()


def main() -> None:
    uvicorn.run(app, host="0.0.0.0", port=CONTAINER_PORT, log_level="info")


if __name__ == "__main__":
    main()
