"""Authenticated host bridge for Dockerized Xinfer agents (swap /v1 proxy + Host MCP HTTP)."""

from __future__ import annotations

import asyncio
import hmac
import socket
import threading
from contextlib import asynccontextmanager
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from mcp.server.transport_security import TransportSecuritySettings
from starlette.middleware.base import BaseHTTPMiddleware

from xinfer_agent.memory_mcp import create_memory_obsidian_mcp_server
from xinfer_agent.memory_store import WorkingMemoryStore
from xinfer_agent.obsidian_mcp import ObsidianVaultManager


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def create_host_bridge_app(
    *,
    swap_url_getter: Any,
    bridge_token: str,
    memory_store: WorkingMemoryStore,
    obsidian_manager: ObsidianVaultManager,
) -> FastAPI:
    """Create FastAPI app bridging container requests safely to host swap + MCP."""
    mcp_server = create_memory_obsidian_mcp_server(
        memory_store=memory_store,
        obsidian_manager=obsidian_manager,
        name="xinfer-host-memory",
    )
    mcp_asgi = mcp_server.streamable_http_app(
        streamable_http_path="/mcp",
        stateless_http=True,
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        async with mcp_server.session_manager.run():
            yield

    app = FastAPI(title="Xinfer Authenticated Container Bridge", lifespan=lifespan)

    class _BearerAuthMiddleware(BaseHTTPMiddleware):
        async def dispatch(self, request: Request, call_next: Any) -> Response:
            auth = request.headers.get("authorization", "")
            expected = f"Bearer {bridge_token}"
            if not hmac.compare_digest(auth, expected):
                return JSONResponse({"error": "Unauthorized bridge request"}, status_code=401)
            return await call_next(request)

    app.add_middleware(_BearerAuthMiddleware)
    app.mount("/host-mcp", mcp_asgi)

    @app.get("/health")
    async def bridge_health() -> dict[str, Any]:
        return {"ok": True, "bridge": "xinfer-container-bridge"}

    @app.api_route("/v1/{subpath:path}", methods=["GET", "POST"])
    async def proxy_swap_v1(subpath: str, request: Request) -> Response:
        # Strict allowlist: never expose admin /swap/models delete or host path endpoints to containers
        clean_sub = subpath.strip("/")
        if clean_sub not in {"models", "chat/completions"}:
            raise HTTPException(status_code=403, detail=f"Blocked endpoint '/v1/{clean_sub}' from container bridge")

        swap_base = str(swap_url_getter()).rstrip("/")
        target_url = f"{swap_base}/v1/{clean_sub}"
        body = await request.body()

        fwd_headers = {
            k: v
            for k, v in request.headers.items()
            if k.lower() in {"content-type", "accept", "x-request-id"}
        }

        if request.method == "GET":
            async with httpx.AsyncClient(timeout=30.0) as client:
                r = await client.get(target_url, headers=fwd_headers)
                return Response(content=r.content, status_code=r.status_code, media_type=r.headers.get("content-type"))

        client = httpx.AsyncClient(timeout=httpx.Timeout(connect=10.0, read=600.0, write=30.0, pool=10.0))
        req = client.build_request("POST", target_url, content=body, headers=fwd_headers)
        upstream = await client.send(req, stream=True)

        async def _stream_and_close():
            try:
                async for chunk in upstream.aiter_bytes():
                    yield chunk
            finally:
                await upstream.aclose()
                await client.aclose()

        return StreamingResponse(
            _stream_and_close(),
            status_code=upstream.status_code,
            media_type=upstream.headers.get("content-type", "application/json"),
        )

    return app


class HostBridgeServer:
    """Lifecycle wrapper running the authenticated bridge on a background daemon thread."""

    def __init__(
        self,
        *,
        swap_url_getter: Any,
        bridge_token: str,
        memory_store: WorkingMemoryStore,
        obsidian_manager: ObsidianVaultManager,
        bind_host: str = "0.0.0.0",
    ) -> None:
        self.bind_host = bind_host
        self.port = _pick_free_port()
        self.bridge_token = bridge_token
        self.app = create_host_bridge_app(
            swap_url_getter=swap_url_getter,
            bridge_token=bridge_token,
            memory_store=memory_store,
            obsidian_manager=obsidian_manager,
        )
        self._server: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def ensure_started(self) -> int:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return self.port
            config = uvicorn.Config(
                self.app,
                host=self.bind_host,
                port=self.port,
                log_level="warning",
                access_log=False,
            )
            self._server = uvicorn.Server(config)
            self._thread = threading.Thread(target=self._server.run, daemon=True, name="xinfer-host-bridge")
            self._thread.start()
            return self.port

    def stop(self) -> None:
        with self._lock:
            if self._server is not None:
                self._server.should_exit = True
            self._server = None
            self._thread = None
