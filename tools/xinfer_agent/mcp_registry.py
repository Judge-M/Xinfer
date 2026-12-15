"""Extensible MCP server registry (stdio / SSE / HTTP) and curated integrations."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


BUILTIN_PRESETS: list[dict[str, Any]] = [
    {
        "id": "mem0-openmemory",
        "name": "Mem0 / OpenMemory MCP",
        "description": "External cross-tool semantic memory over HTTP/SSE or stdio.",
        "transport": "http",
        "url": "http://127.0.0.1:8765/mcp/openmemory/sse",
        "command": "",
        "args": [],
        "env": {},
        "docs_url": "https://github.com/mem0ai/mem0",
    },
    {
        "id": "obsidian-local-rest-api",
        "name": "Obsidian Local REST API MCP",
        "description": "Live active-note awareness (get_active_file) while Obsidian Desktop is open.",
        "transport": "stdio",
        "command": "npx",
        "args": ["-y", "obsidian-mcp-server"],
        "env": {"OBSIDIAN_API_KEY": "", "OBSIDIAN_BASE_URL": "https://127.0.0.1:27124"},
        "docs_url": "https://github.com/coddingtonbear/obsidian-local-rest-api",
    },
    {
        "id": "brainconnect",
        "name": "Judge-M BrainConnect (brain_*)",
        "description": "Human-promoted claim ledger and deterministic wiki projection via MCP.",
        "transport": "stdio",
        "command": "python",
        "args": ["-m", "brainconnect.mcp_server"],
        "env": {},
        "docs_url": "https://github.com/Judge-M/BrainConnect",
    },
    {
        "id": "docker-mcp-toolkit",
        "name": "Docker MCP Toolkit Gateway",
        "description": "Run third-party MCP servers managed via Docker Desktop MCP Toolkit.",
        "transport": "stdio",
        "command": "docker",
        "args": ["mcp", "gateway", "run"],
        "env": {},
        "docs_url": "https://docs.docker.com/ai/mcp-catalog-and-toolkit/",
    },
]


def normalize_server_entry(raw: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize one user MCP server definition."""
    transport = str(raw.get("transport") or "stdio").strip().lower()
    if transport not in {"stdio", "sse", "http", "streamable_http"}:
        raise ValueError(f"Unsupported MCP transport '{transport}'.")
    server_id = str(raw.get("id") or "").strip()
    name = str(raw.get("name") or server_id).strip()
    if not server_id:
        raise ValueError("MCP server 'id' is required.")

    entry: dict[str, Any] = {
        "id": server_id,
        "name": name or server_id,
        "enabled": bool(raw.get("enabled", True)),
        "transport": transport,
        "command": str(raw.get("command") or "").strip(),
        "args": [str(a) for a in (raw.get("args") or []) if str(a).strip()],
        "url": str(raw.get("url") or "").strip(),
        "headers": {str(k): str(v) for k, v in (raw.get("headers") or {}).items()},
        "env": {str(k): str(v) for k, v in (raw.get("env") or {}).items()},
        "container_safe": bool(raw.get("container_safe", transport in {"sse", "http", "streamable_http"})),
    }
    if transport == "stdio" and not entry["command"]:
        raise ValueError(f"MCP server '{server_id}' requires 'command' for stdio transport.")
    if transport in {"sse", "http", "streamable_http"} and not entry["url"]:
        raise ValueError(f"MCP server '{server_id}' requires 'url' for {transport} transport.")
    return entry


def test_mcp_server_config(entry: dict[str, Any]) -> dict[str, Any]:
    """Lightweight connectivity/binary check without leaking secrets."""
    norm = normalize_server_entry(entry)
    transport = norm["transport"]
    if transport == "stdio":
        import shutil

        resolved = shutil.which(norm["command"]) or (
            norm["command"] if Path(norm["command"]).exists() else None
        )
        return {
            "ok": bool(resolved),
            "detail": f"Executable found: {resolved}" if resolved else f"Command not found on PATH: {norm['command']}",
        }

    import httpx

    try:
        with httpx.Client(timeout=5.0, verify=False) as client:
            resp = client.get(norm["url"], headers=norm["headers"])
        return {
            "ok": resp.status_code < 500,
            "detail": f"HTTP {resp.status_code} from {norm['url']}",
        }
    except Exception as exc:
        return {"ok": False, "detail": str(exc)}
