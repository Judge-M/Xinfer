#!/usr/bin/env python3
"""Minimal stdlib-only stdio MCP server exposing local xinfer-swap models and VRAM controls.

Usage:
  python tools/xinfer_mcp.py --url http://127.0.0.1:8080
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from typing import Any

PROTOCOL_VERSION = "2024-11-05"

TOOLS = [
    {
        "name": "xinfer_list_models",
        "description": "List registered local models in xinfer-swap and show which model is loaded.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "xinfer_vram_status",
        "description": "Inspect xinfer-swap runtime state and active GPU VRAM allocations.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "xinfer_load_model",
        "description": "Load or swap to a registered local model ID in xinfer-swap.",
        "inputSchema": {
            "type": "object",
            "properties": {"model": {"type": "string", "description": "Model ID from xinfer_list_models"}},
            "required": ["model"],
        },
    },
    {
        "name": "xinfer_chat",
        "description": "Send a chat prompt to a local xinfer-swap OpenAI-compatible model.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "model": {"type": "string", "description": "Target model ID (optional if one is active)"},
                "prompt": {"type": "string", "description": "User message prompt"},
                "max_tokens": {"type": "integer", "default": 512},
                "temperature": {"type": "number", "default": 0.7},
            },
            "required": ["prompt"],
        },
    },
]


def http_json(base_url: str, path: str, payload: dict[str, Any] | None = None, api_key: str = "") -> Any:
    url = base_url.rstrip("/") + path
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        detail = err.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {err.code} from {path}: {detail}") from err


def call_tool(base_url: str, api_key: str, name: str, args: dict[str, Any]) -> Any:
    if name == "xinfer_list_models":
        return http_json(base_url, "/v1/models", api_key=api_key)
    if name == "xinfer_vram_status":
        out: dict[str, Any] = {"swap": http_json(base_url, "/swap/status", api_key=api_key)}
        if out["swap"].get("state") == "ready":
            try:
                out["vram"] = http_json(base_url, "/v1/vram", api_key=api_key)
            except Exception as exc:
                out["vram_error"] = str(exc)
        return out
    if name == "xinfer_load_model":
        return http_json(base_url, "/swap/load", {"model": args["model"]}, api_key=api_key)
    if name == "xinfer_chat":
        model = args.get("model") or ""
        if not model:
            st = http_json(base_url, "/swap/status", api_key=api_key)
            model = st.get("active_model", "")
        body: dict[str, Any] = {
            "messages": [{"role": "user", "content": args["prompt"]}],
            "max_tokens": int(args.get("max_tokens", 512)),
            "temperature": float(args.get("temperature", 0.7)),
            "stream": False,
        }
        if model:
            body["model"] = model
        return http_json(base_url, "/v1/chat/completions", body, api_key=api_key)
    raise ValueError(f"Unknown tool: {name}")


def send(msg: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(msg, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def main() -> int:
    parser = argparse.ArgumentParser(description="Xinfer stdio MCP server")
    parser.add_argument("--url", default=os.environ.get("XINFER_SWAP_URL", "http://127.0.0.1:8080"))
    parser.add_argument("--api-key", default=os.environ.get("XINFER_API_KEY", ""))
    args = parser.parse_args()

    for line in sys.stdin:
        text = line.strip()
        if not text:
            continue
        try:
            req = json.loads(text)
        except json.JSONDecodeError:
            continue
        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}
        if method.startswith("notifications/") or req_id is None:
            continue
        try:
            if method == "initialize":
                result = {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "xinfer-mcp", "version": "1.0.0"},
                }
            elif method == "tools/list":
                result = {"tools": TOOLS}
            elif method == "tools/call":
                payload = call_tool(args.url, args.api_key, params["name"], params.get("arguments") or {})
                result = {"content": [{"type": "text", "text": json.dumps(payload, indent=2)}]}
            elif method == "ping":
                result = {}
            else:
                send({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}})
                continue
            send({"jsonrpc": "2.0", "id": req_id, "result": result})
        except Exception as exc:
            send({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": str(exc)}})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
