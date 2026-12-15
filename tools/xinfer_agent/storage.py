"""Persistent SQLite thread storage and agent/BYOK/Obsidian/MCP configuration."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from xinfer_agent.mcp_registry import normalize_server_entry


def default_agent_data_dir() -> Path:
    override = os.environ.get("XINFER_AGENT_DATA_DIR", "").strip()
    if override:
        return Path(override)
    local_app = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app:
        return Path(local_app) / "Xinfer" / "agent"
    return Path.home() / ".local" / "share" / "Xinfer" / "agent"


DEFAULT_CONFIG: dict[str, Any] = {
    "execution": {
        "default_mode": "container",  # "container" | "local"
        "workspace_dir": "",
        "docker_image": "xinfer-agent-sandbox:latest",
    },
    "byok_providers": {
        "openai": {
            "enabled": False,
            "api_key": "",
            "base_url": "https://api.openai.com/v1",
            "models": ["gpt-4o", "gpt-4.1", "o3-mini"],
        },
        "anthropic": {
            "enabled": False,
            "api_key": "",
            "base_url": "https://api.anthropic.com",
            "models": ["claude-sonnet-4-20250514", "claude-3-7-sonnet-latest"],
        },
        "gemini": {
            "enabled": False,
            "api_key": "",
            "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
            "models": ["gemini-2.5-pro", "gemini-2.5-flash"],
        },
        "custom": {
            "enabled": False,
            "api_key": "",
            "base_url": "",
            "models": [],
        },
    },
    "obsidian": {
        "vault_path": "",
        "policy": "read_only",  # "disabled" | "read_only" | "inbox_only"
    },
    "mcp_servers": [],
}


def mask_secret(secret: str) -> str:
    s = (secret or "").strip()
    if not s:
        return ""
    if len(s) <= 8:
        return "*" * len(s)
    return f"{s[:4]}...{s[-4:]}"


def _deep_merge(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    out = json.loads(json.dumps(base))
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


class AgentConfigStore:
    """Thread-safe configuration store persisted under %LOCALAPPDATA%/Xinfer/agent/config.json."""

    def __init__(self, data_dir: Path | str | None = None) -> None:
        self.data_dir = Path(data_dir) if data_dir else default_agent_data_dir()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.config_path = self.data_dir / "config.json"
        self._lock = threading.Lock()
        self._config = self._load_unlocked()

    def _load_unlocked(self) -> dict[str, Any]:
        if not self.config_path.exists():
            cfg = json.loads(json.dumps(DEFAULT_CONFIG))
            self._save_unlocked(cfg)
            return cfg
        try:
            raw = json.loads(self.config_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return _deep_merge(DEFAULT_CONFIG, raw)
        except Exception:
            pass
        return json.loads(json.dumps(DEFAULT_CONFIG))

    def _save_unlocked(self, cfg: dict[str, Any]) -> None:
        tmp = self.config_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        tmp.replace(self.config_path)

    def get_raw(self) -> dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self._config))

    def get_redacted(self) -> dict[str, Any]:
        cfg = self.get_raw()
        for prov_cfg in cfg.get("byok_providers", {}).values():
            raw_key = str(prov_cfg.get("api_key") or "")
            prov_cfg["has_key"] = bool(raw_key.strip())
            prov_cfg["api_key"] = mask_secret(raw_key)
        return cfg

    def update(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            merged = _deep_merge(self._config, patch)
            # Preserve existing BYOK keys if caller passed masked placeholder back
            old_provs = self._config.get("byok_providers", {})
            new_provs = merged.get("byok_providers", {})
            for pname, pcfg in new_provs.items():
                if not isinstance(pcfg, dict):
                    continue
                old_key = str((old_provs.get(pname) or {}).get("api_key") or "")
                incoming = str(pcfg.get("api_key") or "")
                if old_key and incoming == mask_secret(old_key):
                    pcfg["api_key"] = old_key
                elif incoming == "__KEEP__":
                    pcfg["api_key"] = old_key
            # Validate MCP server entries cleanly
            raw_servers = merged.get("mcp_servers")
            if isinstance(raw_servers, list):
                merged["mcp_servers"] = [normalize_server_entry(s) for s in raw_servers]
            # Validate execution & obsidian policies
            mode = str(merged.get("execution", {}).get("default_mode") or "container")
            if mode not in {"container", "local"}:
                merged["execution"]["default_mode"] = "container"
            obs_policy = str(merged.get("obsidian", {}).get("policy") or "read_only")
            if obs_policy not in {"disabled", "read_only", "inbox_only"}:
                merged["obsidian"]["policy"] = "read_only"

            self._config = merged
            self._save_unlocked(merged)
        return self.get_redacted()

    def list_public_byok_models(self) -> list[dict[str, Any]]:
        cfg = self.get_raw()
        items: list[dict[str, Any]] = []
        for provider, pcfg in cfg.get("byok_providers", {}).items():
            if not pcfg.get("enabled"):
                continue
            has_key = bool(str(pcfg.get("api_key") or "").strip())
            base_url = str(pcfg.get("base_url") or "").strip()
            if not has_key and not (provider == "custom" and base_url):
                continue
            for model in pcfg.get("models") or []:
                m = str(model).strip()
                if m:
                    items.append(
                        {
                            "id": f"{provider}:{m}",
                            "provider": provider,
                            "model": m,
                            "base_url": base_url,
                        }
                    )
        return items


class ThreadStore:
    """SQLite persistence for agent chat threads + localStorage (xinfer.chats.v1) migration."""

    def __init__(self, data_dir: Path | str | None = None) -> None:
        self.data_dir = Path(data_dir) if data_dir else default_agent_data_dir()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "threads.db"
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS threads (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL DEFAULT 'New Chat',
                    pinned INTEGER NOT NULL DEFAULT 0,
                    provider TEXT NOT NULL DEFAULT 'xinfer',
                    model_id TEXT NOT NULL DEFAULT '',
                    mode TEXT NOT NULL DEFAULT 'container',
                    workspace_dir TEXT NOT NULL DEFAULT '',
                    system_prompt TEXT NOT NULL DEFAULT '',
                    params_json TEXT NOT NULL DEFAULT '{}',
                    messages_json TEXT NOT NULL DEFAULT '[]',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_threads_updated ON threads(updated_at DESC);
                """
            )

    def _row_to_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": str(row["id"]),
            "title": str(row["title"]),
            "pinned": bool(row["pinned"]),
            "provider": str(row["provider"]),
            "modelId": str(row["model_id"]),
            "mode": str(row["mode"]),
            "workspaceDir": str(row["workspace_dir"]),
            "systemPrompt": str(row["system_prompt"]),
            "params": json.loads(row["params_json"] or "{}"),
            "messages": json.loads(row["messages_json"] or "[]"),
            "createdAt": float(row["created_at"]),
            "updatedAt": float(row["updated_at"]),
        }

    def list_threads(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, title, pinned, provider, model_id, mode, workspace_dir,
                       system_prompt, params_json, messages_json, created_at, updated_at
                FROM threads
                ORDER BY pinned DESC, updated_at DESC
                LIMIT 200
                """
            ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def get_thread(self, thread_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM threads WHERE id = ?", (thread_id,)).fetchone()
        return self._row_to_dict(row) if row else None

    def upsert_thread(self, payload: dict[str, Any]) -> dict[str, Any]:
        tid = str(payload.get("id") or f"thr-{uuid.uuid4().hex[:12]}")
        now = time.time() * 1000.0
        existing = self.get_thread(tid)
        created_at = float(payload.get("createdAt") or (existing["createdAt"] if existing else now))
        updated_at = float(payload.get("updatedAt") or now)

        title = str(payload.get("title") or (existing["title"] if existing else "New Chat"))
        pinned = 1 if payload.get("pinned", existing["pinned"] if existing else False) else 0
        provider = str(payload.get("provider") or (existing["provider"] if existing else "xinfer"))
        model_id = str(payload.get("modelId") if "modelId" in payload else (existing["modelId"] if existing else ""))
        mode = str(payload.get("mode") or (existing["mode"] if existing else "container"))
        workspace_dir = str(
            payload.get("workspaceDir") if "workspaceDir" in payload else (existing["workspaceDir"] if existing else "")
        )
        system_prompt = str(
            payload.get("systemPrompt") if "systemPrompt" in payload else (existing["systemPrompt"] if existing else "")
        )
        params = payload.get("params") if "params" in payload else (existing["params"] if existing else {})
        messages = payload.get("messages") if "messages" in payload else (existing["messages"] if existing else [])

        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO threads (
                    id, title, pinned, provider, model_id, mode, workspace_dir,
                    system_prompt, params_json, messages_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    title = excluded.title,
                    pinned = excluded.pinned,
                    provider = excluded.provider,
                    model_id = excluded.model_id,
                    mode = excluded.mode,
                    workspace_dir = excluded.workspace_dir,
                    system_prompt = excluded.system_prompt,
                    params_json = excluded.params_json,
                    messages_json = excluded.messages_json,
                    updated_at = excluded.updated_at
                """,
                (
                    tid,
                    title,
                    pinned,
                    provider,
                    model_id,
                    mode,
                    workspace_dir,
                    system_prompt,
                    json.dumps(params),
                    json.dumps(messages),
                    created_at,
                    updated_at,
                ),
            )
        return self.get_thread(tid)  # type: ignore[return-value]

    def delete_thread(self, thread_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM threads WHERE id = ?", (thread_id,))
            return cur.rowcount > 0

    def import_legacy_sessions(self, sessions: list[dict[str, Any]]) -> int:
        imported = 0
        for s in sessions:
            if not isinstance(s, dict):
                continue
            sid = str(s.get("id") or "").strip()
            if not sid:
                continue
            if self.get_thread(sid) is not None:
                continue
            # Convert legacy ChatMessage list cleanly
            legacy_msgs = s.get("messages") or []
            self.upsert_thread(
                {
                    "id": sid,
                    "title": str(s.get("title") or "Imported Chat"),
                    "pinned": bool(s.get("pinned")),
                    "provider": "xinfer",
                    "modelId": str(s.get("modelId") or ""),
                    "mode": "container",
                    "workspaceDir": "",
                    "systemPrompt": str(s.get("systemPrompt") or ""),
                    "params": s.get("params") or {},
                    "messages": legacy_msgs,
                    "createdAt": float(s.get("createdAt") or time.time() * 1000.0),
                    "updatedAt": float(s.get("updatedAt") or time.time() * 1000.0),
                }
            )
            imported += 1
        return imported
