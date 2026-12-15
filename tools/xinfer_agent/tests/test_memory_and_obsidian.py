"""Unit tests for host Tier 1 Memory, Tier 2 Obsidian policy, and Xinfer client adapter."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from xinfer_agent.client_adapter import (
    GenerationParams,
    sanitize_xinfer_chat_payload,
    xinfer_response_parser,
)
from xinfer_agent.memory_store import WorkingMemoryStore
from xinfer_agent.obsidian_mcp import INBOX_FOLDER, ObsidianConfig, ObsidianVaultManager


def test_working_memory_scratchpad_cap_and_fts5(tmp_path: Path) -> None:
    store = WorkingMemoryStore(memory_dir=tmp_path / "mem", scratchpad_cap_bytes=1024)
    big_text = "x" * 2048
    res = store.update_scratchpad(big_text, mode="replace")
    assert res.truncated is True
    assert res.bytes_used <= 1024
    assert len(store.read_scratchpad().encode("utf-8")) <= 1024

    store.save_memory("User prefers RTX 5080 FP8 KV cache on Windows", category="hardware", tags=["5080", "kv"])
    store.save_memory("Docker sandbox mounts workspace rw and vault via host MCP", category="architecture")

    hits = store.recall_memory("5080 windows")
    assert len(hits) == 1
    assert "RTX 5080" in hits[0]["content"]
    assert hits[0]["category"] == "hardware"

    # Symbols / punctuation in FTS queries must not raise sqlite3 OperationalError
    sym_hits = store.recall_memory("C++ (enable_thinking=true)?! /v1/chat")
    assert isinstance(sym_hits, list)

    stats = store.stats()
    assert stats["total_facts"] == 2


def test_obsidian_policy_blocks_obsidian_dir_and_enforces_inbox(tmp_path: Path) -> None:
    vault = tmp_path / "MyVault"
    (vault / ".obsidian").mkdir(parents=True)
    (vault / ".obsidian" / "app.json").write_text('{"secret": true}', encoding="utf-8")
    (vault / "Projects").mkdir()
    (vault / "Projects" / "Architecture.md").write_text("# Architecture\n\nDirectStorage streaming.", encoding="utf-8")

    # 1. Default Read-Only mode
    mgr = ObsidianVaultManager(
        ObsidianConfig(
            vault_path=str(vault),
            policy="read_only",
            qmd_index="pytest_xinfer_obsidian",
            collection_name="pytest_vault",
        )
    )
    res = mgr.read_note("Projects/Architecture.md")
    assert "DirectStorage streaming" in res["content"]

    with pytest.raises(PermissionError):
        mgr.read_note(".obsidian/app.json")

    with pytest.raises(PermissionError):
        mgr.read_note("../outside.md")

    with pytest.raises(PermissionError):
        mgr.write_inbox_note("draft.md", "Blocked in read_only")

    search = mgr.search_vault("DirectStorage")
    assert any(r["path"] == "Projects/Architecture.md" for r in search["results"])
    assert not any(".obsidian" in r["path"].lower() for r in search["results"])

    # 2. Inbox-Only mode allows writing strictly to Xinfer-Inbox/*.md without overwrite
    mgr.update_config(policy="inbox_only")
    created = mgr.write_inbox_note("meeting-notes", "# Notes\nAction items")
    assert created["path"] == f"{INBOX_FOLDER}/meeting-notes.md"
    assert (vault / INBOX_FOLDER / "meeting-notes.md").exists()

    with pytest.raises(FileExistsError):
        mgr.write_inbox_note("meeting-notes.md", "Overwrite attempt")

    with pytest.raises(PermissionError):
        mgr.write_inbox_note("../Projects/Architecture.md", "Escape")

    with pytest.raises(PermissionError):
        mgr.read_note(".obsidian\\app.json")


def test_sanitize_xinfer_chat_payload_and_reasoning_parser() -> None:
    raw = {
        "model": "qwen4",
        "messages": [
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,abc", "detail": "high"}}]}
        ],
        "stream": True,
        "store": True,
        "logprobs": True,
        "reasoning": {"effort": "high"},
        "service_tier": "auto",
        "web_search_options": {},
    }
    params = GenerationParams(
        thinking="on",
        reasoning_effort="medium",
        use_custom_sampling=True,
        temperature=0.6,
        top_p=0.95,
        top_k=32,
        min_p=0.05,
        max_tokens=2048,
        seed=42,
    )
    sanitized = sanitize_xinfer_chat_payload(raw, params)
    for forbidden in ("store", "logprobs", "reasoning", "service_tier", "web_search_options"):
        assert forbidden not in sanitized
    assert sanitized["enable_thinking"] is True
    assert sanitized["reasoning_effort"] == "medium"
    assert sanitized["top_k"] == 32
    assert sanitized["min_p"] == 0.05
    assert sanitized["max_tokens"] == 2048
    assert sanitized["seed"] == 42
    assert sanitized["timings_per_token"] is True
    assert sanitized["messages"][0]["content"][0]["image_url"]["detail"] == "auto"

    class DummyDelta:
        reasoning_content = "step by step"

    parts = list(xinfer_response_parser(DummyDelta(), []))
    assert len(parts) == 1
    assert parts[0].type == "text_reasoning"
    assert parts[0].text == "step by step"
