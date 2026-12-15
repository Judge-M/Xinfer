"""Host MCP server exposing Tier 1 Working Memory and Tier 2 Obsidian Vault (QMD)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from xinfer_agent.memory_store import WorkingMemoryStore
from xinfer_agent.obsidian_mcp import ObsidianConfig, ObsidianVaultManager


def create_memory_obsidian_mcp_server(
    memory_store: WorkingMemoryStore | None = None,
    obsidian_manager: ObsidianVaultManager | None = None,
    name: str = "xinfer-host-memory",
) -> MCPServer:
    """Create a configured MCPServer exposing Tier 1 Memory & Tier 2 Obsidian tools."""
    mem = memory_store or WorkingMemoryStore()
    obs = obsidian_manager or ObsidianVaultManager()
    server = MCPServer(
        name=name,
        instructions=(
            "Host-owned Tier 1 persistent working memory (SQLite FTS5 + MEMORY.md) "
            "and policy-enforced Tier 2 Obsidian Vault search/read/inbox tools."
        ),
    )

    @server.tool(
        name="recall_memory",
        description="Search host Tier 1 SQLite FTS5 working memory via BM25 keywords.",
    )
    def recall_memory(query: str, limit: int = 8, category: str = "") -> str:
        hits = mem.recall_memory(query=query, limit=limit, category=category or None)
        return json.dumps({"results": hits, "scratchpad_preview": mem.read_scratchpad()[:600]}, indent=2)

    @server.tool(
        name="save_memory",
        description="Save a durable fact, user preference, or engineering decision to host Tier 1 memory.",
    )
    def save_memory(content: str, category: str = "general", tags: str = "") -> str:
        saved = mem.save_memory(content=content, category=category, tags=tags)
        return json.dumps({"saved": saved}, indent=2)

    @server.tool(
        name="update_scratchpad",
        description="Replace or append concise active notes in host MEMORY.md (enforces 4 KB cap).",
    )
    def update_scratchpad(content: str, mode: str = "replace") -> str:
        res = mem.update_scratchpad(content=content, mode=mode)
        return json.dumps(
            {
                "path": res.path,
                "bytes_used": res.bytes_used,
                "cap_bytes": res.cap_bytes,
                "truncated": res.truncated,
            },
            indent=2,
        )

    @server.tool(
        name="search_vault",
        description="Search the configured host Obsidian Vault using QMD (hard-blocks .obsidian/).",
    )
    def search_vault(query: str, limit: int = 8, mode: str = "search") -> str:
        return json.dumps(obs.search_vault(query=query, limit=limit, mode=mode), indent=2)

    @server.tool(
        name="read_note",
        description="Read a Markdown note from the configured host Obsidian Vault (hard-blocks .obsidian/).",
    )
    def read_note(relative_path: str, start_line: int = 1, num_lines: int = 200) -> str:
        return json.dumps(
            obs.read_note(relative_path=relative_path, start_line=start_line, num_lines=num_lines),
            indent=2,
        )

    @server.tool(
        name="write_inbox_note",
        description=(
            "Create a new Markdown draft note strictly inside <Vault>/Xinfer-Inbox/. "
            "Requires Obsidian write policy to be 'inbox_only'."
        ),
    )
    def write_inbox_note(filename: str, content: str) -> str:
        return json.dumps(obs.write_inbox_note(filename=filename, content=content, overwrite=False), indent=2)

    return server


def main() -> None:
    parser = argparse.ArgumentParser(description="Xinfer Host Tier 1 Memory & Tier 2 Obsidian MCP server")
    parser.add_argument("--memory-dir", default="", help="Override memory directory")
    parser.add_argument("--vault-path", default="", help="Configured Obsidian vault directory")
    parser.add_argument("--vault-policy", default="read_only", choices=["disabled", "read_only", "inbox_only"])
    args = parser.parse_args()

    mem = WorkingMemoryStore(args.memory_dir or None)
    obs = ObsidianVaultManager(ObsidianConfig(vault_path=args.vault_path, policy=args.vault_policy))
    mcp_server = create_memory_obsidian_mcp_server(mem, obs)
    mcp_server.run()


if __name__ == "__main__":
    main()
