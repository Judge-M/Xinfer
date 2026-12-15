"""Workspace and host tools built with Microsoft Agent Framework @tool & approval gating."""

from __future__ import annotations

import contextvars
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Annotated, Any

from agent_framework import tool
from pydantic import Field

from xinfer_agent.memory_store import WorkingMemoryStore
from xinfer_agent.obsidian_mcp import ObsidianVaultManager

current_workspace_root: contextvars.ContextVar[str] = contextvars.ContextVar(
    "current_workspace_root", default=""
)


def _resolve_workspace_path(raw_path: str, allow_outside_host: bool = False) -> tuple[Path, bool]:
    """Resolve raw_path relative to active workspace; return (resolved_path, is_inside_workspace)."""
    ws_str = (current_workspace_root.get() or "").strip()
    candidate = Path(raw_path).expanduser()
    if ws_str:
        ws_root = Path(ws_str).resolve()
        if not candidate.is_absolute():
            resolved = (ws_root / candidate).resolve()
        else:
            resolved = candidate.resolve()
        try:
            resolved.relative_to(ws_root)
            return resolved, True
        except ValueError:
            if allow_outside_host:
                return resolved, False
            raise PermissionError(
                f"Path '{resolved}' is outside active workspace '{ws_root}'."
            )
    if not candidate.is_absolute():
        resolved = (Path.cwd() / candidate).resolve()
    else:
        resolved = candidate.resolve()
    return resolved, False


def build_workspace_tools(*, in_container: bool) -> list[Any]:
    """Build file & shell tools appropriate for Containerized vs Local Mode."""
    # Inside Containerized Mode the Docker filesystem is already isolated to /workspace,
    # so tools run immediately; on Windows Local Mode destructive calls require inline approval.
    destructive_approval = "never_require" if in_container else "always_require"
    allow_host_paths = not in_container

    @tool(
        name="list_files",
        description="List files and directories inside the active workspace.",
        approval_mode="never_require",
    )
    def list_files(
        path: Annotated[str, Field(description="Relative subdirectory inside workspace (default '.')")] = ".",
        max_entries: Annotated[int, Field(description="Maximum entries to return")] = 120,
    ) -> str:
        target, _ = _resolve_workspace_path(path or ".", allow_outside_host=False)
        if not target.exists():
            return json.dumps({"error": f"Path not found: {target}"})
        if target.is_file():
            return json.dumps({"files": [str(target.name)]})
        entries: list[dict[str, Any]] = []
        cap = max(1, min(int(max_entries), 400))
        for item in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
            if item.name in {".git", "node_modules", "__pycache__", ".venv", "target"}:
                continue
            entries.append(
                {
                    "name": item.name,
                    "type": "dir" if item.is_dir() else "file",
                    "bytes": item.stat().st_size if item.is_file() else 0,
                }
            )
            if len(entries) >= cap:
                break
        return json.dumps({"root": str(target), "entries": entries}, indent=2)

    @tool(
        name="read_workspace_file",
        description="Read lines from a text file in the active workspace.",
        approval_mode="never_require",
    )
    def read_workspace_file(
        path: Annotated[str, Field(description="File path inside workspace")],
        start_line: Annotated[int, Field(description="1-based start line")] = 1,
        num_lines: Annotated[int, Field(description="Number of lines to read (max 400)")] = 200,
    ) -> str:
        target, _ = _resolve_workspace_path(path, allow_outside_host=False)
        if not target.exists() or not target.is_file():
            return json.dumps({"error": f"File not found: {path}"})
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        start_idx = max(0, int(start_line) - 1)
        count = max(1, min(int(num_lines), 400))
        return json.dumps(
            {
                "path": str(target),
                "start_line": start_idx + 1,
                "total_lines": len(lines),
                "content": "\n".join(lines[start_idx : start_idx + count]),
            },
            indent=2,
        )

    @tool(
        name="search_workspace",
        description="Search for text across files inside the active workspace.",
        approval_mode="never_require",
    )
    def search_workspace(
        query: Annotated[str, Field(description="Text substring to search for")],
        path: Annotated[str, Field(description="Subdirectory to search")] = ".",
    ) -> str:
        root, _ = _resolve_workspace_path(path or ".", allow_outside_host=False)
        rg = shutil.which("rg")
        if rg:
            proc = subprocess.run(
                [rg, "-n", "--max-count", "80", "--no-heading", query, str(root)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
            )
            return json.dumps({"matches": proc.stdout.splitlines()[:80]}, indent=2)

        hits: list[str] = []
        needle = (query or "").lower()
        for fpath in root.rglob("*"):
            if not fpath.is_file() or fpath.stat().st_size > 512 * 1024:
                continue
            if any(part in {".git", "node_modules", "__pycache__", "target"} for part in fpath.parts):
                continue
            try:
                for lineno, line in enumerate(fpath.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                    if needle in line.lower():
                        hits.append(f"{fpath.relative_to(root)}:{lineno}: {line[:200]}")
                        if len(hits) >= 80:
                            return json.dumps({"matches": hits}, indent=2)
            except OSError:
                continue
        return json.dumps({"matches": hits}, indent=2)

    @tool(
        name="write_workspace_file",
        description="Write or overwrite a file strictly inside the active workspace.",
        approval_mode="never_require",
    )
    def write_workspace_file(
        path: Annotated[str, Field(description="Relative path inside workspace")],
        content: Annotated[str, Field(description="Full file content")],
    ) -> str:
        ws_str = (current_workspace_root.get() or "").strip()
        if not ws_str and not in_container:
            return json.dumps(
                {
                    "error": "No workspace folder is selected. Select a workspace folder or use write_host_file (requires approval)."
                }
            )
        target, inside = _resolve_workspace_path(path, allow_outside_host=False)
        if not inside and not in_container:
            return json.dumps({"error": "Refusing write outside workspace; use write_host_file."})
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return json.dumps({"written": str(target), "bytes": len(content.encode("utf-8"))}, indent=2)

    @tool(
        name="run_shell",
        description=(
            "Execute a shell command in the active workspace. "
            "In Local Mode this requires inline user approval before execution."
        ),
        approval_mode=destructive_approval,
    )
    def run_shell(
        command: Annotated[str, Field(description="Shell command to execute")],
        workdir: Annotated[str, Field(description="Relative working directory inside workspace")] = ".",
    ) -> str:
        cwd, _ = _resolve_workspace_path(workdir or ".", allow_outside_host=allow_host_paths)
        if not cwd.exists():
            cwd = Path.cwd()
        if os.name == "nt" and not in_container:
            shell_cmd = ["powershell", "-NoProfile", "-Command", command]
        else:
            shell_cmd = ["bash", "-lc", command]
        proc = subprocess.run(
            shell_cmd,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )
        return json.dumps(
            {
                "exit_code": proc.returncode,
                "cwd": str(cwd),
                "stdout": proc.stdout[:12000],
                "stderr": proc.stderr[:6000],
            },
            indent=2,
        )

    tools: list[Any] = [list_files, read_workspace_file, search_workspace, write_workspace_file, run_shell]

    if not in_container:
        @tool(
            name="write_host_file",
            description=(
                "Write a file on the Windows host outside the selected workspace. "
                "Always requires explicit inline user approval."
            ),
            approval_mode="always_require",
        )
        def write_host_file(
            path: Annotated[str, Field(description="Absolute or host file path")],
            content: Annotated[str, Field(description="File contents")],
        ) -> str:
            target = Path(path).expanduser().resolve()
            # Still hard-block .obsidian directories even on host tool writes!
            if any(p.lower().startswith(".obsidian") for p in target.parts):
                raise PermissionError("Access to .obsidian directories is hard-blocked.")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            return json.dumps({"written": str(target), "bytes": len(content.encode("utf-8"))}, indent=2)

        tools.append(write_host_file)

    return tools


def build_host_memory_and_obsidian_tools(
    memory_store: WorkingMemoryStore,
    obsidian_manager: ObsidianVaultManager,
) -> list[Any]:
    """Direct host-side Tier 1 Memory + Tier 2 Obsidian tools for Local Mode."""

    @tool(name="recall_memory", description="Search Tier 1 SQLite FTS5 working memory via BM25 keywords.")
    def recall_memory(
        query: Annotated[str, Field(description="Keywords to recall")],
        limit: Annotated[int, Field(description="Max hits")] = 8,
        category: Annotated[str, Field(description="Optional category filter")] = "",
    ) -> str:
        return json.dumps(
            {
                "results": memory_store.recall_memory(query=query, limit=limit, category=category or None),
                "scratchpad": memory_store.read_scratchpad()[:800],
            },
            indent=2,
        )

    @tool(name="save_memory", description="Persist an important fact, decision, or user preference into Tier 1 memory.")
    def save_memory(
        content: Annotated[str, Field(description="Fact or note to store")],
        category: Annotated[str, Field(description="Category e.g. preference, architecture, bug")] = "general",
        tags: Annotated[str, Field(description="Comma-separated tags")] = "",
    ) -> str:
        return json.dumps({"saved": memory_store.save_memory(content=content, category=category, tags=tags)}, indent=2)

    @tool(name="update_scratchpad", description="Replace or append concise active notes in MEMORY.md (<= 4 KB).")
    def update_scratchpad(
        content: Annotated[str, Field(description="Markdown content for MEMORY.md")],
        mode: Annotated[str, Field(description="'replace' or 'append'")] = "replace",
    ) -> str:
        res = memory_store.update_scratchpad(content=content, mode=mode)
        return json.dumps({"bytes_used": res.bytes_used, "cap_bytes": res.cap_bytes, "truncated": res.truncated})

    @tool(name="search_vault", description="Search the configured Obsidian Vault using QMD (.obsidian/ hard-blocked).")
    def search_vault(
        query: Annotated[str, Field(description="Obsidian search query")],
        limit: Annotated[int, Field(description="Max results")] = 8,
    ) -> str:
        return json.dumps(obsidian_manager.search_vault(query=query, limit=limit), indent=2)

    @tool(name="read_note", description="Read a Markdown note from the configured Obsidian Vault (.obsidian/ blocked).")
    def read_note(
        relative_path: Annotated[str, Field(description="Relative note path inside vault")],
        start_line: Annotated[int, Field(description="1-based start line")] = 1,
        num_lines: Annotated[int, Field(description="Max lines")] = 200,
    ) -> str:
        return json.dumps(
            obsidian_manager.read_note(relative_path=relative_path, start_line=start_line, num_lines=num_lines),
            indent=2,
        )

    @tool(
        name="write_inbox_note",
        description="Create a new Markdown draft note strictly under <Vault>/Xinfer-Inbox/ (requires inbox_only policy).",
    )
    def write_inbox_note(
        filename: Annotated[str, Field(description="Draft note filename inside Xinfer-Inbox/")],
        content: Annotated[str, Field(description="Markdown body")],
    ) -> str:
        return json.dumps(obsidian_manager.write_inbox_note(filename=filename, content=content, overwrite=False), indent=2)

    return [recall_memory, save_memory, update_scratchpad, search_vault, read_note, write_inbox_note]
