"""Host-owned Tier 2 Obsidian Vault integration via QMD with strict path & write policies."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

VALID_POLICIES = {"disabled", "read_only", "inbox_only"}
INBOX_FOLDER = "Xinfer-Inbox"
BLOCKED_SEGMENTS = {".obsidian", ".git", ".trash", ".qmd"}
ALLOWED_NOTE_EXTENSIONS = {".md", ".markdown", ".txt", ".canvas"}


def find_qmd_executable() -> str | None:
    """Locate @tobilu/qmd binary on Windows/POSIX hosts."""
    env_bin = os.environ.get("XINFER_QMD_BIN", "").strip()
    if env_bin and Path(env_bin).exists():
        return env_bin

    candidates: list[Path] = []
    local_app = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app:
        candidates.extend(
            [
                Path(local_app) / "Xinfer" / "qmd" / "node_modules" / ".bin" / "qmd.cmd",
                Path(local_app) / "Xinfer" / "qmd" / "node_modules" / ".bin" / "qmd",
                Path(local_app) / "Programs" / "Xinfer" / "qmd" / "node_modules" / ".bin" / "qmd.cmd",
            ]
        )
    app_data = os.environ.get("APPDATA", "").strip()
    if app_data:
        candidates.append(Path(app_data) / "npm" / "qmd.cmd")

    for cand in candidates:
        if cand.exists():
            return str(cand)

    return shutil.which("qmd")


def _has_blocked_segment(rel_parts: tuple[str, ...]) -> bool:
    for part in rel_parts:
        low = part.lower().strip()
        if low in BLOCKED_SEGMENTS or low.startswith(".obsidian"):
            return True
    return False


def _sanitize_inbox_filename(name_or_relpath: str) -> str:
    cleaned = (name_or_relpath or "").replace("\\", "/").strip().lstrip("/")
    if not cleaned:
        raise ValueError("Note filename must be non-empty.")
    # Allow user to pass either "note.md" or "Xinfer-Inbox/sub/note.md"
    prefix = f"{INBOX_FOLDER.lower()}/"
    if cleaned.lower().startswith(prefix):
        cleaned = cleaned[len(prefix) :].lstrip("/")
    parts = [p for p in cleaned.split("/") if p and p != "."]
    if not parts or any(p == ".." for p in parts):
        raise PermissionError("Invalid relative path: parent directory traversal is forbidden.")
    if any(p.lower() in BLOCKED_SEGMENTS or p.lower().startswith(".obsidian") for p in parts):
        raise PermissionError("Access to .obsidian and internal vault directories is forbidden.")
    parts = [re.sub(r'[<>:"|?*\x00-\x1f]', "-", p).strip() for p in parts]
    if any(not p for p in parts):
        raise ValueError("Invalid characters in note filename.")
    if not parts[-1].lower().endswith(".md"):
        parts[-1] = f"{parts[-1]}.md"
    return "/".join(parts)


@dataclass
class ObsidianConfig:
    vault_path: str = ""
    policy: str = "read_only"  # "disabled" | "read_only" | "inbox_only"
    qmd_index: str = "xinfer_obsidian"
    collection_name: str = "obsidian_vault"


class ObsidianVaultManager:
    """Manages QMD indexing and policy-enforced read/write access to an Obsidian vault."""

    def __init__(self, config: ObsidianConfig | None = None) -> None:
        self.config = config or ObsidianConfig()
        if self.config.policy not in VALID_POLICIES:
            self.config.policy = "read_only"

    def update_config(self, vault_path: str | None = None, policy: str | None = None) -> None:
        if vault_path is not None:
            self.config.vault_path = vault_path.strip()
        if policy is not None:
            if policy not in VALID_POLICIES:
                raise ValueError(f"Unsupported Obsidian policy '{policy}'. Expected one of {sorted(VALID_POLICIES)}.")
            self.config.policy = policy

    def _resolved_vault_root(self) -> Path:
        if self.config.policy == "disabled":
            raise PermissionError("Obsidian vault access is currently disabled in Settings.")
        raw = (self.config.vault_path or "").strip()
        if not raw:
            raise ValueError("Obsidian vault path is not configured.")
        root = Path(raw).expanduser().resolve()
        if not root.exists() or not root.is_dir():
            raise FileNotFoundError(f"Obsidian vault folder does not exist: {root}")
        return root

    def _validate_note_path(self, relative_path: str, for_write: bool = False) -> tuple[Path, Path]:
        root = self._resolved_vault_root()
        rel_norm = (relative_path or "").replace("\\", "/").strip().lstrip("/")
        if not rel_norm:
            raise ValueError("Note relative path must be non-empty.")

        raw_parts = tuple(p for p in Path(rel_norm).parts if p not in ("", "."))
        if any(p == ".." for p in raw_parts) or _has_blocked_segment(raw_parts):
            raise PermissionError("Access denied: .obsidian/ and parent escapes are hard-blocked.")

        candidate = (root / rel_norm).resolve()
        try:
            rel_resolved = candidate.relative_to(root)
        except ValueError as exc:
            raise PermissionError("Access denied: path resolves outside the Obsidian vault.") from exc

        if _has_blocked_segment(rel_resolved.parts):
            raise PermissionError("Access denied: .obsidian/ and internal directories are hard-blocked.")

        if for_write:
            if self.config.policy != "inbox_only":
                raise PermissionError(
                    f"Obsidian vault write blocked (policy is '{self.config.policy}'; switch to 'inbox_only' in Settings)."
                )
            if not rel_resolved.parts or rel_resolved.parts[0] != INBOX_FOLDER:
                raise PermissionError(f"Writes are restricted strictly to '{INBOX_FOLDER}/'.")

        return root, candidate

    def _run_qmd(self, args: list[str], timeout: int = 120) -> tuple[int, str, str]:
        qmd_bin = find_qmd_executable()
        if not qmd_bin:
            raise FileNotFoundError("QMD CLI (@tobilu/qmd) is not installed.")
        cmd = [qmd_bin, "--index", self.config.qmd_index, *args]
        env = os.environ.copy()
        for node_dir in (r"C:\Program Files\nodejs", r"C:\Program Files (x86)\nodejs"):
            if Path(node_dir).exists() and node_dir.lower() not in env.get("PATH", "").lower():
                env["PATH"] = f"{node_dir}{os.pathsep}{env.get('PATH', '')}"
        env["QMD_FORCE_CPU"] = "1"
        env["NO_COLOR"] = "1"
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            env=env,
        )
        return proc.returncode, proc.stdout, proc.stderr

    def ensure_collection(self) -> dict[str, Any]:
        root = self._resolved_vault_root()
        qmd_bin = find_qmd_executable()
        if not qmd_bin:
            return {"ok": False, "qmd_installed": False, "error": "QMD CLI not found"}

        col = self.config.collection_name
        rc_show, out_show, _ = self._run_qmd(["collection", "show", col])
        root_norm = str(root).replace("\\", "/").lower()
        has_matching_col = rc_show == 0 and root_norm in out_show.replace("\\", "/").lower()
        if not has_matching_col:
            if rc_show == 0:
                self._run_qmd(["collection", "remove", col])
            rc_add, out_add, err_add = self._run_qmd(
                ["collection", "add", str(root), "--name", col, "--mask", "**/*.md"]
            )
            if rc_add != 0:
                return {
                    "ok": False,
                    "qmd_installed": True,
                    "error": (err_add or out_add).strip() or "qmd collection add failed",
                }
        return {"ok": True, "qmd_installed": True, "collection": col, "vault_path": str(root)}

    def reindex(self, embed: bool = False) -> dict[str, Any]:
        ens = self.ensure_collection()
        if not ens.get("ok"):
            return ens
        rc_upd, out_upd, err_upd = self._run_qmd(["update"], timeout=180)
        result: dict[str, Any] = {
            "ok": rc_upd == 0,
            "qmd_installed": True,
            "update_stdout": out_upd.strip(),
            "update_stderr": err_upd.strip(),
        }
        if embed and rc_upd == 0:
            rc_emb, out_emb, err_emb = self._run_qmd(
                ["embed", "-c", self.config.collection_name, "--max-docs-per-batch", "32", "--timeout", "10"],
                timeout=600,
            )
            result["embed_ok"] = rc_emb == 0
            result["embed_stdout"] = out_emb.strip()
            result["embed_stderr"] = err_emb.strip()
        return result

    def status(self) -> dict[str, Any]:
        qmd_bin = find_qmd_executable()
        vault_valid = False
        note_count = 0
        inbox_count = 0
        if self.config.vault_path:
            p = Path(self.config.vault_path).expanduser()
            if p.exists() and p.is_dir():
                vault_valid = True
                try:
                    resolved = p.resolve()
                    for item in resolved.rglob("*.md"):
                        try:
                            rel = item.relative_to(resolved)
                        except ValueError:
                            continue
                        if _has_blocked_segment(rel.parts):
                            continue
                        note_count += 1
                        if rel.parts and rel.parts[0] == INBOX_FOLDER:
                            inbox_count += 1
                except OSError:
                    pass

        qmd_status_text = ""
        if qmd_bin:
            try:
                rc, out, err = self._run_qmd(["status"], timeout=15)
                qmd_status_text = (out if rc == 0 else err).strip()
            except Exception as exc:
                qmd_status_text = str(exc)

        return {
            "vault_path": self.config.vault_path,
            "vault_exists": vault_valid,
            "policy": self.config.policy,
            "inbox_folder": INBOX_FOLDER,
            "note_count": note_count,
            "inbox_note_count": inbox_count,
            "qmd_installed": bool(qmd_bin),
            "qmd_path": qmd_bin or "",
            "qmd_index": self.config.qmd_index,
            "qmd_status": qmd_status_text,
        }

    def _normalize_hit_path(self, raw_path: str, root: Path) -> str | None:
        if not raw_path:
            return None
        cleaned = raw_path.strip().split("?", 1)[0].split("#", 1)[0]
        prefix = f"qmd://{self.config.collection_name}/"
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
        elif cleaned.startswith("qmd://"):
            parts = cleaned[6:].split("/", 1)
            cleaned = parts[1] if len(parts) > 1 else parts[0]

        p = Path(cleaned)
        if p.is_absolute():
            try:
                rel = p.resolve().relative_to(root)
            except ValueError:
                return None
        else:
            rel = Path(cleaned.replace("\\", "/"))
        if _has_blocked_segment(rel.parts):
            return None
        return rel.as_posix()

    def search_vault(self, query: str, limit: int = 8, mode: str = "search") -> dict[str, Any]:
        """Search indexed Obsidian Markdown notes via QMD (with fallback keyword scan)."""
        root = self._resolved_vault_root()
        capped = max(1, min(int(limit), 30))
        q = (query or "").strip()
        if not q:
            return {"engine": "none", "results": []}

        if find_qmd_executable():
            try:
                self.ensure_collection()
                self._run_qmd(["update"], timeout=60)
                subcmd = "query" if mode == "hybrid" else "search"
                args = [subcmd, q, "-c", self.config.collection_name, "-n", str(capped), "--format", "json"]
                if subcmd == "query":
                    args.extend(["--no-gpu", "--no-rerank"])
                rc, out, _ = self._run_qmd(args, timeout=60)
                if rc == 0 and out.strip():
                    parsed = json.loads(out)
                    items = parsed if isinstance(parsed, list) else parsed.get("results", [])
                    results: list[dict[str, Any]] = []
                    for item in items:
                        if not isinstance(item, dict):
                            continue
                        raw_file = str(item.get("file") or item.get("path") or item.get("uri") or "")
                        rel = self._normalize_hit_path(raw_file, root)
                        if not rel:
                            continue
                        results.append(
                            {
                                "path": rel,
                                "title": str(item.get("title") or Path(rel).stem),
                                "score": float(item.get("score") or 0.0),
                                "snippet": str(item.get("snippet") or item.get("context") or item.get("body") or "")[:600],
                            }
                        )
                    return {"engine": f"qmd:{subcmd}", "results": results[:capped]}
            except Exception:
                pass

        # Safe pure-Python fallback keyword search (always respects .obsidian hard-block).
        terms = [t.lower() for t in re.findall(r"[0-9A-Za-z_\-]+", q) if len(t) >= 2]
        hits: list[dict[str, Any]] = []
        if not terms:
            return {"engine": "fallback", "results": []}
        for md_path in root.rglob("*.md"):
            try:
                rel = md_path.resolve().relative_to(root)
            except (OSError, ValueError):
                continue
            if _has_blocked_segment(rel.parts):
                continue
            try:
                text = md_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            low = text.lower()
            score = sum(low.count(term) for term in terms) + (3 if any(t in rel.stem.lower() for t in terms) else 0)
            if score <= 0:
                continue
            first_idx = min((low.find(t) for t in terms if low.find(t) >= 0), default=0)
            start = max(0, first_idx - 100)
            snippet = text[start : start + 400].strip()
            hits.append(
                {
                    "path": rel.as_posix(),
                    "title": rel.stem,
                    "score": float(score),
                    "snippet": snippet,
                }
            )
        hits.sort(key=lambda r: r["score"], reverse=True)
        return {"engine": "fallback", "results": hits[:capped]}

    def read_note(self, relative_path: str, start_line: int = 1, num_lines: int = 200) -> dict[str, Any]:
        """Read an Obsidian note safely, strictly blocking .obsidian/ and escapes."""
        root, target = self._validate_note_path(relative_path, for_write=False)
        if not target.exists() or not target.is_file():
            raise FileNotFoundError(f"Note not found: {relative_path}")
        if target.suffix.lower() not in ALLOWED_NOTE_EXTENSIONS:
            raise PermissionError(f"Unsupported note file extension '{target.suffix}'.")

        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        start_idx = max(0, int(start_line) - 1)
        count = max(1, min(int(num_lines), 800))
        chunk = lines[start_idx : start_idx + count]
        return {
            "path": target.relative_to(root).as_posix(),
            "start_line": start_idx + 1,
            "total_lines": len(lines),
            "content": "\n".join(chunk),
        }

    def write_inbox_note(
        self,
        filename: str,
        content: str,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Create a new Markdown draft note strictly under <Vault>/Xinfer-Inbox/."""
        if self.config.policy != "inbox_only":
            raise PermissionError(
                f"Cannot write note: Obsidian Vault policy is '{self.config.policy}'. Enable 'inbox_only' in Settings."
            )
        safe_subpath = _sanitize_inbox_filename(filename)
        rel_path = f"{INBOX_FOLDER}/{safe_subpath}"
        root, target = self._validate_note_path(rel_path, for_write=True)
        target.parent.mkdir(parents=True, exist_ok=True)

        body = content if content.endswith("\n") else f"{content}\n"
        if target.exists() and not overwrite:
            raise FileExistsError(
                f"Inbox note '{rel_path}' already exists; pass a new filename instead of overwriting existing notes."
            )

        mode = "w" if overwrite else "x"
        with open(target, mode, encoding="utf-8") as fh:
            fh.write(body)

        return {
            "created": True,
            "path": target.relative_to(root).as_posix(),
            "bytes": len(body.encode("utf-8")),
            "timestamp": time.time(),
        }
