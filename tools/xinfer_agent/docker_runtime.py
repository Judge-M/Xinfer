"""Docker Desktop availability, image build, and isolated workspace sandbox manager."""

from __future__ import annotations

import hashlib
import os
import secrets
import shutil
import socket
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

DEFAULT_IMAGE = "xinfer-agent-sandbox:latest"
CONTAINER_PREFIX = "xinfer-sandbox-"


def _pick_free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _find_docker_bin() -> str | None:
    return shutil.which("docker") or (
        r"C:\Program Files\Docker\Docker\resources\bin\docker.exe"
        if Path(r"C:\Program Files\Docker\Docker\resources\bin\docker.exe").exists()
        else None
    )


@dataclass
class SandboxInstance:
    container_name: str
    workspace_dir: str
    host_port: int
    container_token: str
    bridge_port: int

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.host_port}"


class DockerSandboxManager:
    """Builds and runs isolated single-workspace Docker containers for Xinfer Agent."""

    def __init__(self, image_name: str = DEFAULT_IMAGE, fallback_workspace: Path | None = None) -> None:
        self.image_name = image_name or DEFAULT_IMAGE
        if fallback_workspace is None:
            local_app = os.environ.get("LOCALAPPDATA", "").strip()
            base = Path(local_app) / "Xinfer" / "agent" if local_app else Path.home() / ".local" / "share" / "Xinfer" / "agent"
            fallback_workspace = base / "sandbox-workspace"
        self.fallback_workspace = fallback_workspace
        self.fallback_workspace.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._active: SandboxInstance | None = None
        self._build_lock = threading.Lock()
        self._building = False
        self._last_build_output = ""

    def _run_docker(self, args: list[str], timeout: int = 20) -> tuple[int, str, str]:
        docker_bin = _find_docker_bin()
        if not docker_bin:
            return 127, "", "Docker CLI is not installed or not on PATH."
        proc = subprocess.run(
            [docker_bin, *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        return proc.returncode, proc.stdout, proc.stderr

    def status(self) -> dict[str, Any]:
        docker_bin = _find_docker_bin()
        if not docker_bin:
            return {
                "docker_installed": False,
                "docker_running": False,
                "image_ready": False,
                "image_name": self.image_name,
                "building": self._building,
                "error": "Docker Desktop is not installed.",
            }
        rc, out, err = self._run_docker(["info", "--format", "{{.ServerVersion}}"], timeout=8)
        running = rc == 0 and bool(out.strip())
        image_ready = False
        if running:
            rc_img, out_img, _ = self._run_docker(["images", "-q", self.image_name], timeout=8)
            image_ready = rc_img == 0 and bool(out_img.strip())

        return {
            "docker_installed": True,
            "docker_running": running,
            "server_version": out.strip() if running else "",
            "image_ready": image_ready,
            "image_name": self.image_name,
            "building": self._building,
            "last_build_output": self._last_build_output[-2000:],
            "active_container": self._active.container_name if self._active else None,
            "active_workspace": self._active.workspace_dir if self._active else None,
            "error": "" if running else (err.strip() or "Docker Desktop daemon is not running."),
        }

    def build_image(self) -> dict[str, Any]:
        with self._build_lock:
            self._building = True
            try:
                agent_root = Path(__file__).resolve().parent
                dockerfile = agent_root / "docker" / "Dockerfile"
                if not dockerfile.exists():
                    return {"ok": False, "error": f"Dockerfile not found at {dockerfile}"}
                rc, out, err = self._run_docker(
                    ["build", "-t", self.image_name, "-f", str(dockerfile), str(agent_root)],
                    timeout=900,
                )
                combined = f"{out}\n{err}".strip()
                self._last_build_output = combined
                return {
                    "ok": rc == 0,
                    "exit_code": rc,
                    "output": combined[-4000:],
                }
            finally:
                self._building = False

    def ensure_sandbox(
        self,
        *,
        workspace_dir: str,
        bridge_port: int,
        bridge_token: str,
        auto_build: bool = True,
    ) -> SandboxInstance:
        """Return a running isolated container mounting ONLY workspace_dir -> /workspace:rw."""
        ws_path = Path(workspace_dir).expanduser().resolve() if workspace_dir.strip() else self.fallback_workspace.resolve()
        ws_path.mkdir(parents=True, exist_ok=True)
        ws_str = str(ws_path)

        with self._lock:
            if (
                self._active is not None
                and self._active.workspace_dir == ws_str
                and self._active.bridge_port == bridge_port
                and self._is_container_healthy(self._active)
            ):
                return self._active

            # Tear down previous sandbox container if workspace or bridge changed
            if self._active is not None:
                self._remove_container_unlocked(self._active.container_name)
                self._active = None

            st = self.status()
            if not st["docker_running"]:
                raise RuntimeError(st.get("error") or "Docker Desktop is not running.")

            if not st["image_ready"]:
                if not auto_build:
                    raise RuntimeError(f"Sandbox image '{self.image_name}' has not been built yet.")
                res = self.build_image()
                if not res.get("ok"):
                    raise RuntimeError(f"Failed building Docker image: {res.get('output', 'unknown error')}")

            digest = hashlib.sha1(ws_str.lower().encode("utf-8")).hexdigest()[:10]
            cname = f"{CONTAINER_PREFIX}{digest}"
            # Clean any stale leftover container with same name
            self._remove_container_unlocked(cname)

            host_port = _pick_free_local_port()
            container_token = secrets.token_urlsafe(24)

            args = [
                "run",
                "-d",
                "--rm",
                "--name",
                cname,
                "-p",
                f"127.0.0.1:{host_port}:8099",
                "--add-host=host.docker.internal:host-gateway",
                "--cap-drop=ALL",
                "--security-opt=no-new-privileges:true",
                "-v",
                f"{ws_str}:/workspace:rw",
                "-e",
                f"XINFER_HOST_BRIDGE_URL=http://host.docker.internal:{bridge_port}",
                "-e",
                f"XINFER_BRIDGE_TOKEN={bridge_token}",
                "-e",
                f"XINFER_CONTAINER_TOKEN={container_token}",
                "-e",
                "XINFER_CONTAINER_WORKSPACE=/workspace",
                self.image_name,
            ]
            rc, out, err = self._run_docker(args, timeout=30)
            if rc != 0:
                raise RuntimeError(f"Failed starting Docker sandbox container: {(err or out).strip()}")

            inst = SandboxInstance(
                container_name=cname,
                workspace_dir=ws_str,
                host_port=host_port,
                container_token=container_token,
                bridge_port=bridge_port,
            )

            # Wait up to 25 seconds for container FastAPI health endpoint
            deadline = time.monotonic() + 25.0
            while time.monotonic() < deadline:
                if self._is_container_healthy(inst):
                    self._active = inst
                    return inst
                time.sleep(0.35)

            _, logs_out, logs_err = self._run_docker(["logs", "--tail", "40", cname], timeout=10)
            self._remove_container_unlocked(cname)
            raise RuntimeError(f"Sandbox container failed health check: {(logs_out + logs_err).strip()}")

    def _is_container_healthy(self, inst: SandboxInstance) -> bool:
        try:
            r = httpx.get(f"{inst.base_url}/health", timeout=1.5)
            return r.status_code == 200
        except Exception:
            return False

    def _remove_container_unlocked(self, name: str) -> None:
        try:
            self._run_docker(["rm", "-f", name], timeout=15)
        except Exception:
            pass

    def stop_all(self) -> None:
        with self._lock:
            if self._active is not None:
                self._remove_container_unlocked(self._active.container_name)
                self._active = None
