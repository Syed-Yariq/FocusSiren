"""Local Ollama runtime bootstrapper for seamless desktop & .exe startup.

Ensures the local Ollama server is running (starting `ollama serve` silently if needed)
and checks whether the configured vision model is available locally.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
from typing import Callable, Optional

from src.ollama_judge import DEFAULT_MODEL, DEFAULT_OLLAMA_URL, OllamaHealth, OllamaJudge


def find_ollama_executable() -> Optional[str]:
    """Locate ollama.exe on PATH or standard Windows install locations."""
    found = shutil.which("ollama")
    if found:
        return found

    candidates = [
        os.path.join(
            os.environ.get("LOCALAPPDATA", ""),
            "Programs",
            "Ollama",
            "ollama.exe",
        ),
        os.path.join(
            os.environ.get("PROGRAMFILES", ""),
            "Ollama",
            "ollama.exe",
        ),
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return None


class OllamaBootstrapper:
    """Manages auto-starting `ollama serve` if it is not already running."""

    def __init__(
        self,
        base_url: str = DEFAULT_OLLAMA_URL,
        model: str = DEFAULT_MODEL,
    ) -> None:
        self.base_url = base_url
        self.model = model
        self._spawned_proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()

    def ensure_server_running(
        self,
        wait_timeout_s: float = 15.0,
        status_callback: Optional[Callable[[str], None]] = None,
    ) -> OllamaHealth:
        """Check if Ollama is reachable; if not, silently start `ollama serve`."""
        with self._lock:
            judge = OllamaJudge(base_url=self.base_url, model=self.model)
            health = judge.check_health(timeout_s=2.0)
            if health.reachable:
                return health

            exe = find_ollama_executable()
            if not exe:
                return OllamaHealth(
                    reachable=False,
                    model_available=False,
                    message="Ollama not installed. Install from ollama.com and run: ollama pull "
                    + self.model,
                )

            if status_callback:
                status_callback("Starting local Ollama server...")

            creation_flags = 0
            if os.name == "nt":
                creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)

            if self._spawned_proc is None or self._spawned_proc.poll() is not None:
                try:
                    self._spawned_proc = subprocess.Popen(
                        [exe, "serve"],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        creationflags=creation_flags,
                    )
                except OSError as exc:
                    return OllamaHealth(
                        reachable=False,
                        model_available=False,
                        message=f"Could not launch Ollama server: {exc}",
                    )

            deadline = time.monotonic() + wait_timeout_s
            while time.monotonic() < deadline:
                time.sleep(0.4)
                health = judge.check_health(timeout_s=1.5)
                if health.reachable:
                    return health

            return OllamaHealth(
                reachable=False,
                model_available=False,
                message="Started Ollama, waiting for server on localhost:11434...",
            )

    def pull_model_if_missing(
        self,
        model: Optional[str] = None,
        status_callback: Optional[Callable[[str], None]] = None,
    ) -> bool:
        """Pull the configured model via local `ollama pull` CLI if missing."""
        target_model = model or self.model
        exe = find_ollama_executable()
        if not exe:
            return False

        if status_callback:
            status_callback(f"Pulling {target_model} via Ollama (first run only)...")

        creation_flags = 0
        if os.name == "nt":
            creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)

        try:
            proc = subprocess.run(
                [exe, "pull", target_model],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                creationflags=creation_flags,
                check=False,
            )
            return proc.returncode == 0
        except OSError:
            return False

    def shutdown_if_spawned(self) -> None:
        """Terminate the Ollama process only if FocusSiren itself spawned it."""
        if self._spawned_proc is not None and self._spawned_proc.poll() is None:
            try:
                self._spawned_proc.terminate()
                self._spawned_proc.wait(timeout=3.0)
            except Exception:
                try:
                    self._spawned_proc.kill()
                except Exception:
                    pass
        self._spawned_proc = None
