"""Constrained subprocess and Docker execution backends."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import os
from pathlib import Path
import signal
from time import monotonic


@dataclass(frozen=True)
class RunnerResult:
    exit_code: int | None
    stdout: str
    stderr: str
    duration_seconds: float
    timed_out: bool = False
    peak_memory_mb: float | None = None

    @property
    def succeeded(self) -> bool:
        return not self.timed_out and self.exit_code == 0


class SubprocessRunner:
    """Execute an allowlisted command without invoking a shell."""

    def __init__(self, log_max_chars: int = 20_000):
        self.log_max_chars = log_max_chars

    async def run(
        self,
        command: list[str],
        *,
        cwd: Path,
        timeout_seconds: int,
        environment: dict[str, str] | None = None,
    ) -> RunnerResult:
        if not command or not Path(command[0]).is_absolute():
            raise ValueError("Runner commands must start with an absolute executable path.")
        started = monotonic()
        safe_environment = environment or {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "LANG": os.environ.get("LANG", "C.UTF-8"),
        }
        process = await asyncio.create_subprocess_exec(
            *command,
            cwd=cwd,
            env=safe_environment,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        timed_out = False
        memory_task = asyncio.create_task(self._monitor_memory(process.pid, process))
        try:
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                process.communicate(), timeout=timeout_seconds
            )
        except TimeoutError:
            timed_out = True
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                process.kill()
            stdout_bytes, stderr_bytes = await process.communicate()
        peak_memory_mb = await memory_task
        return RunnerResult(
            exit_code=None if timed_out else process.returncode,
            stdout=self._decode(stdout_bytes),
            stderr=self._decode(stderr_bytes),
            duration_seconds=monotonic() - started,
            timed_out=timed_out,
            peak_memory_mb=peak_memory_mb,
        )

    @staticmethod
    async def _monitor_memory(pid: int, process) -> float | None:
        peak_kb = 0
        status_path = Path(f"/proc/{pid}/status")
        while process.returncode is None:
            try:
                for line in status_path.read_text().splitlines():
                    if line.startswith(("VmRSS:", "VmHWM:")):
                        peak_kb = max(peak_kb, int(line.split()[1]))
            except (FileNotFoundError, ProcessLookupError, ValueError):
                pass
            await asyncio.sleep(0.05)
        return peak_kb / 1024 if peak_kb else None

    def _decode(self, value: bytes) -> str:
        text = value.decode("utf-8", errors="replace")
        if len(text) <= self.log_max_chars:
            return text
        removed = len(text) - self.log_max_chars
        return text[: self.log_max_chars] + f"\n[truncated {removed} characters]"


class DockerRunner:
    """Run a registry-selected image with no network and bounded resources."""

    def __init__(
        self,
        subprocess_runner: SubprocessRunner,
        *,
        memory_limit: str,
        cpu_limit: float,
        docker_executable: Path = Path("/usr/bin/docker"),
    ):
        self.subprocess_runner = subprocess_runner
        self.memory_limit = memory_limit
        self.cpu_limit = cpu_limit
        self.docker_executable = docker_executable

    async def run(
        self,
        *,
        image: str,
        command: list[str],
        input_dir: Path,
        output_dir: Path,
        timeout_seconds: int,
    ) -> RunnerResult:
        docker_command = [
            str(self.docker_executable),
            "run",
            "--rm",
            "--network",
            "none",
            "--read-only",
            "--cap-drop",
            "ALL",
            "--pids-limit",
            "256",
            "--cpus",
            str(self.cpu_limit),
            "--memory",
            self.memory_limit,
            "--mount",
            f"type=bind,src={input_dir.resolve()},dst=/input,readonly",
            "--mount",
            f"type=bind,src={output_dir.resolve()},dst=/output",
            image,
            *command,
        ]
        return await self.subprocess_runner.run(
            docker_command,
            cwd=output_dir,
            timeout_seconds=timeout_seconds,
        )
