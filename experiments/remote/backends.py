"""Kaggle and deterministic local-simulator remote backends."""

from __future__ import annotations

from dataclasses import dataclass
import asyncio
import json
import os
from pathlib import Path
import shutil
import sys
import re

from app.config import Settings
from experiments.runners import SubprocessRunner


TERMINAL_REMOTE_STATUSES = {"completed", "failed", "cancelled"}


@dataclass(frozen=True)
class BackendState:
    status: str
    logs: str = ""
    error: str | None = None


class SimulatorBackend:
    """Runs the exact portable job bundle locally for offline lifecycle QA."""

    name = "simulator"
    production = False

    def __init__(self, settings: Settings, runner: SubprocessRunner):
        self.settings = settings
        self.runner = runner

    def capability(self) -> tuple[bool, str]:
        return True, "Ready (local remote-job simulator; no external compute)."

    async def submit(self, package: Path, output: Path, accelerator: str) -> str:
        output.mkdir(parents=True, exist_ok=True)
        result = await self.runner.run(
            [str(Path(sys.executable).absolute()), str((package / "run_remote.py").resolve())],
            cwd=package,
            timeout_seconds=self.settings.remote_job_timeout_seconds,
            environment={
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "LANG": os.environ.get("LANG", "C.UTF-8"),
                "RNA_AGENT_OUTPUT_DIR": str(output.resolve()),
            },
        )
        (output / "backend.log").write_text(result.stdout + "\n" + result.stderr)
        state = {
            "status": "completed" if result.succeeded else "failed",
            "error": None if result.succeeded else f"Portable job exited with {result.exit_code}.",
        }
        (output / ".simulator-state.json").write_text(json.dumps(state))
        return f"simulator/{package.name}"

    async def state(self, remote_ref: str, output: Path) -> BackendState:
        state_path = output / ".simulator-state.json"
        if not state_path.is_file():
            return BackendState("failed", error="Simulator state is missing.")
        payload = json.loads(state_path.read_text())
        logs = (output / "backend.log").read_text(errors="replace") if (output / "backend.log").is_file() else ""
        return BackendState(payload["status"], logs=logs, error=payload.get("error"))

    async def download(self, remote_ref: str, output: Path) -> None:
        return None


class KaggleBackend:
    """Thin, shell-free wrapper around the official Kaggle CLI."""

    name = "kaggle"
    production = True

    def __init__(self, settings: Settings, runner: SubprocessRunner):
        self.settings = settings
        self.runner = runner

    def executable(self) -> Path | None:
        configured = self.settings.kaggle_cli_path
        found = str(configured) if configured else shutil.which("kaggle")
        path = Path(found).resolve() if found else None
        return path if path and path.is_file() else None

    def capability(self) -> tuple[bool, str]:
        missing = []
        if self.executable() is None:
            missing.append("Kaggle CLI")
        if not self.settings.kaggle_username:
            missing.append("KAGGLE_USERNAME")
        has_key = bool(
            self.settings.kaggle_key or os.environ.get("KAGGLE_KEY")
            or self.settings.kaggle_api_token or os.environ.get("KAGGLE_API_TOKEN")
        )
        credential_file = Path.home() / ".kaggle" / "kaggle.json"
        if not has_key and not credential_file.is_file():
            missing.append("Kaggle API credential")
        if missing:
            return False, "Missing: " + ", ".join(missing) + "."
        return True, "Ready for private Kaggle kernel submission."

    def _environment(self) -> dict[str, str]:
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "LANG": os.environ.get("LANG", "C.UTF-8"),
        }
        if self.settings.kaggle_username:
            env["KAGGLE_USERNAME"] = self.settings.kaggle_username
        if self.settings.kaggle_key:
            env["KAGGLE_KEY"] = self.settings.kaggle_key
        if self.settings.kaggle_api_token:
            env["KAGGLE_API_TOKEN"] = self.settings.kaggle_api_token
        return env

    async def _call(self, arguments: list[str], cwd: Path, timeout: int = 300):
        executable = self.executable()
        ready, message = self.capability()
        if not ready or executable is None:
            raise RuntimeError(message)
        result = await self.runner.run(
            [str(executable), *arguments], cwd=cwd, timeout_seconds=timeout,
            environment=self._environment(),
        )
        if not result.succeeded:
            detail = (result.stderr or result.stdout).strip()
            raise RuntimeError(f"Kaggle CLI failed: {detail[-1000:] or 'unknown error'}")
        return result

    async def submit(self, package: Path, output: Path, accelerator: str) -> str:
        input_ref = await self._ensure_input_dataset(package)
        metadata_path = package / "kernel-metadata.json"
        metadata = json.loads(metadata_path.read_text())
        if input_ref not in metadata["dataset_sources"]:
            metadata["dataset_sources"].append(input_ref)
            metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True))
        result = await self._call(
            ["kernels", "push", "-p", str(package.resolve())], package
        )
        match = re.search(
            r"https?://(?:www\.)?kaggle\.com/code/([^/\s]+)/([^/?\s]+)",
            result.stdout + "\n" + result.stderr,
        )
        reference = f"{match.group(1)}/{match.group(2)}" if match else metadata["id"]
        if metadata["id"] != reference:
            metadata["id"] = reference
            metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True))
        return reference

    async def _ensure_input_dataset(self, package: Path) -> str:
        marker = package / ".kaggle-input-ref"
        if marker.is_file() and marker.read_text().strip():
            reference = marker.read_text().strip()
        else:
            dataset = package / "input_dataset"
            metadata = json.loads((dataset / "dataset-metadata.json").read_text())
            result = await self._call(
                ["datasets", "create", "-p", str(dataset.resolve()), "-r", "zip"],
                dataset, timeout=600,
            )
            match = re.search(
                r"https?://(?:www\.)?kaggle\.com/datasets/([^/\s]+)/([^/?\s]+)",
                result.stdout + "\n" + result.stderr,
            )
            reference = f"{match.group(1)}/{match.group(2)}" if match else metadata["id"]
            marker.write_text(reference)
        for _ in range(45):
            status = await self._call(
                ["datasets", "status", reference], package, timeout=60
            )
            value = (status.stdout + "\n" + status.stderr).lower()
            if "ready" in value:
                return reference
            if any(word in value for word in ("error", "failed")):
                raise RuntimeError(f"Kaggle input dataset failed to process: {value.strip()[-500:]}")
            await asyncio.sleep(1)
        raise RuntimeError("Kaggle input dataset did not become ready within 45 seconds.")

    async def state(self, remote_ref: str, output: Path) -> BackendState:
        try:
            result = await self._call(["kernels", "status", remote_ref], output)
            text = (result.stdout + "\n" + result.stderr).strip()
        except RuntimeError as exc:
            # The Kaggle CLI exits non-zero when a kernel is in ERROR/CANCELLED
            # state, but includes the authoritative worker status in its output.
            # Preserve that terminal state instead of leaving a local job stuck
            # as running; re-raise unrelated transport/authentication failures.
            text = str(exc).strip()
            lowered_error = text.lower()
            if not any(
                marker in lowered_error
                for marker in (
                    "kernelworkerstatus.error",
                    "kernelworkerstatus.cancel",
                    "kernelworkerstatus.cancelled",
                )
            ):
                raise
        lowered = text.lower()
        if "complete" in lowered:
            status = "completed"
        elif any(word in lowered for word in ("error", "failed", "cancel")):
            status = "failed"
        elif "running" in lowered:
            status = "running"
        else:
            status = "queued"
        return BackendState(status, logs=text, error=text if status == "failed" else None)

    async def download(self, remote_ref: str, output: Path) -> None:
        output.mkdir(parents=True, exist_ok=True)
        job_manifest = output.parent / "package" / "job_manifest.json"
        stage = "prediction"
        if job_manifest.is_file():
            try:
                stage = json.loads(job_manifest.read_text()).get("stage", stage)
            except (OSError, ValueError):
                pass
        pattern = r"(predicted_structure\.pdb|result_manifest\.json)$"
        if stage == "evaluation":
            pattern = r"(metrics\.json|result_manifest\.json)$"
        await self._call(
            [
                "kernels", "output", remote_ref, "-p", str(output.resolve()),
                "--force", "--file-pattern", pattern,
            ],
            output, timeout=600,
        )
