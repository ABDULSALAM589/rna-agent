"""Allowlisted model adapters and standardized run preparation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

from app.config import Settings


@dataclass(frozen=True)
class PreparedRun:
    command: list[str]
    output_path: Path


class ModelUnavailableError(RuntimeError):
    """Raised when a model is registered but its local runtime is unavailable."""


class MockRNAHelixAdapter:
    name = "mock-rna-helix"
    version = "1.0"
    description = (
        "Fast deterministic pipeline check that writes a PDB-like RNA helix. "
        "It is not a scientific structure predictor."
    )
    execution_mode = "subprocess"
    parameter_schema = {
        "radius": {"default": 8.0, "minimum": 2.0, "maximum": 20.0},
        "rise": {"default": 2.8, "minimum": 0.5, "maximum": 10.0},
        "twist": {"default": 32.7, "minimum": 1.0, "maximum": 180.0},
    }
    resource_note = "Fast CPU-only pipeline check; generated coordinates are not scientific."
    required_features: tuple[str, ...] = ()
    optional_features: tuple[str, ...] = ()
    input_note = "Accepts the validated RNA sequence directly."

    @staticmethod
    def availability() -> tuple[bool, str]:
        return True, "Ready"

    @staticmethod
    def ensure_available() -> None:
        return None

    @property
    def timeout_seconds(self) -> None:
        return None

    def validate_parameters(self, supplied: dict) -> dict[str, float]:
        unknown = sorted(set(supplied) - set(self.parameter_schema))
        if unknown:
            raise ValueError(f"Unsupported parameter(s): {', '.join(unknown)}.")
        validated: dict[str, float] = {}
        for name, rules in self.parameter_schema.items():
            value = supplied.get(name, rules["default"])
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"Parameter {name} must be numeric.")
            number = float(value)
            if not rules["minimum"] <= number <= rules["maximum"]:
                raise ValueError(
                    f"Parameter {name} must be between {rules['minimum']} and {rules['maximum']}."
                )
            validated[name] = number
        return validated

    def prepare(self, workdir: Path, sequence: str, parameters: dict) -> PreparedRun:
        workdir.mkdir(parents=True, exist_ok=True)
        input_path = workdir / "input.fasta"
        output_path = workdir / "predicted_structure.pdb"
        input_path.write_text(f">rna_agent_experiment\n{sequence}\n")
        script = Path(__file__).with_name("mock_predictor.py").resolve()
        return PreparedRun(
            command=[
                str(Path(sys.executable).absolute()),
                str(script),
                "--input",
                str(input_path.resolve()),
                "--output",
                str(output_path.resolve()),
                "--radius",
                str(parameters["radius"]),
                "--rise",
                str(parameters["rise"]),
                "--twist",
                str(parameters["twist"]),
            ],
            output_path=output_path,
        )


class FixedRemoteModelAdapter:
    """Metadata-only adapter for a reviewed Kaggle runtime.

    The actual model process is intentionally not installed in the local
    environment.  Remote benchmark runs use the server-controlled runtime
    contract in ``Settings``; local experiment execution fails closed.
    """

    execution_mode = "remote"
    parameter_schema: dict = {}
    required_features: tuple[str, ...] = ()
    optional_features: tuple[str, ...] = ()
    input_note = "Sequence is sent to the fixed Kaggle runtime; no request-specific code is generated."

    def __init__(
        self,
        settings: Settings,
        *,
        name: str,
        version: str,
        description: str,
        resource_note: str,
    ):
        self.settings = settings
        self.name = name
        self.version = version
        self.description = description
        self.resource_note = resource_note

    def availability(self) -> tuple[bool, str]:
        runtime = self.settings.remote_model_runtime(self.name)
        if runtime["sources"] and runtime["command"]:
            return True, "Ready for fixed Kaggle inference."
        return False, "Fixed Kaggle runtime is not configured yet."

    def ensure_available(self) -> None:
        available, message = self.availability()
        if not available:
            raise ModelUnavailableError(f"{self.name}: {message}")

    @property
    def timeout_seconds(self) -> int:
        return self.settings.remote_job_timeout_seconds

    def validate_parameters(self, supplied: dict) -> dict:
        if supplied:
            raise ValueError(f"{self.name} does not accept model parameters.")
        return {}

    def prepare(self, workdir: Path, sequence: str, parameters: dict) -> PreparedRun:
        raise ModelUnavailableError(
            f"{self.name} is remote-only; submit it through the Kaggle benchmark workflow."
        )


class ModelRegistry:
    def __init__(self, settings: Settings):
        from experiments.drfold_adapter import DRfoldAdapter

        adapters = [
            MockRNAHelixAdapter(),
            DRfoldAdapter(settings),
            FixedRemoteModelAdapter(
                settings,
                name="drfold2",
                version="2026-official",
                description="DRfold2 fixed Kaggle RNA 3D structure prediction runtime.",
                resource_note="GPU recommended; upstream DRfold2 checkpoints are mounted in Kaggle.",
            ),
            FixedRemoteModelAdapter(
                settings,
                name="protenix",
                version="v1.0.0",
                description="Protenix fixed Kaggle biomolecular/RNA inference runtime.",
                resource_note="GPU and substantial checkpoint storage required.",
            ),
            FixedRemoteModelAdapter(
                settings,
                name="trrosettaRNA2",
                version="2026-official",
                description="trRosettaRNA2 fixed Kaggle RNA 3D structure prediction runtime.",
                resource_note="GPU recommended; MSA/secondary-structure inputs are runtime controlled.",
            ),
            FixedRemoteModelAdapter(
                settings,
                name="rhofold-plus",
                version="2024-official",
                description="RhoFold+ fixed Kaggle RNA 3D structure prediction runtime.",
                resource_note="GPU recommended; pretrained RNA language-model weights are mounted in Kaggle.",
            ),
        ]
        self._adapters = {adapter.name: adapter for adapter in adapters}

    def get(self, name: str):
        adapter = self._adapters.get(name)
        if adapter is None:
            available = ", ".join(sorted(self._adapters))
            raise ValueError(f"Unknown model {name!r}. Available models: {available}.")
        return adapter

    def list(self) -> list:
        return list(self._adapters.values())
