"""Local model directory and weight format validation for NeuroFence.

Note:
    Application-level path, format, and size validation helps prevent accidental
    remote downloads and arbitrary Python code execution via HuggingFace
    ``trust_remote_code``, but it is NOT equivalent to OS-level sandbox
    isolation (such as containers, VMs, or seccomp).
"""

from dataclasses import dataclass
import json
from pathlib import Path
import re

from config.settings import DEFAULT_MAX_MODEL_SIZE_BYTES
from sandbox.exceptions import (
    InvalidModelDirectoryError,
    MissingModelFilesError,
    ModelSizeLimitExceededError,
    ModelValidationError,
)

PREFERRED_WEIGHT_EXTENSIONS = frozenset({".safetensors"})
SECONDARY_WEIGHT_EXTENSIONS = frozenset({".bin", ".pt", ".pth"})
SUPPORTED_WEIGHT_EXTENSIONS = PREFERRED_WEIGHT_EXTENSIONS | SECONDARY_WEIGHT_EXTENSIONS

UNSUPPORTED_WEIGHT_EXTENSIONS = frozenset(
    {".gguf", ".onnx", ".ckpt", ".h5", ".pb", ".tflite", ".mlmodel"}
)
SUSPICIOUS_EXTENSIONS = frozenset(
    {
        ".py",
        ".pyc",
        ".pyo",
        ".so",
        ".dll",
        ".dylib",
        ".exe",
        ".sh",
        ".bash",
        ".bat",
        ".ps1",
        ".pkl",
        ".pickle",
        ".joblib",
        ".dill",
    }
)

_REMOTE_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")


@dataclass(frozen=True)
class ModelValidationResult:
    """Structured result returned after validating a local model directory."""

    model_dir: Path
    config_path: Path
    weight_files: tuple[Path, ...]
    preferred_format: str
    use_safetensors: bool
    total_size_bytes: int
    warnings: tuple[str, ...] = ()


class ModelValidator:
    """Validates local model directories before loading into memory."""

    def __init__(self, max_model_size_bytes: int = DEFAULT_MAX_MODEL_SIZE_BYTES) -> None:
        if isinstance(max_model_size_bytes, bool) or not isinstance(
            max_model_size_bytes, int
        ):
            raise TypeError("max_model_size_bytes must be an integer.")
        if max_model_size_bytes <= 0:
            raise ValueError("max_model_size_bytes must be greater than zero.")
        self.max_model_size_bytes = max_model_size_bytes

    def validate(self, model_dir: str | Path) -> ModelValidationResult:
        """Validate a local model directory for structure, format, safety, and size.

        Args:
            model_dir: Filesystem path to the local model directory.

        Returns:
            A ModelValidationResult describing validated files and loading format.

        Raises:
            InvalidModelDirectoryError: If the path is invalid, remote, or missing.
            MissingModelFilesError: If config.json or supported weights are absent.
            ModelValidationError: If suspicious/unsupported files or bad config exist.
            ModelSizeLimitExceededError: If directory size exceeds max_model_size_bytes.
        """
        resolved_dir = self._validate_directory_path(model_dir)
        config_path = self._validate_config_file(resolved_dir)
        weight_files, use_safetensors, total_size_bytes, warnings = (
            self._inspect_directory_contents(resolved_dir)
        )

        if total_size_bytes > self.max_model_size_bytes:
            raise ModelSizeLimitExceededError(
                f"Model directory '{resolved_dir}' is {total_size_bytes} bytes, "
                f"exceeding the configured limit of {self.max_model_size_bytes} bytes."
            )

        preferred_format = "safetensors" if use_safetensors else "pytorch"
        return ModelValidationResult(
            model_dir=resolved_dir,
            config_path=config_path,
            weight_files=weight_files,
            preferred_format=preferred_format,
            use_safetensors=use_safetensors,
            total_size_bytes=total_size_bytes,
            warnings=warnings,
        )

    @staticmethod
    def _validate_directory_path(model_dir: str | Path) -> Path:
        if isinstance(model_dir, str):
            raw = model_dir.strip()
            if not raw:
                raise InvalidModelDirectoryError("Model directory path must not be empty.")
            if _REMOTE_SCHEME_RE.match(raw):
                raise InvalidModelDirectoryError(
                    f"Remote model URLs are not permitted: '{raw}'."
                )
            path = Path(raw)
        elif isinstance(model_dir, Path):
            raw = str(model_dir).strip()
            if not raw:
                raise InvalidModelDirectoryError("Model directory path must not be empty.")
            if _REMOTE_SCHEME_RE.match(raw):
                raise InvalidModelDirectoryError(
                    f"Remote model URLs are not permitted: '{raw}'."
                )
            path = model_dir
        else:
            raise InvalidModelDirectoryError(
                "Model directory path must be a pathlib.Path or str."
            )

        resolved = path.expanduser().resolve()
        if not resolved.exists():
            raise InvalidModelDirectoryError(
                f"Model directory does not exist: '{resolved}'."
            )
        if not resolved.is_dir():
            raise InvalidModelDirectoryError(
                f"Model path is not a directory: '{resolved}'."
            )
        return resolved

    @staticmethod
    def _validate_config_file(model_dir: Path) -> Path:
        config_path = model_dir / "config.json"
        if not config_path.is_file():
            raise MissingModelFilesError(
                f"Required model configuration file 'config.json' is missing in '{model_dir}'."
            )
        try:
            content = config_path.read_text(encoding="utf-8")
            parsed = json.loads(content)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ModelValidationError(
                f"Invalid 'config.json' in '{model_dir}': {exc}"
            ) from exc

        if not isinstance(parsed, dict) or not parsed:
            raise ModelValidationError(
                f"Model 'config.json' in '{model_dir}' must be a non-empty JSON object."
            )
        return config_path

    @staticmethod
    def _inspect_directory_contents(
        model_dir: Path,
    ) -> tuple[tuple[Path, ...], bool, int, tuple[str, ...]]:
        safetensors_files: list[Path] = []
        secondary_weight_files: list[Path] = []
        total_size_bytes = 0
        warnings: list[str] = []

        for entry in sorted(model_dir.rglob("*")):
            if entry.is_symlink():
                raise ModelValidationError(
                    f"Symbolic links are not permitted in model directory: '{entry}'."
                )
            if not entry.is_file():
                continue

            total_size_bytes += entry.stat().st_size
            suffix = entry.suffix.lower()

            if suffix in SUSPICIOUS_EXTENSIONS:
                raise ModelValidationError(
                    f"Suspicious or executable file type '{suffix}' is not permitted: '{entry.name}'."
                )
            if suffix in UNSUPPORTED_WEIGHT_EXTENSIONS:
                raise ModelValidationError(
                    f"Unsupported model weight format '{suffix}': '{entry.name}'."
                )
            if suffix in PREFERRED_WEIGHT_EXTENSIONS:
                safetensors_files.append(entry)
            elif suffix in SECONDARY_WEIGHT_EXTENSIONS:
                secondary_weight_files.append(entry)

        if safetensors_files:
            return (tuple(safetensors_files), True, total_size_bytes, tuple(warnings))

        if secondary_weight_files:
            warnings.append(
                "No .safetensors weights found; falling back to PyTorch weight files "
                "(.bin/.pt/.pth). Prefer .safetensors for safer deserialization."
            )
            return (
                tuple(secondary_weight_files),
                False,
                total_size_bytes,
                tuple(warnings),
            )

        raise MissingModelFilesError(
            f"No supported model weight files (.safetensors, .bin, .pt, .pth) found in '{model_dir}'."
        )
