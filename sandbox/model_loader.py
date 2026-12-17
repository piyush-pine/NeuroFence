"""Secure local model loading interface for NeuroFence.

Security Note:
    This module enforces application-level safeguards: local-only paths,
    ``local_files_only=True``, ``trust_remote_code=False``, size limits, and
    preference for ``.safetensors`` weights. Application-level validation is
    NOT equivalent to OS-level sandbox isolation (containers, VMs, or seccomp).
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from config.settings import Settings, get_default_settings
from sandbox.exceptions import ModelLoadingError
from sandbox.validator import ModelValidationResult, ModelValidator


@dataclass(frozen=True)
class ModelLoadConfig:
    """Configuration options for loading a local model inside the sandbox."""

    max_model_size_bytes: int
    offline_only: bool = True
    prefer_safetensors: bool = True
    low_cpu_mem_usage: bool = True
    device_map: str | None = None
    torch_dtype: str | None = None

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> "ModelLoadConfig":
        """Build a ModelLoadConfig from application Settings."""
        resolved_settings = settings or get_default_settings()
        return cls(
            max_model_size_bytes=resolved_settings.max_model_size_bytes,
            offline_only=resolved_settings.offline_only,
        )


@dataclass(frozen=True)
class LoadedModelBundle:
    """Structured container for a locally loaded model, tokenizer, and metadata."""

    model: Any
    tokenizer: Any
    model_dir: Path
    validation: ModelValidationResult
    used_safetensors: bool
    status: str = "loaded"


def _import_ml_dependencies() -> tuple[Any, Any, Any]:
    """Import torch and HuggingFace Transformers lazily with clear error messages."""
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ModelLoadingError(
            "PyTorch ('torch') is required to load models locally. "
            "Install dependencies from requirements.txt."
        ) from exc

    try:
        from transformers import (  # type: ignore[import-not-found]
            AutoModelForCausalLM,
            AutoTokenizer,
        )
    except ImportError as exc:
        raise ModelLoadingError(
            "HuggingFace 'transformers' is required to load models locally. "
            "Install dependencies from requirements.txt."
        ) from exc

    return torch, AutoModelForCausalLM, AutoTokenizer


class LocalModelLoader:
    """Loads validated local HuggingFace models without network access or remote code."""

    def __init__(self, config: ModelLoadConfig | None = None) -> None:
        self.config = config or ModelLoadConfig.from_settings()
        if not self.config.offline_only:
            raise ModelLoadingError(
                "LocalModelLoader requires offline_only=True; online loading is prohibited."
            )
        self.validator = ModelValidator(
            max_model_size_bytes=self.config.max_model_size_bytes
        )

    def load(self, model_dir: str | Path) -> LoadedModelBundle:
        """Validate and load a local model and tokenizer from ``model_dir``.

        Args:
            model_dir: Path to a local HuggingFace model directory.

        Returns:
            LoadedModelBundle containing the model, tokenizer, and validation details.

        Raises:
            SandboxError: If validation fails or loading encounters an error.
        """
        validation = self.validator.validate(model_dir)
        torch, auto_model_cls, auto_tokenizer_cls = _import_ml_dependencies()

        model_path_str = str(validation.model_dir)
        use_safetensors = validation.use_safetensors and self.config.prefer_safetensors

        model_kwargs: dict[str, Any] = {
            "local_files_only": True,
            "trust_remote_code": False,
            "use_safetensors": use_safetensors,
            "low_cpu_mem_usage": self.config.low_cpu_mem_usage,
        }
        if self.config.device_map is not None:
            model_kwargs["device_map"] = self.config.device_map
        if self.config.torch_dtype is not None:
            model_kwargs["torch_dtype"] = self._resolve_torch_dtype(
                torch, self.config.torch_dtype
            )

        try:
            tokenizer = auto_tokenizer_cls.from_pretrained(
                model_path_str,
                local_files_only=True,
                trust_remote_code=False,
            )
            model = auto_model_cls.from_pretrained(model_path_str, **model_kwargs)
            if hasattr(model, "eval"):
                model.eval()
        except Exception as exc:
            raise ModelLoadingError(
                f"Failed to load local model from '{validation.model_dir}': {exc}"
            ) from exc

        return LoadedModelBundle(
            model=model,
            tokenizer=tokenizer,
            model_dir=validation.model_dir,
            validation=validation,
            used_safetensors=use_safetensors,
            status="loaded",
        )

    @staticmethod
    def _resolve_torch_dtype(torch_module: Any, dtype_name: str) -> Any:
        if dtype_name == "auto":
            return "auto"
        resolved = getattr(torch_module, dtype_name, None)
        if resolved is None:
            raise ModelLoadingError(f"Unsupported torch_dtype: '{dtype_name}'.")
        return resolved


def load_local_model(
    model_dir: str | Path, config: ModelLoadConfig | None = None
) -> LoadedModelBundle:
    """Convenience function to validate and load a local model."""
    return LocalModelLoader(config=config).load(model_dir)
