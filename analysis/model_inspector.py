"""Model inspection and metadata extraction for NeuroFence."""

import json
from pathlib import Path
from typing import Any

from analysis.metadata import ModelMetadata
from hooks.activation_tracker import ActivationTracker

_EXCLUDED_CONTAINER_TYPES = frozenset({"ModuleList", "ModuleDict", "Sequential"})
_TRANSFORMER_LAYER_KEYWORDS = (
    "block",
    "decoderlayer",
    "encoderlayer",
    "bertlayer",
    "transformer",
    "attention",
    "mlp",
    "feedforward",
    "layernorm",
    "rmsnorm",
    "linear",
)
_EMBEDDING_KEYWORDS = ("embedding", "embed", "wte", "wpe", "word_embeddings")
_OUTPUT_LAYER_NAMES = (
    "lm_head",
    "classifier",
    "score",
    "output_projection",
    "out_proj",
    "head",
)


class ModelInspector:
    """Inspects a loaded PyTorch model or LoadedModelBundle for architecture and metadata."""

    def __init__(self, model_or_bundle: Any) -> None:
        if model_or_bundle is None:
            raise ValueError("model_or_bundle must not be None.")

        if hasattr(model_or_bundle, "model") and hasattr(model_or_bundle, "validation"):
            self.bundle = model_or_bundle
            self.model = model_or_bundle.model
        else:
            self.bundle = None
            self.model = model_or_bundle

        if self.model is None or not hasattr(self.model, "named_modules"):
            raise TypeError(
                "Expected a PyTorch model with 'named_modules()' or a LoadedModelBundle."
            )

    def identify_transformer_layers(self) -> list[str]:
        """Identify eligible Transformer/neural layers compatible with ActivationTracker."""
        layers: list[str] = []
        for name, module in self.model.named_modules():
            if not name:
                continue
            class_name = type(module).__name__
            if class_name in _EXCLUDED_CONTAINER_TYPES:
                continue
            lowered = class_name.lower()
            if any(keyword in lowered for keyword in _TRANSFORMER_LAYER_KEYWORDS):
                layers.append(name)
        return layers

    def identify_embedding_layers(self) -> list[str]:
        """Identify embedding layers in the model where possible."""
        embeddings: list[str] = []
        for name, module in self.model.named_modules():
            if not name:
                continue
            class_name = type(module).__name__.lower()
            lowered_name = name.lower()
            if "embedding" in class_name or any(
                kw in lowered_name for kw in _EMBEDDING_KEYWORDS
            ):
                if class_name not in _EXCLUDED_CONTAINER_TYPES:
                    embeddings.append(name)
        return embeddings

    def identify_output_layers(self) -> list[str]:
        """Identify output/projection head layers where possible."""
        outputs: list[str] = []
        for name, module in self.model.named_modules():
            if not name:
                continue
            if type(module).__name__ in _EXCLUDED_CONTAINER_TYPES:
                continue
            leaf = name.rsplit(".", 1)[-1].lower()
            if leaf in _OUTPUT_LAYER_NAMES:
                outputs.append(name)
        return outputs

    def count_parameters(self) -> tuple[int, int, int, str | None]:
        """Return (total, trainable, non_trainable, warning) parameter counts."""
        if not hasattr(self.model, "parameters"):
            return (
                0,
                0,
                0,
                "Model does not expose 'parameters()'; parameter counts unavailable.",
            )

        total = 0
        trainable = 0
        for param in self.model.parameters():
            count = int(param.numel()) if hasattr(param, "numel") else 1
            total += count
            if bool(getattr(param, "requires_grad", False)):
                trainable += count
        return total, trainable, total - trainable, None

    def detect_device(self) -> str:
        """Identify the model's execution device (e.g., 'cpu', 'cuda:0', or 'unknown')."""
        direct_device = getattr(self.model, "device", None)
        if direct_device is not None:
            return str(direct_device)

        if hasattr(self.model, "parameters"):
            for param in self.model.parameters():
                param_device = getattr(param, "device", None)
                if param_device is not None:
                    return str(param_device)

        return "unknown"

    def _read_config_mapping(self) -> tuple[dict[str, Any], list[str]]:
        """Extract configuration fields from model.config or bundle config.json."""
        warnings: list[str] = []
        raw_cfg = getattr(self.model, "config", None)
        cfg_dict: dict[str, Any] = {}

        if raw_cfg is not None:
            if isinstance(raw_cfg, dict):
                cfg_dict = dict(raw_cfg)
            elif hasattr(raw_cfg, "to_dict"):
                cfg_dict = dict(raw_cfg.to_dict())
            else:
                for attr in (
                    "architectures",
                    "model_type",
                    "hidden_size",
                    "n_embd",
                    "d_model",
                    "dim",
                    "num_hidden_layers",
                    "n_layer",
                    "num_layers",
                    "encoder_layers",
                    "vocab_size",
                ):
                    if hasattr(raw_cfg, attr):
                        cfg_dict[attr] = getattr(raw_cfg, attr)
        elif self.bundle is not None and getattr(self.bundle, "validation", None):
            config_path = getattr(self.bundle.validation, "config_path", None)
            if isinstance(config_path, Path) and config_path.is_file():
                try:
                    loaded = json.loads(config_path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        cfg_dict = loaded
                except (OSError, json.JSONDecodeError) as exc:
                    warnings.append(f"Failed to read config.json metadata: {exc}")

        if not cfg_dict:
            warnings.append(
                "Model configuration metadata is unavailable; architecture fields may be incomplete."
            )
        return cfg_dict, warnings

    @staticmethod
    def _first_int(cfg: dict[str, Any], keys: tuple[str, ...]) -> int | None:
        for key in keys:
            val = cfg.get(key)
            if isinstance(val, int) and not isinstance(val, bool):
                return val
        return None

    def extract_metadata(self) -> ModelMetadata:
        """Extract structured, JSON-serializable metadata from the model."""
        cfg, warnings = self._read_config_mapping()
        detected_layers = self.identify_transformer_layers()
        embedding_layers = self.identify_embedding_layers()
        output_layers = self.identify_output_layers()
        total_params, trainable_params, non_trainable_params, param_warning = (
            self.count_parameters()
        )
        if param_warning:
            warnings.append(param_warning)

        architectures = cfg.get("architectures")
        if isinstance(architectures, list) and architectures:
            architecture = str(architectures[0])
        elif cfg.get("model_type"):
            architecture = str(cfg["model_type"])
        else:
            architecture = type(self.model).__name__

        hidden_size = self._first_int(cfg, ("hidden_size", "n_embd", "d_model", "dim"))
        num_config_layers = self._first_int(
            cfg, ("num_hidden_layers", "n_layer", "num_layers", "encoder_layers")
        )
        vocab_size = self._first_int(cfg, ("vocab_size",))

        if self.bundle is not None:
            model_name = self.bundle.model_dir.name
            validation = self.bundle.validation
            weight_formats = sorted(
                {p.suffix.lstrip(".").lower() for p in validation.weight_files}
            )
            loading_config: dict[str, Any] = {
                "offline_only": True,
                "used_safetensors": bool(self.bundle.used_safetensors),
                "preferred_format": validation.preferred_format,
                "status": self.bundle.status,
            }
        else:
            model_name = type(self.model).__name__
            weight_formats = []
            loading_config = {"offline_only": True}

        return ModelMetadata(
            model_name=model_name,
            architecture=architecture,
            total_parameters=total_params,
            trainable_parameters=trainable_params,
            non_trainable_parameters=non_trainable_params,
            num_detected_layers=len(detected_layers),
            detected_layers=detected_layers,
            embedding_layers=embedding_layers,
            output_layers=output_layers,
            hidden_size=hidden_size,
            num_config_layers=num_config_layers,
            vocab_size=vocab_size,
            device=self.detect_device(),
            weight_formats=weight_formats,
            loading_config=loading_config,
            warnings=warnings,
        )

    def create_activation_tracker(
        self, selected_layers: list[str] | None = None
    ) -> ActivationTracker:
        """Create an ActivationTracker and register hooks on inspected layers."""
        tracker = ActivationTracker(self.model)
        layers_to_track = (
            selected_layers
            if selected_layers is not None
            else self.identify_transformer_layers()
        )
        if layers_to_track:
            tracker.register_hooks(layers_to_track)
        return tracker


def inspect_model(model_or_bundle: Any) -> ModelMetadata:
    """Convenience function to inspect a model or LoadedModelBundle and return metadata."""
    return ModelInspector(model_or_bundle).extract_metadata()
