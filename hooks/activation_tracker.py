"""PyTorch forward-hook activation tracking for NeuroFence."""

from collections.abc import Sequence
from typing import Any

from hooks.activation_utils import extract_primary_tensor, summarize_activation

_EXCLUDED_CONTAINER_TYPES = frozenset({"ModuleList", "ModuleDict", "Sequential"})
_ELIGIBLE_LAYER_KEYWORDS = (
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


class ActivationTracker:
    """Tracks internal layer activation summaries using PyTorch forward hooks.

    Note:
        Activation spikes or anomalous summary values alone do NOT prove a
        backdoor or weight poisoning exists; this module only collects internal
        telemetry for downstream forensic analysis.
    """

    def __init__(self, model: Any) -> None:
        """Initialize the tracker with a loaded PyTorch model or LoadedModelBundle."""
        if model is None:
            raise ValueError("Model must not be None.")
        if not hasattr(model, "named_modules"):
            raise TypeError(
                "Expected a PyTorch model with a 'named_modules()' method."
            )

        self.model = model
        self._hooks: dict[str, Any] = {}
        self._activations: dict[str, list[dict[str, Any]]] = {}
        self._unsupported_outputs: dict[str, int] = {}

    @classmethod
    def from_bundle(cls, bundle: Any) -> "ActivationTracker":
        """Create an ActivationTracker from a sandbox LoadedModelBundle."""
        if bundle is None or not hasattr(bundle, "model"):
            raise TypeError(
                "Expected a LoadedModelBundle with a 'model' attribute."
            )
        return cls(bundle.model)

    def identify_eligible_layers(self) -> list[str]:
        """Identify eligible Transformer/neural layers in the model."""
        eligible: list[str] = []
        for name, module in self.model.named_modules():
            if not name:
                continue
            class_name = type(module).__name__
            if class_name in _EXCLUDED_CONTAINER_TYPES:
                continue
            lowered = class_name.lower()
            if any(keyword in lowered for keyword in _ELIGIBLE_LAYER_KEYWORDS):
                eligible.append(name)
        return eligible

    def register_hooks(self, layer_names: Sequence[str] | None = None) -> list[str]:
        """Register forward hooks on selected or all eligible layers.

        Prevents duplicate hook registration on layers that are already tracked.
        Returns the list of newly registered layer names.
        """
        target_names = (
            list(layer_names)
            if layer_names is not None
            else self.identify_eligible_layers()
        )
        module_map = dict(self.model.named_modules())

        newly_registered: list[str] = []
        for name in target_names:
            if name in self._hooks:
                continue
            if name not in module_map:
                raise ValueError(f"Layer '{name}' was not found in the model.")

            module = module_map[name]
            if not hasattr(module, "register_forward_hook"):
                continue

            handle = module.register_forward_hook(self._make_hook(name))
            self._hooks[name] = handle
            self._activations.setdefault(name, [])
            newly_registered.append(name)

        return newly_registered

    def _make_hook(self, layer_name: str) -> Any:
        def hook_fn(_module: Any, _inputs: Any, output: Any) -> None:
            tensor = extract_primary_tensor(output)
            if tensor is None:
                self._unsupported_outputs[layer_name] = (
                    self._unsupported_outputs.get(layer_name, 0) + 1
                )
                return

            entries = self._activations.setdefault(layer_name, [])
            summary = summarize_activation(
                tensor,
                layer_name=layer_name,
                step=len(entries),
            )
            entries.append(summary)

        return hook_fn

    def get_registered_layers(self) -> list[str]:
        """Return the names of layers currently having active forward hooks."""
        return list(self._hooks.keys())

    def get_activations(
        self, layer_name: str | None = None
    ) -> dict[str, list[dict[str, Any]]] | list[dict[str, Any]]:
        """Retrieve JSON-serializable activation summaries.

        If ``layer_name`` is provided, returns the list of summaries for that
        layer; otherwise returns a dictionary mapping all tracked layer names
        to their summary lists.
        """
        if layer_name is not None:
            if layer_name not in self._activations:
                raise KeyError(f"Layer '{layer_name}' has no recorded activations.")
            return [dict(item) for item in self._activations[layer_name]]

        return {
            name: [dict(item) for item in items]
            for name, items in self._activations.items()
        }

    def get_unsupported_output_counts(self) -> dict[str, int]:
        """Return counts of unsupported layer outputs encountered per layer."""
        return dict(self._unsupported_outputs)

    def clear_activations(self) -> None:
        """Clear all stored activation summaries and unsupported output counters."""
        for name in self._activations:
            self._activations[name].clear()
        self._unsupported_outputs.clear()

    def remove_hooks(self) -> int:
        """Remove all registered forward hooks and return the number removed."""
        removed = 0
        for handle in self._hooks.values():
            if hasattr(handle, "remove"):
                handle.remove()
                removed += 1
        self._hooks.clear()
        return removed

    def __enter__(self) -> "ActivationTracker":
        return self

    def __exit__(self, _exc_type: Any, _exc_val: Any, _exc_tb: Any) -> None:
        self.remove_hooks()
