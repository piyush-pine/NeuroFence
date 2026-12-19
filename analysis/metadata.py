"""Structured, JSON-serializable model metadata definitions for NeuroFence."""

from dataclasses import asdict, dataclass, field
import json
from typing import Any


@dataclass(frozen=True)
class ModelMetadata:
    """JSON-serializable metadata extracted from a local model or bundle.

    Note:
        Filesystem paths are intentionally omitted or reduced to directory
        basenames to avoid exposing sensitive host path details.
    """

    model_name: str
    architecture: str
    total_parameters: int
    trainable_parameters: int
    non_trainable_parameters: int
    num_detected_layers: int
    detected_layers: list[str] = field(default_factory=list)
    embedding_layers: list[str] = field(default_factory=list)
    output_layers: list[str] = field(default_factory=list)
    hidden_size: int | None = None
    num_config_layers: int | None = None
    vocab_size: int | None = None
    device: str = "unknown"
    weight_formats: list[str] = field(default_factory=list)
    loading_config: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        """Serialize metadata to a formatted JSON string."""
        return json.dumps(self.to_dict(), indent=indent)
