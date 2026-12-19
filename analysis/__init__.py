"""Forensic analysis modules for activation and weight inspection in NeuroFence."""

from analysis.metadata import ModelMetadata
from analysis.model_inspector import ModelInspector, inspect_model

__all__ = ["ModelInspector", "ModelMetadata", "inspect_model"]
