"""PyTorch neural network activation hook utilities for NeuroFence."""

from hooks.activation_tracker import ActivationTracker
from hooks.activation_utils import (
    calculate_l2_norm,
    calculate_mean,
    calculate_min_max,
    calculate_std,
    detach_tensor,
    extract_primary_tensor,
    get_tensor_shape,
    is_tensor_like,
    summarize_activation,
)

__all__ = [
    "ActivationTracker",
    "calculate_l2_norm",
    "calculate_mean",
    "calculate_min_max",
    "calculate_std",
    "detach_tensor",
    "extract_primary_tensor",
    "get_tensor_shape",
    "is_tensor_like",
    "summarize_activation",
]
