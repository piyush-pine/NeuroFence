"""Tensor detachment and activation summary utilities for NeuroFence."""

import math
from typing import Any


def is_tensor_like(obj: Any) -> bool:
    """Return True if ``obj`` exposes a tensor-like interface (shape and detach)."""
    return obj is not None and hasattr(obj, "shape") and hasattr(obj, "detach")


def extract_primary_tensor(output: Any) -> Any | None:
    """Extract the primary activation tensor from a PyTorch layer output.

    Transformer layers may return a tensor directly, a tuple/list of tensors
    (e.g., ``(hidden_states, past_key_value)``), or a dictionary containing
    ``last_hidden_state`` / ``hidden_states``. Unsupported outputs return ``None``.
    """
    if is_tensor_like(output):
        return output

    if isinstance(output, (tuple, list)):
        for item in output:
            found = extract_primary_tensor(item)
            if found is not None:
                return found
        return None

    if isinstance(output, dict):
        for key in ("last_hidden_state", "hidden_states", "logits"):
            if key in output:
                found = extract_primary_tensor(output[key])
                if found is not None:
                    return found
        for value in output.values():
            found = extract_primary_tensor(value)
            if found is not None:
                return found
        return None

    return None


def detach_tensor(tensor: Any) -> Any:
    """Detach a tensor from its computation graph and move it to CPU memory.

    Does not modify the original tensor or retain GPU memory references.
    """
    if not is_tensor_like(tensor):
        raise TypeError("Expected a tensor-like object with 'shape' and 'detach'.")

    detached = tensor.detach()
    if hasattr(detached, "cpu"):
        detached = detached.cpu()
    return detached


def get_tensor_shape(tensor: Any) -> list[int]:
    """Return the tensor shape as a JSON-serializable list of integers."""
    if not hasattr(tensor, "shape"):
        raise TypeError("Expected a tensor-like object with a 'shape' attribute.")
    return [int(dim) for dim in tensor.shape]


def _to_float_tensor(detached: Any) -> Any:
    """Convert a detached CPU tensor to float32 when supported for stable statistics."""
    if hasattr(detached, "float"):
        return detached.float()
    return detached


def _scalar_value(val: Any) -> float:
    """Extract a native Python float from a scalar tensor or numeric value."""
    if hasattr(val, "item"):
        return float(val.item())
    return float(val)


def calculate_mean(tensor: Any) -> float:
    """Calculate the mean activation value of a detached tensor."""
    t = _to_float_tensor(detach_tensor(tensor))
    return _scalar_value(t.mean())


def calculate_std(tensor: Any) -> float:
    """Calculate the population standard deviation of a detached tensor."""
    t = _to_float_tensor(detach_tensor(tensor))
    numel = int(t.numel()) if hasattr(t, "numel") else math.prod(get_tensor_shape(t))
    if numel <= 1:
        return 0.0
    try:
        return _scalar_value(t.std(unbiased=False))
    except TypeError:
        return _scalar_value(t.std())


def calculate_min_max(tensor: Any) -> tuple[float, float]:
    """Calculate the minimum and maximum activation values of a detached tensor."""
    t = _to_float_tensor(detach_tensor(tensor))
    return _scalar_value(t.min()), _scalar_value(t.max())


def calculate_l2_norm(tensor: Any) -> float:
    """Calculate the L2 norm (magnitude) of a detached tensor."""
    t = _to_float_tensor(detach_tensor(tensor))
    if hasattr(t, "norm"):
        try:
            return _scalar_value(t.norm(p=2))
        except TypeError:
            return _scalar_value(t.norm())
    raise TypeError("Tensor does not support L2 norm calculation.")


def summarize_activation(
    tensor: Any,
    layer_name: str | None = None,
    step: int | None = None,
) -> dict[str, Any]:
    """Compute JSON-serializable summary statistics for an activation tensor.

    Detaches the tensor from the computation graph and moves it to CPU before
    computing summary metrics, avoiding retention of full activation tensors.
    """
    detached = _to_float_tensor(detach_tensor(tensor))
    shape = get_tensor_shape(detached)
    numel = (
        int(detached.numel())
        if hasattr(detached, "numel")
        else math.prod(shape) if shape else 1
    )

    if numel == 0:
        summary: dict[str, Any] = {
            "shape": shape,
            "numel": 0,
            "mean": 0.0,
            "std": 0.0,
            "min": 0.0,
            "max": 0.0,
            "l2_norm": 0.0,
        }
    else:
        min_val, max_val = calculate_min_max(detached)
        summary = {
            "shape": shape,
            "numel": numel,
            "mean": calculate_mean(detached),
            "std": calculate_std(detached),
            "min": min_val,
            "max": max_val,
            "l2_norm": calculate_l2_norm(detached),
        }

    if layer_name is not None:
        summary["layer_name"] = str(layer_name)
    if step is not None:
        summary["step"] = int(step)

    return summary
