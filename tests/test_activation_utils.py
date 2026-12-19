"""Unit tests for hooks.activation_utils."""

import json
import math
import unittest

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


class _FakeScalar:
    def __init__(self, value: float) -> None:
        self._value = float(value)

    def item(self) -> float:
        return self._value


class _FakeTensor:
    """Minimal CPU/CUDA-aware tensor double for offline unit testing."""

    def __init__(
        self,
        values: list[float],
        shape: tuple[int, ...],
        device: str = "cpu",
        requires_grad: bool = False,
    ) -> None:
        self._values = [float(v) for v in values]
        self.shape = shape
        self.device = device
        self.requires_grad = requires_grad

    def detach(self) -> "_FakeTensor":
        return _FakeTensor(
            self._values,
            self.shape,
            device=self.device,
            requires_grad=False,
        )

    def cpu(self) -> "_FakeTensor":
        return _FakeTensor(
            self._values,
            self.shape,
            device="cpu",
            requires_grad=self.requires_grad,
        )

    def float(self) -> "_FakeTensor":
        return self

    def numel(self) -> int:
        return len(self._values)

    def mean(self) -> _FakeScalar:
        return _FakeScalar(sum(self._values) / len(self._values))

    def std(self, unbiased: bool = False) -> _FakeScalar:
        mean = sum(self._values) / len(self._values)
        denom = len(self._values) - 1 if unbiased else len(self._values)
        var = sum((x - mean) ** 2 for x in self._values) / denom
        return _FakeScalar(math.sqrt(var))

    def min(self) -> _FakeScalar:
        return _FakeScalar(min(self._values))

    def max(self) -> _FakeScalar:
        return _FakeScalar(max(self._values))

    def norm(self, p: int = 2) -> _FakeScalar:
        return _FakeScalar(sum(abs(x) ** p for x in self._values) ** (1.0 / p))


class TestActivationUtils(unittest.TestCase):
    """Tests for tensor detachment and activation summary calculations."""

    def test_detach_tensor_moves_to_cpu_and_clears_grad(self) -> None:
        gpu_tensor = _FakeTensor(
            [1.0, 2.0, 3.0, 4.0],
            shape=(2, 2),
            device="cuda:0",
            requires_grad=True,
        )
        detached = detach_tensor(gpu_tensor)

        self.assertEqual(detached.device, "cpu")
        self.assertFalse(detached.requires_grad)
        # Original tensor remains untouched.
        self.assertEqual(gpu_tensor.device, "cuda:0")
        self.assertTrue(gpu_tensor.requires_grad)

    def test_tensor_shape_and_statistics(self) -> None:
        tensor = _FakeTensor([1.0, 2.0, 3.0, 4.0], shape=(1, 2, 2))

        self.assertTrue(is_tensor_like(tensor))
        self.assertEqual(get_tensor_shape(tensor), [1, 2, 2])
        self.assertAlmostEqual(calculate_mean(tensor), 2.5)
        self.assertAlmostEqual(calculate_std(tensor), math.sqrt(1.25))
        self.assertEqual(calculate_min_max(tensor), (1.0, 4.0))
        self.assertAlmostEqual(calculate_l2_norm(tensor), math.sqrt(30.0))

    def test_summarize_activation_is_json_serializable(self) -> None:
        tensor = _FakeTensor([-2.0, 0.0, 2.0, 4.0], shape=(2, 2), requires_grad=True)
        summary = summarize_activation(tensor, layer_name="block.0", step=0)

        encoded = json.dumps(summary)
        decoded = json.loads(encoded)

        self.assertEqual(decoded["layer_name"], "block.0")
        self.assertEqual(decoded["step"], 0)
        self.assertEqual(decoded["shape"], [2, 2])
        self.assertEqual(decoded["numel"], 4)
        self.assertAlmostEqual(decoded["mean"], 1.0)
        self.assertAlmostEqual(decoded["min"], -2.0)
        self.assertAlmostEqual(decoded["max"], 4.0)

    def test_single_element_tensor_std_is_zero(self) -> None:
        tensor = _FakeTensor([42.0], shape=(1,))
        self.assertEqual(calculate_std(tensor), 0.0)

    def test_extract_primary_tensor_handles_tuple_dict_and_unsupported(self) -> None:
        tensor = _FakeTensor([1.0, 2.0], shape=(1, 2))
        self.assertIs(extract_primary_tensor(tensor), tensor)
        self.assertIs(extract_primary_tensor((tensor, "extra")), tensor)
        self.assertIs(
            extract_primary_tensor({"last_hidden_state": tensor}), tensor
        )
        self.assertIsNone(extract_primary_tensor("unsupported-output"))
        self.assertIsNone(extract_primary_tensor((None, 123)))


if __name__ == "__main__":
    unittest.main()
