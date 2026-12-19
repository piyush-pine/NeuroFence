"""Unit tests for hooks.activation_tracker.ActivationTracker."""

from pathlib import Path
import unittest

from hooks.activation_tracker import ActivationTracker
from sandbox.model_loader import LoadedModelBundle
from sandbox.validator import ModelValidationResult
from tests.test_activation_utils import _FakeTensor


class _FakeHookHandle:
    def __init__(self, hooks_list: list, callback) -> None:
        self._hooks_list = hooks_list
        self._callback = callback
        self.removed = False

    def remove(self) -> None:
        if not self.removed and self._callback in self._hooks_list:
            self._hooks_list.remove(self._callback)
        self.removed = True


class _BaseFakeModule:
    def __init__(self) -> None:
        self._forward_hooks: list = []

    def register_forward_hook(self, hook_fn) -> _FakeHookHandle:
        self._forward_hooks.append(hook_fn)
        return _FakeHookHandle(self._forward_hooks, hook_fn)

    def __call__(self, x):
        out = self.forward(x)
        for hook_fn in list(self._forward_hooks):
            hook_fn(self, (x,), out)
        return out

    def forward(self, x):
        return x


class _FakeLinear(_BaseFakeModule):
    def __init__(self, scale: float) -> None:
        super().__init__()
        self.scale = scale

    def forward(self, x: _FakeTensor) -> _FakeTensor:
        return _FakeTensor(
            [v * self.scale for v in x._values],
            shape=x.shape,
            device=x.device,
            requires_grad=x.requires_grad,
        )


class _FakeTransformerBlock(_BaseFakeModule):
    def __init__(self, scale: float) -> None:
        super().__init__()
        self.attn = _FakeLinear(scale)

    def forward(self, x: _FakeTensor):
        hidden = self.attn(x)
        return (hidden, None)


class _FakeUnsupportedLayer(_BaseFakeModule):
    def forward(self, x):
        return "non-tensor-metadata"


class _FakeTransformerModel(_BaseFakeModule):
    def __init__(self) -> None:
        super().__init__()
        self.block_0 = _FakeTransformerBlock(2.0)
        self.block_1 = _FakeTransformerBlock(3.0)
        self.unsupported = _FakeUnsupportedLayer()

    def named_modules(self):
        return [
            ("", self),
            ("block_0", self.block_0),
            ("block_0.attn", self.block_0.attn),
            ("block_1", self.block_1),
            ("block_1.attn", self.block_1.attn),
            ("unsupported", self.unsupported),
        ]

    def forward(self, x: _FakeTensor) -> _FakeTensor:
        h, _ = self.block_0(x)
        h, _ = self.block_1(h)
        _ = self.unsupported(h)
        return h


class TestActivationTracker(unittest.TestCase):
    """Tests for PyTorch forward-hook activation tracking."""

    def test_identify_and_register_eligible_layers(self) -> None:
        model = _FakeTransformerModel()
        tracker = ActivationTracker(model)

        eligible = tracker.identify_eligible_layers()
        self.assertIn("block_0", eligible)
        self.assertIn("block_1", eligible)
        self.assertNotIn("unsupported", eligible)

        registered = tracker.register_hooks()
        self.assertEqual(registered, eligible)
        self.assertEqual(tracker.get_registered_layers(), eligible)

    def test_duplicate_registration_is_prevented(self) -> None:
        model = _FakeTransformerModel()
        tracker = ActivationTracker(model)

        first = tracker.register_hooks(["block_0"])
        second = tracker.register_hooks(["block_0", "block_1"])

        self.assertEqual(first, ["block_0"])
        self.assertEqual(second, ["block_1"])
        self.assertEqual(len(model.block_0._forward_hooks), 1)
        self.assertEqual(len(model.block_1._forward_hooks), 1)

    def test_capture_multiple_and_selected_layers_on_cpu(self) -> None:
        model = _FakeTransformerModel()
        tracker = ActivationTracker(model)
        tracker.register_hooks(["block_0", "block_1"])

        x = _FakeTensor([1.0, 2.0], shape=(1, 2), device="cpu", requires_grad=True)
        _ = model(x)

        activations = tracker.get_activations()
        self.assertIn("block_0", activations)
        self.assertIn("block_1", activations)
        self.assertEqual(len(activations["block_0"]), 1)
        self.assertAlmostEqual(activations["block_0"][0]["mean"], 3.0)
        self.assertAlmostEqual(activations["block_1"][0]["mean"], 9.0)
        self.assertEqual(activations["block_1"][0]["shape"], [1, 2])

    def test_clear_activations_and_remove_hooks(self) -> None:
        model = _FakeTransformerModel()
        tracker = ActivationTracker(model)
        tracker.register_hooks(["block_0"])

        _ = model(_FakeTensor([1.0, 1.0], shape=(1, 2)))
        self.assertEqual(len(tracker.get_activations("block_0")), 1)

        tracker.clear_activations()
        self.assertEqual(tracker.get_activations("block_0"), [])

        removed = tracker.remove_hooks()
        self.assertEqual(removed, 1)
        self.assertEqual(tracker.get_registered_layers(), [])
        self.assertEqual(len(model.block_0._forward_hooks), 0)

    def test_unsupported_layer_output_handled_gracefully(self) -> None:
        model = _FakeTransformerModel()
        tracker = ActivationTracker(model)
        tracker.register_hooks(["unsupported"])

        _ = model(_FakeTensor([1.0, 2.0], shape=(1, 2)))
        self.assertEqual(tracker.get_activations("unsupported"), [])
        self.assertEqual(tracker.get_unsupported_output_counts(), {"unsupported": 1})

    def test_integration_with_loaded_model_bundle(self) -> None:
        model = _FakeTransformerModel()
        model_dir = Path("/tmp/fake-model")
        validation = ModelValidationResult(
            model_dir=model_dir,
            config_path=model_dir / "config.json",
            weight_files=(model_dir / "model.safetensors",),
            preferred_format="safetensors",
            use_safetensors=True,
            total_size_bytes=128,
        )
        bundle = LoadedModelBundle(
            model=model,
            tokenizer=object(),
            model_dir=model_dir,
            validation=validation,
            used_safetensors=True,
        )

        with ActivationTracker.from_bundle(bundle) as tracker:
            tracker.register_hooks(["block_0"])
            _ = bundle.model(_FakeTensor([2.0, 4.0], shape=(1, 2)))
            self.assertAlmostEqual(tracker.get_activations("block_0")[0]["mean"], 6.0)

        # Context manager exit cleanly removes all hooks.
        self.assertEqual(len(model.block_0._forward_hooks), 0)


if __name__ == "__main__":
    unittest.main()
