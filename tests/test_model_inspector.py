"""Unit tests for analysis.model_inspector.ModelInspector."""

import json
from pathlib import Path
from types import SimpleNamespace
import unittest

from analysis.model_inspector import ModelInspector, inspect_model
from hooks.activation_tracker import ActivationTracker
from sandbox.model_loader import LoadedModelBundle
from sandbox.validator import ModelValidationResult
from tests.test_activation_tracker import _BaseFakeModule, _FakeTransformerBlock
from tests.test_activation_utils import _FakeTensor


class _FakeParam:
    def __init__(self, numel_val: int, requires_grad: bool, device: str = "cpu") -> None:
        self._numel = numel_val
        self.requires_grad = requires_grad
        self.device = device

    def numel(self) -> int:
        return self._numel


class _FakeEmbedding(_BaseFakeModule):
    pass


class _FakeLMHead(_BaseFakeModule):
    pass


class _FakeLlamaDecoderLayer(_BaseFakeModule):
    pass


class _FakeBertLayer(_BaseFakeModule):
    pass


class _FakeGPTModel(_BaseFakeModule):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            architectures=["GPT2LMHeadModel"],
            model_type="gpt2",
            n_embd=128,
            n_layer=2,
            vocab_size=1000,
        )
        self.wte = _FakeEmbedding()
        self.h_0 = _FakeTransformerBlock(1.5)
        self.h_1 = _FakeTransformerBlock(2.0)
        self.lm_head = _FakeLMHead()
        self._params = [
            _FakeParam(100, requires_grad=True, device="cpu"),
            _FakeParam(50, requires_grad=False, device="cpu"),
        ]

    def named_modules(self):
        return [
            ("", self),
            ("transformer.wte", self.wte),
            ("transformer.h.0", self.h_0),
            ("transformer.h.1", self.h_1),
            ("lm_head", self.lm_head),
        ]

    def parameters(self):
        return iter(self._params)


class _FakeLlamaLikeModel(_BaseFakeModule):
    def __init__(self) -> None:
        super().__init__()
        self.config = {
            "architectures": ["LlamaForCausalLM"],
            "hidden_size": 256,
            "num_hidden_layers": 1,
            "vocab_size": 32000,
        }
        self.embed_tokens = _FakeEmbedding()
        self.layer_0 = _FakeLlamaDecoderLayer()
        self.lm_head = _FakeLMHead()

    def named_modules(self):
        return [
            ("", self),
            ("model.embed_tokens", self.embed_tokens),
            ("model.layers.0", self.layer_0),
            ("lm_head", self.lm_head),
        ]

    def parameters(self):
        return iter([_FakeParam(300, requires_grad=True, device="cuda:0")])


class _FakeModelWithoutConfig(_BaseFakeModule):
    def __init__(self) -> None:
        super().__init__()
        self.encoder_0 = _FakeBertLayer()

    def named_modules(self):
        return [
            ("", self),
            ("encoder.layer.0", self.encoder_0),
        ]


class TestModelInspector(unittest.TestCase):
    """Tests for model inspection, metadata extraction, and tracker integration."""

    def test_rejects_unsupported_model_objects(self) -> None:
        with self.assertRaises(ValueError):
            ModelInspector(None)
        with self.assertRaises(TypeError):
            ModelInspector(object())

    def test_parameter_counting_and_layer_identification(self) -> None:
        model = _FakeGPTModel()
        inspector = ModelInspector(model)

        total, trainable, non_trainable, warning = inspector.count_parameters()
        self.assertEqual(total, 150)
        self.assertEqual(trainable, 100)
        self.assertEqual(non_trainable, 50)
        self.assertIsNone(warning)

        self.assertEqual(
            inspector.identify_transformer_layers(),
            ["transformer.h.0", "transformer.h.1"],
        )
        self.assertEqual(inspector.identify_embedding_layers(), ["transformer.wte"])
        self.assertEqual(inspector.identify_output_layers(), ["lm_head"])
        self.assertEqual(inspector.detect_device(), "cpu")

    def test_extract_metadata_for_different_architectures(self) -> None:
        gpt_meta = inspect_model(_FakeGPTModel())
        self.assertEqual(gpt_meta.architecture, "GPT2LMHeadModel")
        self.assertEqual(gpt_meta.hidden_size, 128)
        self.assertEqual(gpt_meta.num_config_layers, 2)
        self.assertEqual(gpt_meta.vocab_size, 1000)

        llama_meta = inspect_model(_FakeLlamaLikeModel())
        self.assertEqual(llama_meta.architecture, "LlamaForCausalLM")
        self.assertEqual(llama_meta.hidden_size, 256)
        self.assertEqual(llama_meta.num_config_layers, 1)
        self.assertEqual(llama_meta.vocab_size, 32000)
        self.assertEqual(llama_meta.device, "cuda:0")
        self.assertEqual(llama_meta.detected_layers, ["model.layers.0"])

    def test_missing_config_and_parameters_handled_gracefully(self) -> None:
        meta = inspect_model(_FakeModelWithoutConfig())
        self.assertEqual(meta.architecture, "_FakeModelWithoutConfig")
        self.assertIsNone(meta.hidden_size)
        self.assertIsNone(meta.vocab_size)
        self.assertEqual(meta.total_parameters, 0)
        self.assertEqual(meta.device, "unknown")
        self.assertTrue(len(meta.warnings) >= 2)
        # Ensure still JSON-serializable.
        self.assertIsInstance(json.loads(meta.to_json()), dict)

    def test_loaded_model_bundle_metadata_does_not_expose_full_host_path(self) -> None:
        model_dir = Path("/home/secret_user/private_models/tiny-llm")
        validation = ModelValidationResult(
            model_dir=model_dir,
            config_path=model_dir / "config.json",
            weight_files=(model_dir / "model.safetensors",),
            preferred_format="safetensors",
            use_safetensors=True,
            total_size_bytes=2048,
        )
        bundle = LoadedModelBundle(
            model=_FakeGPTModel(),
            tokenizer=object(),
            model_dir=model_dir,
            validation=validation,
            used_safetensors=True,
        )

        meta = inspect_model(bundle)
        self.assertEqual(meta.model_name, "tiny-llm")
        self.assertNotIn("secret_user", meta.to_json())
        self.assertEqual(meta.weight_formats, ["safetensors"])
        self.assertTrue(meta.loading_config["offline_only"])
        self.assertTrue(meta.loading_config["used_safetensors"])

    def test_integration_with_activation_tracker(self) -> None:
        model = _FakeGPTModel()
        inspector = ModelInspector(model)
        layers = inspector.identify_transformer_layers()

        tracker = ActivationTracker(model)
        registered = tracker.register_hooks(layers)
        self.assertEqual(registered, layers)

        # Also test helper method create_activation_tracker with selected layers.
        selected_tracker = inspector.create_activation_tracker(["transformer.h.0"])
        self.assertEqual(selected_tracker.get_registered_layers(), ["transformer.h.0"])

        _ = model.h_0(_FakeTensor([2.0, 4.0], shape=(1, 2)))
        self.assertAlmostEqual(
            selected_tracker.get_activations("transformer.h.0")[0]["mean"],
            4.5,
        )
        selected_tracker.remove_hooks()
        tracker.remove_hooks()


if __name__ == "__main__":
    unittest.main()
