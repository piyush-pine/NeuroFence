"""Unit tests for analysis.metadata.ModelMetadata."""

import json
import unittest

from analysis.metadata import ModelMetadata


class TestModelMetadata(unittest.TestCase):
    """Tests for structured, JSON-serializable model metadata."""

    def test_to_dict_and_to_json_roundtrip(self) -> None:
        meta = ModelMetadata(
            model_name="tiny-gpt2",
            architecture="GPT2LMHeadModel",
            total_parameters=1200,
            trainable_parameters=800,
            non_trainable_parameters=400,
            num_detected_layers=2,
            detected_layers=["transformer.h.0", "transformer.h.1"],
            embedding_layers=["transformer.wte"],
            output_layers=["lm_head"],
            hidden_size=64,
            num_config_layers=2,
            vocab_size=50257,
            device="cpu",
            weight_formats=["safetensors"],
            loading_config={"offline_only": True, "used_safetensors": True},
            warnings=[],
        )

        as_dict = meta.to_dict()
        self.assertEqual(as_dict["model_name"], "tiny-gpt2")
        self.assertEqual(as_dict["total_parameters"], 1200)

        decoded = json.loads(meta.to_json())
        self.assertEqual(decoded, as_dict)

    def test_optional_fields_default_gracefully(self) -> None:
        meta = ModelMetadata(
            model_name="GenericModel",
            architecture="GenericModel",
            total_parameters=0,
            trainable_parameters=0,
            non_trainable_parameters=0,
            num_detected_layers=0,
        )
        self.assertIsNone(meta.hidden_size)
        self.assertIsNone(meta.num_config_layers)
        self.assertIsNone(meta.vocab_size)
        self.assertEqual(meta.device, "unknown")
        self.assertEqual(meta.warnings, [])


if __name__ == "__main__":
    unittest.main()
