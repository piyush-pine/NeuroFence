"""Unit tests for sandbox.model_loader.LocalModelLoader."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from config.settings import Settings
from sandbox.exceptions import InvalidModelDirectoryError, ModelLoadingError
from sandbox.model_loader import (
    LoadedModelBundle,
    LocalModelLoader,
    ModelLoadConfig,
    load_local_model,
)


def _create_valid_model_dir(root: Path, filename: str = "model.safetensors") -> Path:
    model_dir = root / "local-llm"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(
        json.dumps({"model_type": "gpt2", "vocab_size": 128}),
        encoding="utf-8",
    )
    (model_dir / filename).write_bytes(b"safetensors-placeholder")
    return model_dir


class TestLocalModelLoader(unittest.TestCase):
    """Tests for secure local model loading."""

    def test_requires_offline_only_configuration(self) -> None:
        config = ModelLoadConfig(max_model_size_bytes=1024 * 1024, offline_only=False)
        with self.assertRaises(ModelLoadingError):
            LocalModelLoader(config=config)

    def test_from_settings_builds_offline_config(self) -> None:
        settings = Settings(max_model_size_bytes=2048, offline_only=True)
        config = ModelLoadConfig.from_settings(settings)
        self.assertEqual(config.max_model_size_bytes, 2048)
        self.assertTrue(config.offline_only)

    def test_load_rejects_remote_url(self) -> None:
        loader = LocalModelLoader()
        with self.assertRaises(InvalidModelDirectoryError):
            loader.load("https://huggingface.co/meta-llama/Llama-2-7b")

    def test_load_gracefully_handles_missing_ml_dependencies(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = _create_valid_model_dir(Path(tmp))
            loader = LocalModelLoader()

            with patch(
                "sandbox.model_loader._import_ml_dependencies",
                side_effect=ModelLoadingError("PyTorch ('torch') is required."),
            ):
                with self.assertRaises(ModelLoadingError) as ctx:
                    loader.load(model_dir)
                self.assertIn("torch", str(ctx.exception))

    def test_load_enforces_local_files_only_and_no_remote_code(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = _create_valid_model_dir(Path(tmp), "model.safetensors")

            fake_torch = SimpleNamespace(float16="float16_dtype")
            fake_tokenizer = MagicMock(name="tokenizer")
            fake_model = MagicMock(name="model")

            mock_auto_tokenizer = MagicMock()
            mock_auto_tokenizer.from_pretrained.return_value = fake_tokenizer
            mock_auto_model = MagicMock()
            mock_auto_model.from_pretrained.return_value = fake_model

            config = ModelLoadConfig(
                max_model_size_bytes=1024 * 1024,
                offline_only=True,
                torch_dtype="float16",
            )

            with patch(
                "sandbox.model_loader._import_ml_dependencies",
                return_value=(fake_torch, mock_auto_model, mock_auto_tokenizer),
            ):
                bundle = load_local_model(model_dir, config=config)

            self.assertIsInstance(bundle, LoadedModelBundle)
            self.assertEqual(bundle.status, "loaded")
            self.assertTrue(bundle.used_safetensors)
            self.assertIs(bundle.model, fake_model)
            self.assertIs(bundle.tokenizer, fake_tokenizer)
            fake_model.eval.assert_called_once()

            mock_auto_tokenizer.from_pretrained.assert_called_once_with(
                str(model_dir.resolve()),
                local_files_only=True,
                trust_remote_code=False,
            )
            mock_auto_model.from_pretrained.assert_called_once_with(
                str(model_dir.resolve()),
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
                low_cpu_mem_usage=True,
                torch_dtype="float16_dtype",
            )

    def test_load_wraps_transformers_failure_in_model_loading_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = _create_valid_model_dir(Path(tmp))
            fake_torch = SimpleNamespace()
            mock_auto_tokenizer = MagicMock()
            mock_auto_tokenizer.from_pretrained.side_effect = OSError("corrupt tokenizer")
            mock_auto_model = MagicMock()

            loader = LocalModelLoader()
            with patch(
                "sandbox.model_loader._import_ml_dependencies",
                return_value=(fake_torch, mock_auto_model, mock_auto_tokenizer),
            ):
                with self.assertRaises(ModelLoadingError) as ctx:
                    loader.load(model_dir)
                self.assertIn("Failed to load local model", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
