"""Unit tests for sandbox.validator.ModelValidator."""

import json
from pathlib import Path
import tempfile
import unittest

from sandbox.exceptions import (
    InvalidModelDirectoryError,
    MissingModelFilesError,
    ModelSizeLimitExceededError,
    ModelValidationError,
)
from sandbox.validator import ModelValidator


def _create_valid_model_dir(
    root: Path,
    weight_filename: str = "model.safetensors",
    weight_bytes: bytes = b"dummy-weights",
) -> Path:
    model_dir = root / "test-model"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(
        json.dumps({"model_type": "gpt2", "hidden_size": 64}),
        encoding="utf-8",
    )
    (model_dir / weight_filename).write_bytes(weight_bytes)
    return model_dir


class TestModelValidator(unittest.TestCase):
    """Tests for local model directory validation."""

    def test_valid_safetensors_model_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = _create_valid_model_dir(Path(tmp), "model.safetensors")
            validator = ModelValidator(max_model_size_bytes=1024 * 1024)

            result = validator.validate(model_dir)

            self.assertEqual(result.model_dir, model_dir.resolve())
            self.assertEqual(result.preferred_format, "safetensors")
            self.assertTrue(result.use_safetensors)
            self.assertEqual(len(result.weight_files), 1)
            self.assertEqual(result.weight_files[0].name, "model.safetensors")
            self.assertEqual(result.warnings, ())

    def test_prefers_safetensors_when_both_formats_present(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = _create_valid_model_dir(Path(tmp), "model.safetensors")
            (model_dir / "pytorch_model.bin").write_bytes(b"fallback-bin")
            validator = ModelValidator()

            result = validator.validate(model_dir)

            self.assertEqual(result.preferred_format, "safetensors")
            self.assertTrue(result.use_safetensors)
            self.assertEqual([p.name for p in result.weight_files], ["model.safetensors"])

    def test_pytorch_bin_fallback_emits_warning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = _create_valid_model_dir(Path(tmp), "pytorch_model.bin")
            validator = ModelValidator()

            result = validator.validate(model_dir)

            self.assertEqual(result.preferred_format, "pytorch")
            self.assertFalse(result.use_safetensors)
            self.assertTrue(len(result.warnings) >= 1)

    def test_missing_model_directory_raises_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing_dir = Path(tmp) / "does-not-exist"
            validator = ModelValidator()

            with self.assertRaises(InvalidModelDirectoryError):
                validator.validate(missing_dir)

    def test_invalid_model_path_inputs_raise_error(self) -> None:
        validator = ModelValidator()

        for bad_input in ("", "   ", "https://huggingface.co/gpt2", "hf://org/model"):
            with self.assertRaises(InvalidModelDirectoryError):
                validator.validate(bad_input)

        with self.assertRaises(InvalidModelDirectoryError):
            validator.validate(123)  # type: ignore[arg-type]

    def test_file_instead_of_directory_raises_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            file_path = Path(tmp) / "not_a_dir.txt"
            file_path.write_text("hello", encoding="utf-8")
            validator = ModelValidator()

            with self.assertRaises(InvalidModelDirectoryError):
                validator.validate(file_path)

    def test_missing_config_file_raises_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "no-config"
            model_dir.mkdir()
            (model_dir / "model.safetensors").write_bytes(b"weights")
            validator = ModelValidator()

            with self.assertRaises(MissingModelFilesError):
                validator.validate(model_dir)

    def test_invalid_json_config_raises_validation_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "bad-config"
            model_dir.mkdir()
            (model_dir / "config.json").write_text("{not-json", encoding="utf-8")
            (model_dir / "model.safetensors").write_bytes(b"weights")
            validator = ModelValidator()

            with self.assertRaises(ModelValidationError):
                validator.validate(model_dir)

    def test_missing_weights_raises_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "no-weights"
            model_dir.mkdir()
            (model_dir / "config.json").write_text('{"model_type": "gpt2"}', encoding="utf-8")
            validator = ModelValidator()

            with self.assertRaises(MissingModelFilesError):
                validator.validate(model_dir)

    def test_unsupported_model_format_raises_validation_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = _create_valid_model_dir(Path(tmp), "model.gguf")
            validator = ModelValidator()

            with self.assertRaises(ModelValidationError):
                validator.validate(model_dir)

    def test_suspicious_python_or_pickle_file_raises_validation_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = _create_valid_model_dir(Path(tmp), "model.safetensors")
            (model_dir / "modeling_custom.py").write_text("print('evil')", encoding="utf-8")
            validator = ModelValidator()

            with self.assertRaises(ModelValidationError):
                validator.validate(model_dir)

    def test_model_size_limit_exceeded_raises_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = _create_valid_model_dir(
                Path(tmp), "model.safetensors", weight_bytes=b"x" * 2048
            )
            validator = ModelValidator(max_model_size_bytes=512)

            with self.assertRaises(ModelSizeLimitExceededError):
                validator.validate(model_dir)


if __name__ == "__main__":
    unittest.main()
