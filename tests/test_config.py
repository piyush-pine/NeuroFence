"""Unit tests for NeuroFence configuration, imports, and entry point."""

import contextlib
import io
from pathlib import Path
import unittest

import analysis
import config
from config.settings import (
    DEFAULT_MAX_MODEL_SIZE_BYTES,
    DEFAULT_MODEL_STORAGE_DIR,
    Settings,
    get_default_settings,
)
import hooks
import main
import sandbox
import ui


class TestPackageImports(unittest.TestCase):
    """Verify all planned NeuroFence packages and modules can be imported."""

    def test_packages_importable(self) -> None:
        self.assertIsNotNone(config)
        self.assertIsNotNone(sandbox)
        self.assertIsNotNone(analysis)
        self.assertIsNotNone(hooks)
        self.assertIsNotNone(ui)
        self.assertIsNotNone(main)


class TestSettingsDefaults(unittest.TestCase):
    """Verify default configuration values and types."""

    def test_default_settings(self) -> None:
        settings = get_default_settings()
        self.assertEqual(settings.app_name, "NeuroFence")
        self.assertTrue(settings.offline_only)
        self.assertIsInstance(settings.model_storage_dir, Path)
        self.assertEqual(settings.model_storage_dir, DEFAULT_MODEL_STORAGE_DIR.resolve())
        self.assertEqual(settings.max_model_size_bytes, DEFAULT_MAX_MODEL_SIZE_BYTES)
        self.assertGreater(settings.max_model_size_bytes, 0)
        self.assertGreater(settings.max_model_size_mb, 0)


class TestSettingsValidation(unittest.TestCase):
    """Verify validation rules for Settings."""

    def test_custom_valid_settings(self) -> None:
        custom_dir = Path("/tmp/neurofence_models")
        settings = Settings(
            model_storage_dir=custom_dir,
            max_model_size_bytes=512 * 1024 * 1024,
            offline_only=True,
        )
        self.assertEqual(settings.model_storage_dir, custom_dir.resolve())
        self.assertEqual(settings.max_model_size_bytes, 512 * 1024 * 1024)
        self.assertAlmostEqual(settings.max_model_size_mb, 512.0)

    def test_string_path_is_converted_to_pathlib_path(self) -> None:
        settings = Settings(model_storage_dir="/tmp/nf_test_models")
        self.assertIsInstance(settings.model_storage_dir, Path)
        self.assertEqual(settings.model_storage_dir, Path("/tmp/nf_test_models").resolve())

    def test_invalid_max_model_size_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            Settings(max_model_size_bytes=0)
        with self.assertRaises(ValueError):
            Settings(max_model_size_bytes=-1024)

    def test_invalid_max_model_size_type_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            Settings(max_model_size_bytes=True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Settings(max_model_size_bytes="1024")  # type: ignore[arg-type]

    def test_invalid_offline_only_type_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            Settings(offline_only="yes")  # type: ignore[arg-type]

    def test_empty_model_storage_dir_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            Settings(model_storage_dir="   ")

    def test_invalid_model_storage_dir_type_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            Settings(model_storage_dir=123)  # type: ignore[arg-type]

    def test_empty_app_name_or_version_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            Settings(app_name="")
        with self.assertRaises(ValueError):
            Settings(version="   ")


class TestMainEntryPoint(unittest.TestCase):
    """Verify the minimal application entry point."""

    def test_main_outputs_status_and_returns_zero(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exit_code = main.main()
        output = buf.getvalue()
        self.assertEqual(exit_code, 0)
        self.assertIn("NeuroFence", output)
        self.assertIn("Initialized", output)


if __name__ == "__main__":
    unittest.main()
