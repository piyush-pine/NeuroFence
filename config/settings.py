"""Application configuration and validation for NeuroFence."""

from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_STORAGE_DIR = DEFAULT_PROJECT_ROOT / "models"
DEFAULT_MAX_MODEL_SIZE_BYTES = 10 * 1024 * 1024 * 1024  # 10 GiB


@dataclass
class Settings:
    """Configuration settings for offline NeuroFence execution.

    Attributes:
        app_name: Display name of the application.
        version: Current application version string.
        model_storage_dir: Local directory where downloaded models are stored.
        max_model_size_bytes: Maximum allowed model file size in bytes.
        offline_only: Whether network-disabled offline-only mode is enforced.
    """

    app_name: str = "NeuroFence"
    version: str = "0.1.0"
    model_storage_dir: Path = field(default_factory=lambda: DEFAULT_MODEL_STORAGE_DIR)
    max_model_size_bytes: int = DEFAULT_MAX_MODEL_SIZE_BYTES
    offline_only: bool = True

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate configuration values and normalize filesystem paths."""
        if not isinstance(self.app_name, str) or not self.app_name.strip():
            raise ValueError("app_name must be a non-empty string.")

        if not isinstance(self.version, str) or not self.version.strip():
            raise ValueError("version must be a non-empty string.")

        if isinstance(self.model_storage_dir, str):
            if not self.model_storage_dir.strip():
                raise ValueError("model_storage_dir must not be empty.")
            self.model_storage_dir = Path(self.model_storage_dir)
        elif isinstance(self.model_storage_dir, Path):
            if not str(self.model_storage_dir).strip():
                raise ValueError("model_storage_dir must not be empty.")
        else:
            raise TypeError("model_storage_dir must be a pathlib.Path or str.")

        self.model_storage_dir = self.model_storage_dir.expanduser().resolve()

        if isinstance(self.max_model_size_bytes, bool) or not isinstance(
            self.max_model_size_bytes, int
        ):
            raise TypeError("max_model_size_bytes must be an integer.")
        if self.max_model_size_bytes <= 0:
            raise ValueError("max_model_size_bytes must be greater than zero.")

        if not isinstance(self.offline_only, bool):
            raise TypeError("offline_only must be a boolean.")

    @property
    def max_model_size_mb(self) -> float:
        """Return the maximum model file size in mebibytes (MiB)."""
        return self.max_model_size_bytes / (1024 * 1024)


def get_default_settings() -> Settings:
    """Return a validated Settings instance with default values."""
    return Settings()
