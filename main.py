"""Minimal application entry point for NeuroFence."""

from config.settings import Settings, get_default_settings


def main() -> int:
    """Initialize NeuroFence configuration and display status."""
    settings: Settings = get_default_settings()
    mode = "Offline-only" if settings.offline_only else "Online-permitted"

    print(f"{settings.app_name} v{settings.version}")
    print("Status: Initialized (foundation ready; scanning modules not yet implemented)")
    print(f"Execution Mode: {mode}")
    print(f"Model Storage Directory: {settings.model_storage_dir}")
    print(f"Max Model File Size: {settings.max_model_size_mb:.2f} MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
