"""Custom exceptions for the NeuroFence local model sandbox."""


class SandboxError(Exception):
    """Base exception for all model sandbox errors."""


class InvalidModelDirectoryError(SandboxError):
    """Raised when a model directory path is invalid, remote, or does not exist."""


class MissingModelFilesError(SandboxError):
    """Raised when required configuration or model weight files are missing."""


class ModelValidationError(SandboxError):
    """Raised when model files fail security, format, or integrity validation."""


class ModelSizeLimitExceededError(SandboxError):
    """Raised when a model directory exceeds the configured size limit."""


class ModelLoadingError(SandboxError):
    """Raised when loading a validated local model or tokenizer fails."""
