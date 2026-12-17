# NeuroFence

**NeuroFence** is an offline AI security and model forensics tool designed to inspect locally downloaded Large Language Models (LLMs) for potential weight poisoning and hidden backdoors by monitoring neural network activations.

## Problem Statement

As open-weight LLMs are increasingly shared and deployed locally, model supply-chain security becomes critical. Malicious actors can embed **weight poisoning** or **neural backdoors (trojans)** into fine-tuned or redistributed model weights. A poisoned model behaves normally on standard benchmarks and benign prompts, making detection difficult through conventional evaluation alone, but exhibits targeted malicious or anomalous behavior when a specific trigger is present.

NeuroFence aims to detect these hidden anomalies by loading models in a controlled local environment, attaching activation hooks to inspect internal layer behavior, and analyzing activation patterns for signs of backdoor triggers.

## Offline-First Design

NeuroFence is built strictly for **offline, local execution**:
- No cloud APIs, external telemetry, or remote inference calls.
- No web servers or web dashboards.
- All model inspection, activation monitoring, and forensic analysis run locally on your machine.

## Planned Architecture & Modules

- `config/` — Application configuration, model storage paths, maximum model file size limits, and offline-only enforcement (`settings.py`).
- `sandbox/` — Isolated local model loading and controlled execution environment for untrusted weights.
- `hooks/` — PyTorch forward and activation hooks to capture intermediate neural network activations during inspection.
- `analysis/` — Forensic analysis routines for detecting anomalous activation patterns and potential weight poisoning.
- `ui/` — Local desktop interface (PyQt6) for configuring scans and viewing forensic results.
- `tests/` — Automated unit and integration tests.

## Getting Started

> **Note:** NeuroFence is currently in active development. The secure local model sandbox is implemented; activation hooks, backdoor detection algorithms, and the desktop UI are planned for upcoming milestones.

Install dependencies in a local virtual environment:

```bash
pip install -r requirements.txt
```

Run the application entry point:

```bash
python3 main.py
```

## Secure Local Model Sandbox

The `sandbox/` package provides validated, offline-only local model loading:

- `sandbox/exceptions.py` — Structured exceptions (`InvalidModelDirectoryError`, `MissingModelFilesError`, `ModelValidationError`, `ModelSizeLimitExceededError`, `ModelLoadingError`).
- `sandbox/validator.py` — `ModelValidator` checks directory existence, `config.json` integrity, supported weight formats, suspicious/executable files, symlinks, and configurable size limits before loading.
- `sandbox/model_loader.py` — `LocalModelLoader` and `load_local_model()` load validated models and tokenizers using HuggingFace `transformers` and PyTorch (`LoadedModelBundle`).

### Supported Local Model Formats

- **Preferred:** `.safetensors` (prioritized when present for safer tensor deserialization).
- **Secondary fallback:** `.bin`, `.pt`, `.pth` (used only when `.safetensors` files are absent, with a validation warning).
- **Rejected:** Unsupported weight formats (`.gguf`, `.onnx`, `.ckpt`, `.h5`, `.pb`, `.tflite`, `.mlmodel`) and suspicious/executable files (`.py`, `.pyc`, `.pkl`, `.pickle`, `.so`, `.dll`, `.sh`, `.exe`, etc.).

### Security Restrictions

- **Offline-only:** `local_files_only=True` is enforced and remote URLs (`http://`, `https://`, `hf://`, etc.) are rejected.
- **No remote code execution:** `trust_remote_code=False` is enforced and `.py` files inside model directories are rejected.
- **Size limits:** Model directories exceeding `Settings.max_model_size_bytes` (default: 10 GiB) are blocked before loading.
- **Important limitation:** Application-level validation in `sandbox/` is **not** equivalent to OS-level sandbox isolation (such as containers, VMs, or seccomp).

### Configuring a Local Model Directory

Configure the local model storage directory and size limit via `config.settings.Settings`:

```python
from pathlib import Path
from config.settings import Settings
from sandbox import ModelLoadConfig, LocalModelLoader

settings = Settings(
    model_storage_dir=Path("/path/to/local/models"),
    max_model_size_bytes=5 * 1024 * 1024 * 1024,  # 5 GiB
    offline_only=True,
)
loader = LocalModelLoader(ModelLoadConfig.from_settings(settings))
bundle = loader.load(settings.model_storage_dir / "my-local-model")
```

## Running Tests

Run all unit tests (including sandbox validator and loader tests):

```bash
python3 -m unittest discover -s tests -v
```

Or with `pytest` (if installed):

```bash
pytest
```

Run only the sandbox tests:

```bash
python3 -m unittest tests.test_model_validator tests.test_model_loader -v
```

