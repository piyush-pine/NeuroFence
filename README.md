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

Run all unit tests (including sandbox and activation tracking tests):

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

Run only the activation tracking tests:

```bash
python3 -m unittest tests.test_activation_tracker tests.test_activation_utils -v
```

## PyTorch Activation Tracking (`hooks/`)

### What PyTorch Forward Hooks Are

PyTorch forward hooks (`module.register_forward_hook(...)`) are callbacks attached to individual `nn.Module` layers. Whenever the model executes a forward pass, PyTorch invokes each registered hook with the layer's inputs and outputs—without modifying model weights or altering layer definitions.

### How NeuroFence Captures Internal Layer Outputs

- `hooks/activation_tracker.py` (`ActivationTracker`) inspects `model.named_modules()` to identify eligible Transformer and neural layers (blocks, attention, MLP, normalization, and linear layers), prevents duplicate hook registration, and records per-layer summaries during inference.
- `hooks/activation_utils.py` extracts the primary activation tensor from tensor, tuple, list, or dictionary layer outputs, detaches tensors from the computation graph (`detach()`), moves them to CPU (`cpu()`) to avoid retaining GPU memory, and computes JSON-serializable summary statistics (`shape`, `numel`, `mean`, `std`, `min`, `max`, `l2_norm`).

### Usage Example

```python
import torch
from hooks import ActivationTracker
from sandbox import load_local_model

bundle = load_local_model("/path/to/local/model")

with ActivationTracker.from_bundle(bundle) as tracker:
    tracker.register_hooks()  # Or pass specific layer names
    inputs = bundle.tokenizer("Hello world", return_tensors="pt")
    with torch.no_grad():
        _ = bundle.model(**inputs)
    summaries = tracker.get_activations()

# Hooks are automatically removed on context exit (or call tracker.remove_hooks())
```

### Current Limitations

- **Telemetry only:** Activation summaries (mean, std, min, max, L2 norm) do not by themselves prove weight poisoning or a backdoor exists; downstream forensic analysis (`analysis/`) is not yet implemented.
- **Summary-first storage:** Full activation tensors are not retained by default to conserve CPU/GPU memory.
- **Layer output formats:** Non-tensor outputs that do not contain a nested tensor are skipped and counted via `get_unsupported_output_counts()`.

