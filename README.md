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

> **Note:** NeuroFence is currently in its initial foundation stage. Scanning and backdoor detection modules are not yet implemented.

Install dependencies in a local virtual environment:

```bash
pip install -r requirements.txt
```

Run the application entry point:

```bash
python3 main.py
```

Run tests:

```bash
pytest
```

