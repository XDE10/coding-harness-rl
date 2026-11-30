# Contributing to Coding Harness RL

Open a GitHub issue for public bugs and proposals. Include your OS, Python version, the code revision, and the smallest command that demonstrates the problem. For GPU issues, include the model revision, harness version, GPU and driver. Use the [private reporting process](SECURITY.md) for security concerns.

Clone the repository and run the CPU checks from its root.

```bash
python -m pip install -e .
bash scripts/verify.sh
```

Install CPU PyTorch to include the gradient checks. GitHub CI requires these checks. When changing an experiment protocol, document the task selection, model revision, seeds and scoring changes. Link evidence for changed results. Keep checkpoints, raw trajectory logs and local credentials out of Git.

[English quick start](../README.md#english) · [中文快速开始](../README.md#zh-cn) · [Reproduction and evidence](../docs/REPRODUCIBILITY.md)
