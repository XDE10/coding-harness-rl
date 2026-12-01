<a name="zh-cn"></a>

# Coding Harness RL · 单卡编程智能体强化学习

**简体中文** · [English](#english)

用一张 GPU 训练 Qwen3.5-9B，让它在原版 Pi 和 OpenCode 中读代码、改代码、跑测试。显卡轮流生成轨迹和更新 LoRA，仓库测试提供奖励。用训练时未见过的 mini-swe-agent 检查跨工具迁移。

## 结果

- **Super Adapter。** 分别训练 Pi 和 OpenCode LoRA，再验证两者能否互补。等权拼接在 Pi 的 60 题 SWE 子集上达到 **43.33%**，是该套件中所测 adapter 的最高点估计。
- **Pi Soup。** 合并两次不同随机种子的 Pi LoRA，五套评测均值从基座的 **33.12% 提升到 44.27%**，在 mini-swe-agent 上提升 **10.00 个百分点**。这些是历史点估计，SWE 评测使用轻量 60 题子集。[评测口径与统计证据](docs/REPRODUCIBILITY.md#what-the-historical-v5-results-measure)

## 快速开始

克隆后从仓库根目录运行。完整验证需要 Linux、可用的 bubblewrap、Python 3.11 或更高版本、Git 和 Bash；沙箱不可用时评分会安全失败。

```bash
git clone --depth 1 https://github.com/XDE10/coding-harness-rl.git
cd coding-harness-rl
python -m pip install -e .
bash scripts/verify.sh
```

GPU 实验需要 Linux、可用的 bubblewrap、Node.js 20.6 或更高版本。V5 使用 80–96 GB 显存的 GPU，并要求已委派 cgroup v2 的 CPU、内存、PID、I/O 控制器，以及至少有 16 GiB 可用空间的 tmpfs 工作目录（通常为 `/dev/shm`）。默认使用当前进程的 cgroup；若部署使用独立的委派子树，可在协议 JSON 中设置 `rollout.resource_limits.cgroup_root`。请使用独立的非特权账户运行部署；脚本会在安装 registry 软件包之前拒绝 root 执行。部署脚本会下载基座与推荐 adapter。

复现历史 V5 结果时，需要显式开启旧版评分。仅在信任提交代码时使用以下命令。

```bash
bash scripts/setup_gpu.sh
OCA_ALLOW_LEGACY_GRADING=1 HARNESS=pi bash scripts/run_eval.sh
```

以下命令分别运行 Pi 默认训练和已记录的 seed2 配方。单卡环境下逐条运行。

```bash
OCA_ALLOW_LEGACY_GRADING=1 HARNESS=pi bash scripts/run_train.sh

OCA_ALLOW_LEGACY_GRADING=1 HARNESS=pi STEPS=50 LOSS_MODE=tis_clip LORA_SEED=2027 ROLLOUT_SEED=102 \
  OUT_DIR=./runs/v5_pi_seed2 bash scripts/run_train.sh
```

Adapter 选择与合并、训练记录、断点恢复和官方 SWE-bench 复判见[复现指南](docs/REPRODUCIBILITY.md)。

## 仓库结构

- [`oca/`](oca/) 存放训练、评估、工具适配与评分代码，[`scripts/`](scripts/) 提供安装与运行入口。
- [`protocol/`](protocol/) 存放 V5 配置和冻结清单，[`tasks/`](tasks/)、[`grader/`](grader/) 和 [`data/`](data/) 存放基准题与评分材料。
- [`tests/`](tests/) 存放 CPU 回归测试，[`docs/`](docs/) 存放技术报告和公开实验记录。

[中文技术报告](docs/V5_EXPLAINER_ZH.md) · [English report](docs/V5_REPORT_EN.md) · [权重和评测报告](https://huggingface.co/XDE10/Qwen3.5-9B-Harness-Adapters-v5/tree/e986f449fc8e6545efa87b1ddfb0e4a30851d49e) · [贡献指南](.github/CONTRIBUTING.md)

本项目受 [Hugging Face Harness Adapters](https://huggingface.co/blog/harness-adapters-at-scale) 启发，独立实现单卡训练与评测。项目代码采用 [MIT 协议](LICENSE)。开源评测题保留各自的[原始许可证和来源](data/ood_oss/LICENSES/README.md)。历史 TRL 代码的署名见[第三方署名](#third-party-attribution)。

---

<a name="english"></a>

# Coding Harness RL

[简体中文](#zh-cn) · **English**

[![CI](https://github.com/XDE10/coding-harness-rl/actions/workflows/ci.yml/badge.svg)](https://github.com/XDE10/coding-harness-rl/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![V5 weights](https://img.shields.io/badge/Hugging%20Face-V5%20adapters-yellow)](https://huggingface.co/XDE10/Qwen3.5-9B-Harness-Adapters-v5)

Train Qwen3.5-9B to fix code in unmodified Pi and OpenCode on a single GPU. One GPU alternates between generating rollouts and updating LoRA weights. Repository tests supply the reward. mini-swe-agent provides a check on transfer to a harness the model never trained with.

## Results

- **Super Adapter.** We merged Pi and OpenCode LoRAs to test whether separately learned skills combine. The 0.5/0.5 concatenation reached **43.33%** on the 60-task SWE subset in Pi, the highest result among the tested adapters on that suite.
- **Pi Soup.** Merging LoRAs from two differently seeded Pi runs raised the five-suite mean from **33.12% to 44.27%** over the base model. The same adapter gained **10.00 percentage points** on mini-swe-agent. These are historical point estimates, and the SWE suites use a lightweight 60-task subset. [Evaluation protocol and statistical evidence](docs/REPRODUCIBILITY.md#what-the-historical-v5-results-measure)

## Quick start

Clone and run these commands from the repository root. Full verification needs Linux with working bubblewrap, Python 3.11 or later, Git and Bash; grading fails closed when the sandbox is unavailable.

```bash
git clone --depth 1 https://github.com/XDE10/coding-harness-rl.git
cd coding-harness-rl
python -m pip install -e .
bash scripts/verify.sh
```

For GPU runs, use Linux with working bubblewrap, Node.js 20.6 or later, and an 80–96 GB GPU as used in the V5 experiments. V5 rollouts also require delegated cgroup-v2 CPU, memory, PID, and I/O controllers plus at least 16 GiB free on a tmpfs workdir (normally `/dev/shm`). The default uses the process's current cgroup; a deployment with a separate delegated subtree can set `rollout.resource_limits.cgroup_root` in its protocol JSON. Run setup from a dedicated unprivileged account; the script refuses root execution before installing registry packages. Setup downloads the base weights and recommended adapter.

Reproducing the historical V5 results requires explicitly enabling legacy grading. Use the following commands only with submissions you trust.

```bash
bash scripts/setup_gpu.sh
OCA_ALLOW_LEGACY_GRADING=1 HARNESS=pi bash scripts/run_eval.sh
```

Train V5 on Pi, or reproduce the recorded seed2 settings in a separate run. Run one command at a time on a single GPU.

```bash
OCA_ALLOW_LEGACY_GRADING=1 HARNESS=pi bash scripts/run_train.sh

OCA_ALLOW_LEGACY_GRADING=1 HARNESS=pi STEPS=50 LOSS_MODE=tis_clip LORA_SEED=2027 ROLLOUT_SEED=102 \
  OUT_DIR=./runs/v5_pi_seed2 bash scripts/run_train.sh
```

Use the [reproduction guide](docs/REPRODUCIBILITY.md) for adapter selection and merging, run manifests, checkpoint recovery and official SWE-bench rescoring.

## Repository

- [`oca/`](oca/) contains the Python training, evaluation, harness adapters and graders.
- [`scripts/`](scripts/) contains setup and run entry points.
- [`protocol/`](protocol/) records V5 settings and frozen task lists. [`tasks/`](tasks/), [`grader/`](grader/) and [`data/`](data/) contain benchmark inputs and grading fixtures.
- [`tests/`](tests/) contains CPU regression tests. [`docs/`](docs/) contains technical reports and published evidence.

[Technical report](docs/V5_REPORT_EN.md) · [中文技术报告](docs/V5_EXPLAINER_ZH.md) · [Weights and evaluation reports](https://huggingface.co/XDE10/Qwen3.5-9B-Harness-Adapters-v5/tree/e986f449fc8e6545efa87b1ddfb0e4a30851d49e) · [Contributing](.github/CONTRIBUTING.md)

Coding Harness RL is an independent project inspired by [Hugging Face Harness Adapters](https://huggingface.co/blog/harness-adapters-at-scale). Hugging Face publishes the [TRL/Harbor training example](https://github.com/huggingface/trl/tree/b2686bf5c300756cdf878b84f83a48f794e2fb94/examples/async_grpo_harbor) and the [Super Adapter model card and weights](https://huggingface.co/harness-hub/Qwen3.8-27B-super-adapter). Our implementation and evaluation protocols are described in the technical report. Project code is licensed under the [MIT License](LICENSE).

## Third-party attribution

- The [historical `colab/trl_reward.py`](https://github.com/XDE10/coding-harness-rl/blob/839ae12c539fca93f301066826d4c7416ba1098e/colab/trl_reward.py) adapted `tool_efficiency` from [Hugging Face TRL](https://github.com/huggingface/trl/blob/b2686bf5c300756cdf878b84f83a48f794e2fb94/examples/async_grpo_harbor/async_grpo_harbor.py) to accept the tool budget as an argument. Copyright 2020–2026 The HuggingFace Team. All rights reserved. Licensed under the [Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0).
- The Click, More Itertools, and Packaging benchmark fixtures retain their [upstream licenses and source attributions](data/ood_oss/LICENSES/README.md).
- OpenEnv and Harbor are installed separately. Their implementations and the linked model weights are distributed separately from this repository.
