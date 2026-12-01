#!/usr/bin/env bash
# One-click single-GPU colocated V5 Agentic RL training (Dr.GRPO + Dual-Ratio TIS-Clip + 248-Module LoRA).
# Usage examples:
#   bash scripts/run_train.sh                                 # Default: Pi harness, 50 steps, seed 2026
#   HARNESS=opencode STEPS=50 LORA_SEED=2026 bash scripts/run_train.sh
#   HARNESS=pi LORA_SEED=2027 ROLLOUT_SEED=102 OUT_DIR=./runs/v5_pi_seed2 bash scripts/run_train.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  PYTHON_BIN="python"
fi

export OCA_HOME="${OCA_HOME:-$HOME/.cache/oca}"
HARNESS="${HARNESS:-pi}"
STEPS="${STEPS:-50}"
LORA_SEED="${LORA_SEED:-2026}"
ROLLOUT_SEED="${ROLLOUT_SEED:-42}"
CONCURRENCY="${CONCURRENCY:-48}"
LOSS_MODE="${LOSS_MODE:-tis_clip}"
ADV_MODE="${ADV_MODE:-dr_grpo}"
OUT_DIR="${OUT_DIR:-${OCA_RUNS_DIR:-$REPO_ROOT/runs}/v5_${HARNESS}_${LOSS_MODE}_s${LORA_SEED}_r${ROLLOUT_SEED}}"
TASK_PROTOCOL=protocol/screen_v5_multifile.json

if ! "$PYTHON_BIN" -m oca.train --mode train --out-dir "$OUT_DIR" --task-ids-file "$TASK_PROTOCOL" --check-task-pool; then
  echo "[run_train] Building SWE-smith-py multi-file training pool (zero overlap with SWE-bench_Verified)..."
  timeout 1800 "$PYTHON_BIN" -u -m oca.benchmarks.swe_smith_train --protocol "$TASK_PROTOCOL"
fi

echo "[run_train] Starting colocated RL: harness=$HARNESS steps=$STEPS lora_seed=$LORA_SEED rollout_seed=$ROLLOUT_SEED out=$OUT_DIR"
"$PYTHON_BIN" -u -m oca.train \
  --config protocol/oca-v5.json \
  --mode train \
  --harness "$HARNESS" \
  --task-ids-file "$TASK_PROTOCOL" \
  --steps "$STEPS" \
  --lora-init-seed "$LORA_SEED" \
  --seed "$ROLLOUT_SEED" \
  --concurrency "$CONCURRENCY" \
  --loss-mode "$LOSS_MODE" \
  --adv-mode "$ADV_MODE" \
  --use-deltanet-lora \
  --dynamic-sampling \
  --curriculum \
  --out-dir "$OUT_DIR"

echo "[run_train] DONE -> $OUT_DIR/checkpoints/step_$(printf '%03d' "$STEPS")"
