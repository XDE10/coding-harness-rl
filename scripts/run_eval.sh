#!/usr/bin/env bash
# One-click paired evaluation (Base vs LoRA adapter) with automatic trajectory audit.
# Usage examples:
#   bash scripts/run_eval.sh                                        # Pi on 65-task heldout (4 seeds) with HF soup_v5_pi_qr_svd
#   HARNESS=mini_swe SPLIT=heldout SEEDS="101 102" bash scripts/run_eval.sh
#   HARNESS=pi SPLIT=swe_verified SEEDS="101 102" bash scripts/run_eval.sh
#   LORA_SPEC="my_ckpt=./runs/my_run/checkpoints/step_050" bash scripts/run_eval.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  PYTHON_BIN="python"
fi

export OCA_HOME="${OCA_HOME:-$HOME/.cache/oca}"
HARNESS="${HARNESS:-pi}"
SPLIT="${SPLIT:-heldout}"
case "$SPLIT:$HARNESS" in
  heldout:pi|heldout:opencode) SEEDS="${SEEDS:-101 102 103 104}" ;;
  *) SEEDS="${SEEDS:-101 102}" ;;
esac
CONCURRENCY="${CONCURRENCY:-32}"
VLLM_URL="${VLLM_URL:-http://127.0.0.1:8000}"
OUT_DIR="${OUT_DIR:-${OCA_RUNS_DIR:-$REPO_ROOT/runs}/eval_${SPLIT}_${HARNESS}}"

export OCA_HF_ADAPTERS="${OCA_HF_ADAPTERS:-XDE10/Qwen3.5-9B-Harness-Adapters-v5}"
export OCA_ADAPTER_REVISION="${OCA_ADAPTER_REVISION:-e986f449fc8e6545efa87b1ddfb0e4a30851d49e}"
export OCA_ADAPTER_ROOT="$OCA_HOME/adapters/$OCA_ADAPTER_REVISION"
DEFAULT_ADAPTER="$OCA_ADAPTER_ROOT/adapters/soup_v5_pi_qr_svd"
if [ -z "${LORA_SPEC:-}" ]; then
  if [ ! -f "$DEFAULT_ADAPTER/adapter_config.json" ] || [ ! -f "$DEFAULT_ADAPTER/adapter_model.safetensors" ]; then
    echo "[run_eval] Pretrained soup_v5_pi_qr_svd not found locally; downloading from HuggingFace..."
    timeout 900 "$PYTHON_BIN" - <<'PY'
import os
from huggingface_hub import snapshot_download
snapshot_download(os.environ["OCA_HF_ADAPTERS"], revision=os.environ["OCA_ADAPTER_REVISION"],
                  local_dir=os.environ["OCA_ADAPTER_ROOT"], allow_patterns=["adapters/soup_v5_pi_qr_svd/*"])
PY
  fi
  LORA_SPEC="soup_v5_pi_qr_svd=$DEFAULT_ADAPTER"
fi

if [ "$SPLIT" = "swe_verified" ] && ! "$PYTHON_BIN" -m oca.benchmarks.swe_verified --check; then
  echo "[run_eval] Rebuilding frozen 60-task pure-Python SWE-bench_Verified subset..."
  timeout 1800 "$PYTHON_BIN" -u -m oca.benchmarks.swe_verified --protocol protocol/swe_verified_60.json
fi

echo "[run_eval] Running paired eval: harness=$HARNESS split=$SPLIT seeds=($SEEDS) out=$OUT_DIR"
# shellcheck disable=SC2086
"$PYTHON_BIN" -u -m oca.eval \
  --config protocol/oca-v5.json \
  --harness "$HARNESS" \
  --split "$SPLIT" \
  --seeds $SEEDS \
  --concurrency "$CONCURRENCY" \
  --vllm-url "$VLLM_URL" \
  --out-dir "$OUT_DIR" \
  --lora "$LORA_SPEC"

echo "[run_eval] Running trajectory behavioral & anti-hack audit..."
"$PYTHON_BIN" -u -m oca.audit_trajectories --eval-dir "$OUT_DIR" --out "$OUT_DIR/trajectory_audit.json"
echo "[run_eval] DONE -> $OUT_DIR/eval_report.json"
