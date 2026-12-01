#!/usr/bin/env bash
# Bootstrap a Linux single-GPU node with working bubblewrap.
# All paths are configurable via env vars (zero hardcoded /content/ assumptions):
#   OCA_HOME        (default: ~/.cache/oca)
#   OCA_MODEL_ID    (default: Qwen/Qwen3.5-9B)
#   OCA_HF_ADAPTERS (default: XDE10/Qwen3.5-9B-Harness-Adapters-v5)
#   DOWNLOAD_ADAPTER=1 to also download the recommended pretrained `soup_v5_pi_qr_svd` adapter from HuggingFace.
# Run this script from a dedicated unprivileged account; registry installs are never allowed as root.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if (( EUID == 0 )); then
  echo "[setup_gpu] Refusing to install registry packages as root; run setup as a dedicated unprivileged user." >&2
  exit 1
fi

if [ "$(uname -s)" != "Linux" ]; then
  echo "[setup_gpu] Linux is required for GPU rollout isolation." >&2
  exit 1
fi
if ! command -v node >/dev/null || ! command -v npm >/dev/null ||
   ! node -e 'const [major, minor] = process.versions.node.split(".").map(Number); process.exit(major > 20 || (major === 20 && minor >= 6) ? 0 : 1)'; then
  echo "[setup_gpu] Node.js >= 20.6 and npm are required for Pi and OpenCode." >&2
  exit 1
fi

PYTHON_BIN="${PYTHON:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  PYTHON_BIN="python"
fi

export OCA_HOME="${OCA_HOME:-$HOME/.cache/oca}"
export OCA_TOOLS_DIR="${OCA_TOOLS_DIR:-$OCA_HOME/tools}"
export OCA_MODEL_ID="${OCA_MODEL_ID:-Qwen/Qwen3.5-9B}"
export OCA_MODEL_PATH="${OCA_MODEL_PATH:-$OCA_HOME/models/qwen35-9b}"
export OCA_HF_ADAPTERS="${OCA_HF_ADAPTERS:-XDE10/Qwen3.5-9B-Harness-Adapters-v5}"
export OCA_ADAPTER_REVISION="${OCA_ADAPTER_REVISION:-e986f449fc8e6545efa87b1ddfb0e4a30851d49e}"
export OCA_ADAPTER_ROOT="$OCA_HOME/adapters/$OCA_ADAPTER_REVISION"
export OCA_MODEL_REVISION="${OCA_MODEL_REVISION:-$("$PYTHON_BIN" -c 'import json; print(json.load(open("protocol/oca-v5.json"))["model"]["revision"])')}"
DOWNLOAD_ADAPTER="${DOWNLOAD_ADAPTER:-1}"

mkdir -p "$OCA_HOME/models" "$OCA_TOOLS_DIR" "$OCA_HOME/adapters"
"$PYTHON_BIN" - <<'PY'
import shutil
import subprocess

if not shutil.which("bwrap") or subprocess.run([
    "bwrap", "--die-with-parent", "--new-session",
    "--unshare-user", "--unshare-pid", "--unshare-ipc", "--unshare-net", "--unshare-uts",
    "--uid", "0", "--gid", "0", "--cap-drop", "ALL",
    "--ro-bind", "/", "/", "--proc", "/proc", "--dev", "/dev", "/bin/true",
], timeout=5).returncode:
    raise SystemExit("Working Linux bubblewrap user, PID, IPC, mount, and network isolation is required")
PY

echo "[setup_gpu] 1/5 Installing package with GPU extras..."
constraints=()
if [ -n "${GPU_CONSTRAINTS:-}" ]; then
  constraints=(-c "$GPU_CONSTRAINTS")
fi
timeout 1800 "$PYTHON_BIN" -m pip install -q ${constraints[@]+"${constraints[@]}"} -e ".[gpu]"

echo "[setup_gpu] 2/5 Installing unmodified coding CLI harnesses into $OCA_TOOLS_DIR..."
timeout 300 npm install -g --prefix "$OCA_TOOLS_DIR/opencode" --no-audit --no-fund @opencode/cli@2.2.7
timeout 300 npm install -g --prefix "$OCA_TOOLS_DIR/pi" --no-audit --no-fund @mariozechner/pi-coding-agent@0.73.1
chmod -R a+rX "$OCA_TOOLS_DIR"
timeout 300 "$PYTHON_BIN" -m pip install -q ${constraints[@]+"${constraints[@]}"} mini-swe-agent==2.0.0
"$PYTHON_BIN" -m pip list --format=freeze > "$OCA_HOME/gpu-constraints.txt"

echo "[setup_gpu] 3/5 Downloading base model ($OCA_MODEL_ID -> $OCA_MODEL_PATH)..."
HF_HUB_ENABLE_HF_TRANSFER=1 timeout 1800 "$PYTHON_BIN" - <<'PY'
import os
from huggingface_hub import snapshot_download
snapshot_download(os.environ["OCA_MODEL_ID"], revision=os.environ["OCA_MODEL_REVISION"],
                  local_dir=os.environ["OCA_MODEL_PATH"], ignore_patterns=["*.msgpack", "*.h5"])
PY

if [ "$DOWNLOAD_ADAPTER" = "1" ]; then
  echo "[setup_gpu] 4/5 Downloading recommended V5 adapter (soup_v5_pi_qr_svd) from $OCA_HF_ADAPTERS..."
  HF_HUB_ENABLE_HF_TRANSFER=1 timeout 900 "$PYTHON_BIN" - <<'PY'
import os
from huggingface_hub import snapshot_download
snapshot_download(os.environ["OCA_HF_ADAPTERS"], revision=os.environ["OCA_ADAPTER_REVISION"],
                  local_dir=os.environ["OCA_ADAPTER_ROOT"], allow_patterns=["adapters/soup_v5_pi_qr_svd/*"])
PY
fi

echo "[setup_gpu] 5/5 Verifying CPU unit tests..."
bash "$REPO_ROOT/scripts/verify.sh"

echo ""
echo "[setup_gpu] READY! Export these if you run commands manually:"
echo "  export OCA_HOME=\"$OCA_HOME\""
echo "  export OCA_MODEL_PATH=\"$OCA_MODEL_PATH\""
echo "  export PATH=\"$OCA_TOOLS_DIR/opencode/bin:$OCA_TOOLS_DIR/pi/bin:\$PATH\""
