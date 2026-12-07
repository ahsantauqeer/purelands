#!/usr/bin/env bash
# PureLands: set up a RunPod H100 pod (plan Phase 4).
#
# Before running: the pod must have HF_TOKEN set in its environment variables (RunPod pod settings).
# Get the code onto the pod first (one line, see USER_GUIDE.md Phase 4), then from inside purelands/:
#     bash scripts/runpod_setup.sh
#
# What it does: checks the GPU and torch, installs the pinned packages (keeping the template's
# CUDA torch), installs tmux, downloads the tokenized data from your private HF dataset, runs the tests.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ -z "${HF_TOKEN:-}" ]; then
  echo "ERROR: HF_TOKEN is not set. Add it in the pod's Environment Variables (Edit Pod) and restart the terminal."
  exit 1
fi

echo "== GPU =="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

echo "== Python packages =="
# Keep the template's torch (it matches the pod's CUDA). Install everything else pinned.
grep -v '^torch==' requirements.txt > /tmp/req-notorch.txt
pip install -q -r /tmp/req-notorch.txt
python - <<'EOF'
import torch, sys
v = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
print("torch", torch.__version__, "| CUDA", torch.version.cuda, "| GPU available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    sys.exit("ERROR: torch can't see the GPU")
if v < (2, 5):
    sys.exit("ERROR: torch is older than 2.5. Pick a newer RunPod PyTorch template.")
print("bf16 supported:", torch.cuda.is_bf16_supported())
EOF

echo "== tmux =="
if ! command -v tmux >/dev/null; then
  (apt-get update -qq && apt-get install -y -qq tmux) || echo "WARNING: couldn't install tmux; use nohup instead (see guide)"
fi

mkdir -p data
if [ -n "${KAGGLE_API_TOKEN:-}" ] && [ -n "${KAGGLE_USERNAME:-}" ]; then
  echo "== Data (output of your private Kaggle job purelands-prepare-data) =="
  kaggle kernels output "$KAGGLE_USERNAME/purelands-prepare-data" -p data_dl -o -q --file-pattern '.*\.(bin|json)$'
  find data_dl -name '*.bin' -exec mv -f {} data/ \;
  find data_dl -name 'manifest.json' -exec mv -f {} data/ \;
  rm -rf data_dl
else
  echo "== Data (private HF dataset) =="
  python prepare_data.py --download --out-dir data
fi
python prepare_data.py --verify-only --out-dir data

echo "== Tests =="
python -m pytest -q tests

echo
echo "Setup done. Next: the smoke test (USER_GUIDE.md, Phase 4 step 4)."
