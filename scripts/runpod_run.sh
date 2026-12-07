#!/usr/bin/env bash
# PureLands: the whole unattended Phase 4 on the pod. Started by scripts/runpod_auto.py launch.
#   setup -> smoke test -> main run -> upload logs -> the pod deletes itself (so billing stops).
# Needs pod env: HF_TOKEN, KAGGLE_API_TOKEN, KAGGLE_USERNAME, PRICE_PER_HOUR, MAX_POD_USD, TRAIN_BUDGET_USD.
set -uo pipefail
cd /workspace/purelands
POD_T0=$(date +%s)
LOG=/workspace/pod.log
exec > >(tee -a "$LOG") 2>&1

upload_log() {
  python - <<'EOF' || true
from huggingface_hub import HfApi, whoami
api = HfApi(); repo = f"{whoami()['name']}/purelands-200m-base"
api.create_repo(repo, private=True, exist_ok=True)
api.upload_file(path_or_fileobj="/workspace/pod.log", path_in_repo="pod.log", repo_id=repo)
print("pod.log uploaded to", repo)
EOF
}

finish() {
  echo "== $1 =="
  upload_log
  echo "removing this pod so billing stops"
  runpodctl remove pod "$RUNPOD_POD_ID" || runpodctl stop pod "$RUNPOD_POD_ID" || true
  sleep 600   # the local watcher terminates it if self-removal failed
  exit 0
}

echo "== $(date -u) pod $RUNPOD_POD_ID start, \$${PRICE_PER_HOUR}/h =="
bash scripts/runpod_setup.sh || finish "SETUP FAILED"

python train.py --smoke --price-per-hour "$PRICE_PER_HOUR" || finish "SMOKE FAILED"

# Training budget = min(TRAIN_BUDGET_USD, MAX_POD_USD - what setup+smoke already cost - $0.10 for shutdown)
BUDGET=$(python -c "
import time
spent = (time.time() - $POD_T0) / 3600 * $PRICE_PER_HOUR
print(f'{max(0.5, min($TRAIN_BUDGET_USD, $MAX_POD_USD - spent - 0.10)):.2f}')")
echo "== main run: training budget \$$BUDGET, target 3B tokens =="
python train.py --price-per-hour "$PRICE_PER_HOUR" --train-budget-usd "$BUDGET" --max-tokens 3e9 \
  --hard-stop-frac 1.0 --run-name purelands-200m-main
finish "MAIN RUN ENDED (exit $?)"
