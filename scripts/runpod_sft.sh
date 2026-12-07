#!/usr/bin/env bash
# PureLands chat fine-tune on a RunPod GPU: finetune.py -> HellaSwag of the chat model -> upload -> pod removes itself.
# Started by: POD_SCRIPT=runpod_sft.sh python scripts/runpod_auto.py launch
set -uo pipefail
cd /workspace/purelands
exec > >(tee -a /workspace/sft_pod.log) 2>&1
USER_HF=$(python -c "from huggingface_hub import whoami; print(whoami()['name'])")

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
grep -v '^torch==' requirements.txt > /tmp/req.txt
pip install -q -r /tmp/req.txt

python finetune.py --out-dir runs/sft || echo "FINETUNE FAILED"
if [ -f runs/sft/purelands-200m-chat.pt ]; then
  python eval_hellaswag.py --ckpt runs/sft/purelands-200m-chat.pt --out runs/sft/hellaswag_chat.json || true
fi

python - <<'EOF' || true
import shutil
from huggingface_hub import HfApi, whoami
api = HfApi(); repo = f"{whoami()['name']}/purelands-200m-chat"
api.create_repo(repo, private=True, exist_ok=True)
shutil.copy("/workspace/sft_pod.log", "runs/sft/sft_pod.log")
api.upload_folder(folder_path="runs/sft", repo_id=repo, allow_patterns=["*.log", "*.json"],
                  commit_message="logs + HellaSwag")
print("logs uploaded to", repo)
EOF
runpodctl remove pod "$RUNPOD_POD_ID" || runpodctl stop pod "$RUNPOD_POD_ID" || true
sleep 600
