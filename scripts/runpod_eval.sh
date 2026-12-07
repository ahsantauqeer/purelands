#!/usr/bin/env bash
# PureLands Phase 5 on a small RunPod GPU: HellaSwag for PureLands and GPT-2 small, plus text samples.
# Started by: python scripts/runpod_auto.py launch  with POD_SCRIPT=runpod_eval.sh. Results -> HF model repo eval/.
set -uo pipefail
cd /workspace/purelands
exec > >(tee -a /workspace/eval.log) 2>&1
CKPT="hf:$(python -c "from huggingface_hub import whoami; print(whoami()['name'])")/purelands-200m-base"
mkdir -p eval

nvidia-smi --query-gpu=name --format=csv,noheader
grep -v '^torch==' requirements.txt > /tmp/req.txt
pip install -q -r /tmp/req.txt transformers
python eval_hellaswag.py --ckpt "$CKPT" --out eval/hellaswag_purelands.json
python eval_hellaswag.py --hf-model gpt2 --out eval/hellaswag_gpt2.json
for p in "The most important thing to understand about the human body is" \
         "In 1905, Albert Einstein" "The best way to learn a new language is" \
         "Photosynthesis is the process by which"; do
  python sample.py --ckpt "$CKPT" --prompt "$p" --max-new-tokens 150 -n 2
done > eval/samples.txt 2>&1

python - <<'EOF' || true
from huggingface_hub import HfApi, whoami
api = HfApi(); repo = f"{whoami()['name']}/purelands-200m-base"
import shutil; shutil.copy("/workspace/eval.log", "eval/eval.log")
api.upload_folder(folder_path="eval", path_in_repo="eval", repo_id=repo, commit_message="HellaSwag + samples")
print("eval results uploaded to", repo)
EOF
runpodctl remove pod "$RUNPOD_POD_ID" || runpodctl stop pod "$RUNPOD_POD_ID" || true
sleep 600
