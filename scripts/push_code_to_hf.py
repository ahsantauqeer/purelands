#!/usr/bin/env python
"""Upload this project's code to a private Hugging Face repo, <your-hf-user>/purelands-code.

Kaggle notebooks and the RunPod pod download the code from there, so they only ever need HF_TOKEN
(no GitHub token). Run it from the project folder whenever the code changes:

    python scripts/push_code_to_hf.py

The token is read from the HF_TOKEN environment variable by huggingface_hub; it is never printed.
"""
import os
import sys

from huggingface_hub import HfApi, whoami

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ALLOW = ["*.py", "*.md", "*.txt", "*.sh", "*.ipynb", "tests/*.py", "scripts/*", "notebooks/*", ".gitignore"]
IGNORE = ["data/*", "runs/*", "checkpoints/*", ".env*", "*.pt", "*.bin", "**/__pycache__/*", ".venv/*", "venv/*"]


def main():
    if not os.environ.get("HF_TOKEN"):
        sys.exit("HF_TOKEN is not set. See USER_GUIDE.md step 0.2.")
    repo = f"{whoami()['name']}/purelands-code"
    api = HfApi()
    api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(folder_path=ROOT, repo_id=repo, repo_type="model",
                      allow_patterns=ALLOW, ignore_patterns=IGNORE, commit_message="update code")
    print(f"code uploaded to private repo hf:{repo}")
    print(f"  https://huggingface.co/{repo}")


if __name__ == "__main__":
    main()
