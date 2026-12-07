#!/usr/bin/env python
"""Deploy a PureLands chat web app to a Hugging Face Space and wait until it is running.

  python scripts/deploy_space.py                       # in-browser app (web/), free static Space
  python scripts/deploy_space.py --server              # FastAPI server app (space/): Docker Space, needs HF PRO
  python scripts/deploy_space.py --private             # only you can open it
The model repo the app loads (<you>/PureLands-200M-Chat) must be public for a public Space.
"""
import argparse
import os
import shutil
import sys
import tempfile
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHARED = ["model.py", "config.py", "chat_format.py"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="purelands-chat")
    p.add_argument("--private", action="store_true")
    p.add_argument("--server", action="store_true", help="deploy the FastAPI server app (Docker, needs HF PRO)")
    p.add_argument("--wait-min", type=float, default=25)
    args = p.parse_args()

    from huggingface_hub import HfApi, whoami
    api = HfApi()
    user = whoami()["name"]
    repo = f"{user}/{args.name}"
    with tempfile.TemporaryDirectory() as d:
        if args.server:
            shutil.copytree(os.path.join(ROOT, "space"), d, dirs_exist_ok=True)
            for f in SHARED:
                shutil.copy(os.path.join(ROOT, f), os.path.join(d, f))
        else:
            shutil.copytree(os.path.join(ROOT, "web"), d, dirs_exist_ok=True)
        api.create_repo(repo, repo_type="space", space_sdk="docker" if args.server else "static",
                        private=args.private, exist_ok=True)
        api.upload_folder(folder_path=d, repo_id=repo, repo_type="space", commit_message="deploy PureLands chat",
                          ignore_patterns=["__pycache__/*", "*.pyc"])
    print(f"uploaded: https://huggingface.co/spaces/{repo}", flush=True)

    deadline = time.time() + args.wait_min * 60
    last = None
    while time.time() < deadline:
        stage = api.get_space_runtime(repo).stage
        if stage != last:
            print(time.strftime("%H:%M:%S"), "stage:", stage, flush=True)
            last = stage
        if stage == "RUNNING":
            break
        if stage in ("BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR"):
            sys.exit(f"Space failed: {stage} - see the logs on the Space page")
        time.sleep(20)
    else:
        sys.exit("timed out waiting for the Space")

    host = f"{user.lower()}-{args.name.lower()}"
    url = f"https://{host}.hf.space" if args.server else f"https://{host}.static.hf.space"
    check = url + ("/api/health" if args.server else "/index.html")
    for _ in range(30):
        try:
            with urllib.request.urlopen(check, timeout=30) as r:
                body = r.read().decode("utf-8", "replace")
                print("check:", r.status, body[:80] if args.server else f"{len(body)} bytes of HTML")
                break
        except Exception as e:
            print("waiting for the app:", type(e).__name__, flush=True)
            time.sleep(10)
    print("app:", url)


if __name__ == "__main__":
    main()
