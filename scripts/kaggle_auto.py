#!/usr/bin/env python
"""Drive Kaggle from your PC (Phases 2 and 3), so nobody has to click around in notebooks.

Needs two environment variables (scripts/setup_windows.ps1 sets them):
  KAGGLE_API_TOKEN  your Kaggle API token (Kaggle -> Settings -> API -> Create New Token); never printed
  KAGGLE_USERNAME   your Kaggle username (not secret)

Kaggle notebooks started through the API can't read Kaggle Secrets, so this flow needs no secrets on Kaggle:
  - the code goes up as a private Kaggle dataset   <user>/purelands-code
  - Phase 2 runs as a private CPU script           <user>/purelands-prepare-data  (shards = its output)
  - Phase 3 runs as a private 2x T4 script         <user>/purelands-sweep         (reads Phase 2's output)
  - the RunPod pod later downloads the shards from Phase 2's output with the same Kaggle token

  python scripts/kaggle_auto.py check
  python scripts/kaggle_auto.py push-code
  python scripts/kaggle_auto.py run prepare        |  run sweep
  python scripts/kaggle_auto.py status prepare     |  status sweep
  python scripts/kaggle_auto.py fetch prepare      |  fetch sweep     (small result files only)
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE_FILES = ["config.py", "model.py", "muon.py", "data.py", "prepare_data.py", "train.py", "sample.py",
              "eval_hellaswag.py", "requirements.txt", "scripts/sweep.py"]
KERNELS = {"prepare": "purelands-prepare-data", "sweep": "purelands-sweep"}
CODE_DATASET = "purelands-code"
PIP = '"tiktoken==0.14.0", "datasets==5.2.0", "huggingface_hub==2.6.0"'

COMMON = '''
import glob, os, shutil, subprocess, sys, time
def find_dir(name):
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    if not hits:
        raise SystemExit(f"{name} not found under /kaggle/input")
    return os.path.dirname(hits[0])
CODE = "/tmp/purelands"
shutil.copytree(find_dir("train.py"), CODE, dirs_exist_ok=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", PIP_PKGS], check=True)
os.chdir(CODE)
def run(*args):
    print("+", " ".join(args), flush=True)
    return subprocess.call([sys.executable, *args])
'''.replace("PIP_PKGS", PIP)

PREPARE_SCRIPT = COMMON + '''
rc = run("prepare_data.py", "--out-dir", "/kaggle/working/data")
shutil.copy("/kaggle/working/data/manifest.json", "/kaggle/working/manifest.json")
sys.exit(rc)
'''

SWEEP_SCRIPT = COMMON + '''
DATA = find_dir("purelands_val_000000.bin")
OUT = "/kaggle/working/runs"
print("data:", DATA, flush=True)
# 1) debug run (~10M params, a few minutes). Try torch.compile; fall back to --no-compile on failure.
base = ["train.py", "--preset", "debug", "--data-dir", DATA, "--out-dir", OUT]
no_compile = run(*base, "--run-name", "debug") != 0
if no_compile:
    print("torch.compile failed on this GPU -> using --no-compile", flush=True)
    if run(*base, "--run-name", "debug-nocompile", "--no-compile") != 0:
        raise SystemExit("debug run failed")
# 2) the LR sweep, 2 runs at a time
args = ["sweep.py", "--data-dir", DATA, "--out-dir", OUT, "--max-tokens", "2e8"]
rc = run(*(args + (["--no-compile"] if no_compile else [])))
# keep the output small: logs + summary only
for d in glob.glob(OUT + "/*/checkpoints"):
    shutil.rmtree(d, ignore_errors=True)
sys.exit(rc)
'''


def need_env():
    missing = [v for v in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME") if not os.environ.get(v)]
    if missing:
        sys.exit(f"missing environment variable(s): {', '.join(missing)} - run scripts/setup_windows.ps1")
    return os.environ["KAGGLE_USERNAME"]


def kaggle(*args, check=True, capture=False):
    exe = shutil.which("kaggle") or os.path.join(os.path.dirname(sys.executable), "kaggle")
    r = subprocess.run([exe, *args], text=True, capture_output=capture)
    if check and r.returncode != 0:
        if capture:
            print(r.stdout, r.stderr)
        sys.exit(f"kaggle {args[0]} {args[1] if len(args) > 1 else ''} failed (exit {r.returncode})")
    return r


def check(user):
    r = kaggle("kernels", "list", "--mine", "--page-size", "1", capture=True, check=False)
    if r.returncode != 0:
        print(r.stderr.strip()[-500:])
        sys.exit("Kaggle authentication FAILED - check KAGGLE_API_TOKEN")
    print(f"Kaggle API works for user {user}")


def push_code(user):
    with tempfile.TemporaryDirectory() as d:
        for f in CODE_FILES:
            shutil.copy(os.path.join(ROOT, f), os.path.join(d, os.path.basename(f)))   # flat layout
        meta = {"title": CODE_DATASET, "id": f"{user}/{CODE_DATASET}", "licenses": [{"name": "CC0-1.0"}]}
        json.dump(meta, open(os.path.join(d, "dataset-metadata.json"), "w"))
        exists = kaggle("datasets", "files", f"{user}/{CODE_DATASET}", capture=True, check=False).returncode == 0
        if exists:
            kaggle("datasets", "version", "-p", d, "-m", "update code")
        else:
            kaggle("datasets", "create", "-p", d)       # private by default
    print(f"code dataset ready: https://www.kaggle.com/datasets/{user}/{CODE_DATASET} (private)")


def run_kernel(user, which):
    slug = KERNELS[which]
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, "kernel.py"), "w").write(PREPARE_SCRIPT if which == "prepare" else SWEEP_SCRIPT)
        meta = {"id": f"{user}/{slug}", "title": slug, "code_file": "kernel.py", "language": "python",
                "kernel_type": "script", "is_private": True, "enable_internet": True,
                "enable_gpu": which == "sweep", "dataset_sources": [f"{user}/{CODE_DATASET}"],
                "kernel_sources": [f"{user}/{KERNELS['prepare']}"] if which == "sweep" else [],
                "competition_sources": []}
        json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
        args = ["kernels", "push", "-p", d]
        if which == "sweep":
            args += ["--accelerator", "NvidiaTeslaT4"]      # "GPU T4 x2"
        kaggle(*args)
    print(f"started: https://www.kaggle.com/code/{user}/{slug}")


def status(user, which):
    kaggle("kernels", "status", f"{user}/{KERNELS[which]}")


def fetch(user, which):
    out = os.path.join(ROOT, "runs", f"kaggle_{which}")
    os.makedirs(out, exist_ok=True)
    pattern = r".*(manifest\.json|\.log)$" if which == "prepare" else r".*(\.csv|\.md|\.log|train\.log)$"
    kaggle("kernels", "output", f"{user}/{KERNELS[which]}", "-p", out, "-o", "--file-pattern", pattern)
    print(f"downloaded to {out}")
    for name in ("manifest.json", os.path.join("runs", "sweep_summary.md")):
        p = os.path.join(out, name)
        if os.path.exists(p):
            print(open(p).read())


def wait_for(user, which, poll_s=300):
    """Poll until the job finishes. Returns 'complete', 'error' or 'cancel...'."""
    import time
    while True:
        r = kaggle("kernels", "status", f"{user}/{KERNELS[which]}", capture=True, check=False)
        s = (r.stdout + r.stderr).lower()
        print(time.strftime("%H:%M"), s.strip()[-80:], flush=True)
        for state in ("complete", "error", "cancel"):
            if f"status.{state}" in s or f'"{state}' in s:
                return state
        time.sleep(poll_s)


def chain(user):
    """Wait for the data job, check its manifest, then start the sweep."""
    state = wait_for(user, "prepare")
    if state != "complete":
        sys.exit(f"data job ended with status {state}; not starting the sweep")
    fetch(user, "prepare")
    m = json.load(open(os.path.join(ROOT, "runs", "kaggle_prepare", "manifest.json")))
    if m["train_tokens"] < 3.5e9 or m["val_tokens"] < 10e6 or m["train_shards"] < 35:
        sys.exit(f"data check FAILED: {m}")
    print(f"data check OK: {m['train_shards']} shards, {m['train_tokens']:,} train / {m['val_tokens']:,} val tokens")
    run_kernel(user, "sweep")


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("check", "push-code", "run", "status", "fetch", "chain"):
        sys.exit(__doc__)
    user = need_env()
    cmd = sys.argv[1]
    if cmd == "check":
        check(user)
    elif cmd == "push-code":
        push_code(user)
    elif cmd == "chain":
        chain(user)
    else:
        if len(sys.argv) < 3 or sys.argv[2] not in KERNELS:
            sys.exit(f"usage: kaggle_auto.py {cmd} prepare|sweep")
        {"run": run_kernel, "status": status, "fetch": fetch}[cmd](user, sys.argv[2])


if __name__ == "__main__":
    main()
