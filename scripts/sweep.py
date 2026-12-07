#!/usr/bin/env python
"""Phase 3 learning-rate sweep on the ~73M proxy model, using both Kaggle T4s at once.

  Stage 1: Muon LR in {0.01, 0.02, 0.04}, AdamW LR 3e-3
  Stage 2: AdamW LR in {1e-3, 6e-3} at the best Muon LR from stage 1
Each run sees the same data in the same order (same seed). Winner = lowest final val loss.

  python scripts/sweep.py                       # full sweep (~6-7 hours on 2x T4)
  python scripts/sweep.py --max-tokens 2e7      # quick dry run of the machinery
Results: runs/sweep_summary.md (+ each run's runs/<name>/log.csv)
"""
import argparse
import csv
import os
import queue
import subprocess
import sys
import threading

_HERE = os.path.dirname(os.path.abspath(__file__))
# train.py lives one folder up in the repo, or next to this file in the flat Kaggle code dataset
ROOT = os.path.dirname(_HERE) if os.path.exists(os.path.join(os.path.dirname(_HERE), "train.py")) else _HERE


def final_val_loss(run_dir):
    path = os.path.join(run_dir, "log.csv")
    if not os.path.exists(path):
        return None
    vals = [float(r["val_loss"]) for r in csv.DictReader(open(path)) if r.get("val_loss")]
    return vals[-1] if vals else None


def had_rollbacks(run_dir):
    path = os.path.join(run_dir, "log.csv")
    return os.path.exists(path) and any((r.get("event") or "").startswith("rollback")
                                        for r in csv.DictReader(open(path)))


def run_stage(jobs, gpus, args):
    """jobs: list of (name, muon_lr, adam_lr). Runs them across the GPUs, one job per GPU at a time."""
    q = queue.Queue()
    for j in jobs:
        q.put(j)

    def worker(gpu):
        while True:
            try:
                name, mlr, alr = q.get_nowait()
            except queue.Empty:
                return
            run_dir = os.path.join(args.out_dir, name)
            if final_val_loss(run_dir) is not None and os.path.exists(os.path.join(run_dir, "DONE")):
                print(f"[gpu {gpu}] {name}: already done, skipping", flush=True)
                continue
            cmd = [sys.executable, os.path.join(ROOT, "train.py"), "--preset", "proxy",
                   "--muon-lr", str(mlr), "--adam-lr", str(alr), "--max-tokens", str(int(args.max_tokens)),
                   "--run-name", name, "--data-dir", args.data_dir, "--out-dir", args.out_dir,
                   "--no-upload", "--seed", "1337"]
            if args.no_compile:
                cmd.append("--no-compile")
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
            print(f"[gpu {gpu}] starting {name}: Muon LR {mlr}, AdamW LR {alr}", flush=True)
            os.makedirs(run_dir, exist_ok=True)
            with open(os.path.join(run_dir, "stdout.txt"), "w") as out:
                rc = subprocess.call(cmd, env=env, stdout=out, stderr=subprocess.STDOUT, cwd=ROOT)
            if rc == 0:
                open(os.path.join(run_dir, "DONE"), "w").close()
            print(f"[gpu {gpu}] finished {name}: exit {rc}, final val loss {final_val_loss(run_dir)}", flush=True)

    threads = [threading.Thread(target=worker, args=(g,)) for g in gpus]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--max-tokens", type=float, default=250e6)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out-dir", default="runs")
    p.add_argument("--gpus", default="0,1")
    p.add_argument("--no-compile", action="store_true")
    args = p.parse_args()
    gpus = [int(g) for g in args.gpus.split(",")]

    def tag(x):
        return f"{x:g}".replace(".", "p")

    stage1 = [(f"sweep_muon{tag(m)}_adam3e-3", m, 3e-3) for m in (0.01, 0.02, 0.04)]
    run_stage(stage1, gpus, args)
    res1 = {n: final_val_loss(os.path.join(args.out_dir, n)) for n, _, _ in stage1}
    done1 = [(n, m) for n, m, _ in stage1 if res1[n] is not None]
    if not done1:
        sys.exit("stage 1 produced no results; check runs/*/stdout.txt")
    best_muon = min(done1, key=lambda x: res1[x[0]])[1]
    print(f"best Muon LR: {best_muon}", flush=True)

    stage2 = [(f"sweep_muon{tag(best_muon)}_adam{a:g}", best_muon, a) for a in (1e-3, 6e-3)]
    run_stage(stage2, gpus, args)

    rows = []
    for n, m, a in stage1 + stage2:
        d = os.path.join(args.out_dir, n)
        rows.append((n, m, a, final_val_loss(d), had_rollbacks(d)))
    ok = [r for r in rows if r[3] is not None]
    best = min(ok, key=lambda r: r[3])
    lines = ["# PureLands LR sweep (proxy model, 8 layers x 640)", "",
             f"Tokens per run: {args.max_tokens / 1e6:.0f}M", "",
             "| run | Muon LR | AdamW LR | final val loss | rollbacks? |", "|---|---|---|---|---|"]
    for n, m, a, v, rb in rows:
        lines.append(f"| {n} | {m} | {a} | {v if v is None else f'{v:.4f}'} | {'yes' if rb else 'no'} |")
    lines += ["", f"**Best: Muon LR {best[1]}, AdamW LR {best[2]} (val loss {best[3]:.4f})**"]
    text = "\n".join(lines)
    with open(os.path.join(args.out_dir, "sweep_summary.md"), "w") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
