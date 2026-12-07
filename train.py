#!/usr/bin/env python
"""PureLands training script (plan Section 3).

Examples
  Local CPU sanity check (needs data/):  python train.py --preset debug --no-compile --max-tokens 2e6
  Kaggle debug run:                      python train.py --preset debug
  Kaggle LR sweep run:                   python train.py --preset proxy --muon-lr 0.04
  RunPod smoke test:                     python train.py --smoke --price-per-hour 2.69
  RunPod main run (inside tmux):         python train.py --price-per-hour 2.69 --train-budget-usd 7.5
  Resume:                                python train.py --resume runs/<run>/checkpoints/<file>.pt
                                         python train.py --resume hf:<user>/purelands-200m-base
  Finish early from a checkpoint:        python train.py --resume hf:<user>/purelands-200m-base --decay-now 300

Main pieces (in reading order)
  lr_multiplier()          warmup-stable-decay schedule
  budget helpers           how many tokens $7.50 buys at the measured speed
  HFUploader               background checkpoint uploads to a private HF repo
  Trainer.train_step()     one optimizer step = grad_accum micro-batches
  Trainer._loop()          logging, eval, budget checks, checkpoints, loss-spike watchdog
"""
import argparse
import copy
import csv
import math
import os
import queue
import random
import sys
import threading
import time
import warnings
from dataclasses import asdict, fields
from datetime import datetime, timedelta

import numpy as np
import torch

from config import ModelConfig, TrainConfig, model_config, train_config
from data import ShardedLoader, list_shards
from model import GPT, generate, EOT_TOKEN
from muon import Muon

PEAK_FLOPS = [("H100", 989e12), ("H200", 989e12), ("A100", 312e12), ("L40S", 362e12),
              ("L4", 121e12), ("A10", 125e12), ("V100", 125e12), ("T4", 65e12), ("P100", 18.7e12)]


# ---------------------------------------------------------------------------
# Learning-rate schedule: warmup -> stable -> decay (plan 3.3)
# ---------------------------------------------------------------------------
def lr_multiplier(step, warmup_steps, total_steps=None, decay_start=None):
    """Multiplier applied to every group's base LR.
    0..warmup: linear ramp up. Then 1.0 until decay_start. Then linear down to 0 at total_steps.
    Before the budget controller has picked total_steps, it is just warmup + stable."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    if total_steps is None or decay_start is None or step < decay_start:
        return 1.0
    return max(0.0, (total_steps - step) / max(1, total_steps - decay_start))


# ---------------------------------------------------------------------------
# Budget controller math (plan 3.4)
# ---------------------------------------------------------------------------
def tokens_for_budget(budget_usd, price_per_hour, tokens_per_sec, safety=0.97):
    """The plan's formula: T = (budget / price) * 3600 * tokens_per_sec * safety."""
    return budget_usd / price_per_hour * 3600 * tokens_per_sec * safety


def steps_for_budget(step, elapsed_s, tokens_per_sec, batch_tokens, budget_usd, price_per_hour, safety=0.97):
    """Same formula, but counting the seconds already spent (startup, compile) against the budget."""
    remaining_s = budget_usd / price_per_hour * 3600 * safety - elapsed_s
    return step + max(0, int(remaining_s * tokens_per_sec // batch_tokens))


def shrink_total_steps(step, total_steps, elapsed_s, sec_per_step, budget_usd, price_per_hour, safety=0.97):
    """Re-projection: if finishing would go over budget, return a smaller total. Never grows."""
    limit_s = budget_usd / price_per_hour * 3600 * safety
    if elapsed_s + (total_steps - step) * sec_per_step <= limit_s:
        return total_steps
    return min(total_steps, step + max(0, int((limit_s - elapsed_s) / sec_per_step)))


# ---------------------------------------------------------------------------
# Hugging Face checkpoint upload (background thread)
# ---------------------------------------------------------------------------
def hf_username():
    from huggingface_hub import whoami
    return whoami()["name"]


class HFUploader:
    """Uploads checkpoints to a private HF model repo without pausing training.
    The token is read by huggingface_hub from the HF_TOKEN environment variable; we never touch it."""

    def __init__(self, repo_id, keep, log):
        from huggingface_hub import HfApi
        self.api, self.repo_id, self.keep, self.log = HfApi(), repo_id, keep, log
        self.api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)
        self.q = queue.Queue()
        self.busy = set()
        self.failures = 0
        threading.Thread(target=self._worker, daemon=True).start()

    def submit(self, local_path, path_in_repo, update_latest=True):
        self.busy.add(os.path.abspath(local_path))
        self.q.put((local_path, path_in_repo, update_latest))

    def wait(self):
        self.q.join()

    def _worker(self):
        while True:
            local_path, path_in_repo, update_latest = self.q.get()
            try:
                t0 = time.time()
                self.api.upload_file(path_or_fileobj=local_path, path_in_repo=path_in_repo,
                                     repo_id=self.repo_id, repo_type="model")
                if update_latest:
                    self.api.upload_file(path_or_fileobj=path_in_repo.encode(), path_in_repo="latest.txt",
                                         repo_id=self.repo_id, repo_type="model")
                folder = os.path.dirname(local_path)
                for extra in ("log.csv", "train.log"):      # loss curve + log survive the pod
                    p = os.path.join(os.path.dirname(folder), extra)
                    if os.path.exists(p):
                        self.api.upload_file(path_or_fileobj=p,
                                             path_in_repo=f"{os.path.dirname(path_in_repo)}/{extra}",
                                             repo_id=self.repo_id, repo_type="model")
                self._prune(os.path.dirname(path_in_repo))
                self.log(f"[upload] {path_in_repo} -> hf:{self.repo_id} ({time.time() - t0:.0f}s)")
            except Exception as e:      # never crash training because of an upload
                self.failures += 1
                self.log(f"[upload] FAILED for {path_in_repo}: {type(e).__name__}: {e}")
            finally:
                self.busy.discard(os.path.abspath(local_path))
                self.q.task_done()

    def _prune(self, folder):
        files = sorted(f for f in self.api.list_repo_files(self.repo_id, repo_type="model")
                       if f.startswith(folder + "/") and f.endswith(".pt"))
        for f in files[:-self.keep]:
            self.api.delete_file(f, repo_id=self.repo_id, repo_type="model")


def resolve_checkpoint(src):
    """Local .pt file, a local folder (newest .pt inside), or hf:<user>/<repo>[:<path in repo>]."""
    if os.path.isfile(src):
        return src
    if os.path.isdir(src):
        pts = sorted(f for f in os.listdir(src) if f.endswith(".pt"))
        if not pts:
            raise FileNotFoundError(f"no .pt files in {src}")
        return os.path.join(src, pts[-1])
    from huggingface_hub import hf_hub_download
    spec = src[3:] if src.startswith("hf:") else src
    repo, _, path_in_repo = spec.partition(":")
    if not path_in_repo:
        with open(hf_hub_download(repo, "latest.txt", repo_type="model")) as f:
            path_in_repo = f.read().strip()
    print(f"downloading {path_in_repo} from hf:{repo} ...", flush=True)
    return hf_hub_download(repo, path_in_repo, repo_type="model")


def load_checkpoint_file(path):
    # weights_only=False because the checkpoint also holds RNG states; only load files you made.
    return torch.load(path, map_location="cpu", weights_only=False)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def to_cpu(obj):
    """Deep-copy a (nested) state dict to CPU memory."""
    if torch.is_tensor(obj):
        return obj.detach().to("cpu", copy=True)
    if isinstance(obj, dict):
        return {k: to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(to_cpu(v) for v in obj)
    return copy.deepcopy(obj)


def pick_amp_dtype(device):
    if device.type != "cuda":
        return None                                       # CPU: plain fp32
    major, _ = torch.cuda.get_device_capability(device)
    return torch.bfloat16 if major >= 8 else torch.float16  # T4/P100 have no bf16 -> fp16 + GradScaler


def peak_flops(device):
    if device.type != "cuda":
        return None
    name = torch.cuda.get_device_name(device)
    for key, val in PEAK_FLOPS:
        if key in name:
            return val
    return None


def find_micro_batch(model, seq_len, batch_tokens, device, amp_dtype, log):
    """Largest power-of-two micro-batch whose forward+backward fits with ~15% headroom
    (headroom for optimizer state, which isn't allocated yet)."""
    total_mem = torch.cuda.get_device_properties(device).total_memory
    for mb in (128, 64, 32, 16, 8, 4, 2, 1):
        if batch_tokens % (mb * seq_len):
            continue
        ok = False
        try:
            torch.cuda.reset_peak_memory_stats(device)
            x = torch.randint(0, 50257 if model.cfg.vocab_size > 50257 else model.cfg.vocab_size,
                              (mb, seq_len), device=device)
            with torch.autocast("cuda", dtype=amp_dtype):
                _, loss = model(x, x)
            loss.backward()
            peak = torch.cuda.max_memory_allocated(device)
            ok = peak < 0.85 * total_mem
            log(f"[micro-batch] {mb:>3}: peak {peak / 2**30:.1f} GiB of {total_mem / 2**30:.0f} GiB "
                f"-> {'fits' if ok else 'too big'}")
        except torch.OutOfMemoryError:
            log(f"[micro-batch] {mb:>3}: out of memory")
        finally:
            model.zero_grad(set_to_none=True)
            loss = x = None
            torch.cuda.empty_cache()
        if ok:
            return mb
    raise RuntimeError("even micro-batch 1 does not fit in GPU memory")


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------
class Trainer:
    def __init__(self, tcfg: TrainConfig, mcfg: ModelConfig, device=None, quiet=False):
        self.t, self.m = tcfg, mcfg
        self.quiet = quiet
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.is_cuda = self.device.type == "cuda"
        random.seed(tcfg.seed); np.random.seed(tcfg.seed); torch.manual_seed(tcfg.seed)
        if self.is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        self.amp_dtype = pick_amp_dtype(self.device)

        self.run_name = tcfg.run_name or f"purelands-{tcfg.preset}-{datetime.now():%Y%m%d-%H%M%S}"
        self.run_dir = os.path.join(tcfg.out_dir, self.run_name)
        self.ckpt_dir = os.path.join(self.run_dir, "checkpoints")
        os.makedirs(self.ckpt_dir, exist_ok=True)
        self._logfile = open(os.path.join(self.run_dir, "train.log"), "a", encoding="utf-8")

        # --- model ---
        self.raw_model = GPT(mcfg).to(self.device)
        self.n_params = self.raw_model.num_params()
        self.seq_len = mcfg.block_size
        if tcfg.batch_tokens % self.seq_len:
            raise ValueError("batch_tokens must be a multiple of the context length")
        if tcfg.micro_batch:
            mb = tcfg.micro_batch
        elif self.is_cuda:
            mb = find_micro_batch(self.raw_model, self.seq_len, tcfg.batch_tokens, self.device,
                                  self.amp_dtype, self.log)
        else:
            mb = 1      # CPU: the fp32 logits alone are 200 MB per sequence, so keep it small
        if tcfg.batch_tokens % (mb * self.seq_len):
            raise ValueError(f"batch_tokens {tcfg.batch_tokens} not divisible by micro_batch*seq_len")
        self.micro_batch = mb
        self.grad_accum = tcfg.batch_tokens // (mb * self.seq_len)
        self.model = torch.compile(self.raw_model) if (tcfg.compile and self.is_cuda) else self.raw_model

        # --- optimizers ---
        groups = self.raw_model.param_groups()
        ns_dtype = torch.bfloat16 if self.amp_dtype == torch.bfloat16 else torch.float32
        self.muon = Muon(groups["muon"], lr=tcfg.muon_lr, momentum=tcfg.muon_momentum,
                         ns_steps=tcfg.ns_steps, ns_dtype=ns_dtype)
        self.adam = torch.optim.AdamW(
            [{"params": groups["embed"]}, {"params": groups["norm"]}], lr=tcfg.adam_lr,
            betas=(tcfg.adam_beta1, tcfg.adam_beta2), eps=tcfg.adam_eps, weight_decay=0.0,
            fused=self.is_cuda)
        self.optimizers = [self.muon, self.adam]
        self.set_base_lrs(tcfg.muon_lr, tcfg.adam_lr)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_dtype == torch.float16)

        # --- data ---
        train_files = list_shards(tcfg.data_dir, "train")
        self.train_loader = ShardedLoader(train_files, mb, self.seq_len, self.device)
        self.val_files = list_shards(tcfg.data_dir, "val")
        self.train_tokens_available = sum(self.train_loader.lengths)

        # --- run state (all of it goes into checkpoints) ---
        self.step = 0
        self.tokens_seen = 0
        self.total_steps = None
        self.decay_start = None
        self.decay_locked = False
        self.elapsed_before = 0.0          # seconds spent in earlier sessions (resume)
        self.rollbacks = 0
        self.loss_ema = None
        self.spike_streak = 0
        self.measured_tps = None
        self.snapshot = None
        self.session_t0 = time.time()
        if tcfg.max_tokens:
            self.set_total_steps(max(1, int(tcfg.max_tokens) // tcfg.batch_tokens))

        self.uploader = None
        self.wandb = None
        self._csv_path = os.path.join(self.run_dir, "log.csv")

    # ----- small utilities -----
    def log(self, msg):
        if not self.quiet:
            print(msg, flush=True)
        if getattr(self, "_logfile", None):
            self._logfile.write(msg + "\n")
            self._logfile.flush()

    def set_base_lrs(self, muon_lr, adam_lr):
        for g in self.muon.param_groups:
            g["base_lr"] = muon_lr
        for g in self.adam.param_groups:
            g["base_lr"] = adam_lr

    def autocast(self):
        return torch.autocast(device_type=self.device.type, dtype=self.amp_dtype or torch.bfloat16,
                              enabled=self.amp_dtype is not None)

    def elapsed(self):
        return self.elapsed_before + (time.time() - self.session_t0)

    def set_total_steps(self, total):
        """Set T (in steps). Decay begins at 80% of it. Frozen once decay has begun."""
        if self.decay_locked:
            return
        self.total_steps = max(total, self.step)
        self.decay_start = max(self.step, int(self.total_steps * (1 - self.t.decay_frac)))

    def decay_now(self, n_steps):
        """Emergency exit: start the final decay right now and finish in n_steps."""
        self.decay_start = self.step
        self.total_steps = self.step + n_steps
        self.decay_locked = True

    def cost(self):
        return self.elapsed() / 3600 * self.t.price_per_hour if self.t.price_per_hour else 0.0

    # ----- one optimizer step -----
    def train_step(self):
        mult = lr_multiplier(self.step, self.t.warmup_steps, self.total_steps, self.decay_start)
        for opt in self.optimizers:
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * mult
        loss_acc = torch.zeros((), device=self.device)
        for _ in range(self.grad_accum):
            x, y = self.train_loader.next_batch()
            with self.autocast():
                _, loss = self.model(x, y)
            loss = loss / self.grad_accum
            loss_acc += loss.detach()
            self.scaler.scale(loss).backward()
        loss_val = loss_acc.item()
        if not math.isfinite(loss_val):
            for opt in self.optimizers:
                opt.zero_grad(set_to_none=True)
            return loss_val, float("nan"), mult
        for opt in self.optimizers:
            self.scaler.unscale_(opt)
        grad_norm = torch.nn.utils.clip_grad_norm_(self.raw_model.parameters(), self.t.grad_clip).item()
        for opt in self.optimizers:
            self.scaler.step(opt)
        self.scaler.update()
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=True)
        self.step += 1
        self.tokens_seen += self.t.batch_tokens
        return loss_val, grad_norm, mult

    # ----- evaluation -----
    @torch.no_grad()
    def evaluate(self):
        if not self.val_files or self.t.val_tokens <= 0:
            return None
        loader = ShardedLoader(self.val_files, self.micro_batch, self.seq_len, self.device, wrap_warning=False)
        n = max(1, self.t.val_tokens // (self.micro_batch * self.seq_len))
        self.model.eval()
        total = torch.zeros((), device=self.device)
        for _ in range(n):
            x, y = loader.next_batch()
            with self.autocast():
                _, loss = self.model(x, y)
            total += loss.float()
        self.model.train()
        return (total / n).item()

    def sample_text(self, max_new_tokens=64):
        if self.m.vocab_size < 50257:
            return None
        import tiktoken
        enc = tiktoken.get_encoding("gpt2")
        idx = torch.tensor([[EOT_TOKEN] + enc.encode_ordinary(self.t.sample_prompt)], device=self.device)
        g = torch.random.get_rng_state()
        torch.manual_seed(42)
        out = generate(self.raw_model, idx, max_new_tokens, temperature=0.8, top_k=50,
                       autocast_dtype=self.amp_dtype)
        torch.random.set_rng_state(g)
        self.raw_model.train()
        return enc.decode(out[0, 1:].tolist())

    # ----- checkpoint state -----
    def state_dict(self, light=False):
        s = {
            "model": self.raw_model.state_dict(),
            "muon": self.muon.state_dict(),
            "adam": self.adam.state_dict(),
            "scaler": self.scaler.state_dict(),
            "step": self.step, "tokens_seen": self.tokens_seen,
            "total_steps": self.total_steps, "decay_start": self.decay_start,
            "decay_locked": self.decay_locked, "loss_ema": self.loss_ema,
        }
        if light:           # in-RAM watchdog snapshot: no data position, no RNG
            return to_cpu(s)
        s.update({
            "loader": self.train_loader.state_dict(),
            "elapsed": self.elapsed(), "rollbacks": self.rollbacks, "measured_tps": self.measured_tps,
            "run_name": self.run_name,
            "model_config": asdict(self.m), "train_config": asdict(self.t),
            "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                    "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all() if self.is_cuda else None},
            "format": "purelands-ckpt-v1",
        })
        return s

    def load_state_dict(self, s, light=False):
        self.raw_model.load_state_dict(s["model"])
        self.muon.load_state_dict(s["muon"])
        self.adam.load_state_dict(s["adam"])
        self.set_base_lrs(self.t.muon_lr, self.t.adam_lr)   # LRs come from the current config
        self.scaler.load_state_dict(s["scaler"])
        self.step, self.tokens_seen = s["step"], s["tokens_seen"]
        self.total_steps, self.decay_start = s["total_steps"], s["decay_start"]
        self.decay_locked, self.loss_ema = s["decay_locked"], s["loss_ema"]
        self.spike_streak = 0
        if light:
            return
        self.train_loader.load_state_dict(s["loader"])
        self.elapsed_before = s["elapsed"]
        self.session_t0 = time.time()
        self.rollbacks = s.get("rollbacks", 0)
        self.measured_tps = s.get("measured_tps")
        rng = s["rng"]
        random.setstate(rng["python"]); np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"])
        if self.is_cuda and rng.get("cuda") is not None:
            torch.cuda.set_rng_state_all(rng["cuda"])

    def save_checkpoint(self, upload=True, update_latest=True):
        name = f"purelands_{self.t.preset}_step{self.step:06d}.pt"
        path = os.path.join(self.ckpt_dir, name)
        tmp = path + ".tmp"
        torch.save(self.state_dict(), tmp)
        os.replace(tmp, path)
        self.log(f"[ckpt] saved {path}")
        # keep only the newest `keep_ckpts` locally (never delete one that's still uploading)
        pts = sorted(f for f in os.listdir(self.ckpt_dir) if f.endswith(".pt"))
        busy = self.uploader.busy if self.uploader else set()
        for f in pts[:-self.t.keep_ckpts]:
            p = os.path.abspath(os.path.join(self.ckpt_dir, f))
            if p not in busy:
                os.remove(p)
        if upload and self.uploader:
            self.uploader.submit(path, f"{self.run_name}/{name}", update_latest=update_latest)
        return path

    # ----- loss-spike watchdog -----
    def take_snapshot(self):
        self.snapshot = self.state_dict(light=True)

    def _watchdog(self, loss):
        """Returns 'ok', 'rolled_back' or 'stop'."""
        t = self.t
        bad = not math.isfinite(loss)
        if not bad and self.loss_ema is not None and self.step > t.warmup_steps \
                and loss > t.spike_factor * self.loss_ema:
            self.spike_streak += 1
            bad = self.spike_streak >= t.spike_patience
        elif not bad:
            self.spike_streak = 0
            self.loss_ema = loss if self.loss_ema is None else t.ema_beta * self.loss_ema + (1 - t.ema_beta) * loss
        if not bad:
            return "ok"
        self.rollbacks += 1
        self.log(f"[watchdog] bad loss {loss:.4f} at step {self.step} (ema {self.loss_ema}); "
                 f"rollback #{self.rollbacks}")
        self._csv({"step": self.step, "event": f"rollback{self.rollbacks}"})
        if self.rollbacks > t.max_rollbacks or self.snapshot is None:
            return "stop"
        loader_state = self.train_loader.state_dict()      # keep the data position: skip past the bad data
        self.load_state_dict(self.snapshot, light=True)
        self.train_loader.load_state_dict(loader_state)
        self.log(f"[watchdog] restored snapshot from step {self.step}; continuing with fresh data")
        return "rolled_back"

    # ----- logging -----
    _CSV_FIELDS = ["step", "tokens", "train_loss", "val_loss", "lr_mult", "grad_norm",
                   "tok_per_sec", "mfu", "elapsed_s", "cost_usd", "event"]

    def _csv(self, row):
        new = not os.path.exists(self._csv_path)
        with open(self._csv_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self._CSV_FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)
        if self.wandb:
            self.wandb.log({k: v for k, v in row.items() if k != "event" and v not in (None, "")},
                           step=row.get("step"))

    # ----- the main loop -----
    def _loop(self, until_step=None):
        """Train until total_steps (or until_step). Returns why it stopped."""
        t = self.t
        budget_mode = t.price_per_hour > 0
        session_start = self.step
        m0 = None                                   # (time, step) at start of throughput window
        last_log_t, last_log_tokens = time.time(), self.tokens_seen
        last_ckpt_t = time.time()
        pf = peak_flops(self.device)
        fpt = self.raw_model.flops_per_token()
        limit_s = t.train_budget_usd / t.price_per_hour * 3600 if budget_mode else None

        while True:
            if self.total_steps is not None and self.step >= self.total_steps:
                return "done"
            if until_step is not None and self.step >= until_step:
                return "until"
            if self.step % t.snapshot_every == 0 and (self.snapshot is None or self.snapshot["step"] != self.step):
                self.take_snapshot()

            loss, gnorm, mult = self.train_step()
            status = self._watchdog(loss)
            if status == "stop":
                self.log("[watchdog] too many rollbacks: saving and stopping")
                return "unstable"
            if status == "rolled_back":
                continue
            if self.decay_start is not None and self.step >= self.decay_start:
                self.decay_locked = True            # T is frozen once decay has begun

            # --- throughput measurement and budget controller ---
            rel = self.step - session_start
            if rel == t.measure_start:
                m0 = (time.time(), self.step)
            if rel == t.measure_end and m0:
                tps = (self.step - m0[1]) * t.batch_tokens / (time.time() - m0[0])
                self.measured_tps = tps
                mfu = f", MFU {tps * fpt / pf:.1%}" if pf else ""
                self.log(f"[speed] measured {tps:,.0f} tokens/s{mfu} (micro-batch {self.micro_batch}, "
                         f"grad accum {self.grad_accum})")
                if budget_mode:
                    T_plan = tokens_for_budget(t.train_budget_usd, t.price_per_hour, tps, t.budget_safety)
                    affordable = steps_for_budget(self.step, self.elapsed(), tps, t.batch_tokens,
                                                  t.train_budget_usd, t.price_per_hour, t.budget_safety)
                    if self.total_steps is None or affordable < self.total_steps:
                        self.set_total_steps(affordable)     # the budget always caps T
                    left_s = (self.total_steps - self.step) * t.batch_tokens / tps
                    end = datetime.now() + timedelta(seconds=left_s)
                    exp_cost = (self.elapsed() + left_s) / 3600 * t.price_per_hour
                    self.log(f"[budget] T = {self.total_steps * t.batch_tokens / 1e9:.2f}B tokens = "
                             f"{self.total_steps} steps (plan formula: {T_plan / 1e9:.2f}B). Decay starts at step "
                             f"{self.decay_start}. Expected end {end:%H:%M} (in {left_s / 3600:.2f} h), "
                             f"expected cost ${exp_cost:.2f} of ${t.train_budget_usd:.2f}")
                    if self.total_steps * t.batch_tokens > self.train_tokens_available:
                        self.log("[budget] WARNING: T is larger than the training data; the loader will wrap around")
                    if tps < t.min_tokens_per_sec:
                        self.log(f"[budget] TOO SLOW: {tps:,.0f} < {t.min_tokens_per_sec:,.0f} tokens/s. "
                                 "Stopping before spending more money. Terminate the pod and debug on free compute.")
                        return "too_slow"
            if budget_mode and m0 and rel > t.measure_end and not self.decay_locked \
                    and self.step % t.recheck_every == 0:
                sec_per_step = (time.time() - m0[0]) / (self.step - m0[1])
                new_total = shrink_total_steps(self.step, self.total_steps, self.elapsed(), sec_per_step,
                                               t.train_budget_usd, t.price_per_hour, t.budget_safety)
                if new_total < self.total_steps:
                    self.set_total_steps(new_total)
                    self.log(f"[budget] running slower than planned: T shrunk to {self.total_steps} steps "
                             f"({self.total_steps * t.batch_tokens / 1e9:.2f}B tokens), decay at {self.decay_start}")
            if budget_mode and self.elapsed() > limit_s * t.hard_stop_frac:
                self.log(f"[budget] HARD STOP: elapsed time passed {t.hard_stop_frac:.0%} of the budget")
                return "hard_stop"

            # --- logging ---
            if t.log_every and self.step % t.log_every == 0:
                now = time.time()
                tps = (self.tokens_seen - last_log_tokens) / max(1e-9, now - last_log_t)
                last_log_t, last_log_tokens = now, self.tokens_seen
                mfu = tps * fpt / pf if pf else None
                total = f"/{self.total_steps}" if self.total_steps else ""
                self.log(f"step {self.step}{total} | loss {loss:.4f} | lr x{mult:.3f} | gnorm {gnorm:.3f} | "
                         f"{tps:,.0f} tok/s" + (f" | MFU {mfu:.1%}" if mfu else "") +
                         f" | {self.tokens_seen / 1e9:.3f}B tok" +
                         (f" | ${self.cost():.2f}" if budget_mode else ""))
                self._csv({"step": self.step, "tokens": self.tokens_seen, "train_loss": f"{loss:.5f}",
                           "lr_mult": f"{mult:.4f}", "grad_norm": f"{gnorm:.4f}", "tok_per_sec": f"{tps:.0f}",
                           "mfu": f"{mfu:.4f}" if mfu else "", "elapsed_s": f"{self.elapsed():.0f}",
                           "cost_usd": f"{self.cost():.3f}" if budget_mode else ""})
            if t.val_every and self.step % t.val_every == 0:
                self._do_val()
            if t.sample_every and self.step % t.sample_every == 0:
                self._do_sample()
            if time.time() - last_ckpt_t > t.ckpt_every_minutes * 60:
                self.save_checkpoint()
                last_ckpt_t = time.time()

    def _do_val(self):
        vl = self.evaluate()
        if vl is not None:
            self.log(f"[val] step {self.step} | val loss {vl:.4f}")
            self._csv({"step": self.step, "tokens": self.tokens_seen, "val_loss": f"{vl:.5f}",
                       "elapsed_s": f"{self.elapsed():.0f}"})
        return vl

    def _do_sample(self):
        txt = self.sample_text()
        if txt:
            self.log(f"[sample] step {self.step}: {txt!r}")

    def finish(self, reason):
        self.log(f"[end] stopping: {reason}")
        if reason != "too_slow":
            self._do_val()
            self._do_sample()
        self.save_checkpoint()
        if self.uploader:
            self.log("[end] waiting for the upload to finish ...")
            self.uploader.wait()
            if self.uploader.failures:
                self.log(f"[end] WARNING: {self.uploader.failures} upload(s) failed - check the log above")
        self.log(f"[end] steps {self.step}, tokens {self.tokens_seen / 1e9:.3f}B, "
                 f"time {self.elapsed() / 3600:.2f} h" +
                 (f", estimated cost ${self.cost():.2f}" if self.t.price_per_hour else ""))
        if self.is_cuda and self.t.price_per_hour:
            self.log("=" * 70)
            self.log("  Training finished and the final upload is done.")
            self.log("  Check the checkpoint is on Hugging Face, then TERMINATE THE POD on RunPod")
            self.log("  (Terminate, not Stop: a stopped pod still bills for its disk).")
            self.log("=" * 70)
        self.close()

    def close(self):
        if getattr(self, "_logfile", None):
            self._logfile.close()
            self._logfile = None


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train PureLands")
    p.add_argument("--preset", choices=["full", "proxy", "debug", "tiny"], default=None)
    p.add_argument("--price-per-hour", type=float, help="RunPod H100 price in $/hour (turns on the budget controller)")
    p.add_argument("--train-budget-usd", type=float)
    p.add_argument("--max-tokens", type=float, help="fixed token target instead of the budget controller, e.g. 250e6")
    p.add_argument("--muon-lr", type=float)
    p.add_argument("--adam-lr", type=float)
    p.add_argument("--micro-batch", type=int)
    p.add_argument("--batch-tokens", type=int)
    p.add_argument("--warmup-steps", type=int)
    p.add_argument("--val-every", type=int)
    p.add_argument("--val-tokens", type=int)
    p.add_argument("--sample-every", type=int)
    p.add_argument("--log-every", type=int)
    p.add_argument("--ckpt-every-minutes", type=float)
    p.add_argument("--min-tokens-per-sec", type=float)
    p.add_argument("--hard-stop-frac", type=float, help="stop when time spent passes this fraction of the budget "
                                                        "(default 1.05; 1.0 = never exceed the budget)")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--resume", help="local .pt, a checkpoint folder, or hf:<user>/<repo>")
    p.add_argument("--decay-now", type=int, metavar="N", help="with --resume: start the final decay now, over N steps")
    p.add_argument("--reset-budget-clock", action="store_true",
                   help="with --resume: count only this session's time against --train-budget-usd")
    p.add_argument("--smoke", action="store_true", help="2-3 minute end-to-end test on the paid GPU")
    p.add_argument("--run-name")
    p.add_argument("--data-dir")
    p.add_argument("--out-dir")
    p.add_argument("--upload", dest="upload", action="store_true", default=None)
    p.add_argument("--no-upload", dest="upload", action="store_false")
    p.add_argument("--hf-ckpt-repo")
    p.add_argument("--seed", type=int)
    p.add_argument("--device")
    p.add_argument("--wandb", action="store_true", default=None)
    return p.parse_args(argv)


_ARG_TO_FIELD = {"price_per_hour": "price_per_hour", "train_budget_usd": "train_budget_usd",
                 "muon_lr": "muon_lr", "adam_lr": "adam_lr", "micro_batch": "micro_batch",
                 "batch_tokens": "batch_tokens", "warmup_steps": "warmup_steps", "val_every": "val_every",
                 "val_tokens": "val_tokens", "sample_every": "sample_every", "log_every": "log_every",
                 "ckpt_every_minutes": "ckpt_every_minutes", "min_tokens_per_sec": "min_tokens_per_sec",
                 "hard_stop_frac": "hard_stop_frac",
                 "run_name": "run_name", "data_dir": "data_dir", "out_dir": "out_dir", "upload": "upload",
                 "hf_ckpt_repo": "hf_ckpt_repo", "seed": "seed", "wandb": "wandb"}


def build_configs(args, ckpt=None):
    if ckpt is not None:
        mcfg = ModelConfig(**ckpt["model_config"])
        known = {f.name for f in fields(TrainConfig)}
        tcfg = TrainConfig(**{k: v for k, v in ckpt["train_config"].items() if k in known})
        tcfg.run_name = ckpt.get("run_name", tcfg.run_name)
        if args.preset and args.preset != tcfg.preset:
            raise SystemExit(f"--preset {args.preset} doesn't match the checkpoint ({tcfg.preset})")
    else:
        preset = args.preset or "full"
        mcfg, tcfg = model_config(preset), train_config(preset)
    for a, f in _ARG_TO_FIELD.items():
        v = getattr(args, a)
        if v is not None:
            setattr(tcfg, f, v)
    if args.max_tokens is not None:
        tcfg.max_tokens = int(args.max_tokens)
    if args.no_compile:
        tcfg.compile = False
    if args.upload is None and ckpt is None:
        tcfg.upload = tcfg.preset == "full" and bool(os.environ.get("HF_TOKEN"))
    return mcfg, tcfg


def setup_uploader(tr):
    t = tr.t
    if not t.upload:
        return
    if not os.environ.get("HF_TOKEN"):
        tr.log("[upload] HF_TOKEN is not set: checkpoints will only be saved locally!")
        return
    repo = t.hf_ckpt_repo or f"{hf_username()}/purelands-{'200m-base' if t.preset == 'full' else t.preset}"
    tr.uploader = HFUploader(repo, t.keep_ckpts, tr.log)
    tr.log(f"[upload] checkpoints go to private repo hf:{repo}")


def run_smoke(tr):
    t = tr.t
    t.measure_start, t.measure_end = 10, 30
    t.val_tokens = min(t.val_tokens, 1_000_000)
    tr.log("[smoke] 30 steps -> save -> reload -> 10 more steps -> upload")
    status = tr._loop(until_step=30)
    ok = status == "until"
    vl = tr._do_val()
    tr._do_sample()
    path = tr.save_checkpoint(upload=False)
    step_before = tr.step
    tr.load_state_dict(load_checkpoint_file(path))
    assert tr.step == step_before
    tr.log(f"[smoke] reloaded checkpoint at step {tr.step}")
    if ok:
        status = tr._loop(until_step=40)
        ok = status == "until"
    tr.save_checkpoint(update_latest=False)
    if tr.uploader:
        tr.uploader.wait()
        ok = ok and tr.uploader.failures == 0
    tps = tr.measured_tps or 0
    tr.log("=" * 70)
    tr.log(f"[smoke] throughput {tps:,.0f} tokens/s (need >= {t.min_tokens_per_sec:,.0f}), "
           f"micro-batch {tr.micro_batch}, val loss {vl}")
    if t.price_per_hour and tps:
        T = tokens_for_budget(t.train_budget_usd, t.price_per_hour, tps, t.budget_safety)
        tr.log(f"[smoke] projected T for ${t.train_budget_usd} at ${t.price_per_hour}/h: {T / 1e9:.2f}B tokens")
    if not tr.uploader:
        tr.log("[smoke] WARNING: no HF upload configured (is HF_TOKEN set?)")
        ok = False
    ok = ok and tps >= t.min_tokens_per_sec
    tr.log(f"[smoke] RESULT: {'PASS - start the main run' if ok else 'FAIL - terminate the pod and debug'}")
    tr.log("=" * 70)
    return ok


def main(argv=None):
    args = parse_args(argv)
    ckpt = None
    if args.resume:
        ckpt = load_checkpoint_file(resolve_checkpoint(args.resume))
    mcfg, tcfg = build_configs(args, ckpt)
    if args.smoke:
        tcfg.upload = bool(os.environ.get("HF_TOKEN")) if args.upload is None else tcfg.upload
        tcfg.run_name = tcfg.run_name or f"smoke-{datetime.now():%Y%m%d-%H%M%S}"
        if not tcfg.price_per_hour:
            raise SystemExit("--smoke needs --price-per-hour")
    if not (tcfg.max_tokens or tcfg.price_per_hour or args.smoke or (ckpt and ckpt["total_steps"])):
        raise SystemExit("give --price-per-hour (budget mode) or --max-tokens (fixed token target)")

    tr = Trainer(tcfg, mcfg, device=args.device)
    tr.log(f"PureLands | preset {tcfg.preset} | {tr.n_params / 1e6:.1f}M params | device {tr.device} "
           f"({torch.cuda.get_device_name(tr.device) if tr.is_cuda else 'cpu'}) | precision "
           f"{tr.amp_dtype or torch.float32} | compile {tcfg.compile and tr.is_cuda}")
    tr.log(f"batch {tcfg.batch_tokens:,} tokens = {tr.grad_accum} x micro-batch {tr.micro_batch} x {tr.seq_len} | "
           f"Muon LR {tcfg.muon_lr} | AdamW LR {tcfg.adam_lr} | run dir {tr.run_dir}")
    if ckpt is not None:
        tr.load_state_dict(ckpt)
        del ckpt
        tr.log(f"[resume] restored step {tr.step}, {tr.tokens_seen / 1e9:.3f}B tokens, "
               f"{tr.elapsed_before / 3600:.2f} h already spent")
        if args.reset_budget_clock:
            tr.elapsed_before = 0.0
            tr.log("[resume] --reset-budget-clock: the budget counts this session only")
        if args.max_tokens is not None and not args.decay_now:
            if tr.decay_locked:
                tr.log("[resume] WARNING: decay already started; ignoring --max-tokens")
            else:
                tr.set_total_steps(max(1, int(args.max_tokens) // tcfg.batch_tokens))
                tr.log(f"[resume] --max-tokens: new target {tr.total_steps} steps "
                       f"({tr.total_steps * tcfg.batch_tokens / 1e9:.2f}B tokens), decay at {tr.decay_start}")
        if args.decay_now:
            tr.decay_now(args.decay_now)
            tr.log(f"[resume] --decay-now: decaying from step {tr.step} to {tr.total_steps}")
    if tcfg.wandb:
        try:
            import wandb
            tr.wandb = wandb.init(project="purelands", name=tr.run_name, config=asdict(tcfg), resume="allow")
        except Exception as e:
            tr.log(f"[wandb] disabled: {e}")
    setup_uploader(tr)
    tr.session_t0 = time.time()

    if args.smoke:
        ok = run_smoke(tr)
        tr.close()
        sys.exit(0 if ok else 1)
    try:
        reason = tr._loop()
    except KeyboardInterrupt:
        reason = "interrupted (Ctrl+C)"
    tr.finish(reason)
    sys.exit(0 if reason == "done" else (2 if reason == "too_slow" else 1))


if __name__ == "__main__":
    warnings.filterwarnings("once")
    main()
