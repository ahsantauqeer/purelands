#!/usr/bin/env python
"""Turn the PureLands base model into a chat model (supervised fine-tuning on SmolTalk).

  python finetune.py                                   # full run on a GPU, uploads to hf:<you>/purelands-200m-chat
  python finetune.py --max-convs 300 --steps 3 --no-upload --device cpu --micro-batch 1   # quick CPU check

Loss is only on the assistant's replies (format in chat_format.py). Conversations are packed into 1024-token
rows. Same optimizers as pre-training (Muon for matrices, AdamW for embeddings/norms) at lower LRs,
short warmup, linear decay to 0.
"""
import argparse
import json
import math
import os
import random
import time
from multiprocessing import Pool

import numpy as np
import torch

from chat_format import encode_conversation, prompt_ids, reply
from config import ModelConfig
from model import GPT
from muon import Muon
from train import load_checkpoint_file, pick_amp_dtype, resolve_checkpoint

SAMPLE_PROMPTS = [
    "Hi! Who are you?",
    "What is photosynthesis? Explain it simply.",
    "Give me three tips for learning a new language.",
    "Write a short poem about the ocean.",
    "What is the capital of France?",
    "How do I make a cup of tea?",
]


def _encode(msgs):
    return encode_conversation(msgs)


def tokenize(dataset, split, max_convs, workers):
    from datasets import load_dataset
    ds = load_dataset(dataset, split=split, streaming=True)
    convs = []
    for i, row in enumerate(ds):
        if max_convs and i >= max_convs:
            break
        convs.append(row["messages"])
    if workers > 1:
        with Pool(workers) as pool:
            out = pool.map(_encode, convs, chunksize=512)
    else:
        out = [_encode(c) for c in convs]
    return out


def pack(encoded, T, seed=0):
    """Concatenate conversations (shuffled) and cut into rows of T+1 tokens. Returns (x, y) int64 arrays."""
    random.Random(seed).shuffle(encoded)
    ids = np.fromiter((t for e in encoded for t in e[0]), dtype=np.int32)
    mask = np.fromiter((m for e in encoded for m in e[1]), dtype=np.bool_)
    n = (len(ids) - 1) // T
    x = ids[:n * T].reshape(n, T)
    y = ids[1:n * T + 1].reshape(n, T).astype(np.int64)
    y[~mask[1:n * T + 1].reshape(n, T)] = -1           # no loss on prompts
    return x.astype(np.int64), y


@torch.no_grad()
def evaluate(model, x, y, mb, device, amp):
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, len(x), mb):
        xb = torch.from_numpy(x[i:i + mb]).to(device)
        yb = torch.from_numpy(y[i:i + mb]).to(device)
        cnt = int((yb != -1).sum())
        if cnt == 0:
            continue
        with torch.autocast(device_type=device.type, dtype=amp or torch.bfloat16, enabled=amp is not None):
            _, loss = model(xb, yb)
        tot += float(loss) * cnt
        n += cnt
    model.train()
    return tot / max(1, n)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default=None, help="base checkpoint; default hf:<you>/purelands-200m-base")
    p.add_argument("--dataset", default="HuggingFaceTB/smol-smoltalk")
    p.add_argument("--max-convs", type=int, default=0, help="0 = all")
    p.add_argument("--val-convs", type=int, default=2000)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--steps", type=int, default=0, help="override the number of steps")
    p.add_argument("--batch-tokens", type=int, default=131072)
    p.add_argument("--micro-batch", type=int, default=0, help="0 = 64 on a >=100 GB GPU, else 32")
    p.add_argument("--muon-lr", type=float, default=0.002)
    p.add_argument("--adam-lr", type=float, default=6e-4)
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--out-dir", default="runs/sft")
    p.add_argument("--hf-repo", default=None, help="default <you>/purelands-200m-chat")
    p.add_argument("--no-upload", action="store_true")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    logf = open(os.path.join(args.out_dir, "finetune.log"), "a", encoding="utf-8")

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n"); logf.flush()

    user = None
    if not args.no_upload or not args.base:
        from huggingface_hub import whoami
        user = whoami()["name"]
    base = args.base or f"hf:{user}/purelands-200m-base"
    device = torch.device(args.device)
    amp = pick_amp_dtype(device)
    torch.manual_seed(0)

    # --- model ---
    ckpt = load_checkpoint_file(resolve_checkpoint(base))
    mcfg = ModelConfig(**ckpt["model_config"])
    model = GPT(mcfg)
    model.load_state_dict(ckpt["model"])
    base_info = {"step": ckpt.get("step"), "tokens_seen": ckpt.get("tokens_seen")}
    del ckpt
    model.to(device).train()
    log(f"base model {base}: step {base_info['step']}, {base_info['tokens_seen'] or 0:,} tokens | device {device}")

    # --- data ---
    t0 = time.time()
    train_enc = tokenize(args.dataset, "train", args.max_convs, args.workers)
    try:
        val_enc = tokenize(args.dataset, "test", args.val_convs, args.workers)
    except Exception:
        val_enc, train_enc = train_enc[:args.val_convs], train_enc[args.val_convs:]
    T = mcfg.block_size
    x_tr, y_tr = pack(train_enc, T)
    x_va, y_va = pack(val_enc, T, seed=1)
    n_sup = int((y_tr != -1).sum())
    log(f"data: {len(train_enc):,} train convs -> {len(x_tr):,} rows ({x_tr.size / 1e6:.1f}M tokens, "
        f"{n_sup / 1e6:.1f}M trained-on) | {len(val_enc):,} val convs -> {len(x_va)} rows | {time.time() - t0:.0f}s")
    del train_enc, val_enc

    rows_per_step = max(1, args.batch_tokens // T)
    if not args.micro_batch:
        big = device.type == "cuda" and torch.cuda.get_device_properties(device).total_memory > 100e9
        args.micro_batch = 64 if big else (32 if device.type == "cuda" else 1)
    mb = min(args.micro_batch, rows_per_step)
    accum = max(1, rows_per_step // mb)
    rows_per_step = mb * accum
    steps = args.steps or max(1, int(args.epochs * len(x_tr) / rows_per_step))
    log(f"batch {rows_per_step} rows x {T} = {rows_per_step * T:,} tokens (micro {mb} x accum {accum}) | "
        f"{steps} steps ({steps * rows_per_step / len(x_tr):.2f} epochs) | Muon LR {args.muon_lr}, AdamW LR {args.adam_lr}")

    # --- optimizers ---
    groups = model.param_groups()
    ns_dtype = torch.bfloat16 if amp == torch.bfloat16 else torch.float32
    muon = Muon(groups["muon"], lr=args.muon_lr, momentum=0.95, ns_dtype=ns_dtype)
    adam = torch.optim.AdamW([{"params": groups["embed"]}, {"params": groups["norm"]}], lr=args.adam_lr,
                             betas=(0.9, 0.95), weight_decay=0.0, fused=device.type == "cuda")
    opts = [(muon, args.muon_lr), (adam, args.adam_lr)]
    fwd = torch.compile(model) if (device.type == "cuda" and not args.no_compile) else model

    def lr_mult(s):
        return min(1.0, (s + 1) / args.warmup) if s < args.warmup else max(0.0, (steps - s) / max(1, steps - args.warmup))

    val0 = evaluate(model, x_va, y_va, mb, device, amp)
    log(f"[val] step 0 | val loss {val0:.4f}")
    order = np.random.default_rng(0).permutation(len(x_tr))
    pos, t_last, tok_last = 0, time.time(), 0
    for step in range(steps):
        m = lr_mult(step)
        for opt, lr in opts:
            for g in opt.param_groups:
                g["lr"] = lr * m
        loss_sum = 0.0
        for _ in range(accum):
            if pos + mb > len(order):
                order, pos = np.random.default_rng(step).permutation(len(x_tr)), 0
            idx = np.sort(order[pos:pos + mb]); pos += mb
            xb = torch.from_numpy(x_tr[idx]).to(device, non_blocking=True)
            yb = torch.from_numpy(y_tr[idx]).to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=amp or torch.bfloat16, enabled=amp is not None):
                _, loss = fwd(xb, yb)
            (loss / accum).backward()
            loss_sum += float(loss.detach()) / accum
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        for opt, _ in opts:
            opt.step()
            opt.zero_grad(set_to_none=True)
        if not math.isfinite(loss_sum):
            raise SystemExit(f"loss is {loss_sum} at step {step} - stopping")
        if step % 20 == 0 or step == steps - 1:
            now = time.time()
            done = (step + 1) * rows_per_step * T
            tps = (done - tok_last) / max(1e-9, now - t_last)
            t_last, tok_last = now, done
            log(f"step {step + 1}/{steps} | loss {loss_sum:.4f} | lr x{m:.3f} | gnorm {gnorm:.3f} | {tps:,.0f} tok/s")
        if args.eval_every and (step + 1) % args.eval_every == 0 and step + 1 < steps:
            log(f"[val] step {step + 1} | val loss {evaluate(model, x_va, y_va, mb, device, amp):.4f}")
    val_end = evaluate(model, x_va, y_va, mb, device, amp)
    log(f"[val] step {steps} | val loss {val_end:.4f} (was {val0:.4f} before fine-tuning)")

    # --- samples ---
    samples = []
    torch.manual_seed(0)
    for q in SAMPLE_PROMPTS:
        a = reply(model, prompt_ids([], q), autocast_dtype=amp)
        samples.append({"user": q, "assistant": a})
        log(f"[sample] User: {q}\n          Assistant: {a}")
    with open(os.path.join(args.out_dir, "samples.json"), "w", encoding="utf-8") as f:
        json.dump(samples, f, indent=2, ensure_ascii=False)

    # --- save + upload ---
    path = os.path.join(args.out_dir, "purelands-200m-chat.pt")
    torch.save({"model": model.state_dict(), "model_config": ckpt_cfg(mcfg), "step": steps,
                "tokens_seen": base_info["tokens_seen"], "base": base, "base_step": base_info["step"],
                "sft": {"dataset": args.dataset, "steps": steps, "val_loss": val_end, "val_loss_before": val0,
                        "chat_format": "v1"}, "format": "purelands-chat-v1"}, path)
    with open(os.path.join(args.out_dir, "latest.txt"), "w") as f:
        f.write("purelands-200m-chat.pt")
    log(f"saved {path}")
    if not args.no_upload:
        from huggingface_hub import HfApi
        repo = args.hf_repo or f"{user}/purelands-200m-chat"
        api = HfApi()
        api.create_repo(repo, private=True, exist_ok=True)
        logf.flush()
        api.upload_folder(folder_path=args.out_dir, repo_id=repo, commit_message="SFT on SmolTalk",
                          allow_patterns=["*.pt", "*.log", "*.json", "latest.txt"])
        log(f"uploaded to private repo hf:{repo}")
    logf.close()


def ckpt_cfg(mcfg):
    from dataclasses import asdict
    return asdict(mcfg)


if __name__ == "__main__":
    main()
