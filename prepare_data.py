#!/usr/bin/env python
"""Tokenize FineWeb-Edu into uint16 shards and upload them to a private HF dataset repo (plan Section 4).

  python prepare_data.py --upload --delete-after-upload      # what the Kaggle notebook runs
  python prepare_data.py --train-tokens 2e7 --val-tokens 2e6  # small local test
  python prepare_data.py --verify-only                        # re-run the checks on data/
  python prepare_data.py --download                           # fetch shards from your HF repo into data/

How the split works: the first documents of the stream go into the validation shard until it holds
10M tokens; every later document goes to training. So validation documents are never trained on.
As an extra guard we hash every validation document and skip exact duplicates of them in training.
Each document is stored as [<|endoftext|>] + its tokens.
"""
import argparse
import hashlib
import json
import os
import random
import sys
import threading
import time
import queue

import numpy as np

from data import list_shards, load_shard, read_header, write_shard

EOT = 50256


def doc_hash(text):
    return hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()


class Uploader:
    """Uploads finished shards in the background while tokenization continues."""

    def __init__(self, repo_id, delete_after):
        from huggingface_hub import HfApi
        self.api, self.repo_id, self.delete_after = HfApi(), repo_id, delete_after
        self.api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
        self.q = queue.Queue()
        self.errors = []
        threading.Thread(target=self._work, daemon=True).start()

    def submit(self, path):
        self.q.put(path)

    def _work(self):
        while True:
            path = self.q.get()
            for attempt in range(5):
                try:
                    self.api.upload_file(path_or_fileobj=path, path_in_repo=os.path.basename(path),
                                         repo_id=self.repo_id, repo_type="dataset")
                    print(f"  uploaded {os.path.basename(path)}", flush=True)
                    if self.delete_after and path.endswith(".bin"):
                        os.remove(path)
                    break
                except Exception as e:
                    print(f"  upload of {os.path.basename(path)} failed ({type(e).__name__}), retry {attempt + 1}/5")
                    time.sleep(10 * (attempt + 1))
            else:
                self.errors.append(path)
            self.q.task_done()

    def wait(self):
        self.q.join()


def tokenize_and_shard(args):
    import tiktoken
    from datasets import load_dataset

    enc = tiktoken.get_encoding("gpt2")
    os.makedirs(args.out_dir, exist_ok=True)
    uploader = None
    if args.upload:
        from huggingface_hub import whoami
        repo = args.repo or f"{whoami()['name']}/purelands-data"
        uploader = Uploader(repo, args.delete_after_upload)
        print(f"uploading shards to private dataset repo hf:{repo}")

    ds = load_dataset(args.dataset, name=args.subset, split="train", streaming=True)
    shard_tokens = int(args.shard_tokens)
    val_target, train_target = int(args.val_tokens), int(args.train_tokens)

    buf = np.empty(shard_tokens, dtype=np.uint16)
    fill = 0
    val_parts, val_count, val_docs = [], 0, 0
    val_hashes = set()
    train_written, train_docs, shard_idx, skipped_dupes = 0, 0, 0, 0
    t0 = time.time()

    def flush_train(n):
        nonlocal shard_idx
        path = os.path.join(args.out_dir, f"purelands_train_{shard_idx:06d}.bin")
        write_shard(path, buf[:n])
        shard_idx += 1
        rate = train_written / max(1e-9, time.time() - t0)
        print(f"wrote {os.path.basename(path)} | train {train_written / 1e9:.2f}B / {train_target / 1e9:.2f}B "
              f"tokens | {rate / 1e6:.1f}M tok/s | {(time.time() - t0) / 60:.0f} min", flush=True)
        if uploader:
            uploader.submit(path)

    done = False
    for batch in ds.iter(batch_size=args.batch_docs):
        texts = batch["text"]
        toks_list = enc.encode_ordinary_batch(texts, num_threads=args.threads)
        for text, toks in zip(texts, toks_list):
            doc = np.empty(len(toks) + 1, dtype=np.uint16)
            doc[0] = EOT
            doc[1:] = toks
            if val_count < val_target:                         # --- validation ---
                take = doc[:val_target - val_count]            # last val doc is cut at exactly 10M
                val_parts.append(take)
                val_count += len(take)
                val_docs += 1
                val_hashes.add(doc_hash(text))
                if val_count >= val_target:
                    path = os.path.join(args.out_dir, "purelands_val_000000.bin")
                    write_shard(path, np.concatenate(val_parts))
                    val_parts = None
                    print(f"wrote {os.path.basename(path)}: {val_count:,} tokens from {val_docs:,} documents")
                    if uploader:
                        uploader.submit(path)
                continue
            if doc_hash(text) in val_hashes:                   # --- training ---
                skipped_dupes += 1
                continue
            doc = doc[:train_target - train_written]
            pos = 0
            while pos < len(doc):
                n = min(len(doc) - pos, shard_tokens - fill)
                buf[fill:fill + n] = doc[pos:pos + n]
                fill += n
                pos += n
                train_written += n
                if fill == shard_tokens:
                    flush_train(fill)
                    fill = 0
            train_docs += 1
            if train_written >= train_target:
                done = True
                break
        if done:
            break
    if fill:
        flush_train(fill)

    manifest = {"dataset": args.dataset, "subset": args.subset, "tokenizer": "gpt2",
                "val_tokens": val_count, "val_docs": val_docs, "train_tokens": train_written,
                "train_docs": train_docs, "train_shards": shard_idx, "shard_tokens": shard_tokens,
                "skipped_val_duplicates_in_train": skipped_dupes,
                "format": "256 x int32 header [magic, version, ntokens] + uint16 tokens"}
    mpath = os.path.join(args.out_dir, "manifest.json")
    with open(mpath, "w") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps(manifest, indent=2))
    if uploader:
        uploader.submit(mpath)
        print("waiting for uploads to finish ...")
        uploader.wait()
        if uploader.errors:
            raise SystemExit(f"FAILED uploads: {uploader.errors}. Re-run with --upload-only.")
        print("all uploads done")
    return manifest


def verify(data_dir, expect_train=None, expect_val=None):
    """Plan Phase 2 checks: shard counts/tokens, and a random slice decodes to readable text."""
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    train, val = list_shards(data_dir, "train"), list_shards(data_dir, "val")
    ok = True
    n_train = sum(read_header(f) for f in train)
    n_val = sum(read_header(f) for f in val)
    print(f"train: {len(train)} shards, {n_train:,} tokens | val: {len(val)} shards, {n_val:,} tokens")
    if expect_train and n_train < expect_train:
        print(f"  CHECK FAILED: expected >= {int(expect_train):,} train tokens"); ok = False
    if expect_val and n_val < expect_val:
        print(f"  CHECK FAILED: expected >= {int(expect_val):,} val tokens"); ok = False
    rng = random.Random(0)
    for name, files in (("train", train), ("val", val)):
        if not files:
            continue
        toks = load_shard(rng.choice(files))
        if toks.max() >= 50257:
            print(f"  CHECK FAILED: {name} has token ids >= 50257"); ok = False
        start = rng.randrange(0, max(1, len(toks) - 120))
        print(f"--- random {name} slice ---\n{enc.decode(toks[start:start + 120].tolist())}\n")
    mpath = os.path.join(data_dir, "manifest.json")
    if os.path.exists(mpath):
        m = json.load(open(mpath))
        print(f"manifest: val docs {m['val_docs']:,}, train docs {m['train_docs']:,}, "
              f"val duplicates skipped in train: {m['skipped_val_duplicates_in_train']}")
    print("VERIFY:", "OK" if ok else "FAILED")
    return ok


def download(repo, data_dir, max_train_shards=None):
    from huggingface_hub import snapshot_download, whoami
    repo = repo or f"{whoami()['name']}/purelands-data"
    allow = ["purelands_val_*.bin", "manifest.json"]
    allow += ([f"purelands_train_{i:06d}.bin" for i in range(max_train_shards)] if max_train_shards
              else ["purelands_train_*.bin"])
    snapshot_download(repo, repo_type="dataset", local_dir=data_dir, allow_patterns=allow)
    print(f"downloaded hf:{repo} -> {data_dir}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="data")
    p.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    p.add_argument("--subset", default="sample-10BT")
    p.add_argument("--train-tokens", type=float, default=3.5e9)
    p.add_argument("--val-tokens", type=float, default=10e6)
    p.add_argument("--shard-tokens", type=float, default=100e6)
    p.add_argument("--batch-docs", type=int, default=1024)
    p.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    p.add_argument("--upload", action="store_true", help="upload shards to a private HF dataset repo")
    p.add_argument("--delete-after-upload", action="store_true", help="save disk: delete each shard once uploaded")
    p.add_argument("--repo", help="default: <your-hf-user>/purelands-data")
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--download", action="store_true", help="download shards from HF instead of making them")
    p.add_argument("--max-train-shards", type=int, help="with --download: only the first N train shards")
    args = p.parse_args()

    if args.download:
        download(args.repo, args.out_dir, args.max_train_shards)
        return
    if not args.verify_only:
        tokenize_and_shard(args)
        if args.delete_after_upload:
            print("(shards were deleted after upload; run with --download then --verify-only to re-check)")
            return
    return 0 if verify(args.out_dir, args.train_tokens, args.val_tokens) else 1


if __name__ == "__main__":
    rc = main() or 0
    # Hard exit: the abandoned streaming iterator can leave non-daemon threads that keep the
    # interpreter alive forever after the work is done (this hung the first Kaggle run).
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(rc)
