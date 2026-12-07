#!/usr/bin/env python
"""HellaSwag evaluation (plan Phase 5).

Each example is a sentence start plus 4 possible endings; exactly one is sensible.
We score each ending by the model's average per-token loss on the ending's tokens (length-normalised),
and the model "picks" the ending with the lowest loss.
  acc      : pick by *total* loss of the ending
  acc_norm : pick by *average per-token* loss (the number we compare; GPT-2 Small gets ~29.5%)

Runs on our checkpoints and, for comparison, on any HF causal LM (e.g. gpt2) using the same scoring.

  python eval_hellaswag.py --ckpt hf:<user>/purelands-200m-base
  python eval_hellaswag.py --hf-model gpt2          # needs `pip install transformers`
  python eval_hellaswag.py --ckpt ... --limit 500   # quick check on the first 500 examples
"""
import argparse
import json
import os
import time
import urllib.request

import tiktoken
import torch
import torch.nn.functional as F

URL = "https://raw.githubusercontent.com/rowanz/hellaswag/master/data/hellaswag_val.jsonl"
EOT = 50256


def load_examples(cache_dir):
    """The 10,042-example validation set. From the HF Hub (Rowan/hellaswag); falls back to GitHub."""
    try:
        from datasets import load_dataset
        ds = load_dataset("Rowan/hellaswag", split="validation")
        return [{"ctx": r["ctx"], "endings": r["endings"], "label": r["label"]} for r in ds]
    except Exception as e:
        print(f"HF Hub copy unavailable ({type(e).__name__}); trying GitHub")
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, "hellaswag_val.jsonl")
    if not os.path.exists(path):
        urllib.request.urlretrieve(URL, path + ".tmp")
        os.replace(path + ".tmp", path)
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def build_rows(example, enc):
    """4 rows of [EOT] + context + ending, padded, with a mask marking ending tokens."""
    ctx = [EOT] + enc.encode_ordinary(example["ctx"])
    rows, masks = [], []
    for ending in example["endings"]:
        end = enc.encode_ordinary(" " + ending)
        rows.append(ctx + end)
        masks.append([0] * len(ctx) + [1] * len(end))
    L = max(len(r) for r in rows)
    tokens = torch.zeros(4, L, dtype=torch.long)
    mask = torch.zeros(4, L, dtype=torch.long)
    for i, (r, m) in enumerate(zip(rows, masks)):
        tokens[i, :len(r)] = torch.tensor(r)
        mask[i, :len(m)] = torch.tensor(m)
    return tokens, mask, int(example["label"])


@torch.no_grad()
def score(logits, tokens, mask):
    """Returns (sum loss, mean loss) per row over the ending tokens."""
    logits = logits[:, :-1, :].float()
    targets = tokens[:, 1:]
    m = mask[:, 1:].float()
    losses = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1),
                             reduction="none").view(targets.shape)
    total = (losses * m).sum(1)
    return total, total / m.sum(1)


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--ckpt", help="PureLands checkpoint: local .pt or hf:<user>/<repo>")
    g.add_argument("--hf-model", help="a Hugging Face model id for comparison, e.g. gpt2")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--cache-dir", default=os.path.join(os.path.expanduser("~"), ".cache", "purelands"))
    p.add_argument("--out", help="write the results as JSON here")
    args = p.parse_args()

    device = torch.device(args.device)
    if args.ckpt:
        from sample import load_model
        from train import pick_amp_dtype
        model, _ = load_model(args.ckpt, device)
        amp = pick_amp_dtype(device)
        name = args.ckpt

        def forward(tokens):
            with torch.autocast(device.type, dtype=amp or torch.bfloat16, enabled=amp is not None):
                return model(tokens, all_logits=True)[0]
    else:
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(args.hf_model).to(device).eval()
        name = args.hf_model

        def forward(tokens):
            return model(tokens).logits

    enc = tiktoken.get_encoding("gpt2")
    examples = load_examples(args.cache_dir)
    if args.limit:
        examples = examples[:args.limit]
    correct = correct_norm = 0
    t0 = time.time()
    for i, ex in enumerate(examples, 1):
        tokens, mask, label = build_rows(ex, enc)
        tokens, mask = tokens.to(device), mask.to(device)
        total, mean = score(forward(tokens), tokens, mask)
        correct += int(total.argmin().item() == label)
        correct_norm += int(mean.argmin().item() == label)
        if i % 1000 == 0 or i == len(examples):
            print(f"{i}/{len(examples)} | acc {correct / i:.4f} | acc_norm {correct_norm / i:.4f} | "
                  f"{time.time() - t0:.0f}s", flush=True)
    res = {"model": name, "n": len(examples), "acc": correct / len(examples),
           "acc_norm": correct_norm / len(examples)}
    print(json.dumps(res, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
