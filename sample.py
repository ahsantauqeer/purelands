#!/usr/bin/env python
"""Generate text with a PureLands checkpoint (uses a KV cache, so it's fast).

  python sample.py --ckpt hf:<user>/purelands-200m-base --prompt "The ocean is"
  python sample.py --ckpt runs/<run>/checkpoints/<file>.pt --temperature 0.7 --top-p 0.9 -n 3
  python sample.py --ckpt ... --interactive          # type prompts, empty line to quit

temperature: lower = safer and more repetitive, higher = more random (0 = always the top token).
top-k: only sample from the k most likely tokens.  top-p: from the smallest set covering p of the probability.
"""
import argparse

import tiktoken
import torch

from config import ModelConfig
from model import GPT, EOT_TOKEN, generate
from train import load_checkpoint_file, pick_amp_dtype, resolve_checkpoint


def load_model(source, device):
    ckpt = load_checkpoint_file(resolve_checkpoint(source))
    mcfg = ModelConfig(**ckpt["model_config"])
    model = GPT(mcfg)
    model.load_state_dict(ckpt["model"])
    info = {"step": ckpt.get("step"), "tokens_seen": ckpt.get("tokens_seen")}
    return model.to(device).eval(), info


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True, help="local .pt, folder, or hf:<user>/<repo>")
    p.add_argument("--prompt", default="The most important thing to understand about the human body is")
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("-n", "--num-samples", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-cache", action="store_true", help="disable the KV cache (slower; for checking)")
    p.add_argument("--interactive", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    model, info = load_model(args.ckpt, device)
    print(f"loaded PureLands checkpoint: step {info['step']}, {info['tokens_seen'] or 0:,} tokens seen")
    enc = tiktoken.get_encoding("gpt2")
    amp = pick_amp_dtype(device)

    def run(prompt):
        idx = torch.tensor([[EOT_TOKEN] + enc.encode_ordinary(prompt)] * args.num_samples, device=device)
        out = generate(model, idx, args.max_new_tokens, temperature=args.temperature, top_k=args.top_k,
                       top_p=args.top_p, use_cache=not args.no_cache, autocast_dtype=amp)
        for i in range(args.num_samples):
            toks = out[i, 1:].tolist()
            if EOT_TOKEN in toks[idx.size(1) - 1:]:               # stop at end of document
                toks = toks[:toks.index(EOT_TOKEN, idx.size(1) - 1)]
            print("-" * 60)
            print(enc.decode(toks))
        print("-" * 60)

    torch.manual_seed(args.seed)
    if args.interactive:
        while True:
            prompt = input("prompt> ").strip()
            if not prompt:
                break
            run(prompt)
    else:
        run(args.prompt)


if __name__ == "__main__":
    main()
