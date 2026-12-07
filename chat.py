#!/usr/bin/env python
"""Chat with PureLands in the terminal.

  python chat.py                                    # downloads hf:<you>/purelands-200m-chat
  python chat.py --ckpt runs/sft/purelands-200m-chat.pt
Commands: /reset clears the conversation, empty line quits.
"""
import argparse

import torch

from chat_format import prompt_ids, reply
from sample import load_model
from train import pick_amp_dtype


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=None, help="default hf:<you>/purelands-200m-chat")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--max-new-tokens", type=int, default=300)
    p.add_argument("--system", default=None, help="optional system message")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    ckpt = args.ckpt
    if ckpt is None:
        from huggingface_hub import whoami
        ckpt = f"hf:{whoami()['name']}/purelands-200m-chat"
    device = torch.device(args.device)
    model, _ = load_model(ckpt, device)
    amp = pick_amp_dtype(device)
    print("PureLands chat - a 200M model: expect mistakes. /reset to start over, empty line to quit.")
    history = []
    while True:
        q = input("\nYou: ").strip()
        if not q:
            break
        if q == "/reset":
            history = []
            print("(conversation cleared)")
            continue
        a = reply(model, prompt_ids(history, q, args.system), max_new_tokens=args.max_new_tokens,
                  temperature=args.temperature, top_p=args.top_p, autocast_dtype=amp)
        print(f"PureLands: {a}")
        history += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]


if __name__ == "__main__":
    main()
