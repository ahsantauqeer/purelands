#!/usr/bin/env python
"""Export a PureLands checkpoint as a Hugging Face transformers model (trust_remote_code), check it, upload it.

  python scripts/export_hf.py --ckpt hf:<you>/purelands-200m-base --out runs/hf/PureLands-200M --card cards/base.md
  python scripts/export_hf.py --ckpt hf:<you>/purelands-200m-chat --out runs/hf/PureLands-200M-Chat --chat \
      --card cards/chat.md --repo <you>/PureLands-200M-Chat
The repo is created private; make it public on its Hugging Face settings page when you want to.
"""
import argparse
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch  # noqa: E402

CHAT_TEMPLATE = (
    "{{ eos_token }}{% for m in messages %}"
    "{% if m['role'] == 'system' %}{{ 'System: ' + m['content'] | trim + '\n\n' }}"
    "{% elif m['role'] == 'user' %}{{ 'User: ' + m['content'] | trim + '\n\nAssistant:' }}"
    "{% elif m['role'] == 'assistant' %}{{ ' ' + m['content'] | trim + eos_token }}{% endif %}"
    "{% endfor %}"
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--chat", action="store_true")
    p.add_argument("--card", help="README.md to include")
    p.add_argument("--repo", help="upload to this HF repo (private)")
    args = p.parse_args()

    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from sample import load_model

    model, info = load_model(args.ckpt, torch.device("cpu"))
    c = model.cfg
    os.makedirs(args.out, exist_ok=True)
    for f in ("configuration_purelands.py", "modeling_purelands.py"):
        shutil.copy(os.path.join(ROOT, "hf_export", f), os.path.join(args.out, f))
    cfg = {"architectures": ["PureLandsForCausalLM"], "model_type": "purelands",
           "auto_map": {"AutoConfig": "configuration_purelands.PureLandsConfig",
                        "AutoModelForCausalLM": "modeling_purelands.PureLandsForCausalLM"},
           "n_layer": c.n_layer, "d_model": c.d_model, "n_head": c.n_head, "d_mlp": c.d_mlp,
           "vocab_size": c.vocab_size, "block_size": c.block_size, "rope_base": c.rope_base,
           "norm_eps": c.norm_eps, "logit_softcap": c.logit_softcap, "bos_token_id": 50256,
           "eos_token_id": 50256, "pad_token_id": 50256, "tie_word_embeddings": True, "torch_dtype": "float32"}
    json.dump(cfg, open(os.path.join(args.out, "config.json"), "w"), indent=2)
    json.dump({"bos_token_id": 50256, "eos_token_id": 50256, "pad_token_id": 50256, "do_sample": True,
               "temperature": 0.7, "top_p": 0.9, "top_k": 50, "repetition_penalty": 1.1},
              open(os.path.join(args.out, "generation_config.json"), "w"), indent=2)
    sd = {k: v.contiguous() for k, v in model.state_dict().items()}
    save_file(sd, os.path.join(args.out, "model.safetensors"), metadata={"format": "pt"})

    tok = AutoTokenizer.from_pretrained("openai-community/gpt2")
    tok.pad_token = tok.eos_token
    if args.chat:
        tok.chat_template = CHAT_TEMPLATE
    tok.save_pretrained(args.out)
    if args.card:
        shutil.copy(args.card, os.path.join(args.out, "README.md"))

    # --- check: same logits as the training code ---
    hf = AutoModelForCausalLM.from_pretrained(args.out, trust_remote_code=True).eval()
    ids = torch.tensor([[50256] + tok.encode("The most important thing to understand about the human body is")])
    with torch.no_grad():
        a = model(ids, all_logits=True)[0][..., :50257]
        b = hf(ids).logits[..., :50257]
    diff = (a - b).abs().max().item()
    print(f"max logit difference vs training code: {diff:.2e}")
    if diff > 1e-3:
        sys.exit("export check FAILED")
    if args.chat:
        msgs = [{"role": "user", "content": "What is the capital of France?"}]
        x = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        from chat_format import prompt_ids
        assert x["input_ids"][0].tolist() == prompt_ids([], msgs[0]["content"]), "chat template mismatch"
        out = hf.generate(**x, max_new_tokens=60)
        print("chat check:", tok.decode(out[0, x["input_ids"].size(1):], skip_special_tokens=True))
    else:
        out = hf.generate(ids, max_new_tokens=40)
        print("generate check:", tok.decode(out[0, 1:]))

    if args.repo:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(args.repo, private=True, exist_ok=True)
        api.upload_folder(folder_path=args.out, repo_id=args.repo, commit_message="PureLands export")
        print(f"uploaded: https://huggingface.co/{args.repo} (private)")


if __name__ == "__main__":
    main()
