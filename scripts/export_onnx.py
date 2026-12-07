#!/usr/bin/env python
"""Export PureLands to ONNX for in-browser chat (onnxruntime-web), with a KV cache, and check it.

  python scripts/export_onnx.py --ckpt <local model folder or hf:...> --out runs/onnx

Graph:  input_ids (1, T) int64, past_key / past_value (L, 1, H, P, D) float
     -> logits (1, 50257) float for the LAST position, present_key / present_value (L, 1, H, P+T, D)
Feed the whole prompt once with P = 0, then one token at a time with the returned presents.
Writes model.onnx (fp32) and model_fp16.onnx, and compares both with the PyTorch model.
"""
import argparse
import json
import os
import sys
from dataclasses import fields

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from config import ModelConfig  # noqa: E402
from model import GPT, GPT2_VOCAB  # noqa: E402


def rms(x, w, eps):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)


def rope(x, cos, sin):
    half = x.size(-1) // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class Step(nn.Module):
    def __init__(self, gpt: GPT):
        super().__init__()
        self.g = gpt
        c = gpt.cfg
        self.H, self.D, self.eps = c.n_head, c.head_dim, c.norm_eps

    def forward(self, input_ids, past_key, past_value):
        g, H, D, eps = self.g, self.H, self.D, self.eps
        T = input_ids.shape[1]
        P = past_key.shape[3]
        pos = torch.arange(T, device=input_ids.device) + P
        cos = g.rope_cos[pos][None, None]       # (1, 1, T, D/2)
        sin = g.rope_sin[pos][None, None]
        kpos = torch.arange(P + T, device=input_ids.device)
        mask = kpos[None, :] <= pos[:, None]     # (T, P+T): causal, everything in the past is visible
        x = g.wte(input_ids)
        keys, vals = [], []
        for i, b in enumerate(g.blocks):
            a = b.attn
            h = rms(x, b.norm1.weight, eps)
            q = a.q(h).view(1, T, H, D).transpose(1, 2)
            k = a.k(h).view(1, T, H, D).transpose(1, 2)
            v = a.v(h).view(1, T, H, D).transpose(1, 2)
            q = rope(rms(q, a.q_norm.weight, eps), cos, sin)
            k = rope(rms(k, a.k_norm.weight, eps), cos, sin)
            k = torch.cat([past_key[i], k], dim=2)
            v = torch.cat([past_value[i], v], dim=2)
            keys.append(k)
            vals.append(v)
            att = (q.float() @ k.float().transpose(-1, -2)) * (D ** -0.5)     # scores + softmax in fp32
            att = att.masked_fill(~mask, float("-inf")).softmax(-1).to(v.dtype)
            y = (att @ v).transpose(1, 2).reshape(1, T, H * D)
            x = x + a.o(y)
            x = x + b.mlp(rms(x, b.norm2.weight, eps))
        x = rms(x[:, -1], g.norm_f.weight, eps)
        logits = F.linear(x, g.wte.weight).float()[:, :GPT2_VOCAB]   # full matrix: shared with the embedding
        cap = g.cfg.logit_softcap
        if cap:
            logits = cap * torch.tanh(logits / cap)
        return logits, torch.stack(keys), torch.stack(vals)


def dedupe_tied(path):
    """The exporter stores a transposed copy of the tied embedding for the output MatMul. Replace that
    MatMul with Gemm(x, wte, transB=1) and drop the copy (-45M params)."""
    import onnx
    from onnx import helper, numpy_helper
    m = onnx.load(path)
    inits = {i.name: i for i in m.graph.initializer}
    emb = next(n for n in m.graph.node if n.op_type == "Gather" and n.input[0] in inits).input[0]
    E = numpy_helper.to_array(inits[emb])
    for idx, n in enumerate(m.graph.node):
        if n.op_type != "MatMul" or n.input[1] not in inits:
            continue
        w = inits[n.input[1]]
        if list(w.dims) != [E.shape[1], E.shape[0]] or not np.array_equal(numpy_helper.to_array(w), E.T):
            continue
        gemm = helper.make_node("Gemm", [n.input[0], emb], list(n.output), name=n.name + "_tied", transB=1)
        m.graph.node.remove(n)
        m.graph.node.insert(idx, gemm)
        m.graph.initializer.remove(w)
        onnx.save(m, path)
        print(f"  tied output layer to {emb}: {os.path.getsize(path) / 1e6:.0f} MB")
        return
    print("  (no transposed embedding copy found)")


def load(src):
    if os.path.isdir(src):
        from safetensors.torch import load_file
        cfg = json.load(open(os.path.join(src, "config.json")))
        m = GPT(ModelConfig(**{k: v for k, v in cfg.items() if k in {f.name for f in fields(ModelConfig)}}))
        m.load_state_dict(load_file(os.path.join(src, "model.safetensors")))
        return m.eval()
    from sample import load_model
    return load_model(src, torch.device("cpu"))[0]


def check(path, model, ids):
    """Run prompt + 8 cached steps in onnxruntime and in PyTorch; return the worst logit difference."""
    import onnxruntime as ort
    s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    c = model.cfg
    fdt = np.float16 if "fp16" in path else np.float32
    pk = np.zeros((c.n_layer, 1, c.n_head, 0, c.head_dim), dtype=fdt)
    pv = pk.copy()
    seq = list(ids)
    worst = 0.0
    feed = np.array([seq], dtype=np.int64)
    for _ in range(9):
        logits, pk, pv = s.run(None, {"input_ids": feed, "past_key": pk, "past_value": pv})
        with torch.no_grad():
            ref = model(torch.tensor([seq]))[0][0, -1, :GPT2_VOCAB].numpy()
        worst = max(worst, float(np.abs(logits[0].astype(np.float32) - ref).max()))
        nxt = int(ref.argmax())
        seq.append(nxt)
        feed = np.array([[nxt]], dtype=np.int64)
    return worst


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--upload", help="HF model repo to upload onnx/model_fp16.onnx + onnx/model_q8.onnx to")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    model = load(args.ckpt)
    c = model.cfg
    ids = torch.tensor([[50256, 12982, 25, 15902, 0]])
    axes = {"input_ids": {1: "T"}, "past_key": {3: "P"}, "past_value": {3: "P"},
            "present_key": {3: "PT"}, "present_value": {3: "PT"}}

    def export(m, dtype, path):
        step = Step(m).eval()
        pk = torch.zeros(c.n_layer, 1, c.n_head, 0, c.head_dim, dtype=dtype)
        with torch.no_grad():
            torch.onnx.export(step, (ids, pk, pk.clone()), path, dynamo=False, opset_version=17,
                              input_names=["input_ids", "past_key", "past_value"],
                              output_names=["logits", "present_key", "present_value"], dynamic_axes=axes)
        print("exported", path, f"{os.path.getsize(path) / 1e6:.0f} MB")
        dedupe_tied(path)

    f32 = os.path.join(args.out, "model.onnx")
    f16 = os.path.join(args.out, "model_fp16.onnx")
    export(model, torch.float32, f32)
    import copy
    export(copy.deepcopy(model).half(), torch.float16, f16)

    # int8 weights (per-channel) for browsers without WebGPU: smaller and ~2.5x faster on CPU
    from onnxruntime.quantization import QuantType, quantize_dynamic
    q8 = os.path.join(args.out, "model_q8.onnx")
    quantize_dynamic(f32, q8, weight_type=QuantType.QInt8, per_channel=True, op_types_to_quantize=["MatMul"])
    print("exported", q8, f"{os.path.getsize(q8) / 1e6:.0f} MB")

    from chat_format import prompt_ids
    q = prompt_ids([], "Give me three tips for learning a new language.")
    print(f"fp32 max logit diff vs PyTorch: {check(f32, model, q):.2e}")
    print(f"fp16 max logit diff vs PyTorch: {check(f16, model, q):.2e}")
    print(f"q8   max logit diff vs PyTorch: {check(q8, model, q):.2e}  (int8: expected to be larger)")
    if args.upload:
        from huggingface_hub import HfApi
        api = HfApi()
        for f in (f16, q8):
            api.upload_file(path_or_fileobj=f, path_in_repo=f"onnx/{os.path.basename(f)}", repo_id=args.upload,
                            commit_message=f"browser model {os.path.basename(f)}")
            print(f"uploaded onnx/{os.path.basename(f)} -> {args.upload}")


if __name__ == "__main__":
    main()
