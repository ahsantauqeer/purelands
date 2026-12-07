---
license: apache-2.0
language:
- en
library_name: transformers
pipeline_tag: text-generation
datasets:
- HuggingFaceFW/fineweb-edu
tags:
- pretrained
- from-scratch
- muon
model-index:
- name: PureLands-200M
  results:
  - task:
      type: text-generation
    dataset:
      name: HellaSwag (validation, 10,042)
      type: Rowan/hellaswag
    metrics:
    - type: acc_norm
      value: 32.05
    - type: acc
      value: 29.70
---

# PureLands-200M

PureLands-200M is a 201M-parameter base language model, trained from scratch on 2.27B tokens of FineWeb-Edu for about $10 of rented GPU time. It beats GPT-2 small (124M) on HellaSwag after training on less than a quarter as many tokens.

| Model | Params | Training tokens | HellaSwag acc | HellaSwag acc_norm |
|---|---|---|---|---|
| **PureLands-200M** | 201M | 2.27B | **29.70** | **32.05** |
| GPT-2 small | 124M | about 10B | 28.56 | 29.75 |

Both models were scored with the same code on the full HellaSwag validation set (10,042 examples).

This is a **base model**: it continues text and doesn't follow instructions. For a chat version, see [PureLands-200M-Chat](https://huggingface.co/ahsan1339/PureLands-200M-Chat).

**Code and full write-up:** [github.com/ahsantauqeer/purelands](https://github.com/ahsantauqeer/purelands)

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "ahsan1339/PureLands-200M"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, trust_remote_code=True)

ids = tok("<|endoftext|>Photosynthesis is", return_tensors="pt").input_ids
out = model.generate(ids, max_new_tokens=100)
print(tok.decode(out[0, 1:]))
```

**Prompt format:** start prompts with `<|endoftext|>`, which the model saw before every training document.

**Remote code:** `trust_remote_code=True` is needed because the architecture is custom (a short `modeling_purelands.py` in this repo).

**Limitations of the loader:**
- No KV cache, so generation recomputes the context at every step. That's fine for a model this size.
- No padded batches.
- Maximum context of 1,024 tokens.

## Architecture

A Llama-style decoder-only transformer:

| | |
|---|---|
| Layers | 16 |
| Width | 896 |
| Attention heads | 14 (head size 64) |
| MLP | SwiGLU, hidden size 2,432 |
| Normalization | RMSNorm (pre-norm), plus QK-norm on the queries and keys |
| Positions | RoPE (base 10,000) |
| Embeddings | tied input/output |
| Output | logit soft-cap of 30 |
| Biases | none |
| Vocabulary | GPT-2 BPE (50,257 tokens, padded to 50,304) |
| Context | 1,024 tokens |

## Training

- **Data:** FineWeb-Edu `sample-10BT`, of which 2.27B tokens were used. Validation documents (10M tokens) were removed from the training data by hash.
- **Optimizers:**
  - Muon (learning rate 0.01, Nesterov momentum 0.95) for all weight matrices.
  - AdamW (learning rate 6e-3, betas 0.9/0.95) for the embeddings and norms.
  - Both learning rates were chosen by a sweep on a 73M-parameter proxy model.
- **Schedule:** warmup–stable–decay: 100 warmup steps, then the learning rate falls linearly to 0 over the last 20% of steps.
- **Batch and length:** 524,288 tokens per step, 4,324 steps.
- **Hardware:**
  - One NVIDIA H200, bf16 with `torch.compile`.
  - About 298k tokens per second, which is 42% of the GPU's peak compute.
  - About 2.1 hours of training.
- **Final validation loss:** 3.002.

## Limitations

- This is a small model trained on a small budget:
  - It writes fluent, educational-style prose, but often states false facts.
  - It can repeat itself.
  - It has no instruction-following ability.
- It has had no safety tuning, so it may produce biased or incorrect text. Don't rely on it for facts.

## License

- **Weights and code:** Apache-2.0.
- **Training data:** FineWeb-Edu is released under ODC-BY.
