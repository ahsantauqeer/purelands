---
license: apache-2.0
language:
- en
library_name: transformers
pipeline_tag: text-generation
base_model: ahsan1339/PureLands-200M
datasets:
- HuggingFaceTB/smol-smoltalk
tags:
- chat
- sft
- from-scratch
---

# PureLands-200M-Chat

PureLands-200M-Chat is a small chat model, made by fine-tuning [PureLands-200M](https://huggingface.co/ahsan1339/PureLands-200M) (a 201M-parameter model trained from scratch on 2.27B tokens) on SmolTalk conversations.

It answers questions, gives step-by-step tips, writes short poems and follows simple instructions. It's a 200M model, though, so expect confident mistakes.

**[Try it in your browser →](https://huggingface.co/spaces/ahsan1339/purelands-chat)**

The model runs locally in your browser on your GPU (WebGPU) or your CPU. The `onnx/` folder holds the browser builds: `model_fp16.onnx` and `model_q8.onnx`, both with a KV cache.

| | Base | Chat |
|---|---|---|
| Validation loss on held-out SmolTalk replies | 2.375 | **1.323** |
| HellaSwag acc_norm (10,042 examples) | 32.05 | 32.22 |
| HellaSwag acc | 29.70 | 29.50 |

HellaSwag is essentially unchanged, so chat tuning didn't damage what the model learned in pre-training.

**Code and full write-up:** [github.com/ahsantauqeer/purelands](https://github.com/ahsantauqeer/purelands)

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "ahsan1339/PureLands-200M-Chat"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, trust_remote_code=True)

msgs = [{"role": "user", "content": "Give me three tips for learning a new language."}]
x = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
out = model.generate(**x, max_new_tokens=300)
print(tok.decode(out[0, x["input_ids"].size(1):], skip_special_tokens=True))
```

The default sampling settings are in `generation_config.json`: temperature 0.7, top-p 0.9, repetition penalty 1.1.

**Chat format:** the chat template produces

```
<|endoftext|>User: {message}\n\nAssistant: {reply}<|endoftext|>User: ...
```

- An optional `System: ...\n\n` line can come first.
- Every reply ends with `<|endoftext|>`, which is also the stop token.

## Example outputs

These are unedited samples (temperature 0.7):

> **User:** What is the capital of France?
> **Assistant:** The capital of France is Paris.

> **User:** Give me three tips for learning a new language.
> **Assistant:** Here are three tips for learning a new language:
> 1. **Start with the basics**: Begin by reading books, watching videos, and speaking with native speakers or tutors…
> 2. **Practice regularly**: The more you practice your language, the more comfortable it becomes…
> 3. **Learn by doing**: Rather than trying to learn everything at once, focus on developing a strong foundation…

> **User:** Write a short poem about the ocean.
> **Assistant:** In twilight's hush, where the sun dips below the horizon, / A vast, shimmering sea stretches before, / A world that is both familiar and unknown, / Where the waves' fury stirs, and the sky's darkening.

**Typical failures:**
- **Made-up personas:** asked "Who are you?", it may invent a persona, such as a photographer named Emily. SmolTalk contains role-play conversations.
- **Wrong details:** its how-to steps can be wrong; its tea recipe is not one to follow.

## Training

- **Data:** [smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk), 460k conversations. That's 418M tokens, of which 303M are assistant replies that the model was trained on.
  - The user and system turns are masked out of the loss.
  - Conversations are packed into 1,024-token rows.
- **Length:** 1 epoch, 3,187 steps of 131,072 tokens each.
- **Optimizers:** the same as in pre-training, at lower learning rates. Muon at 0.002 for the matrices; AdamW at 6e-4 for the embeddings and norms.
- **Schedule:** 30 warmup steps, then a linear decay to 0.
- **Hardware:** one H100, bf16 with `torch.compile`, about 268k tokens per second, about 29 minutes.

## Limitations

- **Size limits:** this is a 200M-parameter model with a 1,024-token context:
  - It often states false facts with confidence.
  - It loses track of long conversations.
  - It can't do real reasoning or maths.
- **No safety tuning:** it has had no RLHF or other safety training. Don't use it for anything where correctness or safety matters.
- **Loader:** the custom loader has no KV cache and doesn't support padded batches.

## License

- **Weights and code:** Apache-2.0.
- **Training data:**
  - FineWeb-Edu (pre-training) is released under ODC-BY.
  - SmolTalk (fine-tuning) is released under Apache-2.0.
