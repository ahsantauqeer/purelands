# PureLands results

PureLands-200M is a Llama-style base language model trained from scratch, on 2026-12-07, using one rented H200 GPU.

| Model | Params | Training tokens | Final val loss | HellaSwag acc | HellaSwag acc_norm |
|---|---|---|---|---|---|
| **PureLands-200M** | 201M | **2.27B** (FineWeb-Edu) | **3.002** | **29.70%** | **32.05%** |
| GPT-2 Small | 124M | about 10B (WebText) | not comparable | 28.56% | 29.75% |

- **HellaSwag test:** all 10,042 examples of the validation split, scored the same way for both models and run on the same GPU (an RTX 4090).
- **acc_norm:** scores each answer ending by its average loss per token, which keeps long endings from being penalised.
- **Result:** PureLands beats GPT-2 small by **+2.3 points acc_norm** and +1.1 points acc, despite training on less than a quarter of the tokens.
- **The validation loss can't be compared with GPT-2's**, because the two models were scored on different data.

## Chat version (PureLands-200M-Chat)

The base model was fine-tuned for 1 epoch on [smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk): 460k conversations, 418M tokens, of which 303M are trained-on assistant tokens. Training took 29 minutes on one H100 (`finetune.py`).

- **Validation loss on held-out replies:** 2.375 before fine-tuning, **1.323** after.
- **HellaSwag:** 32.22 acc_norm and 29.50 acc, essentially unchanged from the base model, so no regression.
- **Answers:** short questions get correct answers ("The capital of France is Paris."). Asked for tips, it gives well-formatted numbered lists, and it can write short poems.
- **Failures:**
  - It invents personas when asked "Who are you?".
  - Its procedural details are unreliable; for example, its tea recipe is wrong.
- **Try it:** [in your browser](https://huggingface.co/spaces/ahsan1339/purelands-chat), or run `python chat.py` in this repo.

## Hugging Face (transformers) repos

Both repos load with `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)`. Their outputs match the training code exactly: the maximum logit difference is 0.

- [ahsan1339/PureLands-200M](https://huggingface.co/ahsan1339/PureLands-200M): the base model, public.
- [ahsan1339/PureLands-200M-Chat](https://huggingface.co/ahsan1339/PureLands-200M-Chat): the chat model, public. It includes a chat template and the `onnx/` browser builds.

## The model

- **Architecture:** a decoder-only transformer with 16 layers, width 896, and 14 attention heads of size 64.
  - SwiGLU feed-forward layers (hidden size 2432).
  - RoPE position encoding, RMSNorm normalization, and QK-norm.
  - Tied input/output embeddings and a logit soft-cap of 30.
- **Tokenizer:** GPT-2's (vocabulary 50,304), with a context length of 1,024 tokens.
- **Data:** FineWeb-Edu `sample-10BT`, tokenized into 3.5B training tokens and 10M validation tokens. 325 training documents that duplicated validation documents were removed.
- **Optimizers:** Muon (learning rate 0.01) for the weight matrices; AdamW (learning rate 6e-3) for the embeddings and normalization weights.
- **Training:**
  - Batch of 524,288 tokens; 4,324 steps.
  - Warmup–stable–decay learning-rate schedule: 100 warmup steps, with the learning rate falling to zero over the last 20% of steps.
  - bf16 precision with `torch.compile`.
  - About 298,000 tokens per second, which is 41.6% of the GPU's peak compute.
  - No instability and no rollbacks.
- **Weights:** stored in the private Hugging Face repo `ahsan1339/purelands-200m-base`, at `purelands-200m-main/purelands_full_step004324.pt`.

## Validation-loss curve

| Step | 750 | 1000 | 1500 | 2000 | 2500 | 3000 | 3500 (decay starts) | 4000 | 4324 (end) |
|---|---|---|---|---|---|---|---|---|---|
| Val loss | 3.473 | 3.393 | 3.283 | 3.215 | 3.176 | 3.141 | 3.108 | 3.037 | **3.002** |

The final learning-rate decay (steps 3459–4324) brought the loss down about 0.1. The full per-step log is in `purelands-200m-main/log.csv` in the Hugging Face repo.

## Samples

Settings: temperature 0.8, top-k 50, top-p 0.95, 150 new tokens. The samples are unedited and cut for length.

> **In 1905, Albert Einstein** proposed a theory in which photons and particles emitted by the sun would travel through space in a curved path. In order to prove his theory, Einstein conducted experiments in laboratories and found that photons did not travel through space in a straight line. … In 1916, Albert Einstein published the famous General Theory of Relativity, which provided a description of the motion of particles in space. … This was the first major discovery in physics since Newton's time and forever changed the way we think about the universe.

> **The best way to learn a new language is** to study it in its simplest form, not by reading a textbook or listening to a lecture. Learning a new language involves making connections between the language you learn and the world around you. Here are some tips to help you get started: 1. Familiarize yourself with the target language before you start speaking or writing. 2. Practice speaking the language with other people, and by yourself. …

> **Photosynthesis is the process by which** plants turn carbon dioxide into food. Photosynthesis is the process by which plants convert carbon dioxide into food. Photosynthesis is the process by which plants convert carbon dioxide into food. …

**What the samples show:**
- **Strengths:** the model writes fluent, well-formed text in an educational style.
- **Facts:** they are often wrong. For example, it mixes up the 1905 papers with General Relativity.
- **Repetition:** it sometimes repeats itself, as in the photosynthesis sample.

All of this is expected for a 200M base model with no fine-tuning. All eight samples are in `eval/samples.txt` in the Hugging Face repo.

## LR sweep (Phase 3)

The sweep used a smaller proxy model (8 layers × 640), trained for 200M tokens per run on Kaggle's free 2× T4 GPUs.

| Muon LR | AdamW LR | Final val loss |
|---|---|---|
| **0.01** | **0.006** | **3.8221 (chosen)** |
| 0.01 | 0.003 | 3.8638 |
| 0.02 | 0.003 (the plan's defaults) | 3.8659 |
| 0.04 | 0.003 | 3.8824 |
| 0.01 | 0.001 | 4.0349 |

0.006 was the highest AdamW learning rate tested, so a higher one might do slightly better.

## Cost and compute

| Step | Where | Cost |
|---|---|---|
| Data preparation | Kaggle CPU | free |
| LR sweep | Kaggle 2× T4 | free |
| Main training: smoke test plus 2.27B tokens, about 2.6 h of pod time | RunPod H200, community cloud, $3.59/h | about $9.9 |
| HellaSwag and samples | RunPod RTX 4090, secure cloud, $0.89/h | about $0.1 |
| Chat fine-tune: one failed attempt on a faulty community H200, then the real run | RunPod H200 community, then H100 secure ($4.39/h) | about $3.2 |

## Deviations from the plan

- **Fewer tokens than planned:** 2.27B instead of 3B.
  - Community H100s were out of stock, so the run used an H200 at $3.59/h.
  - Pod startup (pulling the image and downloading the data) also used part of the budget.
- **Learning rates:** Muon 0.01 and AdamW 6e-3, from the sweep, instead of the plan's defaults (0.02 and 3e-3).
- **Code distribution:** the code was shipped through a private Hugging Face repo, and the data through a Kaggle job's output.
- **HellaSwag data source:** loaded from Hugging Face (`Rowan/hellaswag`), because the GitHub URL returned a 404 error.
- **Initial loss:** about 16.1 instead of 10.83. This comes from the tied embeddings combined with the zero-initialised output projections. It was harmless: the loss passed 6.8 within 30 steps.
