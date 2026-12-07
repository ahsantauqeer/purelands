# PureLands: technical write-up

This is the full account of how I built PureLands: what I did, why I made each choice, what broke and what came out of it. It goes in the same order I did the work, from an empty folder to a chat model running in a browser tab.

**Contents**
1. [Goal and constraints](#1-goal-and-constraints)
2. [The model](#2-the-model)
3. [The data](#3-the-data)
4. [Optimizers and the learning-rate sweep](#4-optimizers-and-the-learning-rate-sweep)
5. [The training loop](#5-the-training-loop)
6. [Infrastructure: free compute, paid compute, and gluing them together](#6-infrastructure)
7. [The main run](#7-the-main-run)
8. [Evaluation](#8-evaluation)
9. [Chat fine-tuning](#9-chat-fine-tuning)
10. [Exporting to Hugging Face transformers](#10-exporting-to-hugging-face-transformers)
11. [Running in the browser](#11-running-in-the-browser)
12. [The chat UI](#12-the-chat-ui)
13. [Cost](#13-cost)
14. [Lessons and what I'd do differently](#14-lessons-and-what-id-do-differently)

---

## 1. Goal and constraints

I wanted to train a real language model from scratch and understand every line of it. The target:

- **About 200M parameters**, decoder-only, trained from random weights. I didn't fine-tune anyone else's checkpoint.
- **Beat GPT-2 Small on HellaSwag.** GPT-2 Small has 124M parameters and was trained on about 10B tokens. The goal was acc_norm in the low-to-mid 30s; GPT-2 Small gets ~29.75.
- **About $9 of GPU credit** for the main run. Everything else (data prep, debugging, hyperparameter search) had to run on free compute.
- **Plain PyTorch**, on a single GPU, written to be read rather than to be clever. I used no HF Trainer, Lightning or DeepSpeed.

The budget drove almost every decision. At roughly 1B tokens per GPU hour, $9 buys about 2.5–3B tokens. So the whole design aims to get as much out of a short run as possible: the architecture choices that keep training stable, an optimizer that converges fast, and a training loop that can't burn money by accident.

I also chose **not** to use several tricks from recent speedrun-style models: value embeddings, U-Net skips, ReLU², document masking, FP8 and multi-token prediction. Each might help a bit. But I wanted a clean, standard Llama-style baseline that I fully understood, and every extra trick is one more thing that can quietly go wrong in a run I can only afford once.

## 2. The model

`model.py`, `config.py`

| | |
|---|---|
| Layers | 16 |
| Width (`d_model`) | 896 (7 × 128, a tensor-core-friendly size) |
| Attention | 14 heads × 64, standard multi-head attention (no GQA) |
| MLP | SwiGLU, hidden size 2432 (≈ ⅔ · 4 · 896, rounded up to a multiple of 128) |
| Positions | RoPE, base 10,000 |
| Norms | RMSNorm before each block and before the output layer; **QK-norm** on queries and keys |
| Embeddings | Tied input/output |
| Output | Logit soft-cap: `30 · tanh(logits / 30)`, in fp32 |
| Vocabulary | GPT-2 BPE, 50,257 tokens padded to 50,304 |
| Context | 1,024 tokens |
| Biases / dropout | None / 0 |

**Parameters:**
- Each layer has about 3.21M attention parameters and 6.54M MLP parameters, about 9.75M in total.
- 16 layers come to about 156M, and the embedding adds 45.1M.
- That's **201M** in total. A test checks this number.

**Why these choices:**
- **RoPE and RMSNorm** are the modern defaults. RoPE gives attention relative positions for free. RMSNorm is a cheaper LayerNorm and works just as well.
- **QK-norm and the logit soft-cap** are stability insurance.
  - QK-norm normalizes queries and keys per head, so attention scores can't explode.
  - The soft-cap keeps the output logits in (−30, 30).
  - Loss spikes are the classic way a small-budget run dies. Both cost almost nothing at run time.
- **SwiGLU** gives a better MLP at the same parameter count.
- **Tied embeddings** save 45M parameters. That's a big fraction of a 200M model, and for a short run I'd rather spend those parameters in the transformer blocks.
- **Zero-initialised output projections.** The attention output and MLP down-projection in every block start at zero, so each block starts as a pass-through. Training starts from a simple, well-conditioned function and grows from there.
- **The vocabulary is padded** to a multiple of 128 so the output matmul maps cleanly onto the GPU.
- **Attention** uses `F.scaled_dot_product_attention(is_causal=True)`, which dispatches to FlashAttention on Hopper GPUs.

**A surprise at initialisation.** The textbook expectation is a step-0 loss of ln(50,304) ≈ 10.83, but mine was **~16.1**. It took me a moment to see why.
1. At step 0 every block is a pass-through, so the final hidden state is just the token's own embedding `e`, rescaled to unit RMS by the final RMSNorm.
2. With tied weights, the logit for "next token = this same token" is that normalized vector's dot product with `e` itself. That's `||e||² / rms(e) = 0.02 · 896 ≈ 18`, which the soft-cap squashes to about 16.
3. Every other token's logit is close to zero, so the untrained model confidently predicts "the next token repeats this one".

This is harmless: the loss was below 6.8 within 30 steps. Setting `embed_init_std=0.001` brings the initial loss back to 10.83, but I kept the standard init and wrote the test to check the value the maths predicts.

## 3. The data

`prepare_data.py`, `data.py`

- **Source:** FineWeb-Edu, `sample-10BT`, streamed with `datasets`.
  - FineWeb-Edu is web text filtered for educational value.
  - For a small model on a small budget, data quality matters far more than quantity, and this is the best open dataset I know of for that.
- **Tokenizer:** GPT-2 BPE through `tiktoken`, with `<|endoftext|>` (50256) before each document as a separator.
  - I reused GPT-2's tokenizer instead of training my own. It's good enough, it's fast, and it makes the comparison with GPT-2 Small cleaner.
- **Amounts:**
  - 10M validation tokens (9,671 documents) taken from the start of the stream.
  - Then 3.5B training tokens (3,409,223 documents).
  - That's more than the run could ever consume, so the data never repeats.
  - **325 training documents that exactly duplicated a validation document were dropped**, so the validation loss measures generalisation, not memorisation.
- **Format:** 35 shards of 100M tokens each. Each shard is a 256 × int32 header (magic number, version, token count) followed by raw `uint16` tokens.
- **Loader:**
  - It memory-maps the shards and reads them in order as contiguous chunks of B·T+1 tokens, with the targets shifted by one.
  - Its whole state is `(shard index, position)`, which makes resuming from a checkpoint exact.

Tokenizing took **22 minutes** on a free Kaggle CPU session. One quirk: the streaming library left background threads alive, so the Python process hung at exit after printing `VERIFY: OK`. Kaggle then showed the job as "running" forever. The fix was a blunt `os._exit(0)` once everything was written and verified.

## 4. Optimizers and the learning-rate sweep

`muon.py`, `scripts/sweep.py`

**Two optimizers:**

| Parameters | Optimizer | Why |
|---|---|---|
| All 2D weight matrices inside blocks (q, k, v, o, gate, up, down) | **Muon** | Converges noticeably faster than AdamW per token. With a fixed token budget, that's free quality |
| Embedding (tied with the output layer) and RMSNorm gains | AdamW (β = 0.9, 0.95; no weight decay) | Muon is designed for hidden matrices; embeddings and 1-D gains are better served by Adam |

**How Muon works:**
1. It takes the Nesterov momentum of the gradient.
2. It orthogonalises that momentum with 5 Newton–Schulz iterations in bf16. These are just matmuls, no SVD, and they push every direction of the update by the same amount.
3. It scales the update by `sqrt(max(1, rows/cols))`, so learning rates transfer between matrix shapes.

I wrote my own version (~60 lines) from the published reference. A unit test checks that the Newton–Schulz output is close to orthogonal.

**The sweep.** The starting LRs were Muon 0.02 and AdamW 3e-3. Rather than trust them, I swept on a **proxy model**: the same design at 8 layers × 640 (about 73M parameters), 200M tokens per run, with the same seed and data order. The sweep ran for free on Kaggle's 2× T4, two runs in parallel (one per GPU), at about 2–2.4 hours per run. A ~10M-parameter debug run went first, to make sure the loss fell and the samples turned into words.

| Muon LR | AdamW LR | Final val loss |
|---|---|---|
| **0.01** | **0.006** | **3.8221** ✅ |
| 0.01 | 0.003 | 3.8638 |
| 0.02 | 0.003 | 3.8659 |
| 0.04 | 0.003 | 3.8824 |
| 0.01 | 0.001 | 4.0349 |

**Decision:** I used Muon 0.01 and AdamW 6e-3 for the real run. The AdamW result is the bigger finding: going from 3e-3 to 6e-3 gained 0.04 in loss, and 1e-3 was clearly bad. 6e-3 was the edge of my grid, so the true optimum might be higher still. I didn't spend another 2 hours of sweep to find out.

## 5. The training loop

`train.py`

**Batch and precision:**
- 524,288 tokens per optimizer step (512 sequences × 1,024), reached with gradient accumulation.
- The micro-batch is the largest power of two that fits, found automatically on the GPU.
- Training uses bf16 autocast with fp32 master weights. The T4s have no bf16, so they used fp16 with a `GradScaler`.
- Speed settings: `torch.compile`, TF32, fused AdamW, and pinned, non-blocking data transfers.
- Gradients are clipped to a global norm of 1.0.

**Schedule: warmup–stable–decay (WSD).**
1. A 100-step linear warmup.
2. A constant learning rate until 80% of the token target.
3. A linear decay to zero over the last 20%.

I chose WSD over cosine because the target length isn't known in advance (see the budget controller below), and WSD can be ended at any point. If the money runs out early, `--decay-now N` resumes from a checkpoint and starts the decay immediately. The checkpoint at the end of the stable phase is still a good model.

**The budget controller.** This is the part I'm proudest of. I give the trainer the GPU's hourly price and a dollar budget; I don't choose a token count.
1. Between steps 20 and 50, after compile and warmup, it measures real throughput.
2. It sets the token target to `budget / price × 3600 × tokens_per_sec × 0.97`, rounded to whole steps. It prints the target, the end time and the expected cost.
3. Every 100 steps during the stable phase, it re-projects the cost and shrinks the target if needed. The target is frozen once decay starts.
4. If elapsed time passes 105% of the budgeted hours, it saves, uploads and exits cleanly.
5. If throughput is below 200k tokens/s, it refuses to continue at all. A slow run should be debugged on free compute, not paid for.

**Crash safety:**
- **Checkpoints:** every 30 minutes, plus a final one. Each contains the model, all optimizer state, step, tokens seen, the data-loader position, RNG state and the token target. A background thread uploads them to a private Hugging Face repo, so a dead pod loses at most 30 minutes.
- **Resume:** `--resume <path | hf:repo>` restores everything exactly. A test checks that a save → resume continues with the same loss as an uninterrupted run.
- **Loss-spike watchdog:**
  - It keeps an in-RAM snapshot every 200 steps.
  - If the loss is NaN, or above 1.5× its moving average for 3 steps in a row, it rolls back to the snapshot and skips past the offending data.
  - If that happens more than three times, it saves and stops.
- **Smoke mode:** `--smoke` compiles, trains 30 steps, saves, reloads, trains 10 more, uploads, and prints PASS/FAIL with the throughput and projected tokens. It costs about 3 minutes of paid time and catches almost everything that could go wrong on a fresh machine.

**Logging:**
- Every 10 steps: loss, LR, gradient norm, tokens/s, MFU, tokens seen and dollars spent.
- Every 250 steps: validation loss on a fixed 5M-token slice.
- Every 1,000 steps: a sample generation.
- Everything goes to stdout and a CSV file.

**Tests.** The suite runs on CPU in about a minute. It covers:
- the parameter count;
- the initial loss;
- that a tiny model overfits one batch to near zero;
- exact resume;
- the schedule at warmup, stable and decay points, including `--decay-now`;
- that Muon's Newton–Schulz output is orthogonal;
- shard boundaries and resume in the data loader;
- the budget maths;
- the chat format and streaming.

Before spending a cent, I also ran the whole pipeline end to end on my laptop on a tiny slice: tokenize → train → resume → decay → sample → HellaSwag.

## 6. Infrastructure

My own PC has no NVIDIA GPU, so all real compute ran somewhere else:

| Job | Where | Cost |
|---|---|---|
| Tokenizing 3.5B tokens | Kaggle CPU notebook | free |
| Debug run and LR sweep | Kaggle 2× T4 | free |
| Main pre-training run | RunPod H200 | paid |
| Evaluation | RunPod RTX 4090 | paid (cents) |
| Chat fine-tune | RunPod H100 | paid |

**I automated the whole thing from my terminal**, so I wasn't clicking through notebooks or sitting in a web terminal.
- **`scripts/kaggle_auto.py`** uses the Kaggle API to push the code as a dataset, start the data-prep and sweep kernels, poll their status, and fetch their outputs. It can chain them: wait for data prep, check the manifest, then start the sweep automatically.
- **`scripts/runpod_auto.py`** uses RunPod's GraphQL API:
  - It checks prices and stock and launches a pod with the right GPU, image and environment variables. Its `launch-wait` mode retries until stock appears.
  - A `watch` loop tracks the running cost and **terminates the pod if it passes a hard dollar cap**.
- **The pod runs unattended.** Its start command runs `scripts/runpod_run.sh`:
  1. Fetch the code.
  2. Set up and run the tests.
  3. Run the smoke test.
  4. Run the main training.
  5. Upload the log.
  6. Remove itself with `runpodctl remove pod`.

  So the pod stops billing the moment the work is done, even if my laptop is asleep. The evaluation and fine-tuning jobs have their own versions (`runpod_eval.sh`, `runpod_sft.sh`).
- **Moving code and data around:**
  - Code went to every machine through a private Hugging Face repo (`scripts/push_code_to_hf.py`).
  - The Kaggle API can't attach secrets to a kernel, so the Kaggle jobs had no Hugging Face access. The tokenized shards therefore stayed as the Kaggle job's output, and the pod downloaded them with the Kaggle API.
  - Checkpoints, logs and evaluation results all went to Hugging Face.
- **Secrets** live only in environment variables (`HF_TOKEN`, `RUNPOD_API_KEY`, `KAGGLE_API_TOKEN`). On Windows, `scripts/setup_windows.ps1` prompts for them with hidden input. On the pods they're passed as pod environment variables. They never appear in files or logs.

## 7. The main run

**Choosing the GPU.** The plan assumed a community-cloud H100 at about $2.69/h, but when I was ready they were out of stock. The launcher kept retrying and kept getting a supply error. The options were:
- an H100 on secure cloud at $4.39/h;
- an H100 NVL at $3.19/h, with low stock;
- **an H200 on community cloud at $3.59/h**.

I took the H200. It has the same Hopper compute with more memory bandwidth, and it was the cheapest per token of the options actually available.

**The run (2026-12-07):**
- 4,324 steps × 524,288 tokens = **2.27B tokens**.
- About **298k tokens/s** at **41.6% MFU**, with `torch.compile` and bf16.
- No loss spikes and no watchdog rollbacks.
- About 2.6 hours of pod time, including setup and the smoke test.

| Step | 750 | 1000 | 1500 | 2000 | 2500 | 3000 | 3500 (decay) | 4000 | 4324 |
|---|---|---|---|---|---|---|---|---|---|
| Val loss | 3.473 | 3.393 | 3.283 | 3.215 | 3.176 | 3.141 | 3.108 | 3.037 | **3.002** |

The decay phase (steps 3,459–4,324) is clearly visible. It took about 0.1 off the loss in the last 20% of training, which is the usual WSD signature.

**Why 2.27B and not 3B?**
- My target was 3B tokens. The H200's price and pod startup time ate into it: pulling the image and downloading 7 GB of shards are billed but don't train.
- That exposed **a bug in my budget controller**: it started its clock when the training script started, not when the pod started. So it budgeted the full $8 for training alone, and the real pod cost came to about $9.90, more than my balance at the time.
  - The watchdog would have killed the pod just before the decay finished.
  - I topped up my credit and let the run finish as planned.
  - The fix is to measure from the pod's uptime, not the script's start time. `--reset-budget-clock` and the resume-time `--max-tokens` handling came out of this.

**Should I have continued to 4B?** I considered it. But the decay had already finished, so continuing would need a re-warmup and a second decay, about $7 more for maybe a few hundredths of loss. I spent that money on the chat fine-tune instead, which changed what the model can *do* far more than 1.7B more pre-training tokens would have.

## 8. Evaluation

`eval_hellaswag.py`, `scripts/runpod_eval.sh`

- **The benchmark:** HellaSwag, all 10,042 validation examples.
  - Each example has four candidate endings, and the model picks the one with the lowest loss.
  - **acc_norm** uses the loss per token, so long endings aren't penalised. **acc** uses the summed loss.
- **Same conditions:** both PureLands and GPT-2 Small (`gpt2` from Hugging Face) ran with exactly the same scoring code on the same GPU, an RTX 4090 at $0.89/h. That cost about 10 cents.
- **Data source:** HellaSwag came from `Rowan/hellaswag` on Hugging Face, because the original GitHub URL now returns a 404.

| Model | Params | Tokens | HellaSwag acc | HellaSwag acc_norm |
|---|---|---|---|---|
| **PureLands-200M** | 201M | 2.27B | **29.70** | **32.05** |
| GPT-2 Small | 124M | ~10B | 28.56 | 29.75 |

**+2.3 acc_norm over GPT-2 Small with less than a quarter of the training tokens.** That's the payoff of better data (FineWeb-Edu vs WebText), a better optimizer (Muon) and a modern architecture.

The samples are fluent and educational in tone, but often wrong on facts. For example, the model mixes up Einstein's 1905 papers with General Relativity. The base model also sometimes falls into repetition loops. That's typical for 200M parameters.

## 9. Chat fine-tuning

`finetune.py`, `chat_format.py`, `chat.py`

**Data:** [smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk). That's 460k conversations, made specifically for small models; 418M tokens in total, 303M of them assistant replies.

**The chat format** is a plain-text template:

```
<|endoftext|>User: {question}\n\nAssistant: {answer}<|endoftext|>User: ...
```

An optional `System: ...\n\n` line can come first. **Decision: plain-text role markers instead of new special tokens.**
- The original plan was to use the padded vocabulary slots (50257–50303) as `<|user|>`/`<|assistant|>` tokens. But those embeddings were never trained during pre-training, and with tied embeddings they're also output rows the model has never predicted.
- Plain text like `User:` and `Assistant:` is something the base model has already read a million times.
- `<|endoftext|>` already means "this text is over", so it makes a natural stop token.
- The format also works unchanged with the standard GPT-2 tokenizer in transformers and in the browser.

**Training:**
- **Loss:** only on assistant tokens (the reply plus its closing `<|endoftext|>`). User and system turns are masked out, so the model learns to answer, not to imitate users.
- **Packing:** conversations are packed into 1,024-token rows.
- **Optimizers:** the same pair as pre-training at lower rates: Muon 0.002 and AdamW 6e-4. There's a 30-step warmup, then a linear decay to zero.
- **Length:** 1 epoch, 3,187 steps × 131,072 tokens.
- **Hardware:** one H100 (secure cloud, $4.39/h). It ran at about 268k tokens/s and took **29 minutes**.
  - The first attempt landed on a faulty community H200 host ("CUDA device busy or unavailable") and died after costing about $0.20. I relaunched on secure cloud.

**Results:**
- **Validation loss on held-out replies:** 2.375 before fine-tuning, **1.323** after.
- **HellaSwag:** 32.22 acc_norm and 29.50 acc, unchanged within noise. The fine-tune didn't damage what pre-training learned.
- **What it does well:** it answers simple questions correctly, produces well-formatted numbered tips and writes short poems.
- **Where it fails:**
  - Asked "who are you?", it sometimes invents a persona; SmolTalk contains role-play.
  - Its procedural details are often wrong.

**Generation** (`chat_format.stream_tokens`) streams tokens with a KV cache. It supports temperature, top-k, top-p and a repetition penalty. When a conversation gets too long, it drops the oldest turns to fit the 1,024-token context.

## 10. Exporting to Hugging Face transformers

`hf_export/`, `scripts/export_hf.py`

I wrote a small transformers wrapper (`configuration_purelands.py` and `modeling_purelands.py`), so both models load with `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)`. The chat model ships with a Jinja chat template that produces exactly the format above, and a `generation_config.json` with my default sampling settings: temperature 0.7, top-p 0.9 and repetition penalty 1.1.

**Verification is part of the export.** The script loads the uploaded model back from the Hub and compares its logits with my training code. They must match exactly. It also checks that the chat template's output is identical, token for token, to `chat_format.encode_conversation`.

**A bug this caught.** The first export gave logits that differed by up to 8.0. Recent transformers versions build models on the `meta` device and then load the weights. My RoPE sin/cos tables were *buffers computed at construction time*, so they were computed on `meta`, never received real values, and came out as garbage. The fix was to build the RoPE tables lazily, on first use, on the real device. After that, the maximum logit difference was 0.

## 11. Running in the browser

`scripts/export_onnx.py`, `web/engine.js`, `web/index.html`

**Why the browser?**
- My first version was a small FastAPI server streaming tokens over SSE (it's still in `space/`). But Hugging Face now requires a paid plan for Docker and Gradio Spaces, while static Spaces are free.
- So I moved the model into the browser instead. There's no server cost, no queue, unlimited users, and messages never leave the visitor's machine.

**ONNX export with a KV cache.** The model is exported as a single step function:
- **Inputs:** `input_ids` (1, T), `past_key` and `past_value` (layers, 1, heads, P, 64).
- **Outputs:** `logits` (1, 50257) for the last position only, and `present_key`/`present_value` with length P + T.
- **Prefill and decoding use the same graph:** the first call passes the whole prompt with an empty cache, and later calls pass one token each.
- **Logits:** only the last position is returned, and the padded vocabulary rows are cut off, which saves a 50k-wide copy per token.

**Problems I hit, and the fixes:**
- **The file was 985 MB.** The exporter wrote the tied embedding matrix twice: once for the input lookup and once for the output layer. I rewrote the graph so the output is a `Gemm(transB=1)` that reuses the embedding, which brought the fp16 model to **403 MB**.
- **The fp16 converter produced type-mismatched graphs.** Instead of converting after export, I exported from a model already in `.half()`. RMSNorm and softmax stay in fp32 inside the graph, for accuracy.
- **CPU speed:**
  - PyTorch's int8 quantization was only 1.2× faster, with a first-step KL divergence of 0.14 from the full model, so I rejected it.
  - ONNX Runtime's dynamic **int8 per-channel** quantization (q8) was **2.6× faster** on CPU: 27.7 vs 10.7 tokens/s in Node. Its KL was 0.07, the greedy top-1 token was unchanged, and it's 383 MB.

So there are two builds:

| Build | Size | Runs on |
|---|---|---|
| `model_fp16.onnx` | 403 MB | the GPU, through **WebGPU** |
| `model_q8.onnx` | 383 MB | the CPU, through multi-threaded **WebAssembly** |

Both live in the public model repo under `onnx/`.

**The browser engine** (`engine.js`) uses onnxruntime-web and js-tiktoken. It's a direct port of the Python sampler: the same chat template, history fitting, temperature, top-k, top-p and repetition penalty. Details:
- **Picking the backend:** if the browser has WebGPU with `shader-f16`, it uses the fp16 model on the GPU, and the KV cache stays in GPU buffers (`preferredOutputLocation: "gpu-buffer"`), so it never round-trips to JavaScript between tokens. Otherwise it uses the q8 model on WebAssembly. `?cpu` forces CPU mode.
- **Fallback:** after loading, a one-token smoke test runs. If the GPU path fails or returns nonsense, the app falls back to CPU automatically.
- **Multi-threading:** multi-threaded WebAssembly needs `SharedArrayBuffer`, which needs cross-origin isolation. A static host can't set those HTTP headers, so I use `coi-serviceworker`, a tiny MIT-licensed service worker that adds them.
- **Caching:** the model downloads once with a progress bar and is stored with the Cache API. Later visits load it from disk in seconds. `/forget-model` deletes it.
- **Streaming:** the generator yields control to the page between tokens, so text appears word by word even on the CPU path.

**Testing:**
- A Node script runs the ONNX model and compares it with PyTorch: the greedy generations are identical.
- A headless Chrome script (Playwright) loads the real page with WebGPU enabled, downloads the model, holds a multi-turn conversation, runs slash commands, takes screenshots at desktop and mobile sizes, and fails on any console error.
- The same checks run against the deployed Space.

## 12. The chat UI

`web/index.html`, `web/style.css`

I wanted it to feel like a terminal tool rather than another generic chat bubble app:
- **Look:** everything is set in JetBrains Mono on a near-black green background (`#0c100e`) with a single mint accent (`#3ccf9a`).
- **The logo is a single eye**, drawn in SVG. It's the header mark, the favicon and the avatar beside each reply. It blinks every few seconds, glances sideways now and then, and pulses while the model is generating. The animations switch off for visitors with "reduce motion" turned on.
- **Conversation:**
  - User turns start with `>`.
  - While waiting, a braille spinner shows with a rotating verb ("composing…").
  - Replies stream with a block cursor, then a stats line: `└ 20.4s · 5.1 tok/s · gpu`.
- **Download:** model download progress is an ASCII bar.
- **Slash commands:** `/help`, `/clear`, `/temp 0.5`, `/len 400`, `/settings`, `/about`, `/forget-model`.
- **Phones:** the layout works at phone width.

There's no framework and no build step. It's three static files plus the engine, deployed to a static Hugging Face Space by `scripts/deploy_space.py`. The script uploads the files, waits for the Space to come up and checks that the page is served.

## 13. Cost

| Item | Where | Cost |
|---|---|---|
| Data prep (3.5B tokens) | Kaggle CPU | $0 |
| Debug run and 5-run LR sweep | Kaggle 2× T4 | $0 |
| Main run: setup, smoke test, 2.27B tokens | RunPod H200, $3.59/h | ~$9.90 |
| HellaSwag for PureLands and GPT-2, plus samples | RunPod RTX 4090, $0.89/h | ~$0.10 |
| Chat fine-tune (including one failed pod) | RunPod H100, $4.39/h | ~$3.20 |
| Hosting | Static HF Space plus the visitor's browser | $0 |
| **Total** | | **~$13.20** |

## 14. Lessons and what I'd do differently

- **Budget the whole pod, not the script.** Image pulls and data downloads are billed too. My controller's clock started too late, and that was the one real mistake in the run.
- **Free compute is worth the effort.** The sweep cost $0 and took 0.04 off the loss. That's more than an extra few hundred million paid tokens would have bought.
- **Sweep the edges.** The best AdamW LR was the highest one I tried. Next time I'd extend the grid until the loss turns back up.
- **Stability features are cheap insurance.** QK-norm, the soft-cap, zero-init, clipping and warmup together gave a run with zero spikes. With a one-shot budget, I'd include them every time.
- **Verify every export bit for bit.** The meta-device RoPE bug produced a model that loaded fine and generated plausible-looking text, but its logits were wrong. Only the exact logit comparison caught it.
- **Spend money where it changes behaviour.** The 29-minute, ~$3 chat fine-tune did more for the model's usefulness than any amount of extra pre-training I could afford.
- **If I did it again:**
  - Train my own tokenizer on FineWeb-Edu.
  - Use document masking, so attention doesn't cross document boundaries.
  - Push to about 5B tokens with a bigger budget.
  - Add a small preference-tuning stage to cut down the invented personas.
