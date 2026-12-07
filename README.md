# PureLands

I trained PureLands, a 201M-parameter language model, from scratch: no pretrained weights and no training frameworks, just plain PyTorch. I fine-tuned it into a chat model and got it running **entirely in the browser**. The total GPU bill was about $13.

**[Try the chat model in your browser →](https://huggingface.co/spaces/ahsan1339/purelands-chat)** Nothing is sent to a server: the model downloads once and runs on your GPU (WebGPU) or CPU.

| | PureLands-200M | GPT-2 Small |
|---|---|---|
| Parameters | 201M | 124M |
| Training tokens | **2.27B** (FineWeb-Edu) | ~10B (WebText) |
| HellaSwag acc_norm | **32.05%** | 29.75% |
| HellaSwag acc | **29.70%** | 28.56% |

It beats GPT-2 Small on HellaSwag after training on less than a quarter of the data, and it fit inside a budget I could cover with pocket money.

## What's here

- **A Llama-style model** (`model.py`): 16 layers, width 896, RoPE, RMSNorm, QK-norm, SwiGLU, tied embeddings and a logit soft-cap.
- **The Muon optimizer** (`muon.py`) for the weight matrices, with AdamW for the embeddings and norms.
- **A training loop with a budget controller** (`train.py`). I give it the GPU's hourly price and a dollar budget. It measures its own speed and works out how many tokens it can afford. It also handles crash-safe checkpoints to Hugging Face, exact resume, and a loss-spike watchdog that rolls back.
- **Data prep** (`prepare_data.py`): FineWeb-Edu is tokenized into 100M-token shards, with validation documents removed from training.
- **Evaluation:** HellaSwag (`eval_hellaswag.py`), scored identically for PureLands and GPT-2.
- **Chat fine-tuning** (`finetune.py`, `chat_format.py`, `chat.py`) on SmolTalk, with the loss computed only on the assistant's replies.
- **Exports:**
  - Hugging Face transformers (`hf_export/`, `scripts/export_hf.py`).
  - ONNX with a KV cache, in fp16 and int8 versions (`scripts/export_onnx.py`).
- **The browser app** (`web/`): onnxruntime-web, a terminal-style UI and a blinking eye.
- **Automation:**
  - `scripts/kaggle_auto.py` runs the free Kaggle jobs.
  - `scripts/runpod_auto.py` launches, watches and terminates the paid GPU pods, with a dollar cap.
- **Tests** (`tests/`): 34 CPU tests covering the model, the optimizer, the data loader, the schedule, the budget maths, resume and the chat format.

## The full story

[docs/TECHNICAL.md](docs/TECHNICAL.md) covers everything I did, why I did it, the decisions I made along the way, what went wrong and the results. [RESULTS.md](RESULTS.md) has the raw numbers, the loss curve and samples.

## Models

- **Base model:** [ahsan1339/PureLands-200M](https://huggingface.co/ahsan1339/PureLands-200M). It's the from-scratch pre-trained model, which continues text rather than chatting.
- **Chat model:** [ahsan1339/PureLands-200M-Chat](https://huggingface.co/ahsan1339/PureLands-200M-Chat). It includes the transformers weights and the `onnx/` browser builds.
- **The chat Space:** [ahsan1339/purelands-chat](https://huggingface.co/spaces/ahsan1339/purelands-chat).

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

## Running the code

```bash
pip install -r requirements.txt
python -m pytest -q tests                # ~1 minute on CPU

# tokenize the data into data/ (add --upload to push it to a private HF dataset)
python prepare_data.py

# train: the budget controller picks the token count from price and budget
python train.py --price-per-hour 3.59 --train-budget-usd 8
python train.py --smoke --price-per-hour 3.59        # 3-minute check before a paid run
python train.py --resume hf:<user>/purelands-200m-base --decay-now 300   # finish early

# evaluate, sample, chat
python eval_hellaswag.py --ckpt <path-or-hf>
python sample.py --ckpt <path-or-hf> --interactive
python finetune.py --base <path-or-hf>
python chat.py --ckpt <path-or-hf>
```

The Hugging Face token is read from the `HF_TOKEN` environment variable. The RunPod and Kaggle tokens are read from `RUNPOD_API_KEY` and `KAGGLE_API_TOKEN`. None of them are ever written to files or logs.

## Honest limitations

This is a 200M model with a 1,024-token context:
- It writes fluent text but states false facts with confidence.
- It loses track of long conversations.
- It invents personas when asked who it is.
- It has had no safety tuning.

Treat it as a toy model and a learning project, not an assistant.

## License

Apache-2.0 for the code and weights. Third-party data and code keep their own licenses: FineWeb-Edu is ODC-BY, SmolTalk is Apache-2.0, and `coi-serviceworker` is MIT.
