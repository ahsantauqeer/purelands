"""The PureLands chat format, shared by finetune.py and chat.py.

A conversation is one token stream:
    <|endoftext|>System: ...\n\n User: q1\n\nAssistant: a1<|endoftext|>User: q2\n\nAssistant: a2<|endoftext|>
<|endoftext|> (id 50256, the token the base model already uses between documents) ends every assistant
turn, so generation stops there. Only the assistant's words and that closing token are trained on.
"""
import tiktoken
import torch

from model import EOT_TOKEN, KVCache

enc = tiktoken.get_encoding("gpt2")


def encode_conversation(messages):
    """messages: [{"role": "system"|"user"|"assistant", "content": str}] -> (ids, mask); mask 1 = train on it."""
    ids, mask = [EOT_TOKEN], [0]
    for m in messages:
        role, text = m["role"], m["content"].strip()
        if role == "system":
            t = enc.encode_ordinary(f"System: {text}\n\n"); ids += t; mask += [0] * len(t)
        elif role == "user":
            t = enc.encode_ordinary(f"User: {text}\n\nAssistant:"); ids += t; mask += [0] * len(t)
        elif role == "assistant":
            t = enc.encode_ordinary(f" {text}") + [EOT_TOKEN]; ids += t; mask += [1] * len(t)
    return ids, mask


def prompt_ids(history, user_msg, system=None):
    """Token ids for the model to continue: everything so far plus the new user turn."""
    msgs = ([{"role": "system", "content": system}] if system else []) + history + \
           [{"role": "user", "content": user_msg}]
    ids, _ = encode_conversation(msgs)
    return ids


def reply(model, ids, **kw):
    """Sample until <|endoftext|> (end of the assistant turn). Returns the reply text."""
    out = list(stream_tokens(model, ids, **kw))
    return enc.decode(out).strip()


def stream_text(model, ids, **kw):
    """Yield the reply as text pieces while it is generated (never splits a multi-byte character)."""
    toks, sent = [], ""
    for t in stream_tokens(model, ids, **kw):
        toks.append(t)
        text = enc.decode(toks).lstrip()      # replies start with a space token; drop it consistently
        if not text or text.endswith("�"):   # nothing yet, or an incomplete UTF-8 sequence
            continue
        piece = text[len(sent):]
        sent = text
        if piece:
            yield piece


@torch.no_grad()
def stream_tokens(model, ids, max_new_tokens=300, temperature=0.7, top_k=50, top_p=0.9, rep_penalty=1.1,
                  autocast_dtype=None, should_stop=None):
    """Yield token ids until <|endoftext|>. Uses a KV cache, so each new token is cheap."""
    model.eval()
    dev = next(model.parameters()).device
    block = model.cfg.block_size
    ids = ids[-(block - max_new_tokens):] if len(ids) > block - max_new_tokens else ids
    cache = KVCache(model.cfg.n_layer, block)
    x = torch.tensor([ids], device=dev)
    out = []
    for _ in range(min(max_new_tokens, block - len(ids))):
        if should_stop is not None and should_stop():
            return
        with torch.autocast(device_type=dev.type, dtype=autocast_dtype or torch.bfloat16,
                            enabled=autocast_dtype is not None):
            logits, _ = model(x, kv_cache=cache)
        logits = logits[0, -1].float()
        logits[EOT_TOKEN + 1:] = float("-inf")
        if rep_penalty != 1.0 and out:
            prev = torch.tensor(sorted(set(out)), device=dev)
            vals = logits[prev]
            logits[prev] = torch.where(vals > 0, vals / rep_penalty, vals * rep_penalty)
        if temperature <= 0:
            nxt = int(logits.argmax())
        else:
            logits = logits / temperature
            if top_k:
                logits[logits < torch.topk(logits, top_k).values[-1]] = float("-inf")
            probs = torch.softmax(logits, -1)
            if top_p and top_p < 1:
                sp, si = torch.sort(probs, descending=True)
                sp[(sp.cumsum(0) - sp) > top_p] = 0
                probs = torch.zeros_like(probs).scatter(0, si, sp)
            nxt = int(torch.multinomial(probs / probs.sum(), 1))
        if nxt == EOT_TOKEN:
            return
        out.append(nxt)
        yield nxt
        x = torch.tensor([[nxt]], device=dev)


def fit_history(history, user_msg, max_new_tokens, block=1024, system=None):
    """Drop the oldest turns until the prompt leaves room for the reply."""
    h = list(history)
    while True:
        ids = prompt_ids(h, user_msg, system)
        if len(ids) + max_new_tokens <= block or not h:
            return ids[-(block - max_new_tokens):]
        h = h[2:]
