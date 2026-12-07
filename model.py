"""PureLands model: a Llama-style decoder-only transformer (plan Section 2).

Reading order:
  RMSNorm -> RoPE -> Attention -> MLP (SwiGLU) -> Block -> GPT -> generate()

Every block is "pre-norm":   x = x + Attention(RMSNorm(x));  x = x + MLP(RMSNorm(x))
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ModelConfig

EOT_TOKEN = 50256       # GPT-2's <|endoftext|>, put before every document
GPT2_VOCAB = 50257      # real tokens; ids 50257..50303 are padding


class RMSNorm(nn.Module):
    """Divide each vector by its root-mean-square, then multiply by a learned gain.

    Simpler than LayerNorm (no mean subtraction, no bias). Computed in fp32 for stability.
    """

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        out = F.rms_norm(x.float(), (x.size(-1),), self.weight.float(), self.eps)
        return out.to(x.dtype)


# ---------------------------------------------------------------------------
# RoPE: rotary position embeddings.
# Each pair of channels in q and k is rotated by an angle proportional to the
# token's position. The dot product q.k then depends only on the *relative*
# distance between the two tokens, which is exactly what attention needs.
# ---------------------------------------------------------------------------
def precompute_rope(head_dim: int, max_len: int, base: float):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    pos = torch.arange(max_len, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)          # (max_len, head_dim/2)
    return freqs.cos(), freqs.sin()


def apply_rope(x, cos, sin):
    """x: (B, H, T, D). Rotates channel i together with channel i + D/2."""
    half = x.size(-1) // 2
    x1, x2 = x[..., :half].float(), x[..., half:].float()
    cos, sin = cos[None, None], sin[None, None]  # (1, 1, T, D/2)
    out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.to(x.dtype)


class KVCache:
    """Stores past keys/values during generation so each new token costs O(1) layers of work
    instead of re-running the whole prompt."""

    def __init__(self, n_layer: int, max_len: int):
        self.max_len = max_len
        self.pos = 0
        self.k = [None] * n_layer
        self.v = [None] * n_layer

    def update(self, layer: int, k, v):
        B, H, T, D = k.shape
        if self.k[layer] is None:
            self.k[layer] = k.new_zeros(B, H, self.max_len, D)
            self.v[layer] = v.new_zeros(B, H, self.max_len, D)
        s = self.pos
        if s + T > self.max_len:
            raise ValueError("KV cache is full (context length reached)")
        self.k[layer][:, :, s:s + T] = k
        self.v[layer][:, :, s:s + T] = v
        return self.k[layer][:, :, :s + T], self.v[layer][:, :, :s + T]


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_head, self.head_dim = cfg.n_head, cfg.head_dim
        d = cfg.d_model
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        # QK-norm: normalize each head's query and key vectors before RoPE.
        # Keeps attention logits from growing huge, a common cause of loss spikes.
        self.q_norm = RMSNorm(cfg.head_dim, cfg.norm_eps)
        self.k_norm = RMSNorm(cfg.head_dim, cfg.norm_eps)

    def forward(self, x, cos, sin, kv_cache=None):
        B, T, C = x.shape
        H, D = self.n_head, self.head_dim
        q = self.q(x).view(B, T, H, D).transpose(1, 2)   # (B, H, T, D)
        k = self.k(x).view(B, T, H, D).transpose(1, 2)
        v = self.v(x).view(B, T, H, D).transpose(1, 2)
        q = apply_rope(self.q_norm(q), cos, sin)
        k = apply_rope(self.k_norm(k), cos, sin)
        if kv_cache is not None:
            if T > 1 and kv_cache.pos != 0:
                raise ValueError("with a KV cache, feed the prompt once, then one token at a time")
            k, v = kv_cache.update(self.layer_idx, k, v)
        # Causal mask for the prompt (T > 1). A single new token may look at everything cached.
        # On H100 this dispatches to FlashAttention.
        y = F.scaled_dot_product_attention(q, k, v, is_causal=T > 1)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.o(y)


class MLP(nn.Module):
    """SwiGLU: down( silu(gate(x)) * up(x) ). The gate decides how much of `up` passes through."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gate = nn.Linear(cfg.d_model, cfg.d_mlp, bias=False)
        self.up = nn.Linear(cfg.d_model, cfg.d_mlp, bias=False)
        self.down = nn.Linear(cfg.d_mlp, cfg.d_model, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = Attention(cfg, layer_idx)
        self.norm2 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.mlp = MLP(cfg)

    def forward(self, x, cos, sin, kv_cache=None):
        x = x + self.attn(self.norm1(x), cos, sin, kv_cache)
        x = x + self.mlp(self.norm2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.d_model)   # shared with the output layer
        self.blocks = nn.ModuleList([Block(cfg, i) for i in range(cfg.n_layer)])
        self.norm_f = RMSNorm(cfg.d_model, cfg.norm_eps)
        cos, sin = precompute_rope(cfg.head_dim, cfg.block_size, cfg.rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.reset_parameters()

    def reset_parameters(self):
        std = self.cfg.init_std
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=std)
        nn.init.normal_(self.wte.weight, mean=0.0, std=self.cfg.embed_init_std)
        # Zero-init the last layer of each residual branch: every block starts as a pass-through.
        for b in self.blocks:
            nn.init.zeros_(b.attn.o.weight)
            nn.init.zeros_(b.mlp.down.weight)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())   # tied weight counted once

    def flops_per_token(self) -> float:
        """Training FLOPs per token: 6 x params (forward + backward matmuls) + attention scores."""
        c = self.cfg
        return 6 * self.num_params() + 12 * c.n_layer * c.d_model * c.block_size

    def param_groups(self):
        """Split parameters for the two optimizers (plan Section 3.1)."""
        muon, embed, norm = [], [], []
        for name, p in self.named_parameters():
            if name == "wte.weight":
                embed.append(p)
            elif p.ndim == 2:
                muon.append(p)          # q, k, v, o, gate, up, down in every block
            else:
                norm.append(p)          # RMSNorm gains
        return {"muon": muon, "embed": embed, "norm": norm}

    def _logits(self, x):
        logits = F.linear(x, self.wte.weight).float()       # tied output layer
        c = self.cfg.logit_softcap
        if c:
            logits = c * torch.tanh(logits / c)              # soft-cap: smoothly limits to (-30, 30)
        return logits

    def forward(self, idx, targets=None, kv_cache=None, all_logits=False):
        """idx: (B, T) token ids.
        - with targets: returns (None, mean cross-entropy loss)
        - without:      returns (logits for the last position, None), or all positions if all_logits.
        """
        B, T = idx.shape
        start = kv_cache.pos if kv_cache is not None else 0
        if start + T > self.cfg.block_size:
            raise ValueError(f"sequence length {start + T} exceeds block_size {self.cfg.block_size}")
        cos = self.rope_cos[start:start + T]
        sin = self.rope_sin[start:start + T]
        x = self.wte(idx)
        for block in self.blocks:
            x = block(x, cos, sin, kv_cache)
        x = self.norm_f(x)
        if kv_cache is not None:
            kv_cache.pos += T
        if targets is not None:
            logits = self._logits(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-1)
            return None, loss
        if not all_logits:
            x = x[:, -1:, :]
        return self._logits(x), None


@torch.no_grad()
def generate(model: GPT, idx, max_new_tokens: int, temperature: float = 1.0, top_k=None, top_p=None,
             use_cache: bool = True, vocab_limit: int = GPT2_VOCAB, autocast_dtype=None):
    """Sample continuations. idx: (B, T0) prompt tokens. Returns (B, T0 + new)."""
    model.eval()
    block = model.cfg.block_size
    max_new = min(max_new_tokens, block - idx.size(1))
    cache = KVCache(model.cfg.n_layer, block) if use_cache else None
    dev = idx.device.type
    out = idx
    for i in range(max_new):
        inp = out if (cache is None or i == 0) else out[:, -1:]
        with torch.autocast(device_type=dev, dtype=autocast_dtype or torch.bfloat16,
                            enabled=autocast_dtype is not None):
            logits, _ = model(inp, kv_cache=cache)
        logits = logits[:, -1, :].float()
        logits[:, vocab_limit:] = float("-inf")             # never emit padding ids
        if temperature <= 0:
            nxt = logits.argmax(dim=-1, keepdim=True)
        else:
            logits = logits / temperature
            if top_k:
                kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, -1:]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            if top_p is not None and 0 < top_p < 1:
                sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                probs = F.softmax(sorted_logits, dim=-1)
                remove = probs.cumsum(-1) - probs > top_p     # always keep the top token
                sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                logits = torch.full_like(logits, float("-inf")).scatter(1, sorted_idx, sorted_logits)
            nxt = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
        out = torch.cat([out, nxt], dim=1)
    return out
