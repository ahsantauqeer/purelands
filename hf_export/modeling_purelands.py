"""PureLands for Hugging Face transformers (load with trust_remote_code=True).

Same math as the training code: pre-norm blocks, RMSNorm (fp32), QK-norm, RoPE (half-split), SwiGLU,
tied embeddings, logit soft-cap 30. No KV cache: each generation step re-reads the context
(fine for a 200M model with a 1024-token context). Batches with padding are not supported.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GenerationMixin, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput

from .configuration_purelands import PureLandsConfig


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return F.rms_norm(x.float(), (x.size(-1),), self.weight.float(), self.eps).to(x.dtype)


def apply_rope(x, cos, sin):
    half = x.size(-1) // 2
    x1, x2 = x[..., :half].float(), x[..., half:].float()
    cos, sin = cos[None, None], sin[None, None]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n_head, self.head_dim = c.n_head, c.d_model // c.n_head
        d = c.d_model
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.q_norm = RMSNorm(self.head_dim, c.norm_eps)
        self.k_norm = RMSNorm(self.head_dim, c.norm_eps)

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        H, D = self.n_head, self.head_dim
        q = self.q(x).view(B, T, H, D).transpose(1, 2)
        k = self.k(x).view(B, T, H, D).transpose(1, 2)
        v = self.v(x).view(B, T, H, D).transpose(1, 2)
        q = apply_rope(self.q_norm(q), cos, sin)
        k = apply_rope(self.k_norm(k), cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(y.transpose(1, 2).contiguous().view(B, T, C))


class MLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gate = nn.Linear(c.d_model, c.d_mlp, bias=False)
        self.up = nn.Linear(c.d_model, c.d_mlp, bias=False)
        self.down = nn.Linear(c.d_mlp, c.d_model, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm1 = RMSNorm(c.d_model, c.norm_eps)
        self.attn = Attention(c)
        self.norm2 = RMSNorm(c.d_model, c.norm_eps)
        self.mlp = MLP(c)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.norm1(x), cos, sin)
        return x + self.mlp(self.norm2(x))


class PureLandsForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = PureLandsConfig
    base_model_prefix = "purelands"
    _no_split_modules = ["Block"]
    _supports_cache_class = False

    def __init__(self, config):
        super().__init__(config)
        c = config
        self.wte = nn.Embedding(c.vocab_size, c.d_model)
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.n_layer)])
        self.norm_f = RMSNorm(c.d_model, c.norm_eps)
        self._rope = None      # built on first use: transformers creates models on the meta device
        self.post_init()

    def _rope_tables(self, device):
        if self._rope is None or self._rope[0].device != device:
            c = self.config
            hd = c.d_model // c.n_head
            inv_freq = 1.0 / (c.rope_base ** (torch.arange(0, hd, 2, dtype=torch.float32, device=device) / hd))
            freqs = torch.outer(torch.arange(c.block_size, dtype=torch.float32, device=device), inv_freq)
            self._rope = (freqs.cos(), freqs.sin())
        return self._rope

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)

    def get_input_embeddings(self):
        return self.wte

    def set_input_embeddings(self, value):
        self.wte = value

    def forward(self, input_ids, attention_mask=None, labels=None, **kwargs):
        T = input_ids.size(1)
        if T > self.config.block_size:
            input_ids = input_ids[:, -self.config.block_size:]
            T = self.config.block_size
        x = self.wte(input_ids)
        cos, sin = self._rope_tables(input_ids.device)
        cos, sin = cos[:T], sin[:T]
        for b in self.blocks:
            x = b(x, cos, sin)
        x = self.norm_f(x)
        logits = F.linear(x, self.wte.weight).float()
        cap = self.config.logit_softcap
        if cap:
            logits = cap * torch.tanh(logits / cap)
        logits[..., 50257:] = float("-inf")          # padding ids are never real tokens
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1),
                                   ignore_index=-100)
        return CausalLMOutput(loss=loss, logits=logits)

    def prepare_inputs_for_generation(self, input_ids, **kwargs):
        return {"input_ids": input_ids}
