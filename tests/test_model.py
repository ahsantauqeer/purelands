import math

import torch

from config import model_config, ModelConfig
from model import GPT, generate
from muon import Muon


def test_param_count_full_model():
    with torch.device("meta"):
        m = GPT(model_config("full"))
    n = m.num_params()
    # attention 4*896^2 + MLP 3*896*2432 per layer, x16, + tied embedding 50304*896 (+ tiny norm gains)
    expected = 16 * (4 * 896 ** 2 + 3 * 896 * 2432) + 50304 * 896
    assert abs(n - expected) < 50_000
    assert 200e6 < n < 202e6, n


def test_param_groups_cover_everything_once():
    m = GPT(model_config("tiny"))
    g = m.param_groups()
    ids = [id(p) for ps in g.values() for p in ps]
    assert len(ids) == len(set(ids)) == len(list(m.parameters()))
    assert len(g["embed"]) == 1
    assert all(p.ndim == 2 for p in g["muon"]) and all(p.ndim == 1 for p in g["norm"])


def test_zero_init_blocks_are_pass_through():
    m = GPT(model_config("tiny"))
    for b in m.blocks:
        assert b.attn.o.weight.abs().sum() == 0 and b.mlp.down.weight.abs().sum() == 0


def test_loss_at_init():
    """Plan: initial loss ~ ln(50304) = 10.83.
    With the plan's exact init (tied weights, zero-init blocks, embedding std 0.02) the model starts out
    predicting 'next token = current token', with logit 30*tanh(d*std/30) ~ 16 for that token, so the
    initial loss is ~16 instead. We check both: the spec'd init matches that prediction, and a small
    embedding std (no copy bias) gives ln(V)."""
    torch.manual_seed(0)
    cfg = model_config("full")
    m = GPT(cfg)
    x = torch.randint(0, 50257, (1, 64))
    y = torch.randint(0, 50257, (1, 64))
    with torch.no_grad():
        _, loss = m(x, y)
    self_logit = 30 * math.tanh(cfg.d_model * cfg.embed_init_std / 30)
    noise_var = cfg.d_model * cfg.embed_init_std ** 2
    predicted = math.log(math.exp(self_logit) + (cfg.vocab_size - 1) * math.exp(noise_var / 2))
    assert abs(loss.item() - predicted) < 0.4, (loss.item(), predicted)

    cfg2 = ModelConfig(embed_init_std=0.001)
    m2 = GPT(cfg2)
    with torch.no_grad():
        _, loss2 = m2(x, y)
    assert abs(loss2.item() - math.log(50304)) < 0.05


def test_overfit_single_batch():
    torch.manual_seed(0)
    m = GPT(model_config("tiny"))
    g = m.param_groups()
    muon = Muon(g["muon"], lr=0.05, ns_dtype=torch.float32)
    adam = torch.optim.AdamW(g["embed"] + g["norm"], lr=1e-2, betas=(0.9, 0.95), weight_decay=0)
    x = torch.randint(0, 512, (4, 32))
    y = torch.randint(0, 512, (4, 32))
    first = None
    for _ in range(300):
        _, loss = m(x, y)
        first = first or loss.item()
        loss.backward()
        muon.step(); adam.step()
        muon.zero_grad(); adam.zero_grad()
    assert loss.item() < 0.05, (first, loss.item())


def test_kv_cache_matches_no_cache():
    torch.manual_seed(0)
    m = GPT(model_config("tiny"))
    for b in m.blocks:                     # give blocks non-zero weights so attention matters
        torch.nn.init.normal_(b.attn.o.weight, std=0.02)
        torch.nn.init.normal_(b.mlp.down.weight, std=0.02)
    idx = torch.randint(0, 512, (2, 5))
    a = generate(m, idx, 20, temperature=0, use_cache=True, vocab_limit=512)
    b = generate(m, idx, 20, temperature=0, use_cache=False, vocab_limit=512)
    assert torch.equal(a, b)
    assert a.shape == (2, 25)


def test_generate_never_emits_padding_ids():
    torch.manual_seed(0)
    m = GPT(model_config("tiny"))
    out = generate(m, torch.zeros(1, 1, dtype=torch.long), 30, temperature=1.0, vocab_limit=100)
    assert out.max() < 100
