import torch

from muon import Muon, muon_update, zeropower_via_newtonschulz5


def test_newton_schulz_is_approximately_orthogonal():
    torch.manual_seed(0)
    for shape in [(256, 128), (128, 256), (96, 96)]:
        G = torch.randn(*shape)
        X = zeropower_via_newtonschulz5(G, steps=5, dtype=torch.float32)
        s = torch.linalg.svdvals(X)
        # NS5 doesn't give exactly 1; Keller Jordan's coefficients give roughly U S' V^T, S' in ~[0.7, 1.2].
        # A random square matrix has a few near-zero singular values that 5 steps only lift partway,
        # so we require the vast majority (not all) to be in range.
        assert s.max() < 1.5, (shape, s.max())
        assert ((s > 0.5) & (s < 1.5)).float().mean() > 0.95, (shape, s)
        # same "directions" as the SVD's U V^T
        U, _, Vh = torch.linalg.svd(G, full_matrices=False)
        cos = torch.nn.functional.cosine_similarity(X.flatten(), (U @ Vh).flatten(), dim=0)
        assert cos > 0.95


def test_bf16_newton_schulz_runs():
    X = zeropower_via_newtonschulz5(torch.randn(64, 32), dtype=torch.bfloat16)
    assert X.dtype == torch.bfloat16 and torch.isfinite(X.float()).all()


def test_shape_scaling_and_momentum():
    torch.manual_seed(0)
    g = torch.randn(64, 16)
    buf = torch.zeros_like(g)
    u = muon_update(g, buf, beta=0.95, ns_dtype=torch.float32)
    assert torch.allclose(buf, 0.05 * g)                                # m = 0.95*0 + 0.05*g
    s = torch.linalg.svdvals(u)
    assert 0.5 * 2 < s.mean() < 1.5 * 2                               # scaled by sqrt(64/16) = 2
    u2 = muon_update(g.T.contiguous(), torch.zeros(16, 64), ns_dtype=torch.float32)
    assert torch.linalg.svdvals(u2).mean() < 1.5                       # wide matrix: no scaling


def test_zero_gradient_gives_zero_update():
    p = torch.nn.Parameter(torch.ones(8, 8))
    opt = Muon([p], lr=0.1, ns_dtype=torch.float32)
    p.grad = torch.zeros(8, 8)
    opt.step()
    assert torch.equal(p.data, torch.ones(8, 8))
