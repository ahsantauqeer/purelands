"""Muon optimizer, following Keller Jordan's reference implementation.

Idea in one paragraph: for a weight *matrix*, take the momentum of the gradient and replace it
with the closest "orthogonal" matrix (same directions, but every singular value set to ~1).
That makes the update push equally hard in every direction instead of mostly along the few
directions where the gradient happens to be large. In practice it trains transformers noticeably
faster than AdamW for the same compute.

Orthogonalizing exactly would need an SVD (slow). Instead we run 5 iterations of a
Newton-Schulz polynomial, which only needs matrix multiplies and works fine in bf16.

Muon is only for 2D weights inside the blocks. Embeddings and norm gains use AdamW.
"""
import torch


def zeropower_via_newtonschulz5(G, steps: int = 5, dtype=torch.bfloat16, eps: float = 1e-7):
    """Approximately orthogonalize G (maps U S V^T -> U S' V^T with S' roughly in [0.7, 1.2])."""
    assert G.ndim >= 2
    a, b, c = (3.4445, -4.7750, 2.0315)      # coefficients tuned for fast convergence
    X = G.to(dtype)
    transposed = G.size(-2) > G.size(-1)
    if transposed:                            # work with the smaller Gram matrix X X^T
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)   # make the top singular value <= 1
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X


def muon_update(grad, momentum, beta: float = 0.95, ns_steps: int = 5, nesterov: bool = True,
                ns_dtype=torch.bfloat16):
    momentum.lerp_(grad, 1 - beta)                                  # m = beta*m + (1-beta)*g
    update = grad.lerp(momentum, beta) if nesterov else momentum    # Nesterov look-ahead
    update = zeropower_via_newtonschulz5(update, steps=ns_steps, dtype=ns_dtype)
    # Shape scaling: tall matrices get a slightly bigger step, so the LR transfers across shapes.
    update = update * max(1.0, grad.size(-2) / grad.size(-1)) ** 0.5
    return update


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr: float = 0.02, momentum: float = 0.95, nesterov: bool = True,
                 ns_steps: int = 5, weight_decay: float = 0.0, ns_dtype=torch.bfloat16):
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps,
                        weight_decay=weight_decay)
        super().__init__(params, defaults)
        self.ns_dtype = ns_dtype

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p)
                update = muon_update(p.grad, state["momentum_buffer"], beta=group["momentum"],
                                     ns_steps=group["ns_steps"], nesterov=group["nesterov"],
                                     ns_dtype=self.ns_dtype)
                if group["weight_decay"]:
                    p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(update.reshape(p.shape).to(p.dtype), alpha=-group["lr"])
        return loss
