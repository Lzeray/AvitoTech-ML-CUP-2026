"""Optimizers beyond AdamW, written from the published algorithms.

Muon (K. Jordan et al., 2024, "Muon: an optimizer for hidden layers"): SGD momentum whose update of a weight matrix is
replaced by the nearest semi-orthogonal matrix (quintic Newton-Schulz iteration on the momentum), scaled by
sqrt(max(1, rows / cols)). Only for 2-D hidden weights; embeddings, biases, norms and the output layer stay on AdamW.

Combined: one object over Muon and AdamW, so that the training loop sees a single optimizer (param_groups, step,
zero_grad, state_dict for --resume). Groups carry "lr_scale": the loop sets lr = schedule(step) * lr_scale.
"""

from __future__ import annotations

import torch


@torch.no_grad()
def newton_schulz(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Approximately U V^T of the SVD g = U S V^T (all singular values pushed towards 1), in bf16 as in the paper."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.bfloat16()
    tall = x.shape[0] > x.shape[1]
    if tall:
        x = x.T
    x = x / (x.norm() + eps)
    for _ in range(steps):
        s = x @ x.T
        x = a * x + (b * s + c * s @ s) @ x
    if tall:
        x = x.T
    return x.to(g.dtype)


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr: float = 0.02, momentum: float = 0.95, nesterov: bool = True, ns_steps: int = 5,
                 weight_decay: float = 0.0):
        super().__init__(params, dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(p)
                buf = st["buf"]
                buf.mul_(g["momentum"]).add_(p.grad)
                upd = p.grad.add(buf, alpha=g["momentum"]) if g["nesterov"] else buf
                upd = newton_schulz(upd, g["ns_steps"]) * max(1.0, p.shape[0] / p.shape[1]) ** 0.5
                if g["weight_decay"]:
                    p.mul_(1 - g["lr"] * g["weight_decay"])
                p.add_(upd, alpha=-g["lr"])


class Combined:
    """Several optimizers driven as one."""

    def __init__(self, *opts: torch.optim.Optimizer):
        self.opts = opts

    @property
    def param_groups(self) -> list[dict]:
        return [g for o in self.opts for g in o.param_groups]

    @property
    def state(self):
        class _S:  # opt.state.pop(p, None) of the training loop, over all optimizers
            def pop(_, p, default=None):
                out = default
                for o in self.opts:
                    out = o.state.pop(p, out)
                return out
        return _S()

    def zero_grad(self, set_to_none: bool = True) -> None:
        for o in self.opts:
            o.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        for o in self.opts:
            o.step()

    def state_dict(self) -> dict:
        return {"combined": [o.state_dict() for o in self.opts]}

    def load_state_dict(self, sd: dict) -> None:
        for o, s in zip(self.opts, sd["combined"]):
            o.load_state_dict(s)


def muon_split(model: torch.nn.Module, exclude: set[int]) -> tuple[list, list]:
    """2-D weights of Linear / GRU / LSTM / Conv layers with both sides >= 8 (Muon) and everything else (AdamW).
    Embedding tables, the last layer of the head and the parameters in `exclude` stay on AdamW."""
    emb = {id(m.weight) for m in model.modules() if isinstance(m, torch.nn.Embedding)}
    muon, rest = [], []
    for p in model.parameters():
        if id(p) in exclude or id(p) in emb or p.ndim != 2 or min(p.shape) < 8:
            rest.append(p)
        else:
            muon.append(p)
    return muon, rest
