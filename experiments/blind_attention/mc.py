"""Torch Monte Carlo of one optimizer step of a single attention block, written from the block's definition (no engine
code): effective weights drawn Gaussian at given stds, the step -lr G (SGD) or -lr sign(G) (Adam's first step, eps
negligible), and its exact first-order change of the scores and the output (a forward-mode derivative)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
from torch.func import jvp


@dataclass(frozen=True)
class Spec:
    """One block at one shape. ``std`` / ``lr``: per parameter, of the effective (multiplier times stored) weight."""
    case: str
    adam: bool
    batch: int
    seq: int
    d: int
    heads: int
    head_dim: int
    kv: int                 # key / value heads (gqa: heads / 2, each repeated onto consecutive query heads)
    classes: int
    gamma: float            # the scores' multiplier
    loss_c: float           # L = loss_c * sum (y - target)^2
    tau: float              # the targets' RMS
    std: dict = field(hash=False)
    lr: dict = field(hash=False)
    rope_base: float = 10000.0
    norm_eps: float = 0.0

    @property
    def names(self) -> tuple[str, ...]:
        return ("W_qkv", "W_o") if self.case == "fused" else ("W_q", "W_k", "W_v", "W_o")

    def shape(self, name: str) -> tuple[int, int]:
        inner = self.heads * self.head_dim
        rows = {"W_o": self.classes, "W_qkv": 3 * inner, "W_q": inner}.get(name, self.kv * self.head_dim)
        return rows, (inner if name == "W_o" else self.d)


def rotate(t: torch.Tensor, base: float) -> torch.Tensor:
    """Rotary embedding over the last dim of (B, T, H, d_h): pair (i, i + d_h / 2) turned by pos * base^(-2i / d_h)."""
    dh = t.shape[-1]
    freq = base ** (-torch.arange(0, dh, 2, dtype=t.dtype) / dh)
    angle = torch.arange(t.shape[1], dtype=t.dtype)[:, None] * freq
    cos, sin = angle.cos()[None, :, None, :], angle.sin()[None, :, None, :]
    a, b = t[..., :dh // 2], t[..., dh // 2:]
    return torch.cat((a * cos - b * sin, a * sin + b * cos), dim=-1)


def attention(spec: Spec, scores: torch.Tensor) -> torch.Tensor:
    """Softmax over the keys (last dim; queries the dim before), a causal case's future keys masked."""
    if spec.case == "causal":
        seq = scores.shape[-1]
        scores = scores.masked_fill(torch.ones(seq, seq, dtype=torch.bool).triu(1), -math.inf)
    return scores.softmax(-1)


def forward(spec: Spec, w: dict, x: torch.Tensor):
    """(scores (B, H, T, T), y (B, T, classes))."""
    b, t = x.shape[:2]
    inner = spec.heads * spec.head_dim
    if spec.case == "fused":
        q, k, v = ((x @ part.T).view(b, t, spec.heads, spec.head_dim) for part in w["W_qkv"].split(inner))
    else:
        q = (x @ w["W_q"].T).view(b, t, spec.heads, spec.head_dim)
        k, v = ((x @ w[n].T).view(b, t, spec.kv, spec.head_dim).repeat_interleave(spec.heads // spec.kv, dim=2)
                for n in ("W_k", "W_v"))
    if spec.case in ("qknorm", "headsnorm"):
        q, k = (z / (z.square().mean(-1, keepdim=True) + spec.norm_eps).sqrt() for z in (q, k))
    if spec.case == "rope":
        q, k = rotate(q, spec.rope_base), rotate(k, spec.rope_base)
    scores = spec.gamma * torch.einsum("bthi,buhi->bhtu", q, k)
    o = torch.einsum("bhtu,buhi->bthi", attention(spec, scores), v).reshape(b, t, inner)
    return scores, o @ w["W_o"].T


def draw(spec: Spec, gen: torch.Generator):
    x = torch.randn(spec.batch, spec.seq, spec.d, generator=gen, dtype=torch.float64)
    w = {n: torch.randn(*spec.shape(n), generator=gen, dtype=torch.float64) * spec.std[n] for n in spec.names}
    target = torch.randn(spec.batch, spec.seq, spec.classes, generator=gen, dtype=torch.float64) * spec.tau
    return x, w, target


def one_seed(spec: Spec, gen: torch.Generator, groups: dict[str, tuple[str, ...]]) -> dict[str, float]:
    """Per-seed readings: the init score and output mean squares, each parameter's gain <G, -U> / and step norm per
    unit base lr (U the step at the spec's lrs), and each group's mean-square first-order change of the scores and of
    the output."""
    x, w, target = draw(spec, gen)
    w = {n: p.requires_grad_() for n, p in w.items()}
    scores, y = forward(spec, w, x)
    loss = spec.loss_c * (y - target).square().sum()
    grads = dict(zip(w, torch.autograd.grad(loss, list(w.values()))))
    steps = {n: -spec.lr[n] * (g.sign() if spec.adam else g) for n, g in grads.items()}
    out = {"scores": float(scores.detach().square().mean()), "y": float(y.detach().square().mean()),
           "dL/dy": float(((2 * spec.loss_c) * (y - target)).detach().square().mean())}
    for n in w:
        out[f"gain {n}"] = float(-(grads[n] * steps[n]).sum())
        out[f"fro {n}"] = float(steps[n].square().sum())
        out[f"grad {n}"] = float(grads[n].square().mean())
    primal = tuple(p.detach() for p in w.values())
    for name, members in groups.items():
        tangent = tuple(steps[n] if n in members else torch.zeros_like(steps[n]) for n in w)
        _, (ds, dy) = jvp(lambda *ps: forward(spec, dict(zip(w, ps)), x), primal, tangent)
        out[f"dy {name}"] = float(dy.square().mean())
        out[f"ds {name}"] = float(ds.square().mean())
    return out


def run(spec: Spec, seeds: int, seed: int, groups: dict[str, tuple[str, ...]]) -> dict[str, tuple[float, float]]:
    """Each reading's mean over seeds and its standard error."""
    gen = torch.Generator().manual_seed(seed)
    rows = [one_seed(spec, gen, groups) for _ in range(seeds)]
    table = {k: torch.tensor([r[k] for r in rows], dtype=torch.float64) for k in rows[0]}
    return {k: (float(v.mean()), float(v.std() / math.sqrt(seeds))) for k, v in table.items()}


def root(mean_se: tuple[float, float]) -> tuple[float, float]:
    """sqrt of a mean square and its delta-method standard error."""
    mean, se = mean_se
    return (math.sqrt(mean), se / (2 * math.sqrt(mean))) if mean > 0 else (0.0, 0.0)
