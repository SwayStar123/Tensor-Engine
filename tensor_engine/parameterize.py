"""Turn gauge-invariant (sigma, mu) exponents into concrete hyperparameter scalings.

Only the effective weight ``W_eff = multiplier * W`` and its per-step change matter
to the network (abc-symmetry). A *gauge* decides how sigma is split between the
multiplier and the stored init std; an *optimizer* decides which learning rate
produces a given effective update size, and where Adam's epsilon must sit.

Exponents throughout: multiplier alpha, init std (sigma - alpha), learning rate.
"""
from __future__ import annotations

from dataclasses import dataclass

from .exponents import ONE, Mono
from .sde import TrainingScale, schedule
from .solve import Derivation, ParamResult


# ----- gauges ----------------------------------------------------------------------------------

class Gauge:
    name = "gauge"

    def multiplier(self, r: ParamResult) -> Mono:
        raise NotImplementedError


class MultiplierFree(Gauge):
    """All width dependence in init std and learning rate; multipliers are 1 (muP Table 3 style)."""
    name = "mup"

    def multiplier(self, r: ParamResult) -> Mono:
        return ONE


class UnitInit(Gauge):
    """Every stored weight has unit-scale init; the multiplier carries sigma (u-muP style)."""
    name = "unit"

    def multiplier(self, r: ParamResult) -> Mono:
        return r.sigma


# ----- optimizers ------------------------------------------------------------------------------

class Optimizer:
    """Maps a desired effective update size to a learning rate.

    ``stored_update`` is the entry scale of the change of the *stored* parameter,
    which must equal mu - alpha. ``stored_grad`` is the entry scale of the gradient
    w.r.t. the stored parameter: alpha + (gradient w.r.t. effective parameter).
    """
    name = "optimizer"
    normalises_gradient = True   # update size independent of the gradient's scale (see sde.py)

    def lr(self, r: ParamResult, alpha: Mono) -> Mono:
        raise NotImplementedError

    def eps(self, r: ParamResult, alpha: Mono) -> Mono | None:
        return None


class SGD(Optimizer):
    """Update = lr * grad, so the learning rate absorbs the gradient's scale."""
    name = "sgd"
    normalises_gradient = False

    def lr(self, r, alpha):
        stored_update = r.mu - alpha
        stored_grad = alpha + r.grad
        return stored_update - stored_grad


class Adam(Optimizer):
    """Update entries ~ lr (gradient normalised per coordinate), as long as eps is below |grad|.

    eps is set to the gradient-entry scale: any larger and updates become SGD-like
    and shrink with width; any smaller is fine but offers no protection.
    """
    name = "adam"

    def lr(self, r, alpha):
        return r.mu - alpha

    def eps(self, r, alpha):
        return alpha + r.grad


class SignDescent(Adam):
    """Sign-SGD / Lion: same update scale as Adam, no epsilon."""
    name = "sign"

    def eps(self, r, alpha):
        return None


class Muon(Optimizer):
    """Orthogonalised updates for matrices; Adam for vectors (as in practical Muon setups).

    For the low-rank (fixed batch) gradients modelled here, the orthogonalised update
    has unit singular values, so its entries are 1/sqrt(fan_in * fan_out).
    """
    name = "muon"

    def lr(self, r, alpha):
        if not r.param.is_matrix:
            return Adam().lr(r, alpha)
        return r.mu - alpha + (r.param.fan_in + r.param.fan_out) / 2

    def eps(self, r, alpha):
        return None if r.param.is_matrix else Adam().eps(r, alpha)


# ----- rendering -------------------------------------------------------------------------------

@dataclass
class Rule:
    param: str
    shape: str
    multiplier: Mono
    init_std: Mono
    lr: Mono
    eps: Mono | None
    weight_decay: Mono = ONE            # PyTorch-coupled (step includes -lr * wd * theta)
    one_minus_beta: Mono = ONE          # for momentum and second-moment EMAs


def parameterize(d: Derivation, optimizer: Optimizer, gauge: Gauge = MultiplierFree(),
                 training: TrainingScale | None = None) -> dict[str, Rule]:
    """Hyperparameter exponents per parameter.

    Weight decay keeps the per-step decay lr * wd invariant across width and depth (so wd
    scales inversely to the lr). With ``training``, batch-size and duration factors from the
    SDE-matching principle (sde.py) multiply lr, eps, weight decay and 1 - beta.
    """
    extra = schedule(optimizer.normalises_gradient, training) if training else None
    rules = {}
    for name, r in d.params.items():
        alpha = gauge.multiplier(r)
        shape = " x ".join(dim.name for dim in r.param.shape)
        lr, eps = optimizer.lr(r, alpha), optimizer.eps(r, alpha)
        wd, beta = -lr, ONE
        if extra:
            lr, wd, beta = lr + extra.lr, wd + extra.weight_decay, extra.one_minus_beta
            eps = None if eps is None else eps + extra.eps
        rules[name] = Rule(name, shape, alpha, r.sigma - alpha, lr, eps, wd, beta)
    return rules


def format_table(rules: dict[str, Rule]) -> str:
    header = ("param", "shape", "multiplier", "init std", "lr", "eps", "wd", "1-beta")
    rows = [header] + [(r.param, r.shape, str(r.multiplier), str(r.init_std), str(r.lr),
                        "-" if r.eps is None else str(r.eps), str(r.weight_decay), str(r.one_minus_beta))
                       for r in rules.values()]
    widths = [max(len(row[i]) for row in rows) for i in range(len(header))]
    lines = ["  ".join(cell.ljust(w) for cell, w in zip(row, widths)) for row in rows]
    lines.insert(1, "  ".join("-" * w for w in widths))
    return "\n".join(lines)
