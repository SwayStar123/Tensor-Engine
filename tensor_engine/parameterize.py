"""Turn gauge-invariant (sigma, mu) exponents into concrete hyperparameter scalings.

Only the effective weight ``W_eff = multiplier * W`` and its per-step change matter
to the network (abc-symmetry). A *gauge* decides how sigma is split between the
multiplier and the stored init std; an *optimizer* decides which learning rate
produces a given effective update size, and where Adam's epsilon must sit.

Exponents throughout: multiplier alpha, init std (sigma - alpha), learning rate.
"""
from __future__ import annotations

from dataclasses import dataclass

from .calculus import Optimizer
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
        return ONE if r.sigma is None else r.sigma


# ----- rendering -------------------------------------------------------------------------------

@dataclass
class Rule:
    param: str
    shape: str
    multiplier: Mono
    init_std: Mono | None               # None: zero init
    lr: Mono
    eps: Mono | None
    weight_decay: Mono | None = ONE     # PyTorch-coupled (step includes -lr * wd * theta); None: not used
    one_minus_beta: Mono = ONE          # for momentum and second-moment EMAs


def parameterize(d: Derivation, optimizer: Optimizer, gauge: Gauge = MultiplierFree(),
                 training: TrainingScale | None = None) -> dict[str, Rule]:
    """Hyperparameter exponents per parameter.

    Weight decay keeps the per-step decay lr * wd invariant across width and depth (so wd
    scales inversely to the lr). With ``training``, batch-size and duration factors from the
    SDE-matching principle (sde.py) multiply lr, eps, weight decay and 1 - beta.
    """
    rules = {}
    for name, r in d.params.items():
        alpha = gauge.multiplier(r)
        extra = None
        if training:
            e, p = optimizer.noise_powers(r.param)
            extra = schedule(scale=training, update_power=e, eps_power=p)
        shape = " x ".join(dim.name for dim in r.param.shape)
        lr, eps = optimizer.lr(r, alpha), optimizer.eps(r, alpha)
        wd, beta = optimizer.weight_decay(r, lr), ONE
        if extra:
            lr, beta = lr + extra.lr, extra.one_minus_beta
            wd = None if wd is None else wd + extra.weight_decay
            eps = None if eps is None else eps + extra.eps
        init = None if r.sigma is None else r.sigma - alpha
        rules[name] = Rule(name, shape, alpha, init, lr, eps, wd, beta)
    return rules


def format_table(rules: dict[str, Rule]) -> str:
    header = ("param", "shape", "multiplier", "init std", "lr", "eps", "wd", "1-beta")
    rows = [header] + [(r.param, r.shape, str(r.multiplier), "0" if r.init_std is None else str(r.init_std), str(r.lr),
                        "-" if r.eps is None else str(r.eps), "-" if r.weight_decay is None else str(r.weight_decay),
                        str(r.one_minus_beta))
                       for r in rules.values()]
    widths = [max(len(row[i]) for row in rows) for i in range(len(header))]
    lines = ["  ".join(cell.ljust(w) for cell, w in zip(row, widths)) for row in rows]
    lines.insert(1, "  ".join("-" * w for w in widths))
    return "\n".join(lines)
