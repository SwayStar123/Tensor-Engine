"""Turn gauge-invariant (sigma, mu) exponents into concrete hyperparameter scalings.

Only the effective weight ``W_eff = multiplier * W`` and its per-step change matter
to the network (abc-symmetry). A *gauge* decides how sigma is split between the
multiplier and the stored init std; an *optimizer* decides which learning rate
produces a given effective update size, and where Adam's epsilon must sit.

Exponents throughout: multiplier alpha, init std (sigma - alpha), learning rate.
"""
from __future__ import annotations

from dataclasses import dataclass

from .assumptions import Choice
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


# ----- weight decay ----------------------------------------------------------------------------

class DecayRadius(Choice):
    """Which scale coupled weight decay holds the weight at in equilibrium (claim `weight_decay_equilibrium`:
    wd = 2 step - lr - 2 radius). Both readings compute from the same claim; they differ where a weight's updates
    are smaller than its init (hidden matrices), and a wd-transfer experiment decides between them."""
    UPDATE = "update"   # the accumulated updates' scale: lr * wd invariant (fixed decay timescale in steps)
    INIT = "init"       # the init scale: the "equilibrium radius = init scale" principle


# ----- rendering -------------------------------------------------------------------------------

@dataclass
class Rule:
    param: str
    shape: str
    multiplier: Mono
    init_std: Mono | None               # None: zero init
    lr: Mono | None                     # None: a frozen parameter (`Param.trainable`), never optimised
    eps: Mono | None
    weight_decay: Mono | None = ONE     # PyTorch-coupled (step includes -lr * wd * theta); None: not used
    one_minus_beta: Mono | None = ONE   # for momentum and second-moment EMAs (None: frozen)


def parameterize(d: Derivation, optimizer: Optimizer, gauge: Gauge = MultiplierFree(),
                 training: TrainingScale | None = None,
                 decay_radius: DecayRadius | str = DecayRadius.UPDATE) -> dict[str, Rule]:
    """Hyperparameter exponents per parameter.

    Weight decay (PyTorch-coupled) holds each weight's equilibrium norm at a scale (claim
    `weight_decay_equilibrium`, `Optimizer.weight_decay`): ``decay_radius`` "update" (default) puts it at the
    updates' scale, which keeps the per-step decay lr * wd invariant across width and depth (wd scales inversely
    to the lr); "init" puts it at the init scale. With ``training``, batch-size and duration factors from the
    SDE-matching principle (sde.py) multiply lr, eps, weight decay and 1 - beta.
    A frozen parameter keeps its multiplier and init and gets no optimizer hyperparameters (all None).
    """
    rules = {}
    for name, r in d.params.items():
        alpha = gauge.multiplier(r)
        extra = None
        if training:
            e, p = optimizer.noise_powers(r.param, r.geometry)
            extra = schedule(scale=training, update_power=e, eps_power=p)
        shape = " x ".join(dim.name for dim in r.param.shape)
        init = None if r.sigma is None else r.sigma - alpha
        if not r.param.trainable:
            rules[name] = Rule(name, shape, alpha, init, None, None, None, None)
            continue
        lr, eps = optimizer.lr(r, alpha), optimizer.eps(r, alpha)
        wd, beta = optimizer.weight_decay(r, lr, DecayRadius(decay_radius).value), ONE
        if extra:
            lr, beta = lr + extra.lr, extra.one_minus_beta
            wd = None if wd is None else wd + extra.weight_decay
            eps = None if eps is None else eps + extra.eps
        rules[name] = Rule(name, shape, alpha, init, lr, eps, wd, beta)
    return rules


def format_table(rules: dict[str, Rule]) -> str:
    header = ("param", "shape", "multiplier", "init std", "lr", "eps", "wd", "1-beta")
    def cell(m) -> str:
        return "-" if m is None else str(m)

    rows = [header] + [(r.param, r.shape, str(r.multiplier), "0" if r.init_std is None else str(r.init_std), cell(r.lr),
                        cell(r.eps), cell(r.weight_decay), cell(r.one_minus_beta))
                       for r in rules.values()]
    widths = [max(len(row[i]) for row in rows) for i in range(len(header))]
    lines = ["  ".join(cell.ljust(w) for cell, w in zip(row, widths)) for row in rows]
    lines.insert(1, "  ".join("-" * w for w in widths))
    return "\n".join(lines)
