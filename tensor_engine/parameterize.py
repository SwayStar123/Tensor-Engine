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
        return ONE if r.sigma is None else r.sigma


# ----- optimizers ------------------------------------------------------------------------------

class Optimizer:
    """Maps a desired effective update size to a learning rate.

    ``stored_update`` is the entry scale of the change of the *stored* parameter,
    which must equal mu - alpha. ``stored_grad`` is the entry scale of the gradient
    w.r.t. the stored parameter: alpha + (gradient w.r.t. effective parameter).
    """
    name = "optimizer"
    normalises_gradient = True     # update size independent of the gradient's scale (see sde.py)
    update_structure = "aligned"   # spectral structure of matrix updates (Assumptions.update_alignment)

    def lr(self, r: ParamResult, alpha: Mono) -> Mono:
        raise NotImplementedError

    def eps(self, r: ParamResult, alpha: Mono) -> Mono | None:
        return None

    def weight_decay(self, r: ParamResult, lr: Mono) -> Mono | None:
        """PyTorch-coupled decay keeping the per-step decay lr * wd invariant."""
        return -lr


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
    and shrink with width; any smaller is fine but offers no protection. Its matrix updates are
    sign-like: how coherently they act depends on P_eff (Graph.positions, rules.update_gains).
    """
    name = "adam"
    update_structure = "sign"

    def lr(self, r, alpha):
        return r.mu - alpha

    def eps(self, r, alpha):
        return alpha + r.grad


class SignDescent(Adam):
    """Sign-SGD / Lion: same update scale as Adam, no epsilon."""
    name = "sign"

    def eps(self, r, alpha):
        return None


def _orthogonal_entry(r: ParamResult, structure: str) -> Mono:
    """Entry size of an update with unit singular values: 1/sqrt(fi fo) if rank one,
    1/sqrt(max(fi, fo)) if flat over min(fi, fo) directions."""
    fi, fo = r.param.fan_in, r.param.fan_out
    return -fi.max(fo) / 2 if structure == "flat" else -(fi + fo) / 2


class Muon(Optimizer):
    """Orthogonalised updates for matrices; Adam for vectors (as in practical Muon setups).

    The update has unit singular values; with many positions per batch its spectrum is
    flat over min(fan_in, fan_out) directions. Its lr comes out as sqrt(fan_out / fan_in)
    under either spectral assumption.
    """
    name = "muon"
    update_structure = "flat"

    def lr(self, r, alpha):
        if not r.param.is_matrix:
            return Adam().lr(r, alpha)
        return r.mu - alpha - _orthogonal_entry(r, r.structure)

    def eps(self, r, alpha):
        return None if r.param.is_matrix else Adam().eps(r, alpha)


class Sphere(Optimizer):
    """Matrices kept on a fixed-radius Frobenius sphere (radius = init norm), each step rescaled
    to ``lr * ||W||_F`` and retracted (MuonH / AdamH, HyperP; nGPT-like). Vectors use Adam.

    The learning rate is then a *relative* step (an angle): lr = ||dW||_F / ||W||_F = mu - sigma
    in exponents, whatever the direction. Weight decay is redundant: on a sphere it is exactly
    a reparameterisation of the lr.
    """
    def __init__(self, direction: Optimizer):
        self.direction = direction
        self.name = f"sphere({direction.name})"
        self.update_structure = direction.update_structure

    def lr(self, r, alpha):
        if r.param.is_matrix and r.sigma is None:
            raise ValueError(f"{r.param.name}: a zero-initialised matrix has no sphere to stay on")
        return r.mu - r.sigma if r.param.is_matrix else Adam().lr(r, alpha)

    def eps(self, r, alpha):
        return None if r.param.is_matrix else Adam().eps(r, alpha)

    def weight_decay(self, r, lr):
        return None if r.param.is_matrix else -lr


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
    extra = schedule(optimizer.normalises_gradient, training) if training else None
    rules = {}
    for name, r in d.params.items():
        alpha = gauge.multiplier(r)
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
