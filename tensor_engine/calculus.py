"""Optimizer calculus: an optimizer is a transform Q of the gradient; its rules follow from Q.

For a matrix with stored gradient entries of scale g (rank-one-like, G = delta x^T, as a step on
O(1) examples produces; Qiu et al. 2025, "Hyperparameter transfer enables consistent gains of
matrix-preconditioned optimizers"), each primitive says
  * ``entry``: the entry scale of Q(G) (one unit of lr), from which lr = (stored update size) - entry;
  * ``eps``: the scale of the quantity its damping is added to (damping must track it);
  * ``structure``: how Q(G) acts on inputs (`rules.update_gains`), which the derivation uses.
Exponents throughout; ||G||_F = g + (fan_in + fan_out)/2, and Shampoo's eigenvalue lambda = ||G||_F^2.

Momentum and EMAs change no exponents. Vectors (biases, gains) use SGD under SGD and Adam otherwise.
`Chain` turns a primitive into an engine optimizer descriptor, interchangeable with the hand-written
ones in `parameterize`.
"""
from __future__ import annotations

from dataclasses import dataclass

from .exponents import ONE, Mono
from .parameterize import Optimizer


class Transform:
    structure = "aligned"

    def entry(self, g: Mono, fi: Mono, fo: Mono) -> Mono:
        raise NotImplementedError

    def eps(self, g: Mono, fi: Mono, fo: Mono) -> Mono | None:
        return None


class Identity(Transform):
    """SGD: Q(G) = G."""

    def entry(self, g, fi, fo):
        return g


@dataclass(frozen=True)
class Elementwise(Transform):
    """Adam / sign descent / Lion / Adafactor: every entry normalised by its own scale, so entries are
    O(1). ``power``: the power of g its damping is added to (Adam: sqrt(v) + eps, power 1;
    Adafactor: v + eps1, power 2); ``damped=False`` for sign descent and Lion."""
    power: int = 1
    damped: bool = True
    structure = "sign"

    def entry(self, g, fi, fo):
        return ONE

    def eps(self, g, fi, fo):
        return g * self.power if self.damped else None


class Orthogonal(Transform):
    """Muon: Q(G) = U V^T (unit singular values), flat over min(fan_in, fan_out) directions, so entries
    are 1/sqrt(max(fan_in, fan_out)). Its damping normalises G by ||G||_F + eps."""
    structure = "flat"

    def entry(self, g, fi, fo):
        return -fi.max(fo) / 2

    def eps(self, g, fi, fo):
        return g + (fi + fo) / 2


def _singular(g: Mono, b_in: Mono, b_out: Mono) -> Mono:
    """Singular values of a full-rank gradient block: ||G||_F spread over r = min(b_in, b_out) values."""
    return g + (b_in + b_out) / 2 - b_in.min(b_out) / 2


def _blocks(block, fi, fo):
    """(b_in, b_out): the preconditioned block's fans (a whole matrix if no block is given)."""
    return (fi, fo) if block is None else block


@dataclass(frozen=True)
class Kronecker(Transform):
    """Shampoo: Q(G) = L^-e_left G R^-e_right with L = G G^T, R = G^T G. For a rank-one G both share the
    eigenvalue lambda = ||G||_F^2, so Q(G) = lambda^-(e_left + e_right) G; the damping is added to L and R
    (eigenvalue units). e_left = e_right = 1/4 is the original Shampoo (~ orthogonalisation).
    ``block=(b_in, b_out)``: blocked Shampoo; each block has its own eigenvalue g^2 b_in b_out, and the
    blocks' contributions to an output add coherently (Qiu et al. B.5), so the action stays aligned."""
    e_left: float = 0.25
    e_right: float = 0.25
    block: tuple[Mono, Mono] | None = None
    rank: str = "one"        # "one": a step on O(1) examples (Qiu et al.); "full": many positions

    @property
    def structure(self):
        return "flat" if self.rank == "full" else "aligned"

    def _lam(self, g, fi, fo):
        b_in, b_out = _blocks(self.block, fi, fo)
        if self.rank == "full":          # r = min(b_in, b_out) comparable singular values s
            return _singular(g, b_in, b_out) * 2
        return g * 2 + b_in + b_out

    def entry(self, g, fi, fo):
        if self.rank == "full":
            # Q maps every singular value s to s^(1 - 2e): entries s^(1-2e) sqrt(r / (b_in b_out))
            b_in, b_out = _blocks(self.block, fi, fo)
            r = b_in.min(b_out)
            e = self.e_left + self.e_right
            return _singular(g, b_in, b_out) * (1 - 2 * e) + (r - b_in - b_out) / 2
        return g - self._lam(g, fi, fo) * (self.e_left + self.e_right)

    def eps(self, g, fi, fo):
        return self._lam(g, fi, fo)


@dataclass(frozen=True)
class Rotated(Transform):
    """SOAP: Adam in the eigenbasis of L (``left``) and/or R (``right``). Rotating a rank-one G on a side
    collects that side's norm into one coordinate, so the rotated gradient's entries are g plus half
    the rotated fans; Adam makes them O(1), and rotating back spreads them over the rotated fans."""
    left: bool = True
    right: bool = True
    block: tuple[Mono, Mono] | None = None       # (b_in, b_out): blocked SOAP rotates within blocks
    rank: str = "one"        # "full": many positions; two-sided SOAP then normalises the singular values

    @property
    def structure(self):
        if self.left and self.right:
            return "flat" if self.rank == "full" else "aligned"   # rank one: Q(G) = unit delta x^T
        return "sign"

    def _rotated(self, fi, fo):
        b_in, b_out = _blocks(self.block, fi, fo)
        return (b_out / 2 if self.left else ONE) + (b_in / 2 if self.right else ONE)

    def entry(self, g, fi, fo):
        if self.rank == "full" and self.left and self.right:     # = U V^T: entries 1/sqrt(max(b_in, b_out))
            b_in, b_out = _blocks(self.block, fi, fo)
            return -b_in.max(b_out) / 2
        return -self._rotated(fi, fo)

    def eps(self, g, fi, fo):
        if self.rank == "full" and self.left and self.right:     # Adam on the singular values
            b_in, b_out = _blocks(self.block, fi, fo)
            return _singular(g, b_in, b_out)
        return g + self._rotated(fi, fo)


@dataclass(frozen=True)
class Grafted(Transform):
    """Q1#Q2: the direction of Q2 with the Frobenius norm of Q1 (e.g. Adam#Shampoo). For updates of low
    stable rank Frobenius and spectral norms agree, so the step has Q1's scale (Qiu et al. B.4): entries
    and lr as Q1. The grafting damping normalises ||Q2(G)||_F, a rank-one matrix with Q2's entries."""
    norm: Transform
    direction: Transform

    @property
    def structure(self):
        return self.direction.structure

    def entry(self, g, fi, fo):
        return self.norm.entry(g, fi, fo)

    def eps(self, g, fi, fo):
        return self.direction.entry(g, fi, fo) + (fi + fo) / 2


class Chain(Optimizer):
    """An engine optimizer descriptor from a transform: lr = (stored update size) - entry(stored grad),
    eps from the transform, update structure per parameter; vectors use Adam."""

    def __init__(self, transform: Transform, name: str | None = None):
        self.transform = transform
        self.vectors = Identity() if isinstance(transform, Identity) else Elementwise()
        self.name = name or type(transform).__name__.lower()
        self.update_structure = transform.structure
        probe = Mono.of(gradient=1)
        self.normalises_gradient = transform.entry(probe, ONE, ONE).get("gradient") == 0

    def _for(self, param) -> Transform:
        return self.transform if param.is_matrix else self.vectors

    def structure_for(self, param) -> str:
        return self._for(param).structure

    @staticmethod
    def _stored(r, alpha) -> tuple[Mono, Mono, Mono]:
        return alpha + r.grad, r.param.fan_in, r.param.fan_out

    def lr(self, r, alpha):
        return r.mu - alpha - self._for(r.param).entry(*self._stored(r, alpha))

    def eps(self, r, alpha):
        return self._for(r.param).eps(*self._stored(r, alpha))


SGD_ = Chain(Identity(), "sgd")
ADAM_ = Chain(Elementwise(), "adam")
LION = Chain(Elementwise(damped=False), "lion")
ADAFACTOR = Chain(Elementwise(power=2), "adafactor")
MUON_ = Chain(Orthogonal(), "muon")
SHAMPOO = Chain(Kronecker(0.25, 0.25), "shampoo")
SHAMPOO2 = Chain(Kronecker(0.5, 0.5), "shampoo2")
SOAP = Chain(Rotated(True, True), "soap")
