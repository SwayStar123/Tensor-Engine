"""Optimizer calculus: an optimizer is a transform Q of the gradient; its rules follow from Q.

For a matrix with stored gradient entries of scale g (rank-one-like, G = delta x^T, as a step on
O(1) examples produces; Qiu et al. 2025, "Hyperparameter transfer enables consistent gains of
matrix-preconditioned optimizers"), each primitive says
  * ``entry``: the entry scale of Q(G) (one unit of lr), from which lr = (stored update size) - entry;
  * ``eps``: the scale of the quantity its damping is added to (damping must track it);
  * ``structure``: how Q(G) acts on inputs (`rules.update_gains`), which the derivation uses.
Exponents throughout; ||G||_F = g + (fan_in + fan_out)/2, and Shampoo's eigenvalue lambda = ||G||_F^2.

Momentum and EMAs change no exponents. Vectors (biases, gains) use SGD under SGD and Adam otherwise.
`Chain` turns a primitive into an engine optimizer descriptor; SGD, ADAM, MUON, ... are chains, and
`Sphere` wraps any of them in a fixed-radius manifold (HyperP, nGPT).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING

from .assumptions import Structure
from .claims import (ADAM_DAMPING, ADAM_STEP_BOUND, FLAT_SINGULAR_VALUE, GRAFT_NORM, GRAM_EIGENVALUE,
                     KRONECKER_DAMPING, KRONECKER_RANK_ONE, KRONECKER_SINGULAR_MAP, ORTHOGONAL_DAMPING,
                     RANK_ONE_FROBENIUS, ROTATED_DAMPING, SGD_MOMENTUM, SIGN_STEP, SPECTRAL_ENTRY_SCALE)
from .exponents import ONE, Envelope, Mono

if TYPE_CHECKING:
    from .solve import ParamResult


class Optimizer:
    """Maps a desired effective update size to a learning rate.

    ``stored_update`` is the entry scale of the change of the *stored* parameter,
    which must equal mu - alpha. ``stored_grad`` is the entry scale of the gradient
    w.r.t. the stored parameter: alpha + (gradient w.r.t. effective parameter).
    """
    name = "optimizer"
    normalises_gradient = True     # update size independent of the gradient's scale (see sde.py)
    update_structure = Structure.ALIGNED   # spectral structure of matrix updates (Assumptions.update_alignment)

    def structure_for(self, param) -> str:
        """Update structure of this parameter's updates (see `rules.update_gains`)."""
        return self.update_structure

    def rank_for(self, param) -> Mono | None:
        """Cap R on the rank of this parameter's "flat" updates (None: R >= every fan)."""
        return None

    def noise_powers(self, param) -> tuple:
        """(e, p) for the batch/duration rules (`sde.schedule`): the update ~ g^e, and the damping is added
        to a quantity ~ g^p (None: no damping)."""
        return (0 if self.normalises_gradient else 1), 1

    def lr(self, r: ParamResult, alpha: Mono) -> Mono:
        raise NotImplementedError

    def eps(self, r: ParamResult, alpha: Mono) -> Mono | None:
        return None

    def weight_decay(self, r: ParamResult, lr: Mono) -> Mono | None:
        """PyTorch-coupled decay keeping the per-step decay lr * wd invariant."""
        return -lr


class Transform:
    structure = Structure.ALIGNED

    def entry(self, g: Mono, fi: Mono, fo: Mono) -> Mono:
        raise NotImplementedError

    def eps(self, g: Mono, fi: Mono, fo: Mono) -> Mono | None:
        return None


class Identity(Transform):
    """SGD: Q(G) = G."""

    def entry(self, g, fi, fo):
        (out,) = SGD_MOMENTUM.exponent(grad=g)
        return out


@dataclass(frozen=True)
class Elementwise(Transform):
    """Adam / sign descent / Lion / Adafactor: every entry normalised by its own scale, so entries are
    O(1). ``power``: the power of g its damping is added to (Adam: sqrt(v) + eps, power 1;
    Adafactor: v + eps1, power 2); ``damped=False`` for sign descent and Lion."""
    power: int = 1
    damped: bool = True
    structure = Structure.SIGN

    def entry(self, g, fi, fo):
        (out,) = (ADAM_STEP_BOUND if self.damped else SIGN_STEP).exponent(grad=g)
        return out

    def eps(self, g, fi, fo):
        if not self.damped:
            return None
        (root,) = ADAM_DAMPING.exponent(grad=g)       # the exponent of sqrt(v); Adafactor's v is its power
        return root if self.power == 1 else root * self.power


@dataclass(frozen=True)
class Orthogonal(Transform):
    """Muon: Q(G) = U V^T (unit singular values), flat over r = min(R, fan_in, fan_out) directions, where R is
    the rank of the gradient it orthogonalises: at most the linearly independent positions per step (batch x
    sequence, times the momentum horizon). Entries are sqrt(r / (fan_in fan_out)).
    ``rank``: R. "full" (default): R >= every fan (many positions per step: r = min(fan_in, fan_out), entries
    1/sqrt(max(fan_in, fan_out))); "one": R = 1 (a step on O(1) examples; also the Tensor Programs limit, a fixed
    batch as width grows: entries 1/sqrt(fan_in fan_out)); a Mono: R grows like it, and the regime follows from
    min(R, fan_in, fan_out). The lr is sqrt(fan_out / fan_in) in every regime (the stored update size moves with
    r). Its damping normalises G by ||G||_F + eps."""
    rank: str | Mono = "full"

    def __post_init__(self):
        if isinstance(self.rank, Mono):
            if not ONE.le(self.rank):     # a rank is at least 1: no axis may shrink it
                raise ValueError(f"Orthogonal rank {self.rank}: a rank cannot shrink along an axis (exponents >= 0)")
        elif self.rank not in ("full", "one"):
            raise ValueError(f"Orthogonal rank {self.rank!r}: 'full', 'one' or a Mono")

    @property
    def cap(self) -> Mono | None:
        """R as an exponent; None for "full" (R >= every fan)."""
        return None if self.rank == "full" else ONE if self.rank == "one" else self.rank

    @property
    def structure(self):
        return Structure.ALIGNED if self.rank == "one" else Structure.FLAT

    def entry(self, g, fi, fo):
        # claims.SPECTRAL_ENTRY_SCALE with r = min(R, fan_in, fan_out); R on an axis of its own (unordered with the
        # fans): the min of the two power laws, an Envelope
        full, cap = fi.min(fo), self.cap
        if cap is None or full.le(cap):
            return _spectral_entry(ONE, full, fi, fo)
        if cap.le(full):
            return _spectral_entry(ONE, cap, fi, fo)
        return Envelope("min", (_spectral_entry(ONE, cap, fi, fo), _spectral_entry(ONE, full, fi, fo)))

    def eps(self, g, fi, fo):
        (out,) = ORTHOGONAL_DAMPING.exponent(frob=_frobenius(g, fi, fo))
        return out


def _difference(a, b):
    """a - b for exponents that may be envelopes (min / max of power laws). Two envelopes subtract to a power law
    when their pieces pair up with one common difference: e.g. Muon's stored update and its entries both scale with
    the rank min(R, n), which cancels in the lr. Otherwise the difference is not one envelope: not supported."""
    if not (isinstance(a, Envelope) and isinstance(b, Envelope)):
        return a - b
    if a.kind == b.kind and len(a.terms) == len(b.terms):
        for perm in itertools.permutations(b.terms):
            diffs = {x - y for x, y in zip(a.terms, perm)}
            if len(diffs) == 1:
                return diffs.pop()
    raise NotImplementedError(f"the difference {a} - ({b}) is not a single envelope")


def _frobenius(entry: Mono, fi: Mono, fo: Mono) -> Mono:
    """Exponent of ||G||_F for a rank-one block with entries of scale ``entry`` (claims.RANK_ONE_FROBENIUS)."""
    (out,) = RANK_ONE_FROBENIUS.exponent(entry=entry, fan_in=fi, fan_out=fo)
    return out


def _spectral_entry(sing: Mono, rank: Mono, fi: Mono, fo: Mono) -> Mono:
    """Entry scale of U diag(sing) V^T with ``rank`` orthonormal columns (claims.SPECTRAL_ENTRY_SCALE)."""
    (out,) = SPECTRAL_ENTRY_SCALE.exponent(sing=sing, rank=rank, fan_in=fi, fan_out=fo)
    return out


def _singular(g: Mono, b_in: Mono, b_out: Mono) -> Mono:
    """Singular values of a full-rank gradient block: ||G||_F spread over r = min(b_in, b_out) values
    (claims.FLAT_SINGULAR_VALUE)."""
    (out,) = FLAT_SINGULAR_VALUE.exponent(frob=_frobenius(g, b_in, b_out), rank=b_in.min(b_out))
    return out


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
        return Structure.FLAT if self.rank == "full" else Structure.ALIGNED

    def _lam(self, g, fi, fo):
        """Eigenvalue of L and R: the squared singular value (claims.GRAM_EIGENVALUE); a rank-one block's
        only singular value is ||G||_F."""
        b_in, b_out = _blocks(self.block, fi, fo)
        sing = _singular(g, b_in, b_out) if self.rank == "full" else _frobenius(g, b_in, b_out)
        (out,) = GRAM_EIGENVALUE.exponent(sing=sing)
        return out

    def entry(self, g, fi, fo):
        lam_power = self._lam(g, fi, fo) * (self.e_left + self.e_right)
        if self.rank == "full":
            # Q maps every singular value s to s^(1 - 2e) (claims.KRONECKER_SINGULAR_MAP); entries are
            # that singular value spread over r = min(b_in, b_out) directions (claims.SPECTRAL_ENTRY_SCALE)
            b_in, b_out = _blocks(self.block, fi, fo)
            (sing,) = KRONECKER_SINGULAR_MAP.exponent(sing=_singular(g, b_in, b_out), lam_power=lam_power)
            return _spectral_entry(sing, b_in.min(b_out), b_in, b_out)
        (out,) = KRONECKER_RANK_ONE.exponent(entry=g, lam_power=lam_power)
        return out

    def eps(self, g, fi, fo):
        (out,) = KRONECKER_DAMPING.exponent(lam=self._lam(g, fi, fo))
        return out


@dataclass(frozen=True)
class Rotated(Transform):
    """SOAP: Adam in the eigenbasis of L (``left``) and/or R (``right``). Rotating a rank-one G on a side
    collects that side's norm into one coordinate, so the rotated gradient's entries are g plus half
    the rotated fans; Adam makes them O(1), and rotating back spreads them over the rotated fans.

    ``spread``: with EMA statistics of full rank the rotated gradient is not one coordinate: its mass
    spreads over (rotated fan)^spread coordinates on a rotated side. Adam makes every one O(1) and the
    rotations keep the Frobenius norm, so entries are (1 - spread) of the way from the rank-one value
    to Adam's O(1): spread = 0 is the rank-one model (Qiu et al.), spread = 1 is Adam's rules (dense).
    One value for both sides, or (left, right): the output side (backward signals) spreads far more
    than the input side (measured ~0.75 vs ~0.2, `experiments/soap_spectrum.py`); the hidden lr is
    n^-(left + right)/2. The theory does not fix it; it is a structural input like P_eff."""
    left: bool = True
    right: bool = True
    block: tuple[Mono, Mono] | None = None       # (b_in, b_out): blocked SOAP rotates within blocks
    rank: str = "one"        # "full": many positions; two-sided SOAP then normalises the singular values
    spread: Fraction | tuple[Fraction, Fraction] = Fraction(0)

    @property
    def _spreads(self) -> tuple[Fraction, Fraction]:
        s = self.spread if isinstance(self.spread, tuple) else (self.spread, self.spread)
        return Fraction(s[0]), Fraction(s[1])

    @property
    def structure(self):
        if self.left and self.right and self._spreads == (0, 0):
            return Structure.FLAT if self.rank == "full" else Structure.ALIGNED   # rank one: Q(G) = unit delta x^T
        return Structure.SIGN

    def _sides(self, fi, fo) -> dict:
        """Fans each rotated side collects into one coordinate (spread s: fan^(1-s), an assumption; unrotated: 1)."""
        b_in, b_out = _blocks(self.block, fi, fo)
        s_left, s_right = self._spreads
        return dict(rotated_out=b_out * (1 - s_left) if self.left else ONE,
                    rotated_in=b_in * (1 - s_right) if self.right else ONE)

    def _rotated(self, fi, fo):
        """The norm a rotation collects into one coordinate (claims.ROTATED_DAMPING with grad = 1)."""
        (out,) = ROTATED_DAMPING.exponent(grad=ONE, **self._sides(fi, fo))
        return out

    def entry(self, g, fi, fo):
        b_in, b_out = _blocks(self.block, fi, fo)
        if self.rank == "full" and self.left and self.right:     # = U V^T: entries 1/sqrt(max(b_in, b_out))
            return _spectral_entry(ONE, b_in.min(b_out), b_in, b_out)
        if self.left and self.right and self._spreads == (0, 0):  # rank one: Q(G) = u v^T, unit u, v
            return _spectral_entry(ONE, ONE, b_in, b_out)         # (claims.ROTATED_RANK_ONE)
        return -self._rotated(fi, fo)

    def eps(self, g, fi, fo):
        if self.rank == "full" and self.left and self.right:     # Adam on the singular values
            b_in, b_out = _blocks(self.block, fi, fo)
            return _singular(g, b_in, b_out)
        (out,) = ROTATED_DAMPING.exponent(grad=g, **self._sides(fi, fo))     # claims.ROTATED_DAMPING
        return out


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
        (out,) = GRAFT_NORM.exponent(norm_entry=self.norm.entry(g, fi, fo))
        return out

    def eps(self, g, fi, fo):
        (out,) = ORTHOGONAL_DAMPING.exponent(frob=_frobenius(self.direction.entry(g, fi, fo), fi, fo))
        return out


class Chain(Optimizer):
    """An engine optimizer descriptor from a transform: lr = (stored update size) - entry(stored grad),
    eps from the transform, update structure per parameter. Vectors (biases, gains) use SGD under SGD,
    sign descent under sign descent / Lion, and Adam otherwise."""

    def __init__(self, transform: Transform, name: str | None = None):
        self.transform = transform
        if isinstance(transform, Identity):
            self.vectors = Identity()
        elif isinstance(transform, Elementwise):
            self.vectors = Elementwise(damped=transform.damped)
        else:
            self.vectors = Elementwise()
        self.name = name or type(transform).__name__.lower()
        self.update_structure = transform.structure
        probe = Mono.of(gradient=1)
        self.normalises_gradient = transform.entry(probe, ONE, ONE).get("gradient") == 0

    def _for(self, param) -> Transform:
        return self.transform if param.is_matrix else self.vectors

    def structure_for(self, param) -> str:
        return self._for(param).structure

    def rank_for(self, param) -> Mono | None:
        transform = self._for(param)
        return getattr(transform, "cap", None) if transform.structure == Structure.FLAT else None

    def noise_powers(self, param) -> tuple:
        transform, probe = self._for(param), Mono.of(gradient=1)
        damping = transform.eps(probe, ONE, ONE)
        return transform.entry(probe, ONE, ONE).get("gradient"), (None if damping is None else damping.get("gradient"))

    @staticmethod
    def _stored(r, alpha) -> tuple[Mono, Mono, Mono]:
        return alpha + r.grad, r.param.fan_in, r.param.fan_out

    def lr(self, r, alpha):
        return _difference(r.mu - alpha, self._for(r.param).entry(*self._stored(r, alpha)))

    def eps(self, r, alpha):
        return self._for(r.param).eps(*self._stored(r, alpha))


SGD = Chain(Identity(), "sgd")
ADAM = Chain(Elementwise(), "adam")
LION = Chain(Elementwise(damped=False), "lion")       # also sign descent: same rules
ADAFACTOR = Chain(Elementwise(power=2), "adafactor")
MUON = Chain(Orthogonal(), "muon")
SHAMPOO = Chain(Kronecker(0.25, 0.25), "shampoo")
SHAMPOO2 = Chain(Kronecker(0.5, 0.5), "shampoo2")
SOAP = Chain(Rotated(True, True), "soap")


def _is_hidden(param) -> bool:
    """A matrix whose fan-in and fan-out both grow (not an embedding or output head)."""
    return param.is_matrix and bool(param.fan_in.axes) and bool(param.fan_out.axes)


class Sphere(Optimizer):
    """Matrices kept at a fixed radius (their init norm) and retracted after every step: the
    hypersphere optimizers. One class covers HyperP (MuonH / AdamH) and nGPT:

    ``direction``: optimizer direction of hidden matrices (e.g. Muon for MuonH); ``edge``: that of
        embeddings and the head (default: the same; HyperP uses Adam for its head).
    ``per``: "matrix" (Frobenius sphere, HyperP) or "row" (every row a sphere, nGPT). Same exponents;
        it only changes how the retraction is done.
    ``step``: "normalized" (the step is rescaled to lr * ||W||, so lr is a relative step, an angle:
        lr = mu - sigma, HyperP) or "raw" (the direction's own step, then retraction: lr keeps the
        direction's semantics, nGPT).
    ``exclude_input``: keep input embeddings off the sphere (HyperP keeps the token embedding free).
    Vectors and matrices off the sphere use their direction unconstrained. Weight decay is redundant
    on a sphere: there it only reparameterises the lr.
    """
    def __init__(self, direction: Optimizer, edge: Optimizer | None = None, per: str = "matrix",
                 step: str = "normalized", exclude_input: bool = False):
        if per not in ("matrix", "row") or step not in ("normalized", "raw"):
            raise ValueError(f"unknown sphere per={per!r} / step={step!r}")
        self.direction, self.edge = direction, edge or direction
        self.per, self.step, self.exclude_input = per, step, exclude_input
        self.name = f"sphere({direction.name}" + (f", edge {self.edge.name}" if edge else "") + \
            (", rows" if per == "row" else "") + (", raw" if step == "raw" else "") + \
            (", input free" if exclude_input else "") + ")"
        self.update_structure = direction.update_structure

    def on_sphere(self, param) -> bool:
        """Matrices kept on the sphere: not a zero-initialised one (it has no radius to keep, e.g. LoRA's B), and not
        a fixed-fan-in (input) matrix when ``exclude_input``."""
        return param.is_matrix and not param.zero_init and not (self.exclude_input and not param.fan_in.axes)

    def direction_for(self, param) -> Optimizer:
        return self.direction if _is_hidden(param) else self.edge

    def structure_for(self, param) -> str:
        return self.direction_for(param).structure_for(param)

    def rank_for(self, param) -> Mono | None:
        return self.direction_for(param).rank_for(param)

    def lr(self, r, alpha):
        inner = self.direction_for(r.param)
        if not self.on_sphere(r.param):
            return inner.lr(r, alpha) if r.param.is_matrix else ADAM.lr(r, alpha)
        if r.sigma is None:
            raise ValueError(f"{r.param.name}: a zero-initialised matrix has no sphere to stay on")
        return r.mu - r.sigma if self.step == "normalized" else inner.lr(r, alpha)

    def eps(self, r, alpha):
        if not r.param.is_matrix:
            return ADAM.eps(r, alpha)
        # normalising the step does not remove the damping inside the direction (Adam's sqrt(v) + eps,
        # Muon's ||G|| + eps): it still tracks the stored gradient
        return self.direction_for(r.param).eps(r, alpha)

    def noise_powers(self, param):
        inner = self.direction_for(param) if param.is_matrix else ADAM
        e, p = inner.noise_powers(param)
        if param.is_matrix and self.on_sphere(param) and self.step == "normalized":
            e = 0                                 # the step is rescaled to lr * radius
        return e, p

    def weight_decay(self, r, lr):
        return None if self.on_sphere(r.param) else -lr
