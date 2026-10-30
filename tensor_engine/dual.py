"""Steepest descent in each parameter's derived norm (`param_geometry.ParamNorm`): Modula's dualisation, read off the
graph. Each kind's unit-norm step is its block's scaled polar factor (claim `dual_step`): sqrt(fan_out / fan_in) U V^T
("spectral", Muon's Newton-Schulz scaled), unit-RMS columns ("columns"), rows of norm 1 / sqrt(length) ("rows"), the
sign ("sign"). The step moves its block's output by O(1) per unit lr, so the lr keeps only the engine's derived
coefficients (depth, batch, duration), in place of Modula's masses and sensitivities. Registered with `calculus`.

A parameter whose uses read it differently or in slices (a tied lookup and head, a packed bias) steps in the max of
its uses' norms (`max_norm`), with the rules of the use whose norm bounds the others' up to Θ(1) along the scaling axes
(`ParamNorm.uses`): its own step, rescaled into every use's ball, is within max(1, C) of steepest descent, C the
use norms' ratio bound (`max_norm`), and steepest descent with that use binding when C <= 1. The uses' derived
multipliers are not in their norms (findings 2026-10-30).
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from . import max_norm
from .assumptions import Structure
from .calculus import (FLAT_SPECTRUM, ORTHOGONAL_INPUT_CAPTURE, ORTHOGONAL_SATURATED_BRANCH, Chain, Elementwise,
                       MemoryClass, Orthogonal, Transform, _frobenius, _linear_map, _nesterov, _spectral_entry)
from .claims import DUAL_STEP, ORTHOGONAL_DAMPING
from .errors import DerivationError
from .exponents import ONE, Mono
from .param_geometry import ParamGeometry, ParamNorm
from .tangent import UnitBall

KINDS = ("auto", "spectral", "columns", "rows", "sign")


@dataclass(frozen=True)
class Dual(Transform):
    """``kind`` "auto" is a descriptor: `resolved` gives each parameter its norm's kind, block fans, stored ``rows`` and
    ``flipped`` layout (an explicit kind must match the derived one) and, for a max of uses' norms, the ``uses``; only a
    resolved step executes. ``rank``, ``momentum``: as `Orthogonal`'s (Muon's defaults). ``exact``: in a max of uses'
    norms, solve the steepest step where no use's norm bounds the others' at the executed sizes (`max_norm.certified`,
    ADMM: one SVD per operator use per iteration, a gradient-dependent number of iterations) instead of the rescaled
    step within a factor C of it; ``gap``: the relative duality gap it stops at."""
    kind: str = "auto"
    fan_in: Mono | None = None
    fan_out: Mono | None = None
    rows: int | None = None
    flipped: bool = False
    uses: tuple[ParamNorm, ...] = ()
    rank: str | Mono = "full"
    momentum: float = 0.95
    exact: bool = False
    gap: float = 1e-6
    memory_class = MemoryClass.FIXED
    null_from_start = True      # stateless given the momentum filter
    normalises_after_filter = True
    output_homogeneity = (0, 0)

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"Dual kind {self.kind!r}: one of {KINDS}")
        Orthogonal(rank=self.rank)      # validates the rank

    @property
    def name(self):
        return "dual"

    @property
    def executable(self):
        return self.kind != "auto"

    @property
    def _matrix(self) -> bool:
        """A spectral block (an unresolved descriptor reads its exponents as one)."""
        return self.kind in ("auto", "spectral")

    @property
    def spectral(self):
        return self._matrix

    @property
    def _orthogonal(self) -> Orthogonal:
        return Orthogonal(rank=self.rank, momentum=self.momentum)

    @property
    def damping_homogeneity(self):
        return None if self.kind == "sign" else (1, 0)

    def below_damping_degree(self):
        return None if self.kind == "sign" else 1

    @property
    def cap(self) -> Mono | None:
        return self._orthogonal.cap if self._matrix else ONE     # a vector block has rank one

    @property
    def structure(self):
        if self.kind == "sign":
            return Structure.SIGN
        return Structure.ALIGNED if self.cap == ONE else Structure.FLAT

    @property
    def assumes(self):
        if not self._matrix:
            return ()
        common = (ORTHOGONAL_SATURATED_BRANCH, ORTHOGONAL_INPUT_CAPTURE)
        return common if self.rank == "one" else (FLAT_SPECTRUM, *common)

    def resolved(self, geometry: ParamGeometry) -> Transform:
        norm = geometry.norm
        if norm is None or norm.kind is None:
            raise DerivationError(f"dual: no steepest-descent step for this parameter: "
                                  f"{'no derived norm' if norm is None else norm.reason}")
        if self.kind not in ("auto", norm.kind):
            raise DerivationError(f"dual {self.kind}: the parameter's norm is {norm.reason}")
        rank = self._orthogonal.resolved(geometry).rank
        return dataclasses.replace(self, kind=norm.kind, fan_in=norm.fan_in, fan_out=norm.fan_out, rows=norm.rows,
                                   flipped=norm.flipped, uses=norm.uses, rank=rank)

    def stored_rows(self, param, transposed: bool = False) -> int:
        if self.rows is None:
            return super().stored_rows(param, transposed)
        return len(param.shape) - self.rows if transposed else self.rows     # stored (in, out): the other run

    def transposed(self) -> Transform:
        return dataclasses.replace(self, flipped=not self.flipped,
                                   uses=tuple(dataclasses.replace(use, flipped=not use.flipped) for use in self.uses))

    def _of(self, use) -> Dual:
        """The step in one use's norm alone."""
        return dataclasses.replace(self, kind=use.kind, flipped=use.flipped, uses=())

    def _block(self, fi: Mono, fo: Mono) -> tuple[Mono, Mono]:
        """One block's fans: the norm's, or (unresolved) the fans the rule is given."""
        return (fi, fo) if self.fan_in is None else (self.fan_in, self.fan_out)

    def entry(self, g, fi, fo):
        fi, fo = self._block(fi, fo)
        (sing,) = DUAL_STEP.exponent(fan_in=fi, fan_out=fo)
        rank = fi.min(fo) if self.cap is None else fi.min(fo).min(self.cap)
        return _spectral_entry(sing, rank, fi, fo)

    def eps(self, g, fi, fo):
        if self.kind == "sign":
            return None
        (out,) = ORTHOGONAL_DAMPING.exponent(frob=_frobenius(g, *self._block(fi, fo)))
        return out

    def vectors(self):
        return self

    def execute(self, g, state, t, betas, eps):
        self._executed()
        return self.direction(self.filtered(g, state, betas), eps)

    def filtered(self, g, state, betas):
        return _nesterov(g, state, self.momentum)

    def unit_ball(self):
        """The ball `direction` is the (damped, for vectors; Newton-Schulz, for a matrix) LMO of. In a max of uses' norms,
        the governing use's, carrying the uses its tangent step is rescaled into (`tangent.UnitBall.within_uses`);
        disjoint slices each have their own governing use, and no one ball holds them."""
        self._executed()
        if self.uses:
            if self.exact:
                raise DerivationError("dual: an exact tangent step over the intersection of the uses' balls is not "
                                      "implemented (`exact` solves the plain max-norm step only)")
            leads = [use for use in self.uses if use.governs]
            if len(leads) != 1:
                raise DerivationError(f"dual: a tangent step in a max of uses' norms needs one governing use, and "
                                      f"{len(leads)} disjoint groups of uses have one each: no one ball holds them")
            if leads[0].slice is not None:
                raise DerivationError(f"dual: the governing use ({leads[0].reason}) reads only part {leads[0].slice} of "
                                      "the parameter: the tangent step's ball is on the whole view")
            return dataclasses.replace(self._of(leads[0]).unit_ball(), uses=self.uses)
        if self.kind == "sign":
            return UnitBall("entries")
        if self.kind == "spectral":
            return UnitBall("matrix", (-0.5, 0.5) if self.flipped else (0.5, -0.5))
        out_side, axis = self._vector_side()
        power = 0.5 if out_side else -0.5
        return UnitBall("columns", (power, 0.0)) if axis == 0 else UnitBall("rows", (0.0, power))

    def _vector_side(self) -> tuple[bool, int]:
        """A vector kind's (out side, axis of its vectors): columns are the block's out side, stored (in, out) flips."""
        out_side = self.kind == "columns"
        return out_side, 0 if out_side != self.flipped else 1

    def direction(self, u, eps: float = 1e-7):
        """The unit-norm step of the momentum-filtered gradient ``u`` (stateless). In a max of uses' norms,
        `max_norm.step`: the governing use's own step rescaled into every ball (feasible to rounding; about 2-4x a lone
        Newton-Schulz step on CPU for the exact norms). Where its C <= 1
        (to the log tolerance `max_norm.TOLERANCE`) that is the steepest step only as far as the own step is:
        Newton-Schulz's band for an operator norm, exact for lines and the sign. With ``exact``, the certified solve
        where C > 1."""
        import torch

        from .newton_schulz import orthogonalise
        if self.uses:
            return max_norm.step(self.uses, u, lambda use, g: self._of(use).direction(g, eps), eps, self.exact,
                                 self.gap)
        rows, cols = u.shape
        if self.kind == "sign":
            return torch.sign(u)
        if self.kind == "spectral":
            return orthogonalise(u, eps=eps) * ((cols / rows) if self.flipped else (rows / cols)) ** 0.5
        # one vector per column (axis 0) or row; sqrt(length) u / |u| for the block's out side, u / (sqrt(length) |u|)
        # for its in side
        out_side, axis = self._vector_side()
        length = u.shape[axis]
        scale = length ** 0.5 if out_side else length ** -0.5
        return u * (scale / (u.norm(dim=axis, keepdim=True) + eps))

    def momentum_filter(self, betas):
        return self._orthogonal.momentum_filter(betas)

    def correlation_map(self, rows, cols):
        self._executed()
        if self.uses:          # the governing use's map, approximate: the rescale s depends on the gradient
            if self.exact and max_norm.solves(self.uses, rows, cols):
                raise NotImplementedError(f"dual exact: at {rows} x {cols} the step is a convex solve, whose "
                                          "pure-noise correlation map is neither stated nor measured")
            leads = [lead for _, _, lead, _ in max_norm.plan(self.uses, rows, cols)]
            if len({lead.kind for lead in leads}) > 1:
                raise NotImplementedError(f"dual: at {rows} x {cols} its parts are governed by norms of different "
                                          "kinds: no single stated map")
            return self._of(leads[0]).correlation_map(rows, cols)
        if self.kind == "sign":
            return Elementwise(damped=False).correlation_map(rows, cols)      # the sign's arcsine law, exact
        if self.kind == "spectral":
            return self._orthogonal.correlation_map(rows, cols)
        # normalised Gaussian vectors keep their correlation up to O(1 / length): the sampler measures the rest
        return _linear_map(rows, cols)

    def null_map_sampler(self):
        """The step's stateless form, measured per shape by the confinement null where the map above is approximate
        (its default eps negligible against pure-noise vector norms, as for Muon's); a max of uses' norms always."""
        return None if self.kind == "sign" and not self.uses else self.direction


DUAL = Chain(Dual(), "dual")
