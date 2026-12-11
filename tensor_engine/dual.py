"""Steepest descent in each parameter's derived norm (`param_geometry.ParamNorm`; exact at eps 0 for lines, the sign
and an operator norm under the exact polar, within Newton-Schulz's band under the quintic, within max(1, C) / (1 - γ)
in a max of uses' norms whose governing step is a line's or the sign's, `max_norm`; a Newton-Schulz governing step is
not covered), read off the graph: the steepest-descent form of Modula's normalised updates
(`docs/papers/modular_norm.md`). Each kind's unit-norm step is its block's scaled polar factor (claim `dual_step`):
sqrt(fan_out / fan_in) U V^T ("spectral", executed by its ``orthogonaliser``, scaled), unit-RMS columns ("columns"),
rows of norm 1 / sqrt(length) ("rows"), the sign ("sign"). The step moves its block's output by O(1) per unit lr, so
the lr keeps only the engine's derived coefficients (depth, batch, duration), in place of Modula's masses and
sensitivities. Registered with `calculus`.

A parameter whose uses read it differently or in slices (a tied lookup and head, a packed bias) takes the step, and
the rules, of the use whose norm bounds the others' up to Θ(1) along the scaling axes (`ParamNorm.uses`), rescaled into
every use's ball (the guarantee: `max_norm`). The uses' derived multipliers are not in their norms (findings
2026-10-30).
"""
from __future__ import annotations

import dataclasses
import functools
from dataclasses import dataclass

from . import max_norm
from .assumptions import Structure
from .newton_schulz import Orthogonaliser
from .calculus import (LINE_MONOTONICITY, MOMENTUM, SIGN_MONOTONICITY, Chain, Elementwise, MemoryClass, Orthogonal,
                       Transform, _frobenius, _linear_map,
                       _spectral_entry, counted_rank, descriptor_cap)
from .claims import DUAL_STEP, ORTHOGONAL_DAMPING
from .damped import consumed
from .errors import DerivationError
from .exponents import ONE, Mono
from .grades import Formed, Norm
from .param_geometry import ParamGeometry, ParamNorm
from .unit_ball import UnitBall

KINDS = ("auto", "spectral", "columns", "rows", "sign")


@dataclass(frozen=True)
class Dual(Transform):
    """``kind`` "auto" is a descriptor: `resolved` gives each parameter its norm's kind, block fans, stored ``rows`` and
    ``flipped`` layout (an explicit kind must match the derived one) and, for a max of uses' norms, the ``uses``; only a
    resolved step executes. ``rank``, ``momentum``, ``memory_class``: as `Orthogonal`'s (Muon's defaults). ``solve``:
    in a max of uses' norms, solve the step by ADMM where C > 1 (`max_norm.certified`, one SVD per operator use per
    iteration) instead of rescaling the governing use's, certified to ``gap``, the relative duality gap it stops at,
    with one damping factor on the whole step where the own step damps per line (`max_norm._damping`); where C <= 1
    the governing use's own step runs (its orthogonaliser's for an operator norm: steepest only for the exact polar).
    ``orthogonaliser``: its spectral direction's, as `Orthogonal`'s (the shipped quintic by default)."""
    kind: str = "auto"
    fan_in: Mono | None = None
    fan_out: Mono | None = None
    rows: int | None = None
    flipped: bool = False
    uses: tuple[ParamNorm, ...] = ()
    rank: str | Mono = "full"
    momentum: float = 0.95
    memory_class: MemoryClass = MemoryClass.FIXED
    solve: bool = False
    gap: float = 1e-6
    orthogonaliser: Orthogonaliser = Orthogonaliser.NEWTON_SCHULZ
    keeps_sign = True           # a scaled polar factor, unit-RMS rows or columns, or Sign(G): positive rescalings of G
    normalises_after_filter = True
    covariant = True            # its max-norm rescale and solve compare grade-0 quantities only (`max_norm.step`)

    def sign_type(self, eps_vanishing):
        return True         # some kinds' steps are unit-RMS rows or columns or Sign(G): not split by kind

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"Dual kind {self.kind!r}: one of {KINDS}")
        object.__setattr__(self, "rank", Orthogonal(rank=self.rank).rank)      # validated and normalised
        object.__setattr__(self, "memory_class", self._orthogonal.memory_class)     # validated like Muon's
        object.__setattr__(self, "orthogonaliser", self._orthogonal.orthogonaliser)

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
    def keeps_row_space(self):
        return self._matrix or self.kind == "rows"     # a scaled polar factor, or a left diagonal rescaling

    @functools.cached_property
    def _orthogonal(self) -> Orthogonal:
        return Orthogonal(rank=self.rank, momentum=self.momentum, memory_class=self.memory_class,
                          orthogonaliser=self.orthogonaliser)

    @property
    def damped_quantities(self):
        # the orthogonaliser's (Newton-Schulz's ||M||_F + eps), or each line's norm + eps in the state's dtype (`lmo`);
        # the sign is undamped; in a max of uses' norms, the governing uses' own steps' (`max_norm.step`)
        if self.uses:
            return tuple(q for use in self.uses if use.governs for q in self._of(use).damped_quantities or ()) or None
        if self.kind == "sign":
            return None
        return self._orthogonal.damped_quantities if self._matrix else ((self._lines, Formed.STATE),)

    @functools.cached_property
    def output(self):
        """`direction` over its unit ball's radius (a shape constant); in a max of uses' norms the governing use's
        step rescaled by a ratio of its norms (grade 0)."""
        if self.kind == "sign":
            return MOMENTUM / Norm(MOMENTUM, "|M|")
        return self._orthogonal.output if self._matrix else MOMENTUM / self._lines

    @functools.cached_property
    def _lines(self) -> Norm:
        return Norm(MOMENTUM, "line norms")

    def below_damping_degree(self):
        if self.kind == "sign":
            return None
        return self._orthogonal.below_damping_degree() if self._matrix else 1

    @property
    def monotonicity(self):
        """A spectral block's orthogonaliser's (its violation scaled by the step's radius); the sign and unit lines are
        their balls' LMOs (subgradients of the dual norms; damped lines, of its convex smoothing): monotone. None in a
        max of uses' norms: the governing use's step rescaled into the other balls (or solved) is no one ball's LMO,
        and no monotonicity is proved for it."""
        if self.uses:
            return None
        if self._matrix:
            own = self._orthogonal.monotonicity
            if own.violation is None:
                return own
            radius = UnitBall.of("spectral", self.flipped).r
            return dataclasses.replace(own, violation=lambda a, b: radius(*a.shape) * own.violation(a, b))
        return SIGN_MONOTONICITY if self.kind == "sign" else LINE_MONOTONICITY

    @property
    def cap(self) -> Mono | None:
        return self._orthogonal.cap if self._matrix else ONE     # a vector block has rank one

    @property
    def structure(self):
        if self.kind == "sign":
            return Structure.SIGN
        return Structure.ALIGNED if self.cap == ONE else Structure.FLAT

    @property
    def descriptor(self):
        return "elementwise" if self.kind == "sign" else f"spectral {descriptor_cap(self.cap)}"

    @property
    def assumes(self):
        return self._orthogonal.assumes if self._matrix else ()

    def resolved(self, geometry: ParamGeometry) -> Transform:
        norm = geometry.norm
        if norm is None or norm.kind is None:
            raise DerivationError(f"dual: no steepest-descent step for this parameter: "
                                  f"{'no derived norm' if norm is None else norm.reason}")
        if self.kind not in ("auto", norm.kind):
            raise DerivationError(f"dual {self.kind}: the parameter's norm is {norm.reason}")
        rank = self._orthogonal.resolved(geometry).rank if norm.kind == "spectral" else self.rank
        return dataclasses.replace(self, kind=norm.kind, fan_in=norm.fan_in, fan_out=norm.fan_out, rows=norm.rows,
                                   flipped=norm.flipped, uses=norm.uses, rank=rank)

    def lifted_by(self, geometry):
        """This step with the block's uses (`lag_response`), on a spectral block only (a vector block has rank one)."""
        norm = geometry.norm
        spectral = norm is not None and norm.kind == "spectral"
        return dataclasses.replace(self, uses=norm.uses) if spectral and self.unresolved_rank else None

    def lag_response(self, t, uses):
        """Muon's on a spectral step, the orthogonalised momentum times the ball's radius; none in a max of uses (its
        rescale depends on the gradient) or another kind."""
        spectral = self.kind in ("auto", "spectral") and not self.uses
        return self._orthogonal.lag_response(t, uses) if spectral else None

    def stored_rows(self, param, transposed: bool = False) -> int:
        if self.rows is None:
            return super().stored_rows(param, transposed)
        return len(param.shape) - self.rows if transposed else self.rows     # stored (in, out): the other run

    def transposed(self) -> Transform:
        return dataclasses.replace(self, flipped=not self.flipped,
                                   uses=tuple(dataclasses.replace(use, flipped=not use.flipped) for use in self.uses))

    @functools.cached_property
    def _children(self) -> tuple[Dual, ...]:
        """The step in each use's norm alone, one object per use (its damped quantities are this step's)."""
        return tuple(dataclasses.replace(self, kind=use.kind, flipped=use.flipped, uses=()) for use in self.uses)

    def _of(self, use) -> Dual:
        """The step in one use's norm alone."""
        return self._children[self.uses.index(use)]

    def _own_damping(self, use) -> tuple | None:
        """The one damped quantity of the step in ``use``'s norm alone, with where it is formed (`grades.Formed`);
        None: undamped."""
        quantities = self._of(use).damped_quantities
        if quantities is None:
            return None
        if len(quantities) != 1:
            raise ValueError(f"dual: {use.kind}'s own step damps {len(quantities)} quantities, not one")
        return quantities[0]

    def _block(self, fi: Mono, fo: Mono) -> tuple[Mono, Mono]:
        """One block's fans: the norm's, or (unresolved) the fans the rule is given."""
        return (fi, fo) if self.fan_in is None else (self.fan_in, self.fan_out)

    def entry(self, g, fi, fo):
        fi, fo = self._block(fi, fo)
        (sing,) = DUAL_STEP.exponent(fan_in=fi, fan_out=fo)
        rank = counted_rank(self.cap, fi, fo)
        return _spectral_entry(sing, rank, fi, fo)

    def eps(self, g, fi, fo):
        if self.kind == "sign" or (self._matrix and self.orthogonaliser.rules.eps_inert):
            return None
        (out,) = ORTHOGONAL_DAMPING.exponent(frob=_frobenius(g, *self._block(fi, fo)))
        return out

    def vectors(self):
        return self

    def execute(self, g, state, t, betas, eps, *, weight=None):
        self._executed()
        return self.direction(self.filtered(g, state, betas), eps)

    def filtered(self, g, state, betas):
        return self._orthogonal.filtered(g, state, betas)

    def unit_ball(self):
        """The ball `direction` is the (damped, for vectors; its orthogonaliser, for a matrix) LMO of. In a max of uses'
        norms, the governing use's, carrying the uses its tangent step is rescaled into
        (`max_norm.within_uses`); disjoint slices each have their own governing use, and no one ball holds
        them."""
        self._executed()
        if self.uses:
            if self.solve:
                raise DerivationError("dual: a tangent step over the intersection of the uses' balls is not "
                                      "implemented (`solve` solves the plain max-norm step only)")
            leads = [use for use in self.uses if use.governs]
            if len(leads) != 1:
                raise DerivationError(f"dual: a tangent step in a max of uses' norms needs one governing use, and "
                                      f"{len(leads)} disjoint groups of uses have one each: no one ball holds them")
            if leads[0].slice is not None:
                raise DerivationError(f"dual: the governing use ({leads[0].reason}) reads only part {leads[0].slice} "
                                      "of the parameter: the tangent step's ball is on the whole view")
            return dataclasses.replace(self._of(leads[0]).unit_ball(), uses=self.uses)
        return UnitBall.of(self.kind, self.flipped)

    @property
    def rules_read_lmo(self):
        return True     # its rules read `direction`, its unit ball's LMO (polar for a spectral block: no branch)

    def direction(self, u, eps: float = 1e-7):
        """The unit-norm step of the momentum-filtered gradient ``u`` (stateless): the LMO of `unit_ball`, damped by
        eps for lines and its orthogonaliser's for an operator norm. In a max of uses' norms, `max_norm.step`: the
        governing use's step rescaled into every ball, steepest only as far as that step is (Newton-Schulz's band or
        the exact polar for an operator norm, exact at eps 0 for lines and the sign); with ``solve``, the certified
        solve where C > 1."""
        if self.uses:
            return max_norm.step(self.uses, u, lambda use, g: self._of(use).direction(g, eps), eps, self.solve,
                                 self.gap, self._own_damping)
        ball = UnitBall.of(self.kind, self.flipped)
        if self.kind == "spectral":
            return self._orthogonal.orthogonalise(u, eps) * ball.r(*u.shape)
        if self.kind == "sign":
            return ball.lmo(u, eps)
        return ball.lmo(u, consumed(eps, self._lines, lambda: ball.lines(u), rows=True))

    def momentum_filter(self, betas):
        return self._orthogonal.momentum_filter(betas)

    def correlation_map(self, rows, cols):
        self._executed()
        if self.uses:          # the governing use's map, approximate: the rescale s depends on the gradient
            if self.solve and max_norm.solves(self.uses, rows, cols):
                raise DerivationError(f"dual solve: at {rows} x {cols} the step is a convex solve, whose "
                                      "correlation map is neither stated nor measured")
            leads = [lead for _, _, lead, _ in max_norm.plan(self.uses, rows, cols)]
            if len({lead.kind for lead in leads}) > 1:
                raise DerivationError(f"dual: at {rows} x {cols} its parts are governed by norms of different "
                                      "kinds: no single stated map")
            return self._of(leads[0]).correlation_map(rows, cols)
        if self.kind == "sign":
            return Elementwise(damped=False).correlation_map(rows, cols)      # the sign's arcsine law, exact
        if self.kind == "spectral":
            return self._orthogonal.correlation_map(rows, cols)
        # normalised Gaussian vectors keep their correlation up to O(1 / length): `stateless_step` measures the rest
        return _linear_map(rows, cols)

    def stateless_step(self):
        """The step's stateless form, measured per shape where the map above is approximate (its default eps
        negligible against Gaussian vector norms, as for Muon's); a max of uses' norms always."""
        return None if self.kind == "sign" and not self.uses else self.direction


DUAL = Chain(Dual(), "dual")
