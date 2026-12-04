"""Update normalisations of the frontier models' optimizers, as optimizer-calculus transforms (`calculus.Transform`).


* `UnitRMS(inner, gamma)`: update-RMS matching, Q'(G) = gamma Q(G) / rho. Moonlight / Kimi K2's Muon
  (0.2 sqrt(max(n, m)) NS(M)) and DeepSeek-V4's (gamma = 0.18) are ``UnitRMS(Orthogonal(), gamma)`` with the
  published ``by="shape"``: rho is the RMS a full-rank orthogonalised update at that shape, 1/sqrt(max(n, m))
  (`claims.ORTHOGONAL_FULL_RANK_RMS`), not the actual RMS. Here the shape is the transform's matrix domain: for a
  stack of independent matrices it is one member's shape, not the shape obtained by flattening the stack into one
  matrix. The two differ for a rank-deficient update (a rank-r
  update's published step has RMS gamma sqrt(r / min(n, m))). ``by="actual"`` divides by the measured RMS (exactly
  gamma for every update). The published form is a fixed per-shape rescaling of the inner transform, so it keeps
  Muon's rank-independent lr; the actual form makes the step's effect depend on the gradient's rank (its entries are
  pinned to gamma while the action's gain still moves with the rank).
* `Clipped(inner, d)`: Adafactor's update clipping U / max(1, RMS(U) / d) (Shazeer & Stern 2018, Sec. 6) over any
  transform: a factor in [d / RMS(U), 1] on each step, which changes no exponent while RMS(U) = Theta(1). `ADAFACTOR`
  clips the factored estimator.
* `Balanced`: DeepSeek-V4.1-Flash's Sinkhorn-balanced update (embeddings, head, Engram tables): Nesterov momentum,
  rows with norm <= tau * mean row norm zeroed, K alternating row / column l2 normalisations (rows first and last),
  times sqrt(row length) (unit row RMS). A diagonal rescaling of its input (rank preserved), unit-RMS rows,
  degree-0 homogeneous; a sign outer product on a rank-one gradient (`claims.BALANCED_*`).
* `PostSecondMoment(inner, block, beta)`: the inner transform's output divided by the root of a running second moment
  of that output, averaged over a block of entries (`calculus.SecondMoment`'s entry, rows or columns: NorMuon's
  neuron): degree-0 homogeneous, O(1) entries whatever the inner's scale. Its eps tracks the inner's entries.
  NorMuon and AdaMuon are compositions (`NORMUON`, `ADAMUON`): Muon (AdaMuon: `SignOrthogonal`, of Sign(M)), this
  normaliser, then ``UnitRMS(by="actual")`` (their 0.2 sqrt(mn) / ||O||_F).
* `clip_factor` / `score_clip_factors`: QK-Clip's factor on a bilinear score from the score's trained scale
  (`claims.QK_CLIP`); the executed clip is `score_clip.ScoreClip`.

Imported by `calculus` (which the transforms register with); torch-free (each transform's `execute` runs in `torch_optim`).
"""
from __future__ import annotations

import dataclasses
import functools
import math

import numpy as np
from dataclasses import dataclass

from .assumptions import ATTAINED_STEP_MAGNITUDE, NOMINAL_SHAPE_RMS, ExactRank, Stated, Structure
from .calculus import (FULL_RANK_GRADIENT, MOMENTUM, RANK_ONE_GRADIENT, SHARED_DAMPING, Chain, Elementwise,
                       MemoryClass, Momentum, OneUseDirection, Orthogonal, RowBlocks, SecondMoment, Transform, Wrapper,
                       _checked_rank, _entails_attainment, _crossings, _inner, _limit, _linear_map, read_rank, scaled_l2)
from .claims import BALANCED_DIAGONAL, BALANCED_RANK_ONE_SIGN, BALANCED_UNIT_ROWS, QK_CLIP, UNIT_RMS_RESCALE
from .crossover import BaseCount, Crossover
from .damped import consumed
from .errors import DerivationError, FirstStepRefused, LimitRefusal
from .exponents import ONE, Mono, mono_max, mono_min
from .grades import Expression, Formed, Norm
from .working_precision import working_dtype

BALANCED_POSITION_SUM = Stated(
    "balanced_position_sum",
    "The Sinkhorn-balanced step D_r G D_c (claims.BALANCED_DIAGONAL) of a gradient summed over P positions acts on a "
    "past input as a sign step does (`rules.update_gains` 'sign': SIGN_UPDATE_COHERENCE's exponents, not its Stein "
    "constant; the sign step's stated P_eff, non-cancellation and operator readings with D_r G D_c for its +-1 "
    "entries): the input's own term x^T D_c x is a coherent fan-in sum (D_c positive and O(1) over exchangeable "
    "features; an id-read table's own term is its column), diluted through the row norms by the positions, over the "
    "other positions' incoherent overlaps. A diagonal rescaling, not an orthogonalisation: it moves each singular "
    "value by at most the diagonals' condition numbers, so Muon's flat rank-min(P, fans) reading undercounts it "
    "(measured: tests/test_balanced_measured.py). Read at step one from a zero state, as the sign step's.")

DENSE_RANK_ONE_FACTOR = Stated(
    "dense rank-one factor",
    "A rank-one gradient a b^T's factor along the last-normalised side (b for side=\"in\", a for \"out\") has no zero "
    "entries, and no entry of the other factor is at most tau x its mean magnitude (zeroed rows): the balanced step is "
    "then exactly sign(a) sign(b)^T at unit RMS (claims.BALANCED_RANK_ONE_SIGN). n_b < n nonzero entries dilute its "
    "action by sqrt(n_b / n) and the kept rows by sqrt(kept / m): a smaller step than the sign rule reads when the "
    "input is sparse.",
    consequence=("balanced_rank_one_sign",), gradient_rank=True)

CLIP_AS_MULTIPLIER = Stated(
    "clip_as_multiplier",
    "QK-Clip's repeated rescaling of a score's two factors acts on training like a fixed score multiplier of the "
    "clip's factor (claims.QK_CLIP, (3)): exact for the forward at the step it fires, approximate for the dynamics "
    "after it (a normalising optimizer's steps keep their size while the clipped weights shrink, so the clipped "
    "factors move relatively faster than under a multiplier).",
    consequence=("qk_clip",))


@dataclass(frozen=True)
class UnitRMS(Wrapper):
    """Update-RMS matching: Q'(G) = gamma Q(G) / rho (see module docstring). ``by``: "shape" (the published rule: rho is
    the inner transform's full-rank RMS at the matrix's shape, `Transform.full_rank_rms`) or "actual" (rho = RMS(Q(G))
    measured). Exponents: entry gamma + (inner entry - rho's exponent) (claims.UNIT_RMS_RESCALE): 0 at full rank or
    by="actual"; the rest is the inner's; vectors run the inner's vector rule unnormalised (the published matching
    rescales the matrices only)."""
    inner: Transform = Orthogonal()
    gamma: float = 0.2
    by: str = "shape"
    scalar_multiple = True
    covariant = _inner("covariant")     # gamma over a shape constant or the step's own RMS

    @property
    def scalar_reads_step(self):
        return self.by == "actual"

    @property
    def clip_premise(self):
        return None if self.by == "actual" else self.inner.clip_premise    # "actual" divides the clipped RMS out

    def lag_response(self, t, uses):
        """The inner's for "shape" (a fixed per-shape rescale); none for "actual" (each step renormalised)."""
        return self.inner.lag_response(t, uses) if self.by == "shape" else None

    def __post_init__(self):
        if self.by not in ("shape", "actual"):
            raise ValueError(f"UnitRMS by={self.by!r}: 'shape' or 'actual'")
        if self.gamma <= 0:
            raise ValueError(f"UnitRMS gamma={self.gamma}: a positive target RMS")
        super().__post_init__()

    @property
    def name(self):
        return f"{self.inner.name}_rms"

    @property
    def imposed_memory(self):
        return (MemoryClass.FIXED,) if self.by == "actual" else ()

    @classmethod
    def variants(cls):
        return cls(), NORMUON_STEP, ADAMUON_STEP        # Moonlight / Kimi's 0.2; NorMuon's and AdaMuon's alignment

    @property
    def executable(self):
        return self.inner.executable and (self.by == "actual" or self._shape_fixed)

    @property
    def own_assumptions(self):
        return () if self.by == "actual" or self._shape_fixed else (NOMINAL_SHAPE_RMS,)

    @property
    def fixed_multiple(self) -> bool:
        return self.by == "shape" and self._shape_fixed    # gamma / rho a function of the shape alone

    @property
    def _shape_fixed(self) -> bool:
        # `Transform.full_rank_rms` is None at every shape or at none: (1, 1) probes all
        return self.inner.full_rank_rms(1, 1) is not None

    @property
    def second_moment_sized(self):
        # by="actual" renormalises each step to RMS gamma: v does not set the size
        return self.by == "shape" and self.inner.second_moment_sized

    @property
    def entrywise(self):
        return self.by == "shape" and self.inner.entrywise

    @functools.cached_property
    def output(self):
        # gamma / rho: a shape constant, or the step's own RMS
        inner = self.inner.output
        return inner / Norm(inner, "RMS(Q)", whole=True) if self.by == "actual" else inner

    @property
    def centred_response(self):
        return self.by == "shape" and self.inner.centred_response

    @property
    def linear(self):
        return self.by == "shape" and self.inner.linear      # a constant rescaling of a linear step

    @property
    def normalises_after_filter(self):
        return self.by == "actual" or self.inner.normalises_after_filter

    @property
    def weight_relative(self):
        # a shape constant keeps a weight-relative step's scale; the measured RMS divides it out
        return self.by == "shape" and self.inner.weight_relative

    def entry(self, g, fi, fo):
        inner = self.inner.entry(g, fi, fo)
        ratio = ONE if self.by == "actual" else inner - self.inner.full_rank().entry(g, fi, fo)
        (out,) = UNIT_RMS_RESCALE.exponent(gamma=ONE, ratio=ratio)     # gamma: a constant
        return out

    def below_damping_degree(self):
        if self.by == "actual" and self.inner.below_damping_degree() is not None:
            return 0
        return self.inner.below_damping_degree()

    def vectors(self):
        return self.inner.vectors()

    def execute(self, g, state, t, betas, eps, *, weight=None):
        u = self._inner_step(g, state, t, betas, eps, weight)
        if self.by == "shape":
            return u * (self.gamma / self._shape_rms(*g.shape))
        return scaled_l2(u, mean=True)[0] * self.gamma      # a zero step stays zero

    def first_step(self, law, betas):
        """Q'(G) = gamma Q(G) / rho: gain and step size are the inner transform's times gamma / rho (claim `unit_rms_rescale`), rho
        the full-rank RMS at the matrix's shape (``by="shape"``) or the step's own RMS ||Q(G)||_F / sqrt(numel) (``"actual"``,
        which pins the step's RMS to gamma)."""
        from .step_constants import StepResponse
        inner = self.inner.first_step(law, betas)
        if self.by == "shape":
            rho = self._shape_rms(law.rows, law.cols)
        else:
            rho = inner.fro / math.sqrt(law.numel) if law.numel > 0 else 0.0
        factor = self.gamma / rho if rho > 0 else 0.0
        return StepResponse(factor * inner.gain, factor * inner.fro)

    def unit_ball(self):
        """None: its radius gamma / rho is a shape function no rows^a cols^b holds (Muon's sqrt(max(rows, cols))), or,
        by "actual", depends on the gradient (the step's measured RMS)."""
        return None

    def _shape_rms(self, rows, cols):
        rho = self.inner.full_rank_rms(rows, cols)
        if rho is None:
            raise DerivationError(f"transform {self.name}: by='shape' needs an inner whose full-rank update RMS "
                                  "the shape fixes")
        return rho

    def full_rank_rms(self, rows, cols):
        return self.gamma


UPDATE_CLIPPING = Stated(
    "update clipping changes no exponent",
    "U / max(1, RMS(U) / d) is read as U: the clip is inactive at the base (RMS(U) <= d, a constant the engine is not "
    "given) and stays so. A gradient-free inner (Adam, sign, Muon) is bounded, so this is that constant; one growing "
    "with the gradient (SGD) is refused where RMS(U) grows along an axis (`Chain.lr`, `sde.schedule`).")


@dataclass(frozen=True)
class Clipped(Wrapper):
    """Update clipping: Q'(G) = Q(G) / max(1, RMS(Q(G)) / d), the RMS over the executed matrix (or vector). The rest is
    the inner transform's (`UPDATE_CLIPPING`); vectors run the inner's vector rule clipped (Adafactor clips vectors
    too). Not entrywise: the factor reads the whole matrix."""
    inner: Transform = Elementwise(power=2, moment="factored")
    d: float = 1.0
    entrywise = False
    own_assumptions = (UPDATE_CLIPPING,)
    clip_premise = UPDATE_CLIPPING
    scalar_multiple = True
    scalar_reads_step = True
    covariant = False       # RMS(U) is compared with the fixed d

    def __post_init__(self):
        super().__post_init__()
        if self.d <= 0:
            raise ValueError(f"Clipped d={self.d}: a positive threshold")
        if self.inner.weight_relative:      # an absolute threshold on a step sized by the weight: clip, then rescale
            raise ValueError(f"Clipped({self.inner.name}): clip the inner update, then wrap it in Relative")

    @property
    def name(self):
        return f"{self.inner.name}_clipped"

    @classmethod
    def variants(cls):
        return (cls(),)                 # Adafactor's estimator with its proposed d = 1

    def execute(self, g, state, t, betas, eps, *, weight=None):
        u = self._inner_step(g, state, t, betas, eps, weight)
        return u / (scaled_l2(u, mean=True)[1] / self.d).clamp_min(1.0)

    def operator_bound(self, fi, fo):
        # The executed scalar is in [0, 1], including while the clip binds.
        return self.inner.operator_bound(fi, fo)

    def unit_ball(self):
        """The inner's where the clip cannot bind on it: every point of a radius-1 ball has entries, so RMS, at most 1
        (a block's norm bounds its entries), so d >= 1. Elsewhere None: a binding clip's factor depends on the
        gradient."""
        ball = self.inner.unit_ball()
        return ball if ball is not None and ball.radius == (0.0, 0.0) and self.d >= 1 else None

    def first_step(self, law, betas):
        """The inner first step times min(1, d / RMS), RMS = ||Q(G)||_F / sqrt(numel) read on the inner response."""
        from .step_constants import StepResponse
        inner = self.inner.first_step(law, betas)
        rms = inner.fro / math.sqrt(law.numel) if law.numel > 0 else 0.0
        factor = min(1.0, self.d / rms) if rms > 0 else 1.0
        return StepResponse(factor * inner.gain, factor * inner.fro)

    def action_ratio(self, law, betas):
        """The inner's where the clip's factor is the same at every draw: d at or above a per-draw upper bound of
        the inner step's RMS (inactive), or that RMS fixed (`Transform.step_rms`). Refused otherwise: a clip that
        binds on some draws divides those by their own RMS, and the law's RMS says nothing of one draw's."""
        if law.x is None:
            return self.inner.action_ratio(law, betas)
        bounds = self.inner.step_rms(law, betas)
        if bounds is None or not (bounds[1] <= self.d or math.isclose(bounds[1], self.d) or math.isclose(*bounds)):
            raise FirstStepRefused(
                f"the action ratio of {self.name}: its clip at RMS {self.d:g} is inactive only under a per-draw "
                f"upper bound of {self.inner.name}'s step RMS (bounds derived: {bounds}); where it binds on some "
                "draws the ratio under their per-draw normalisation is not derived")
        return self.inner.action_ratio(law, betas)

    def full_rank_rms(self, rows, cols):
        rho = self.inner.full_rank_rms(rows, cols)
        return None if rho is None else min(rho, self.d)


# Adafactor (Shazeer & Stern 2018, Alg. 4) with its proposed d = 1 and an absolute lr; its relative step size is
# `relative.Relative(ADAFACTOR.transform, normalised=False)`. Unlike the box, the group's beta1 momentum runs before the
# normalisation (the clip acts on m_hat / sqrt(V), not on the unfiltered U) and beta2 is fixed with Adam's bias
# correction instead of 1 - t^-0.8.
ADAFACTOR = Chain(Clipped(Elementwise(power=2, moment="factored"), 1.0), "adafactor")


def _rank_one_is_sign(iterations: int) -> bool:
    """Balanced on a rank-one gradient is a sign outer product (claims.BALANCED_RANK_ONE_SIGN, proved from its
    ``sign_iterations`` normalisations on; one keeps the fan-in factor's magnitudes)."""
    return (iterations >= BALANCED_RANK_ONE_SIGN.value("sign_iterations")
            and "rank_one_step_is_sign_outer_product" in BALANCED_RANK_ONE_SIGN.facts)


@dataclass(frozen=True)
class Balanced(Transform):
    """Sinkhorn-balanced Nesterov update.
    M <- b M + (1 - b) G, G' = b M + (1 - b) G (`Momentum.NESTEROV_EMA`),
    rows of G' with l2 norm <= ``tau`` x the mean row norm zeroed, then ``iterations`` (odd) alternating l2
    normalisations, rows first and last, times sqrt(row length) (`update_norms.Balanced.balance`).

    ``side``: whose vectors the last normalisation makes unit RMS, in the (fan_out, fan_in) view: "in" (rows: one
    fan-in vector per output coordinate, e.g. a head's per-vocabulary rows) or "out" (columns: one fan-out vector per
    input coordinate, e.g. an embedding's per-token columns); `transposed` swaps it, so a table stored (vocab, d)
    normalises its token rows either way. ``rank``: whether the gradient it balances is rank one: "one", "full"
    (default: more terms) or "auto" (read, `calculus.read_rank`, as `SignOrthogonal`'s). ``momentum``: b (not
    published; Muon's 0.95 by default).

    Exponents (claims): entries O(1), exponent 0, whatever the gradient's scale (BALANCED_UNIT_ROWS: unit-RMS rows,
    degree-0 homogeneous, no damping: ``tau`` is relative). Structure: on a rank-one gradient a rank-one step
    (BALANCED_DIAGONAL), the aligned sign outer product from three normalisations (BALANCED_RANK_ONE_SIGN); on more
    terms "sign", a normalised sum over positions like Adafactor's factored step (`BALANCED_POSITION_SUM`), not
    Muon's flat spectrum. Vectors run Adam (as published). Its correlation map is the linear one, an approximation
    (on Gaussian noise the balancing is a near-scalar normalisation, off by O(1/rows + 1/cols)); the executed map is
    measured at each shape (`stateless_step`)."""
    rank: str = "full"
    momentum: float = 0.95
    tau: float = 1e-3
    iterations: int = 11
    memory_class = MemoryClass.FIXED
    side: str = "in"
    executable = True
    normalises_after_filter = True
    covariant = True        # tau is relative to the mean row norm
    output = MOMENTUM / Norm(MOMENTUM, "row and column norms")     # alternating l2 normalisations (`balance`)

    def below_damping_degree(self):
        return None

    def __post_init__(self):
        object.__setattr__(self, "rank", _checked_rank("Balanced", self.rank))
        if self.rank not in ("one", "full", "auto"):
            raise ValueError(f"Balanced rank {self.rank}: 'one', 'full' or 'auto' (its action reads no rank cap)")
        if self.iterations < 1 or self.iterations % 2 == 0:
            raise ValueError(f"Balanced iterations {self.iterations}: an odd number (rows first and last)")
        if self.side not in ("in", "out"):
            raise ValueError(f"Balanced side {self.side!r}: 'in' or 'out'")
        if self.tau < 0:
            raise ValueError(f"Balanced tau {self.tau}: a relative row-norm threshold (>= 0)")

    @property
    def name(self):
        return "balanced"

    @property
    def row_blocks(self):
        if self.side == "in":
            return RowBlocks.THRESHOLD if self.tau else RowBlocks.EQUAL
        return None

    @classmethod
    def variants(cls):
        return (cls(),)

    @property
    def one_use_direction(self):
        # tau > 0 zeroes the rows of G' under tau x the mean row norm, which a rank-one G can have: not a multiple of Sign(G)
        return OneUseDirection.SIGN if self.tau == 0 and _rank_one_is_sign(self.iterations) else None

    @property
    def keeps_sign(self):
        return self.tau == 0        # D_rows G D_cols, positive diagonals, after any number of normalisations

    @property
    def _sign_outer_product(self):
        return self.rank == "one" and _rank_one_is_sign(self.iterations)

    @property
    def assumes(self):
        if self._sign_outer_product:
            return (RANK_ONE_GRADIENT, DENSE_RANK_ONE_FACTOR)
        one = (RANK_ONE_GRADIENT,) if self.rank == "one" else ()
        return one if self.structure == Structure.FLAT else (*one, BALANCED_POSITION_SUM)

    @property
    def cap(self):
        """1 on a rank-one gradient (the sign outer product, or claims.BALANCED_DIAGONAL's rank bound); else None."""
        kept = "step_rank_at_most_gradient_rank" in BALANCED_DIAGONAL.facts
        return ONE if self._sign_outer_product or (self.rank == "one" and kept) else None

    @property
    def structure(self):
        # rank one: the aligned sign outer product (claims.BALANCED_RANK_ONE_SIGN) or a rank-one update
        # (claims.BALANCED_DIAGONAL); else a normalised sum over positions (`BALANCED_POSITION_SUM`)
        if self._sign_outer_product:
            return Structure.ALIGNED
        return Structure.FLAT if self.cap == ONE else Structure.SIGN

    def entry(self, g, fi, fo):
        (out,) = BALANCED_UNIT_ROWS.exponent(grad=g)
        return out

    def vectors(self):
        return Elementwise(memory_class=self.memory_class)

    def resolved(self, geometry):
        if not self.unresolved_rank:
            return self
        return dataclasses.replace(self, rank="one" if read_rank(geometry, self).rank == "one" else "full")

    def lifted_by(self, geometry):
        """Itself where "auto" reads rank one; None where it reads more terms, which its action does not read."""
        return self if self.unresolved_rank and read_rank(geometry, self).rank == "one" else None

    def lag_response(self, t, uses):
        """One term without momentum: lag 0 alone (b = 0: the Nesterov EMA is G); else None (not derived)."""
        return np.eye(1, t)[0] if self.momentum == 0 and uses == 1 else None

    def first_step(self, law, betas):
        """One use: the gradient is rank one and the balanced update is the sign outer product (claim
        `balanced_rank_one_sign`; ``tau`` taken negligible), the first step of a sign step (`Elementwise.first_step`).
        Several uses, or too few normalisations for the sign outer product: the alternating row / column
        normalisations read in the uses' width limit (`use_limit.balanced_step`; side "out" on G^T)."""
        if law.uses > 1 or not _rank_one_is_sign(self.iterations):
            from . import use_limit
            from .step_constants import use_step
            return use_step(law, functools.partial(use_limit.balanced_step, iterations=self.iterations, tau=self.tau),
                            transposed=self.side == "out")
        return Elementwise().first_step(law, betas)

    def action_ratio(self, law, betas):
        """Of the step `first_step` reads: one use's sign outer product has the sign step's ratio; one iteration is the
        row normalisation (side "out": the columns'), whose ratio it has (`use_limit.normalised_action`); a longer
        balance on several uses has no derived ratio and reads the isotropic default, stated; a lookup's is 1. Rows
        under ``tau`` move it by O(their share), as the step, whose refusal of a larger share precedes it."""
        if law.x is None:
            return 1.0
        from . import use_limit
        from .step_constants import fixed_support, use_action
        if law.uses == 1 and _rank_one_is_sign(self.iterations):
            # the sign step times sqrt(n / n_b), n_b the summed side's nonzero count (claim `balanced_rank_one_sign`)
            fixed_support(law, "a balanced step's action ratio on one use", (0,) if self.side == "out" else (1,))
            return Elementwise().action_ratio(law, betas)
        if self.iterations > 1:
            return super().action_ratio(law, betas)
        block = SecondMoment.COLUMNS if self.side == "out" else SecondMoment.ROWS
        return use_action(law, functools.partial(use_limit.normalised_action, block=block.value))

    def transposed(self):
        return dataclasses.replace(self, side={"in": "out", "out": "in"}[self.side])

    @staticmethod
    def balance(g, tau: float = 1e-3, iterations: int = 11, side: str = "in"):
        """Sinkhorn-balance a matrix, normalising rows last (columns when ``side="out"``)."""
        if side == "out":
            return Balanced.balance(g.T, tau, iterations, "in").T
        # Row RMS removes the common sqrt(row length); scale the mean reduction to avoid overflow too.
        comparison = g.to(working_dtype(Formed.FLOAT32, g.dtype))
        rho = scaled_l2(comparison, 1, mean=True)[1]
        top = rho.amax()
        mean = (rho / top.masked_fill(top == 0, 1)).mean() * top
        update = g * (rho > tau * mean)
        for k in range(iterations):
            update = scaled_l2(update, 1 - k % 2)[0]
        return update * update.shape[1] ** 0.5

    def execute(self, g, state, t, betas, eps, *, weight=None):
        return self.balance(Momentum.NESTEROV_EMA.step(g, state, self.momentum), self.tau, self.iterations, self.side)

    def momentum_filter(self, betas):
        return Momentum.NESTEROV_EMA.filter(self.momentum)

    def correlation_map(self, rows, cols):
        return _linear_map(rows, cols)

    def stateless_step(self):
        import functools

        return functools.partial(self.balance, tau=self.tau, iterations=self.iterations, side=self.side)


SIGN_TERM_COUNT = Stated(
    "sign_term_count",
    "Sign(M) of k comparable rank-one terms (uses times momentum lags) is a kernel matrix whose top singular value is "
    "at least (sigma_1(k) - o(1)) n, sigma_1(k) = Gamma(k/2) / (sqrt(pi) Gamma((k + 1)/2)) for equal uncorrelated terms "
    "(1, 2/pi, 1/2, ...), and momentum's geometric weights keep it Theta(n): at a fixed term count its stable rank is "
    "Theta(1) at every step (shared inputs lower it). Newton-Schulz of it lifts a width-independent R_K(k) = "
    "sum_l N(k, l) p_K(|lambda_l(k)|)^2 modes (15, 30 at K = 2 and k = 2, 3; the closed form's 599, 4137 at the "
    "shipped K = 5, unconfirmed at n <= 2048), so the step's counted rank is min(n, R_K(k)): the rank-one exponents, "
    "flat only below a width j*_K(k) that geometric weights leave undetermined. Only a term count growing like the "
    "fans (`FULL_RANK_GRADIENT`) makes Sign(M) = sqrt(2/pi) M / ||M|| plus full-rank noise and the flat rule exact "
    "(tests/test_update_norms.py).",
    gradient_rank=True)
SIGN_RANK_ONE_STEP = Stated(
    "sign_rank_one_step",
    "For M exactly rank one (one use, no momentum) Newton-Schulz of Sign(M) is the sign outer product, aligned on its "
    "input: above the flat rule by the gain ratio (`bounds.rank_one_lifts`, tests/test_conformance.py "
    "test_mlp_width).")
SIGN_SHARED_INPUT = Stated(
    "sign_shared_input",
    "The spread Sign step acts coherently on an input part its terms share (a nonzero mean, e.g. relu's), which the "
    "flat rule undercounts (measured on relu inputs, not on zero-mean sin; tests/test_update_norms.py); Muon's "
    "action-ratio correction is not derived for Sign.")
SIGN_CORRELATION_MAP = Stated(
    "sign_correlation_map",
    "The step correlation reads Sign's exact entry map 2/pi arcsin(rho), then Newton-Schulz's Gaussian map, valid "
    "for sign matrices only by universality (not proved).")


@dataclass(frozen=True)
class SignOrthogonal(Orthogonal):
    """AdaMuon's direction: Newton-Schulz of Sign(M) (adamuon sec/1.intro.tex:37). Sign(M) has unit entries, so the
    damped quantity ||Sign(M)||_F = sqrt(fan_in fan_out) does not depend on the gradient (degree 0, never damped by
    it). Rank: Sign(M) of a rank-one M is the sign outer product (`SIGN_RANK_ONE_STEP`); of a fixed count of terms its
    stable rank stays Theta(1) (`SIGN_TERM_COUNT`), so "auto" resolves to the gradient's reading (`calculus.read_rank`)
    alone: "full", "one" (one term, no momentum) or a read fixed count (an `ExactRank` of exponent 0, at the rank-one
    cap), whose crossings past step one are unknown but for one term without momentum; a growing rank cap R is refused
    (Sign does not keep it). Its rows leave M's row space: at rank "full" its capture certificate has only the flat
    saturated branch (`capture.py`). Not a variant on its own (`ADAMUON`)."""
    spectral = False                # Sign(M) mixes M's singular directions
    keeps_row_space = False         # Newton-Schulz's input is Sign(M)
    step_form = None
    monotonicity = None             # G -> O(Sign(G)) is not monotone even for the exact polar factor (tests)
    one_use_direction = OneUseDirection.SIGN      # Sign(G) of a rank-one G is the sign outer product
    row_blocks = RowBlocks.EQUAL    # Sign(M)'s slices have unit entries; comparable spectra (`parts.ROW_BLOCK_SPECTRA`)

    def __post_init__(self):
        super().__post_init__()
        fixed = isinstance(self.rank, ExactRank) and self.rank.read and self.rank.r == ONE     # a read fixed count
        if self.rank not in ("one", "full", "auto") and not fixed:
            raise ValueError(f"SignOrthogonal rank {self.rank}: Sign(M) keeps no rank cap; use 'one', 'full' or "
                             "'auto'")

    @classmethod
    def variants(cls):
        return ()

    @property
    def name(self):
        return "sign_muon"

    @functools.cached_property
    def orthogonalised(self):
        return MOMENTUM / Norm(MOMENTUM, "|M|")      # Sign(M): unit entries, grade 0

    @property
    def cap(self):
        """A fixed term count is at the rank-one cap: its stable rank stays Theta(1) (`SIGN_TERM_COUNT`)."""
        return ONE if isinstance(self.rank, ExactRank) else super().cap

    @property
    def assumes(self):
        if self.cap is None:
            regime = (FULL_RANK_GRADIENT, SIGN_SHARED_INPUT)
        else:       # a fixed term count rests on `SIGN_TERM_COUNT` alone
            regime = (RANK_ONE_GRADIENT,) if self.rank == "one" else ()
        return (SIGN_RANK_ONE_STEP, *regime, SIGN_TERM_COUNT, SIGN_CORRELATION_MAP, self.spectrum_assumption,
                *self.capture_assumptions)

    def resolved(self, geometry):
        if not self.unresolved_rank:
            return self
        rank = self._read_rank(geometry)
        if isinstance(rank, ExactRank) and rank.r != ONE:
            raise DerivationError(f"SignOrthogonal rank 'auto' read {rank}: Sign(M) keeps no rank cap")
        return dataclasses.replace(self, rank=rank)

    def singular_map(self):
        return None         # Sign(M) mixes M's singular directions

    def lag_response(self, t, uses):
        """One term without momentum: lag 0 alone (no lift); else None (Sign(M) mixes the lags' directions)."""
        return np.eye(1, t)[0] if self.momentum == 0 and uses == 1 else None

    def eps(self, g, fi, fo):
        return Orthogonal.eps(self, ONE, fi, fo)     # ||Sign(M)||_F: a unit-entry block (RANK_ONE_FROBENIUS, any rank)

    def entry_crossovers(self, tensor, geometry):
        """A read fixed term count's entry (the rank-one reading's) holds only past the width j*_K(k) where Newton-Schulz's
        lifted modes stop filling the step (`SIGN_TERM_COUNT`: undetermined); below it, the full-rank entry. At step
        one of a single use Sign(G) is the sign outer product: there it holds (regime "past step one"). The full-rank
        entry's min(fans) holds only past where they meet (`calculus._crossings`)."""
        fi, fo = geometry.read_fan_in, geometry.fan_out
        fans = (BaseCount("fan_in", "read fan-in", fi, geometry.base_read_fan_in),
                BaseCount("fan_out", "fan-out", fo, geometry.base_fan_out))
        crossings = ([] if None in (fan.base for fan in fans) else
                     [c for axis in sorted(fi.axes | fo.axes) for c in _crossings(axis, _limit(fans, axis), fans)])
        full_rank = tuple(Crossover(tensor, "damped", c.axis, FULL_RANK_GRADIENT.name, "alternatives", c.derived,
                                    c.other, c.counts, c.ratio, 1, 1.0, (), True, (FULL_RANK_GRADIENT,), c.holds)
                          for c in crossings)
        if not isinstance(self.rank, ExactRank):
            return full_rank if self.rank == "full" else ()
        lifted, full = self.entry(ONE, fi, fo), self.full_rank().entry(ONE, fi, fo)
        modes = BaseCount("sign_modes", "Newton-Schulz-lifted modes of Sign(M)", ONE, None)
        regime = "past step one" if geometry.base_uses == 1 else "any"
        return full_rank + tuple(
            Crossover(tensor, "damped", axis, SIGN_TERM_COUNT.name, "alternatives", lifted.get(axis), full.get(axis),
                      (modes,), None, 1, None, (), True, (SIGN_TERM_COUNT,), regime=regime)
            for axis in sorted(lifted.axes | full.axes) if lifted.get(axis) != full.get(axis))

    def below_damping_degree(self):
        return None

    def filtered(self, g, state, betas):
        """Sign(M): the spectral ball's LMO acts on it."""
        return super().filtered(g, state, betas).sign()

    def limit_rule(self):
        raise LimitRefusal("limit of Newton-Schulz of Sign(M): not derived")

    def first_step(self, law, betas):
        """M_1 is a positive multiple of G. One use: Sign(G) is the sign outer product, rank one with ||.||_F =
        sqrt(nonzero), so the step is p(1) Sign(G) / sqrt(nonzero) (`SIGN_RANK_ONE_STEP`; p the orthogonaliser's
        singular-value map, the quintic's p^K): gain p(1) ||G||_1 / sqrt(nonzero), size p(1). Several uses: refused
        (`_several_uses`)."""
        from .step_constants import StepResponse
        if not law.matrix:
            raise FirstStepRefused("first-step coefficients of Newton-Schulz of Sign(M) on a vector")
        if law.uses > 1:
            raise self._several_uses()
        nonzero = law.nonzero()
        p = float(self.orthogonaliser.rules.singular_value_map(1.0)) if nonzero > 0 else 0.0
        return StepResponse(p * law.grad_l1() / math.sqrt(nonzero) if nonzero > 0 else 0.0, p)

    def action_ratio(self, law, betas):
        """One use: the step is Sign(G) over the root of its realised nonzero count (`first_step`), the sign step's
        ratio where that count is fixed (`step_constants.fixed_support`: both sides nowhere zero). Several uses:
        refused (`_several_uses`; Sign(M) leaves G's row space, so Muon's rule does not carry over,
        `SIGN_SHARED_INPUT`); a lookup's is 1."""
        if law.x is None:
            return 1.0
        if law.uses > 1:
            raise self._several_uses()
        from .step_constants import fixed_support
        fixed_support(law, "the action ratio of Newton-Schulz of Sign(G)")
        return Elementwise().action_ratio(law, betas)

    def step_rms(self, law, betas):
        """One use on sides without a zero entry: p(1) Sign(G) / sqrt(numel) at every draw (`first_step`)."""
        from .step_constants import nowhere_zero
        return self._fixed_rms(law, betas, nowhere_zero)

    @staticmethod
    def _several_uses() -> FirstStepRefused:
        return FirstStepRefused("the first step of Newton-Schulz of Sign(G) on several uses: Sign(G) is the kernel "
                                "matrix sign(d_i . x_j), whose lifted modes grow with the width (no fixed-uses width "
                                "limit, `SIGN_TERM_COUNT`) and whose finite-size singular-value law is not derived")

    def correlation_map(self, rows, cols):
        import numpy as np
        f = super().correlation_map(rows, cols)
        return lambda rho: f(2 / math.pi * np.arcsin(np.clip(rho, -1.0, 1.0)))     # `SIGN_CORRELATION_MAP`

    def stateless_step(self):
        return lambda g: self.orthogonaliser(g.sign())


BLOCK_MOMENTS_COMPARABLE = Stated(
    "block_moments_comparable",
    "Normalising a flat update Q by its output coordinates' running RMS, D Q with D diagonal, keeps Q's flat spectrum "
    "(to a constant) when those RMS values are comparable: exact for an exactly orthogonal Q with fan_out <= fan_in "
    "(unit rows), otherwise its rows' leverage must be spread.")
ENTRY_MOMENTS_SPREAD = Stated(
    "entry_moments_spread",
    "Q / sqrt(V) per entry of a flat Q is sign-like: O(1) entries over min(fan_in, fan_out) directions, its part "
    "linear in Q flat and the rest full rank. Hypothesis: Q's sign pattern is incoherent (sgn Q of stable rank growing "
    "with the fans). It fails for Newton-Schulz of Sign(M) at a fixed term count (`SIGN_TERM_COUNT`): at two terms "
    "sgn Q is Sign(M) for the exact polar factor and has its sigma_1 ~ (2/pi) n to 2% after Newton-Schulz, so the step "
    "is sqrt(n) above the flat rule "
    "(tests/test_update_norms.py).")
UNIT_ROW_MOMENT = Stated(
    "unit_row_moment",
    "Newton-Schulz output of full row rank (counted rank min(R, fan_in, fan_out) literally fan_out) has rows of norm "
    "fixed by its saturated branch's band, so a rows block's V is (1 - beta^t) / fan_in up to a band constant: the "
    "post-moment's eps is a guard set by its base constant and the step attains its magnitude. Read off exponents only "
    "where fan_out grows strictly slower than fan_in and R (`Orthogonal.unit_rows`): it holds once those have grown "
    "past fan_out. Equal exponents (a fixed fan_out against a fixed R, d_ff against d) are not decided: attainment.",
    entails=(ATTAINED_STEP_MAGNITUDE,))
ENTRY_REWEIGHT_ALIGNED = Stated(
    "entry_reweight_aligned",
    "Q / sqrt(V) per entry of an aligned Q is rank one only if Q's entries share one magnitude (Newton-Schulz of a "
    "rank-one Sign(M): V a scalar); otherwise it is read as aligned, a positive reweighting acting on Q's own input "
    "as a sum of positive terms. On other inputs: not derived.")


@dataclass(frozen=True)
class PostSecondMoment(Wrapper):
    """Q'(G) = Q(G) / (sqrt(V) + eps), V <- beta V + (1 - beta) mean_block(Q(G)^2), zero-initialised and uncorrected as
    NorMuon and AdaMuon publish it. ``block`` (`SecondMoment`): "entry" (AdaMuon), "rows" (NorMuon's neuron: an output
    coordinate's fan-in vector) or "columns". ``beta``: its own (NorMuon's 0.95; fixed memory, composed with the
    inner's) or None, the inner filter's one geometric ratio (AdaMuon; several tails refused).

    Entries are O(1), degree 0 (|u| <= (1 - beta)^-1/2 per entry, per row RMS for rows). Eps tracks sqrt(V) or, where
    smaller, the inner's damped quantity (`SHARED_DAMPING`). A row or column block is D Q or Q D (rank and
    cap kept, `BLOCK_MOMENTS_COMPARABLE`); per entry an aligned Q stays aligned (`ENTRY_REWEIGHT_ALIGNED`), a full-rank
    flat Q flat (`ENTRY_MOMENTS_SPREAD`), a rank-capped flat Q is refused. Its eps is a damping of its own, resting on
    `attained step magnitude` unless V is deterministic (``inner_unit_rows``, `UNIT_ROW_MOMENT`). Vectors run the
    inner's vector rule; the step correlation is the inner's, V read as slowly varying and even over blocks (Adam's
    approximation)."""
    inner: Transform = Orthogonal()
    block: SecondMoment = SecondMoment.ENTRY
    beta: float | None = 0.95
    flipped: bool = False           # stored (in, out) (`transposed`): it executes the transposed block
    inner_unit_rows: bool = False   # set by `resolved`: the inner's rows have fixed norms (`Transform.unit_rows`)
    normalises_after_filter = True
    keeps_second_moment = True
    second_moment_sized = True
    covariant = _inner("covariant")     # its eps is a damping of its records (`damping`)
    second_moment_bias_corrected = False    # uncorrected, as published
    centred_response = False
    weight_relative = False         # the division removes a weight-relative inner's scale
    spectral = False                # D Q is not U f(S) V^T

    def __post_init__(self):
        blocks = (SecondMoment.ENTRY, SecondMoment.ROWS, SecondMoment.COLUMNS)
        if self.block not in blocks:
            raise ValueError(f"PostSecondMoment block {self.block!r}: one of {[b.value for b in blocks]}")
        object.__setattr__(self, "block", SecondMoment(self.block))
        super().__post_init__()
        if self.inner_unit_rows and self.block is not SecondMoment.ROWS:
            raise ValueError(f"transform {self.name}: unit inner rows make a rows block's V deterministic, not this "
                             "block's")
        if self.beta is None:       # `_beta`: distinct betas give distinct tails, so the count is the inner's structure
            from .capture import BETAS
            tails = len(self.inner.momentum_filter(BETAS).tails)
            if tails > 1:
                raise DerivationError(f"transform {self.name}: a shared beta needs at most one geometric tail in the "
                                      f"inner's filter, which has {tails}")
        if (self.block is SecondMoment.ENTRY and not self.inner.unresolved_rank
                and self.inner.structure == Structure.FLAT and self.inner.cap is not None):
            raise DerivationError(f"PostSecondMoment of {self.inner.name} with rank {self.inner.cap}: an entrywise "
                                  "division of a flat update below full rank is not derived")

    @property
    def name(self):
        return f"{self.inner.name}_{self.block.value}_moment"

    def second_moment_statistics(self, geometry):
        return "its V averages its inner step's squares Q(G)^2"

    @property
    def imposed_memory(self):
        return () if self.beta is None else (MemoryClass.FIXED,)

    @property
    def entrywise(self):
        return self.block is SecondMoment.ENTRY and self.inner.entrywise

    @property
    def keeps_row_space(self):
        return self.inner.keeps_row_space and self.block is SecondMoment.ROWS    # D Q: a left diagonal map

    @property
    def keeps_sign(self):
        return self.inner.keeps_sign        # Q over a positive sqrt(V) + eps

    @property
    def one_use_direction(self):
        # per entry sign(Q) / sqrt(1 - beta): Sign(G) whenever Q is a multiple of G or Sign(G); a row or column block
        # rescales a multiple of Sign(G) evenly (each row or column holds as many unit entries), not one of G
        inner = self.inner.one_use_direction
        sign = inner is OneUseDirection.SIGN or (self.block is SecondMoment.ENTRY and inner is not None)
        return OneUseDirection.SIGN if sign else None

    @functools.cached_property
    def _root(self) -> Expression:
        return Norm(self.inner.output, "sqrt(V)")       # V: the EMA of the inner's squared output

    @functools.cached_property
    def output(self):
        return self.inner.output / self._root

    @property
    def damped_quantities(self):
        # the group's one eps: the inner's and sqrt(V)'s (`SHARED_DAMPING`), V in the state's dtype
        return (*(self.inner.damped_quantities or ()), (self._root, Formed.STATE))

    def needs_attained_step(self, capture_kept=True):
        return not _entails_attainment(self.own_assumptions)    # its own eps damps the step whatever the inner

    def resolved(self, geometry):
        inner = self.inner.resolved(geometry)
        unit = self.block is SecondMoment.ROWS and inner.unit_rows(geometry)
        return dataclasses.replace(self, inner=inner, inner_unit_rows=unit)

    @property
    def own_assumptions(self):
        if self.inner.structure == Structure.FLAT:
            shape = ENTRY_MOMENTS_SPREAD if self.block is SecondMoment.ENTRY else BLOCK_MOMENTS_COMPARABLE
        else:
            shape = ENTRY_REWEIGHT_ALIGNED if self.block is SecondMoment.ENTRY else None
        unit = (UNIT_ROW_MOMENT,) if self.inner_unit_rows else ()
        return (SHARED_DAMPING,) + (() if shape is None else (shape,)) + unit

    def entry(self, g, fi, fo):
        return ONE      # |Q| <= sqrt(V / (1 - beta)), so |u| <= (1 - beta)^-1/2 per entry (row RMS for rows): O(1), degree 0

    def eps(self, g, fi, fo):
        own = self.inner.entry(g, fi, fo)          # sqrt(V): the RMS of the inner's entries over a block
        inner = self.inner.eps(g, fi, fo)
        return own if inner is None else mono_min((own, inner))

    def eps_crossovers(self, tensor, geometry):
        # its own reading is the inner step's entry, so where that entry holds; and the inner's own eps's
        return self.inner.entry_crossovers(tensor, geometry) + self.inner.eps_crossovers(tensor, geometry)

    def below_damping_degree(self):
        # as the gradient falls, the inner's damping (or its own degree) shrinks its output and sqrt(V) follows it;
        # an inner output of degree 0 never falls below eps (None)
        damped = self.inner.below_damping_degree()
        if damped is not None:
            return damped
        output = self.inner.output
        if not output.homogeneous:
            raise DerivationError(f"transform {self.name}: below-damping degree of an inner step {output.spread}")
        degree = output.grade.gradient
        return degree if degree != 0 else None

    def first_step(self, law, betas):
        """V_1 = (1 - beta) mean_block(Q^2) (zero-initialised, uncorrected), so the step is Q / sqrt(V_1) at eps = 0:
        each block of the inner's first step Q at unit RMS, over sqrt(1 - beta).

        Blocks are the stored matrix's (`stored_block`). One use without a population part (G = k delta x^T): where the
        inner declares Q a positive multiple of G or of Sign(G) (`Transform.one_use_direction`), each block's step is a
        closed form in the law. Per entry it is Sign(G), the sign step. Per row it is sign(delta_i) b sqrt(n) / ||b||, b
        = x or Sign(x): gain |k| ||delta||_1 ||x|| sqrt(n), or the sign step's gain times sqrt(n / active columns). Per
        column, symmetrically: |k| ||x||_1 ||delta|| sqrt(m), or the sign step's. ||x|| and ||delta|| are read as root
        mean squares (Jensen upper bounds, exact as the coordinates' squares concentrate).

        Otherwise (several uses, a population mean, an inner declaring no one-use direction) the inner must be a spectral
        map (`Transform.singular_map`), read in the uses' width limit (`use_limit.normalised_step`; refused otherwise,
        and for a population mean). Per entry the step is sign(Q): the gain is a E ||G||_1, a the limit's sign agreement
        of Q with G over that of G itself, and E ||G||_1 the law's, which carries its signals' tails; its size
        sqrt(nonzero) is exact."""
        from . import use_limit
        from .step_constants import StepResponse, profile_active, profile_root, use_step
        scale = 1 / math.sqrt(1 - self._beta(betas))
        direction = self.inner.one_use_direction
        if self._one_use_closed_form(law):
            l1, nonzero, k = law.grad_l1(), law.nonzero(), abs(law.multiplier)
            along = direction is OneUseDirection.GRADIENT
            if self.stored_block is SecondMoment.ENTRY:
                gain, size = l1, nonzero
            elif self.stored_block is SecondMoment.ROWS:
                size = law.rows * profile_active(law.delta) * law.cols          # a zero row steps by zero
                x2 = sum(c.count * c.energy for c in law.columns)        # E ||x||^2
                gain = (k * law.rows * profile_root(law.delta) * law.delta.abs * math.sqrt(law.cols * x2) if along
                        else l1 * math.sqrt(law.cols / law.active_cols()))
            else:
                size = law.rows * law.active_cols() if nonzero else 0.0      # each active column of norm sqrt(m)
                # E ||x||_1 (one-hot: x^2 = |x|)
                x1 = sum(c.count * (c.energy if law.x is None else c.root) for c in law.columns)
                gain = k * law.rows * law.delta.rms * x1 if along else l1
            return StepResponse(scale * gain, scale * math.sqrt(size))
        singular_map, block = self._spectral_inner(), self.stored_block.value
        step = use_step(law, functools.partial(use_limit.normalised_step, block=block, singular_map=singular_map))
        if self.stored_block is not SecondMoment.ENTRY:
            return StepResponse(scale * step.gain, scale * step.fro)
        sign = use_step(law, functools.partial(use_limit.normalised_step, block=block))
        agreement = step.gain / sign.gain if sign.gain > 0 else 0.0
        return StepResponse(scale * agreement * law.grad_l1(), scale * math.sqrt(law.nonzero()))

    def action_ratio(self, law, betas):
        """One use where `first_step` has a closed form: its step is the sign step (per entry), the sign step over the
        root of a side's realised nonzero count (a row or column block of a multiple of Sign(G): the sign step's ratio
        where that count is fixed, `step_constants.fixed_support`), or the block step (a row or column block of a
        multiple of G), whose ratio it has. Otherwise read in the uses' width limit (`use_limit.normalised_action`)
        over a spectral inner, refused over any other; a lookup's is 1."""
        from . import use_limit
        from .step_constants import fixed_support, use_action
        if law.x is None:
            return 1.0
        if self._one_use_closed_form(law):
            along = self.inner.one_use_direction is OneUseDirection.GRADIENT
            block = self.stored_block if along else SecondMoment.ENTRY
            if not along and self.stored_block is not SecondMoment.ENTRY:   # Sign(x) sqrt(n) / ||Sign(x)||, or delta's
                fixed_support(law, "a block second moment's action ratio over a multiple of Sign(G) on one use",
                              (1,) if self.stored_block is SecondMoment.ROWS else (0,))
            return Elementwise(moment=block).action_ratio(law, betas)
        singular_map, block = self._spectral_inner(), self.stored_block.value
        return use_action(law, functools.partial(use_limit.normalised_action, block=block, singular_map=singular_map))

    def step_rms(self, law, betas):
        """Each nonzero block of the first step Q / sqrt((1 - beta) mean_block(Q^2)) has RMS (1 - beta)^-1/2, less
        under a damping: the step's is at most that, and that on one use whose sides have no zero entry, under
        an inner whose step is then a multiple of G or of Sign(G) (`Transform.one_use_direction`)."""
        from .step_constants import nowhere_zero, one_dense_use
        scale = 1 / math.sqrt(1 - self._beta(betas))
        full = self.inner.one_use_direction is not None and one_dense_use(law, nowhere_zero)
        return (scale if full else 0.0), scale

    def _one_use_closed_form(self, law) -> bool:
        """One use without a population part, under an inner declaring a one-use direction (`first_step`)."""
        return (law.matrix and law.uses == 1 and not (law.mean or law.mean_sd)
                and self.inner.one_use_direction is not None)

    def _spectral_inner(self):
        """The inner's singular-value map (`Transform.singular_map`); refused for an inner that is no spectral map."""
        singular_map = self.inner.singular_map()
        if singular_map is None:
            raise FirstStepRefused(f"the first step of {self.name} beyond its one-use closed forms: its inner "
                                   f"{self.inner.name} is no spectral map, and no deterministic equivalent of its "
                                   "block rescaling is derived")
        return singular_map

    def vectors(self):
        return self.inner.vectors()

    def transposed(self):
        return dataclasses.replace(self, inner=self.inner.transposed(), flipped=not self.flipped)

    @property
    def stored_block(self) -> SecondMoment:
        """The block of the matrix as stored, which the step executes and its first step reads: ``block``'s transpose
        where it is stored (in, out) (``flipped``)."""
        return self.block.transposed() if self.flipped else self.block

    def full_rank_rms(self, rows, cols):
        return None         # Q / sqrt(V)'s RMS follows V's history (zero-initialised, uncorrected), not the shape

    def _beta(self, betas) -> float:
        """The EMA's decay: its own, or the inner filter's geometric ratio (0 for a finite filter)."""
        if self.beta is not None:
            return self.beta
        filt = self.inner.momentum_filter(betas)
        if len(filt.tails) > 1:
            raise DerivationError(f"transform {self.name}: a shared beta needs at most one geometric tail in the "
                                  f"inner's filter, which has {len(filt.tails)}")
        return filt.slowest

    def unit_ball(self):
        """None: dividing by a running second moment is a preconditioner, not a norm."""
        return None

    def execute(self, g, state, t, betas, eps, *, weight=None):
        import torch

        u = self._inner_step(g, state, t, betas, eps, weight)
        beta = self._beta(betas)
        square = self.stored_block.mean(u.square())
        if "v" not in state:
            state["v"] = torch.zeros_like(square)
        state["v"].mul_(beta).add_(square, alpha=1 - beta)
        root = state["v"].sqrt()
        return u / (root + consumed(eps, self._root, root, rows=True))


# NorMuon (normuon main.tex:271-289): EMA momentum, NS5, per-neuron second moment (beta2 = 0.95, main.tex:385), 0.2
# sqrt(mn) / ||O||_F. AdaMuon (adamuon sec/1.intro.tex:26-44): heavy-ball momentum, NS(Sign(M)), entrywise second
# moment with Muon's beta, the same alignment. The rank is the default "full"; the executed composites share the group's
# one eps between Newton-Schulz and the normaliser.
NORMUON_STEP = UnitRMS(PostSecondMoment(Orthogonal(form=Momentum.EMA), SecondMoment.ROWS), 0.2, by="actual")
ADAMUON_STEP = UnitRMS(PostSecondMoment(SignOrthogonal(form=Momentum.HEAVY_BALL), SecondMoment.ENTRY, beta=None), 0.2,
                       by="actual")
NORMUON = Chain(NORMUON_STEP, "normuon")
ADAMUON = Chain(ADAMUON_STEP, "adamuon")


# ----- QK-Clip: its factor on a bilinear score ---------------------------------------------------------------------

def clip_factor(score: Mono) -> Mono:
    """The exponent of QK-Clip's factor eta = min(1, tau / S_max) on a score whose largest value scales as ``score``:
    -max(0, score) on every ray (claims.QK_CLIP, (3)). ONE where the score is O(1): the clip binds by a constant at most."""
    return -mono_max(QK_CLIP.exponent(score=score))


def score_clip_factors(d) -> dict[str, Mono]:
    """For every bilinear score of a derivation's (or evaluation's) graph (`Primitive.bilinear_score`), the clip's
    factor (`clip_factor`) at the score's trained scale (`solve.Derivation.trained`): what QK-Clip multiplies the score
    by in steady state, under `CLIP_AS_MULTIPLIER`."""
    from .primitives import of
    return {op.output.name: clip_factor(d.trained(op.output.name)) for op in d.graph.ops if of(op).bilinear_score}
