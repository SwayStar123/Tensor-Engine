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
  transform: a factor in [d / RMS(U), 1] on each step, which changes no exponent while RMS(U) = Theta(1).
* `Balanced`: DeepSeek-V4.1-Flash's Sinkhorn-balanced update (embeddings, head, Engram tables): Nesterov momentum,
  rows with norm <= tau * mean row norm zeroed, K alternating row / column l2 normalisations (rows first and last),
  times sqrt(row length) (unit row RMS). A diagonal rescaling of its input (rank preserved), unit-RMS rows,
  degree-0 homogeneous; a sign outer product on a rank-one gradient (`claims.BALANCED_*`).
* `PostSecondMoment(inner, block, beta)`: the inner transform's output divided by the root of a running second moment
  of that output, averaged over a block of entries (each entry, or each output coordinate's fan-in vector, NorMuon's
  neuron): degree-0 homogeneous, O(1) entries whatever the inner's scale. Its eps tracks the inner's entries.
  NorMuon and AdaMuon are compositions (`NORMUON`, `ADAMUON`): Muon (AdaMuon: `SignOrthogonal`, of Sign(M)), this
  normaliser, then ``UnitRMS(by="actual")`` (their 0.2 sqrt(mn) / ||O||_F).
* `clip_factor` / `score_clip_factors`: QK-Clip's factor on a bilinear score from the score's trained scale
  (`claims.QK_CLIP`); the executed clip is `score_clip.ScoreClip`.

Imported by `calculus` (which the transforms register with); torch-free (the execution is in `torch_precond`).
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

from .assumptions import USES_RANK, Stated, Structure
from .calculus import Chain, Elementwise, MemoryClass, Orthogonal, Transform, _composed_memory_class, _linear_map
from .claims import BALANCED_UNIT_ROWS, QK_CLIP, UNIT_RMS_RESCALE
from .exponents import ONE, Mono, mono_max, mono_min
from .linear_filter import Filter

BALANCED_FLAT_SPECTRUM = Stated(
    "balanced_flat_spectrum",
    "A Sinkhorn-balanced update of a rank-R gradient (R: the hard outer-product terms per step, times the momentum's "
    "horizon) has its Frobenius norm spread evenly over its r = min(R, fan_in, fan_out) singular values. The rank "
    "bound is exact (claims.BALANCED_DIAGONAL: a diagonal rescaling keeps the rank) and R = 1 is exact "
    "(claims.BALANCED_RANK_ONE_SIGN: a sign outer product); comparable singular values for R > 1 require comparable, "
    "nearly orthogonal terms, as for Muon's flat spectrum.")

CLIP_AS_MULTIPLIER = Stated(
    "clip_as_multiplier",
    "QK-Clip's repeated rescaling of a score's two factors acts on training like a fixed score multiplier of the "
    "clip's factor (claims.QK_CLIP, (3)): exact for the forward at the step it fires, approximate for the dynamics "
    "after it (a normalising optimizer's steps keep their size while the clipped weights shrink, so the clipped "
    "factors move relatively faster than under a multiplier).")


@dataclass(frozen=True)
class UnitRMS(Transform):
    """Update-RMS matching: Q'(G) = gamma Q(G) / rho (see module docstring). ``by``: "shape" (the published rule: rho is
    the inner transform's full-rank RMS at the matrix's shape, `Transform.full_rank_rms`) or "actual" (rho = RMS(Q(G))
    measured). Exponents: entry gamma + (inner entry - rho's exponent) (claims.UNIT_RMS_RESCALE): 0 at full rank or
    by="actual"; structure, rank cap, eps and assumptions are the inner transform's; vectors run the inner's vector
    rule unnormalised (the published matching rescales the matrices only)."""
    inner: Transform = Orthogonal()
    gamma: float = 0.2
    by: str = "shape"

    def __post_init__(self):
        if self.by not in ("shape", "actual"):
            raise ValueError(f"UnitRMS by={self.by!r}: 'shape' or 'actual'")

    @property
    def name(self):
        return f"{self.inner.name}_rms"

    @property
    def memory_class(self):
        imposed = (MemoryClass.FIXED,) if self.by == "actual" else ()
        return _composed_memory_class(self.name, self.inner, *imposed)

    @classmethod
    def variants(cls):
        return cls(), NORMUON_STEP, ADAMUON_STEP        # Moonlight / Kimi's 0.2; NorMuon's and AdaMuon's alignment

    @property
    def spectral(self):
        return self.inner.spectral

    @property
    def executable(self):
        shaped = self.by == "actual" or type(self.inner).full_rank_rms is not Transform.full_rank_rms
        return self.inner.executable and shaped

    @property
    def assumes(self):
        return self.inner.assumes

    def assumptions_for(self, first_update):
        return self.inner.assumptions_for(first_update)

    @property
    def second_moment_normalised(self):
        return self.inner.second_moment_normalised

    @property
    def output_homogeneity(self):
        return (0, 0) if self.by == "actual" else self.inner.output_homogeneity

    @property
    def damping_homogeneity(self):
        return self.inner.damping_homogeneity

    @property
    def normalises_after_filter(self):
        return self.by == "actual" or self.inner.normalises_after_filter

    @property
    def weight_relative(self):
        # a shape constant keeps a weight-relative step's scale; the measured RMS divides it out
        return self.by == "shape" and self.inner.weight_relative

    @property
    def structure(self):
        return self.inner.structure

    @property
    def cap(self):
        return self.inner.cap

    def entry(self, g, fi, fo):
        inner = self.inner.entry(g, fi, fo)
        ratio = ONE if self.by == "actual" else inner - self.inner.full_rank().entry(g, fi, fo)
        (out,) = UNIT_RMS_RESCALE.exponent(gamma=ONE, ratio=ratio)     # gamma: a constant
        return out

    def eps(self, g, fi, fo):
        return self.inner.eps(g, fi, fo)

    def below_damping_degree(self):
        if self.by == "actual" and self.inner.below_damping_degree() is not None:
            return 0
        return self.inner.below_damping_degree()

    def vectors(self):
        return self.inner.vectors()

    def transposed(self):
        return dataclasses.replace(self, inner=self.inner.transposed())

    def resolved(self, geometry):
        return dataclasses.replace(self, inner=self.inner.resolved(geometry))

    def execute(self, g, state, t, betas, eps, *, weight=None):
        self._executed()
        u = self.inner.execute(g, state, t, betas, eps, weight=weight)
        if self.by == "shape":
            rho = self.inner.full_rank_rms(*g.shape)
        else:
            rho = u.pow(2).mean().sqrt().clamp_min(1e-30)
        return u * (self.gamma / rho)

    def first_step(self, law):
        """Q'(G) = gamma Q(G) / rho: gain and step size are the inner transform's times gamma / rho (claim `unit_rms_rescale`), rho
        the full-rank RMS at the matrix's shape (``by="shape"``) or the step's own RMS ||Q(G)||_F / sqrt(numel) (``"actual"``,
        which pins the step's RMS to gamma)."""
        from .step_constants import StepResponse
        inner = self.inner.first_step(law)
        if self.by == "shape":
            rho = self.inner.full_rank_rms(law.rows, law.cols)
        else:
            rho = inner.fro / math.sqrt(law.numel) if law.numel > 0 else 0.0
        factor = self.gamma / rho if rho > 0 else 0.0
        return StepResponse(factor * inner.gain, factor * inner.fro)

    def momentum_filter(self, betas):
        return self.inner.momentum_filter(betas)

    def correlation_map(self, rows, cols):
        # the walk takes unit steps (`walk.py`), invisible to a positive rescaling of each step: exact for both modes
        return self.inner.correlation_map(rows, cols)

    def null_map_sampler(self):
        return self.inner.null_map_sampler()


UPDATE_CLIPPING = Stated(
    "update clipping changes no exponent",
    "U / max(1, RMS(U) / d) multiplies the step by a factor in [d / RMS(U), 1], Theta(1) while RMS(U) = Theta(1) "
    "(exactly 1 for a rank-one gradient's factored or sign step at its first update, so d >= 1 does not bind there). "
    "Where it binds the step is RMS-normalised after its filter; the batch/duration response is the unclipped "
    "transform's, exact only where the clip does not bind.")


def _inner(name: str) -> property:
    """A wrapper's property read from its inner transform."""
    return property(lambda self: getattr(self.inner, name))


@dataclass(frozen=True)
class Clipped(Transform):
    """Update clipping: Q'(G) = Q(G) / max(1, RMS(Q(G)) / d), the RMS over the executed matrix (or vector). Exponents,
    structure, eps, filter and memory are the inner transform's (`UPDATE_CLIPPING`); vectors run the inner's vector rule
    clipped (Adafactor clips vectors too). Not entrywise: the factor reads the whole matrix."""
    inner: Transform = Elementwise(power=2, moment="factored")
    d: float = 1.0

    def __post_init__(self):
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

    memory_class = _inner("memory_class")
    spectral = _inner("spectral")
    executable = _inner("executable")
    second_moment_normalised = _inner("second_moment_normalised")
    output_homogeneity = _inner("output_homogeneity")
    damping_homogeneity = _inner("damping_homogeneity")
    normalises_after_filter = _inner("normalises_after_filter")
    structure = _inner("structure")
    cap = _inner("cap")
    null_from_start = _inner("null_from_start")
    stationary_response_degree = _inner("stationary_response_degree")

    @property
    def assumes(self):
        return self.inner.assumes + (UPDATE_CLIPPING,)

    def assumptions_for(self, first_update):
        return self.inner.assumptions_for(first_update) + (UPDATE_CLIPPING,)

    def entry(self, g, fi, fo):
        return self.inner.entry(g, fi, fo)

    def eps(self, g, fi, fo):
        return self.inner.eps(g, fi, fo)

    def below_damping_degree(self):
        return self.inner.below_damping_degree()     # below its damping the step is small: the clip does not bind

    def vectors(self):
        return dataclasses.replace(self, inner=self.inner.vectors())

    def transposed(self):
        return dataclasses.replace(self, inner=self.inner.transposed())

    def resolved(self, geometry):
        return dataclasses.replace(self, inner=self.inner.resolved(geometry))

    def execute(self, g, state, t, betas, eps, *, weight=None):
        u = self.inner.execute(g, state, t, betas, eps, weight=weight)
        return u / (u.pow(2).mean().sqrt() / self.d).clamp_min(1.0)

    def first_step(self, law):
        """The inner first step times min(1, d / RMS), RMS = ||Q(G)||_F / sqrt(numel) read on the inner response."""
        from .step_constants import StepResponse
        inner = self.inner.first_step(law)
        rms = inner.fro / math.sqrt(law.numel) if law.numel > 0 else 0.0
        factor = min(1.0, self.d / rms) if rms > 0 else 1.0
        return StepResponse(factor * inner.gain, factor * inner.fro)

    def action_ratio(self, law):
        return self.inner.action_ratio(law)          # a ratio to ||dW||_F^2: blind to a positive rescaling

    def momentum_filter(self, betas):
        return self.inner.momentum_filter(betas)

    def correlation_map(self, rows, cols):
        return self.inner.correlation_map(rows, cols)    # the walk takes unit steps: blind to the rescaling

    def early_steps(self, betas):
        return self.inner.early_steps(betas)

    def null_map_sampler(self):
        return self.inner.null_map_sampler()


@dataclass(frozen=True)
class Balanced(Transform):
    """Sinkhorn-balanced Nesterov update.
    M <- b M + (1 - b) G, G' = b M + (1 - b) G (Nesterov),
    rows of G' with l2 norm <= ``tau`` x the mean row norm zeroed, then ``iterations`` (odd) alternating l2
    normalisations, rows first and last, times sqrt(row length) (`update_norms.Balanced.balance`).

    ``side``: whose vectors the last normalisation makes unit RMS, in the (fan_out, fan_in) view: "in" (rows: one
    fan-in vector per output coordinate, e.g. a head's per-vocabulary rows) or "out" (columns: one fan-out vector per
    input coordinate, e.g. an embedding's per-token columns); `transposed` swaps it, so a table stored (vocab, d)
    normalises its token rows either way. ``rank``: R, the rank of the gradient it balances, as for `Orthogonal`:
    "uses" (default: R follows each use's hard outer-product count, `Graph.linear`'s ``uses``),
    "full" (R >= every fan), "one", or a Mono. ``momentum``: b (not published; Muon's 0.95 by default).

    Exponents (claims): entries O(1), exponent 0, whatever the gradient's scale (BALANCED_UNIT_ROWS: unit-RMS rows,
    degree-0 homogeneous, no damping: ``tau`` is relative); structure "flat" with cap R (BALANCED_DIAGONAL: the step is
    a diagonal rescaling of its input, rank <= R; BALANCED_RANK_ONE_SIGN: on a rank-one gradient a sign outer product,
    aligned): on an input it acts with gain fan_in - min(R, fan_in, fan_out)/2, so the rank dilutes it only down
    to the smaller fan, and not at all on a matrix with a fixed fan (embedding, head), unlike Adam's entrywise sign.
    Vectors run Adam (as published). Its correlation map is the linear one, an approximation (on Gaussian noise the
    balancing is a near-scalar normalisation, off by O(1/rows + 1/cols)); the confinement null measures the executed
    map at each shape (`null_map_sampler`)."""
    rank: str | Mono = USES_RANK
    momentum: float = 0.95
    tau: float = 1e-3
    iterations: int = 11
    memory_class = MemoryClass.FIXED
    side: str = "in"
    executable = True
    normalises_after_filter = True
    output_homogeneity = (0, 0)

    def below_damping_degree(self):
        return None

    def __post_init__(self):
        if isinstance(self.rank, Mono):
            if not ONE.le(self.rank):
                raise ValueError(f"Balanced rank {self.rank}: a rank cannot shrink along an axis (exponents >= 0)")
        elif self.rank not in ("full", "one", USES_RANK):
            raise ValueError(f"Balanced rank {self.rank!r}: 'uses', 'full', 'one' or a Mono")
        if self.iterations < 1 or self.iterations % 2 == 0:
            raise ValueError(f"Balanced iterations {self.iterations}: an odd number (rows first and last)")
        if self.side not in ("in", "out"):
            raise ValueError(f"Balanced side {self.side!r}: 'in' or 'out'")

    @property
    def name(self):
        return "balanced"

    @classmethod
    def variants(cls):
        return (cls(),)

    @property
    def assumes(self):
        return () if self.rank == "one" else (BALANCED_FLAT_SPECTRUM,)

    @property
    def cap(self):
        """R (claims.BALANCED_DIAGONAL: the step's rank is at most its gradient's): None for "full", ONE for "one",
        `USES_RANK` (resolved per use by the linear rule), or the Mono."""
        if self.rank == "full":
            return None
        return ONE if self.rank == "one" else self.rank

    @property
    def structure(self):
        # rank one: an aligned sign outer product (claims.BALANCED_RANK_ONE_SIGN); else a rank-capped flat update
        # (claims.BALANCED_DIAGONAL)
        return Structure.ALIGNED if self.rank == "one" else Structure.FLAT

    def entry(self, g, fi, fo):
        (out,) = BALANCED_UNIT_ROWS.exponent(grad=g)
        return out

    def vectors(self):
        return Elementwise(memory_class=self.memory_class)

    def first_step(self, law):
        """One use: the gradient is rank one and the balanced update is the sign outer product (claim
        `balanced_rank_one_sign`; ``tau`` taken negligible), the first step of a sign step (`Elementwise.first_step`). Several
        uses: the update is the fixed point of alternating row / column normalisations of a rank-R matrix, for which the
        engine has no Gaussian-spectrum model (`BALANCED_FLAT_SPECTRUM` only states a flat spectrum), so no coefficients."""
        if law.uses > 1:
            raise NotImplementedError("first-step coefficients of Balanced on a gradient of several uses: no closed form for "
                                      "the Sinkhorn fixed point of a rank-R Gaussian matrix (only R = 1 is a sign outer product)")
        return Elementwise().first_step(law)

    def transposed(self):
        return dataclasses.replace(self, side={"in": "out", "out": "in"}[self.side])

    @staticmethod
    def balance(g, tau: float = 1e-3, iterations: int = 11, side: str = "in"):
        """Sinkhorn-balance a matrix, normalising rows last (columns when ``side="out"``)."""
        if side == "out":
            return Balanced.balance(g.T, tau, iterations, "in").T
        rho = g.norm(dim=1, keepdim=True)
        update = g * (rho > tau * rho.mean())
        for k in range(iterations):
            update = update / update.norm(dim=1 - k % 2, keepdim=True).clamp_min(1e-30)
        return update * update.shape[1] ** 0.5

    def execute(self, g, state, t, betas, eps, *, weight=None):
        import torch

        if "m" not in state:
            state["m"] = torch.zeros_like(g)
        state["m"].mul_(self.momentum).add_(g, alpha=1 - self.momentum)
        return self.balance(state["m"] * self.momentum + g * (1 - self.momentum), self.tau, self.iterations, self.side)

    def momentum_filter(self, betas):
        # G'_t = b M_t + (1 - b) G_t, M_t = (1 - b) sum_k b^k G_{t-k}: h_0 = 1 - b^2, h_k = b (1 - b) b^k
        b = self.momentum
        return Filter.geometric(1 - b * b, b * (1 - b), b)

    def correlation_map(self, rows, cols):
        return _linear_map(rows, cols)

    def null_map_sampler(self):
        import functools

        return functools.partial(self.balance, tau=self.tau, iterations=self.iterations, side=self.side)


SIGN_FULL_RANK = Stated(
    "sign_full_rank",
    "Newton-Schulz of Sign(M) is flat over min(fan_in, fan_out) directions as soon as M holds two or more rank-one "
    "terms (several uses, or a momentum history): Sign mixes them into a kernel matrix whose many modes Newton-Schulz "
    "lifts (participation 0.4 n to 0.55 n for two terms at n = 64, 256, tests/test_update_norms.py; still growing at "
    "n = 1024). Derived only while those modes stay above Newton-Schulz's linear crossover: past it the lifted count "
    "saturates at a width-independent constant, where the flat full-rank rule (emitted at every width) is open. A "
    "full-rank noise-dominated M gives a sign matrix spread by universality.")
SIGN_RANK_ONE_STEP = Stated(
    "sign_rank_one_step",
    "While M is exactly rank one (one use and an empty momentum: the first step of a one-use run, or no momentum) "
    "Newton-Schulz of Sign(M) is the rank-one sign outer product, which acts aligned on its input: above the flat "
    "full-rank rule by the gain ratio (tests/test_conformance.py FIRST_STEP_EXPECTED). The rank follows the uses only "
    "at zero momentum.")
SIGN_SHARED_INPUT = Stated(
    "sign_shared_input",
    "An input component shared by the momentum's terms (a non-zero-mean activation, e.g. relu's) is acted on "
    "coherently by the spread Sign step, which the flat full-rank rule undercounts (measured: hidden deltas above it "
    "on relu inputs, none on zero-mean sin inputs; tests/test_update_norms.py). Muon's action-ratio correction is not "
    "derived for Sign.")
SIGN_CORRELATION_MAP = Stated(
    "sign_correlation_map",
    "The Sign step's walk reads Sign's exact entry map 2/pi arcsin(rho), then Newton-Schulz's Gaussian map on the sign "
    "matrices, which share the Gaussian spectrum only by universality; the confinement null measures the executed "
    "map (`null_map_sampler`).")


@dataclass(frozen=True)
class SignOrthogonal(Orthogonal):
    """AdaMuon's direction: Newton-Schulz of Sign(M) (adamuon sec/1.intro.tex:37). Sign(M) has unit entries, so the
    damped quantity ||Sign(M)||_F = sqrt(fan_in fan_out) does not depend on the gradient (degree 0, never damped by
    it). Rank: Sign(M) of a rank-one M is the sign outer product (`SIGN_RANK_ONE_STEP`); of two or more terms it is
    spread (`SIGN_FULL_RANK`), so "auto" resolves to "full" unless there is one use and no momentum; a growing rank
    cap R is refused (Sign does not keep it). Not a variant on its own (`ADAMUON`)."""
    spectral = False                # Sign(M) mixes M's singular directions
    damping_homogeneity = (0, 0)

    def __post_init__(self):
        super().__post_init__()
        if isinstance(self.rank, Mono) and self.rank != ONE:
            raise ValueError(f"SignOrthogonal rank {self.rank}: Sign(M) keeps no rank cap; use 'one', 'full' or 'auto'")

    @classmethod
    def variants(cls):
        return ()

    @property
    def name(self):
        return "sign_muon"

    @property
    def assumes(self):
        regime = () if self.rank == "one" else (SIGN_FULL_RANK, SIGN_SHARED_INPUT)
        return (SIGN_RANK_ONE_STEP, *regime, SIGN_CORRELATION_MAP, *Orthogonal(rank="one").assumes)

    def resolved(self, geometry):
        if self.rank != "auto":
            return self
        one = ONE.max(geometry.uses) == ONE and self.momentum == 0
        return dataclasses.replace(self, rank="one" if one else "full")

    def eps(self, g, fi, fo):
        return Orthogonal.eps(self, ONE, fi, fo)     # ||Sign(M)||_F: a unit-entry block (RANK_ONE_FROBENIUS, any rank)

    def below_damping_degree(self):
        return None

    def execute(self, g, state, t, betas, eps, *, weight=None):
        from .newton_schulz import orthogonalise
        return orthogonalise(self._momentum(g, state).sign(), eps=eps)

    def limit_rule(self):
        raise NotImplementedError("limit of Newton-Schulz of Sign(M): not derived")

    def first_step(self, law):
        raise NotImplementedError("first-step coefficients of Newton-Schulz of Sign(M): not derived")

    def action_ratio(self, law):
        raise NotImplementedError("action ratio of Newton-Schulz of Sign(M): not derived (`SIGN_SHARED_INPUT`)")

    def correlation_map(self, rows, cols):
        import numpy as np
        f = super().correlation_map(rows, cols)
        return lambda rho: f(2 / math.pi * np.arcsin(np.clip(rho, -1.0, 1.0)))     # `SIGN_CORRELATION_MAP`

    def null_map_sampler(self):
        from .newton_schulz import orthogonalise
        return lambda g: orthogonalise(g.sign())


POST_MOMENT_SHARED_DAMPING = Stated(
    "post_moment_shared_damping",
    "One damping scalar serves a second-moment-normalised update and its inner transform (an optimizer group has one "
    "eps): it tracks the smaller of the two damped quantities on every ray (the running root second moment, the inner's "
    "entry scale; the inner's own, e.g. Muon's ||M||_F), so neither damping exceeds its quantity and, where they "
    "differ, the larger's damping vanishes relative to it. The rules then hold for the base constant at which the "
    "damping is a guard (both papers' reading; a damped Newton-Schulz is linear, not orthogonalising).")
BLOCK_MOMENTS_COMPARABLE = Stated(
    "block_moments_comparable",
    "Normalising a flat update Q by its output coordinates' running RMS, D Q with D diagonal, keeps Q's flat spectrum "
    "(to a constant) when those RMS values are comparable: exact for an exactly orthogonal Q with fan_out <= fan_in "
    "(unit rows), otherwise its rows' leverage must be spread.")
ENTRY_MOMENTS_SPREAD = Stated(
    "entry_moments_spread",
    "An entrywise second-moment-normalised flat update Q / sqrt(V) is a sign-like matrix with O(1) entries spread "
    "over min(fan_in, fan_out) directions: its part linear in Q is flat and its remainder full rank, as for a sign "
    "matrix (`SIGN_FULL_RANK`).")
ENTRY_REWEIGHT_ALIGNED = Stated(
    "entry_reweight_aligned",
    "An entrywise second-moment normalisation of an aligned (rank-one-like) Q is rank one only when Q's entries share "
    "one magnitude (Newton-Schulz of a rank-one Sign(M): V is then a scalar); otherwise it is read as aligned because "
    "a positive reweighting acts on the input Q was built from as a sum of positive terms. Its action on other inputs "
    "is not derived.")


@dataclass(frozen=True)
class PostSecondMoment(Transform):
    """Q'(G) = Q(G) / (sqrt(V) + eps), V <- beta V + (1 - beta) mean_block(Q(G)^2) (zero-initialised, no bias
    correction, as NorMuon and AdaMuon publish it). ``block`` in the (fan_out, fan_in) view: "entry" (AdaMuon), "in"
    (one block per output coordinate, its fan-in vector: NorMuon's neuron), "out" (per input coordinate); `transposed`
    swaps "in" and "out". ``beta``: the EMA's decay, its own constant (NorMuon's beta2 = 0.95), not the param group's
    betas; None shares the inner filter's (AdaMuon's one beta). The group's one eps serves both this damping and the
    inner's (the papers' Newton-Schulz has none of its own; `POST_MOMENT_SHARED_DAMPING`).

    Exponents: entries O(1), exponent 0, whatever the inner's scale (|u| <= sqrt(V / (1 - beta)) per block, and
    degree-0 homogeneous); eps tracks sqrt(V), the inner's entry scale (gradient-free for Muon: 1/sqrt(max(fan_in,
    fan_out)) at full rank), or the inner's damped quantity where that is smaller (`POST_MOMENT_SHARED_DAMPING`;
    never for Sign(M), whose Frobenius norm is sqrt(fan_in fan_out)). Structure: a block "in" /
    "out" step is a diagonal rescaling D Q (rank and cap kept exactly; flat under `BLOCK_MOMENTS_COMPARABLE`); an
    entrywise one keeps an aligned Q aligned (a positive reweighting of a rank-one step built from the input acts on
    that input as a sum of positive terms; exactly rank one when Q's entries share one magnitude, as Newton-Schulz of
    a rank-one Sign(M) does, since V is then a scalar), keeps a full-rank flat Q flat (`ENTRY_MOMENTS_SPREAD`) and
    refuses a rank-capped flat Q (the division mixes its directions with a full-rank remainder). Memory: fixed
    (a constant beta), composed with the inner's; normalised after its filter. Vectors run the inner's vector rule.
    Its walk is the inner's: the same filter, and the inner's correlation map, reading V as slowly varying and even
    over blocks (Adam's approximation, `calculus._linear_map`)."""
    inner: Transform = Orthogonal()
    block: str = "entry"
    beta: float | None = 0.95
    normalises_after_filter = True
    second_moment_normalised = True
    output_homogeneity = (0, 0)

    def __post_init__(self):
        if self.block not in ("entry", "in", "out"):
            raise ValueError(f"PostSecondMoment block {self.block!r}: 'entry', 'in' or 'out'")
        if self.block == "entry" and self.inner.structure == Structure.FLAT and self.inner.cap is not None:
            raise ValueError(f"PostSecondMoment of {self.inner.name} with rank cap {self.inner.cap}: an entrywise "
                             "division of a rank-capped flat update is not derived")

    @property
    def name(self):
        return f"{self.inner.name}_{self.block}_moment"

    @property
    def memory_class(self):
        return _composed_memory_class(self.name, self.inner, MemoryClass.FIXED)

    @property
    def executable(self):
        return self.inner.executable

    @property
    def damping_homogeneity(self):
        return self.inner.output_homogeneity        # sqrt(V) scales like the inner's output

    @property
    def structure(self):
        return self.inner.structure

    @property
    def cap(self):
        return self.inner.cap

    @property
    def assumes(self):
        return self.assumptions_for(None)

    def assumptions_for(self, first_update):
        own = (POST_MOMENT_SHARED_DAMPING,)
        if self.inner.structure == Structure.FLAT:
            own += (ENTRY_MOMENTS_SPREAD if self.block == "entry" else BLOCK_MOMENTS_COMPARABLE,)
        elif self.block == "entry":
            own += (ENTRY_REWEIGHT_ALIGNED,)
        return tuple(dict.fromkeys(self.inner.assumptions_for(first_update) + own))

    def entry(self, g, fi, fo):
        return ONE      # |u| <= sqrt(V / (1 - beta)) per block, V itself built from u: O(1), degree 0

    def eps(self, g, fi, fo):
        own = self.inner.entry(g, fi, fo)          # sqrt(V): the RMS of the inner's entries over a block
        inner = self.inner.eps(g, fi, fo)
        return own if inner is None else mono_min((own, inner))

    def below_damping_degree(self):
        # as the gradient falls, the inner's damping (or its own degree) shrinks its output and sqrt(V) follows it;
        # an inner output of degree 0 never falls below eps (None)
        damped = self.inner.below_damping_degree()
        if damped is not None:
            return damped
        degree = sum(self.inner.output_homogeneity)
        return degree if degree != 0 else None

    def vectors(self):
        return self.inner.vectors()

    def transposed(self):
        return dataclasses.replace(self, inner=self.inner.transposed(),
                                   block={"in": "out", "out": "in"}.get(self.block, self.block))

    def resolved(self, geometry):
        return dataclasses.replace(self, inner=self.inner.resolved(geometry))

    def execute(self, g, state, t, betas, eps, *, weight=None):
        self._executed()
        import torch

        u = self.inner.execute(g, state.setdefault("inner", {}), t, betas, eps, weight=weight)
        beta = self.inner.momentum_filter(betas).slowest if self.beta is None else self.beta
        square = u.square()
        if self.block != "entry":
            square = square.mean(dim=1 if self.block == "in" else 0, keepdim=True)
        if "v" not in state:
            state["v"] = torch.zeros_like(square)
        state["v"].mul_(beta).add_(square, alpha=1 - beta)
        return u / (state["v"].sqrt() + eps)

    def momentum_filter(self, betas):
        return self.inner.momentum_filter(betas)

    def correlation_map(self, rows, cols):
        return self.inner.correlation_map(rows, cols)

    def null_map_sampler(self):
        return self.inner.null_map_sampler()


# NorMuon (normuon main.tex:271-289): EMA momentum, NS5, per-neuron second moment (beta2 = 0.95, main.tex:385), 0.2
# sqrt(mn) / ||O||_F. AdaMuon (adamuon sec/1.intro.tex:26-44): heavy-ball momentum, NS(Sign(M)), entrywise second
# moment with Muon's beta, the same alignment. Both orthogonalise without Nesterov; the rank is derived ("auto").
# The executed composites share the group's one eps between Newton-Schulz and the normaliser.
NORMUON_STEP = UnitRMS(PostSecondMoment(Orthogonal(rank="auto", nesterov=False), "in"), 0.2, by="actual")
ADAMUON_STEP = UnitRMS(PostSecondMoment(SignOrthogonal(rank="auto", nesterov=False), "entry", beta=None), 0.2,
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
