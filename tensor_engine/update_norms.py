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
* `Balanced`: DeepSeek-V4.1-Flash's Sinkhorn-balanced update (embeddings, head, Engram tables): Nesterov momentum,
  rows with norm <= tau * mean row norm zeroed, K alternating row / column l2 normalisations (rows first and last),
  times sqrt(row length) (unit row RMS). A diagonal rescaling of its input (rank preserved), unit-RMS rows,
  degree-0 homogeneous; a sign outer product on a rank-one gradient (`claims.BALANCED_*`).
* `PostSecondMoment(inner, block, beta)`: the inner transform's output divided by the root of a running second moment
  of that output, averaged over a block of entries (each entry, or each output coordinate's fan-in vector, NorMuon's
  neuron): degree-0 homogeneous, O(1) entries whatever the inner's scale. Its eps tracks the inner's entries.
  NorMuon and AdaMuon are compositions (`NORMUON`, `ADAMUON`): Muon (AdaMuon: of Sign(M)), this normaliser, then
  ``UnitRMS(by="actual")`` (their 0.2 sqrt(mn) / ||O||_F).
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

    def execute(self, g, state, t, betas, eps):
        self._executed()
        u = self.inner.execute(g, state, t, betas, eps)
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

    def execute(self, g, state, t, betas, eps):
        import torch

        if "m" not in state:
            state["m"] = torch.zeros_like(g)
        state["m"].mul_(self.momentum).add_(g, alpha=1 - self.momentum)
        return self.balance(state["m"] * self.momentum + g * (1 - self.momentum), self.tau, self.iterations, self.side)

    def momentum_filter(self, betas):
        # G'_t = b M_t + (1 - b) G_t, M_t = (1 - b) sum_k b^k G_{t-k}: h_0 = 1 - b^2, h_k = b (1 - b) b^k
        b = self.momentum
        return 1 - b * b, b * (1 - b), b

    def correlation_map(self, rows, cols):
        return _linear_map(rows, cols)

    def null_map_sampler(self):
        import functools

        return functools.partial(self.balance, tau=self.tau, iterations=self.iterations, side=self.side)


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
    "matrix (calculus.SIGN_FULL_RANK).")


@dataclass(frozen=True)
class PostSecondMoment(Transform):
    """Q'(G) = Q(G) / (sqrt(V) + eps), V <- beta V + (1 - beta) mean_block(Q(G)^2) (zero-initialised, no bias
    correction, as NorMuon and AdaMuon publish it). ``block`` in the (fan_out, fan_in) view: "entry" (AdaMuon), "in"
    (one block per output coordinate, its fan-in vector: NorMuon's neuron), "out" (per input coordinate); `transposed`
    swaps "in" and "out". ``beta``: the EMA's decay; None shares the inner filter's (AdaMuon's one beta).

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
        return tuple(dict.fromkeys(self.inner.assumptions_for(first_update) + own))

    def entry(self, g, fi, fo):
        return ONE      # |u| <= sqrt(V / (1 - beta)) per block, V itself built from u: O(1), degree 0

    def eps(self, g, fi, fo):
        own = self.inner.entry(g, fi, fo)          # sqrt(V): the RMS of the inner's entries over a block
        inner = self.inner.eps(g, fi, fo)
        return own if inner is None else mono_min((own, inner))

    def below_damping_degree(self):
        # as the gradient falls, the inner's damping (or its own degree) shrinks its output and sqrt(V) follows it
        return self.inner.below_damping_degree() or sum(self.inner.output_homogeneity) or None

    def vectors(self):
        return self.inner.vectors()

    def transposed(self):
        return dataclasses.replace(self, inner=self.inner.transposed(),
                                   block={"in": "out", "out": "in"}.get(self.block, self.block))

    def resolved(self, geometry):
        return dataclasses.replace(self, inner=self.inner.resolved(geometry))

    def execute(self, g, state, t, betas, eps):
        self._executed()
        import torch

        u = self.inner.execute(g, state.setdefault("inner", {}), t, betas, eps)
        beta = self.inner.momentum_filter(betas)[2] if self.beta is None else self.beta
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
# moment with Muon's beta, the same alignment. Both orthogonalise without Nesterov; the rank follows the uses.
NORMUON_STEP = UnitRMS(PostSecondMoment(Orthogonal(rank="auto", nesterov=False), "in"), 0.2, by="actual")
ADAMUON_STEP = UnitRMS(PostSecondMoment(Orthogonal(rank="auto", nesterov=False, sign=True), "entry", beta=None), 0.2,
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
