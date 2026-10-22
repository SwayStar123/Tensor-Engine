"""Correlation of a weight's K uses (batch x positions), and what it does to a step's size in function space.

A weight used at K = B T positions has, per tensor, a K x K correlation matrix across uses: within one sequence a T x T
matrix ``within`` (unit diagonal), between two sequences one number ``across`` (a shared mean; one-hot inputs: the chance
that the two hold the same index). Forward: the correlation of the weight's input x. Backward: the correlation of its
backward signals delta for an i.i.d. loss gradient (a skewed target law adds a shared part: `step_constants._loss_stat`).

For a use structure S (input) and Gamma (backward), both of the block form I_B (x) X' + a 1 1^T (X' = within - a 1 1^T):
  * the summed gradient G_ij = Sum_u delta_ui x_uj has variance ms_delta ms_x sum(Gamma o S) (Hadamard sum) instead of
    K ms_delta ms_x: `Coherence.effective_uses` is that sum, the number of independent uses of equal total variance;
  * a sign step acts on the input of use q with coherent mean proportional to gamma_q / sqrt(w) (claim
    `positions_sign_action`: gamma_q = Sum_k g_k S_qk, w = Var G): `Coherence.sign_action` is E gamma_q^2 / (w ms_x)
    averaged over q, tr(S Gamma S) / (K sum(Gamma o S));
  * the function-space change summed over uses is the aligned part (the gain) plus a part coherent across uses through a
    Jacobian shared between uses (claim `step_function_space_coherent`), whose size relative to the aligned part is
    ``Coherence.shared``: K tr((S Gamma)^2) / tr(S Gamma)^2 (1 when the uses are uncorrelated; K when fully coherent).
All of these are Gaussian-model identities of the T3 positions model (`AdamPositions`) with the index q running over uses.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def equicorrelated(t: int, rho: float) -> np.ndarray:
    """(1 - rho) I + rho 1 1^T: t positions with pairwise correlation rho."""
    return (1.0 - rho) * np.eye(t) + rho * np.ones((t, t))


def mean_offdiagonal(m: np.ndarray) -> float:
    """The mean of the off-diagonal entries (0 for one position)."""
    t = m.shape[0]
    return float((m.sum() - np.trace(m)) / (t * (t - 1))) if t > 1 else 0.0


@dataclass(frozen=True)
class Uses:
    """The normalized covariance of the K = batch x seq uses of one tensor: ``within`` (seq x seq) for two uses of one
    sequence, ``across`` for two uses of different sequences. ``spread_within`` / ``spread_across``: the variance of a pair's
    correlation over the random inputs, not only its mean (0: the correlation is deterministic): two uses that hold the same
    one-hot index have correlation 1, two that do not, 0, so the mean P (the chance of the same index) has variance P - P^2.
    The coherence of a step reads the second moment of the correlations, not only their mean."""
    within: np.ndarray
    across: float | np.ndarray
    spread_within: np.ndarray | None = None
    spread_across: float | np.ndarray = 0.0
    # Coefficients V_ab in Var[x_a.x_b / (n ms)] = V_ab / n.  These retain feature-wise fourth
    # cross-moments when a deterministic diagonal map makes coordinates non-exchangeable.
    width_within: np.ndarray | None = field(default=None, compare=False, repr=False)
    width_across: float | np.ndarray | None = field(default=None, compare=False, repr=False)

    @property
    def seq(self) -> int:
        return self.within.shape[0]

    @property
    def mean(self) -> float:
        """The mean correlation of two distinct uses in one sequence."""
        return mean_offdiagonal(self.within)


def indicator_uses(seq: int, within: float, across: float) -> Uses:
    """Uses whose pairs hold the same index with probability ``within`` (one sequence) and ``across`` (two sequences): the
    correlation is 1 for the same index, 0 otherwise (a one-hot input; its linear image by a random matrix)."""
    spread = (within - within ** 2) * (np.ones((seq, seq)) - np.eye(seq))
    return Uses(equicorrelated(seq, within), across, spread, across - across ** 2)


class Block:
    """A K x K matrix X = I_B (x) E + 1_B 1_B^T (x) F (E, F: T x T), the form of every correlation structure of the uses and of
    their products: `Block.of(uses)` has E = within - across 1 1^T and F = across 1 1^T. Products stay of this form."""

    def __init__(self, e: np.ndarray, f: np.ndarray, batch: int):
        self.e, self.f, self.batch = e, f, batch

    @classmethod
    def of(cls, u: Uses, batch: int) -> "Block":
        across = across_matrix(u)
        return cls(u.within - across, across, batch)

    def __matmul__(self, other: "Block") -> "Block":
        return Block(self.e @ other.e, self.e @ other.f + self.f @ other.e + self.batch * self.f @ other.f, self.batch)

    def trace(self) -> float:
        return float(self.batch * (np.trace(self.e) + np.trace(self.f)))


def _spread_terms(s: Uses, m: Uses, g: Uses, batch: int) -> tuple[float, float]:
    """The excess of E tr(S M S M) and E tr(M S G S) over their values at the mean correlations, when the pairs' correlations
    S_ab are random (variance ``spread``) and equal to themselves: Sum_{a != b} Var(S_ab) (M_aa M_bb + M_ab^2) and
    Sum_{a != b} Var(S_ab) (1 + M_ab G_ab)."""
    if s.spread_within is None:
        return 0.0, 0.0
    between = across_matrix(s, spread=True)
    ma, ga = across_matrix(m), across_matrix(g)
    yy = (batch * float((s.spread_within * (1.0 + m.within ** 2)).sum())
          + batch * (batch - 1) * float((between * (1.0 + ma ** 2)).sum()))
    ysy = (batch * float((s.spread_within * (1.0 + m.within * g.within)).sum())
           + batch * (batch - 1) * float((between * (1.0 + ma * ga)).sum()))
    return yy, ysy


@dataclass(frozen=True)
class Coherence:
    """What the use correlations do to a weight's step (see the module docstring)."""
    effective_uses: float       # tr(Gamma S) = sum(Gamma o S): the gradient's variance over ms_delta ms_x
    sign_action: float          # tr(M S Gamma S) / (K tr(Gamma S)): per use, E gamma_q^2 / (w ms_x) summed over the keys' mixing M
    shared: float               # K tr((S M)^2) / tr(S M)^2, at least 1 for correlated uses of equal strength
    mixed_uses: float = 1.0     # tr(S M) / K: the cross-use terms of E sum_uu' M_uu' <x_u, x_u'> over the diagonal's (1: none)
    inputs: Uses | None = field(default=None, compare=False, repr=False)      # the structures it was computed from
    signals: Uses | None = field(default=None, compare=False, repr=False)
    batch: int = 0
    # S M at the mean correlations: the uses' weights of the coherent logit change, whose overlap between two parameters is
    # their cross coherence (`cross_shared`)
    template: "Block | None" = field(default=None, compare=False, repr=False)
    loss: Uses | None = field(default=None, compare=False, repr=False)      # the loss gradient's correlation it used
    kernel: "Block | None" = field(default=None, compare=False, repr=False)  # S M (the template without the loss correlation)


def dense(u: Uses, batch: int) -> np.ndarray:
    """The K x K matrix of a use structure (sequence-major uses): within-sequence blocks ``within``, ``across`` elsewhere."""
    b = Block.of(u, batch)
    return np.kron(np.eye(batch), b.e) + np.kron(np.ones((batch, batch)), b.f)


def finite_width(s: Uses, n: float) -> Uses:
    """The realised correlation of two uses' inputs over n coordinates, r_ab = x_a . x_b / (n ms), is random around the
    correlation of the model with variance (S_aa S_bb + S_ab^2) / n for exchangeable Gaussian coordinates. Fixed
    tables supply their exact feature-wise fourth cross-moment instead. The limit n -> infinity at fixed K drops this
    fluctuation, although it can dominate a step on K >> n uses."""
    t = s.seq
    off = np.ones((t, t)) - np.eye(t)
    diagonal = np.diag(s.within)
    default_within = diagonal[:, None] * diagonal[None, :] + s.within ** 2
    width_within = default_within if s.width_within is None else s.width_within
    spread = off * width_within / n
    if s.spread_within is not None:
        spread = spread + s.spread_within
    across = across_matrix(s)
    default_across = diagonal[:, None] * diagonal[None, :] + across ** 2
    width_across = default_across if s.width_across is None else s.width_across
    return Uses(s.within, s.across, spread,
                np.asarray(width_across) / n + across_matrix(s, spread=True),
                s.width_within, s.width_across)


def coherence(s: Uses, g: Uses, batch: int, mixing: Uses | None = None, inputs: float | None = None,
              loss: Uses | None = None) -> Coherence:
    """The coherence of the uses with input structure ``s`` and backward-signal structure ``g`` (``batch`` sequences).
    ``mixing``: the Gram matrix of the weight's Jacobian to the logits across uses, M = A^T A (the backward structure of an
    i.i.d. loss gradient: attention reads each value at many queries); None: ``g`` (an i.i.d. loss gradient).
    ``inputs``: the number n of the weight's dense input coordinates (None: a lookup, or the limit n -> infinity).
    ``loss``: the correlation Lambda of the loss gradient across uses (its population part follows the logits,
    `step_constants._loss_stat`; None: independent): the coherent energy over the aligned one is then
    K tr(S M Lambda M S) / tr(S M Lambda)^2 (the claim's sum over positions with correlated loss gradients), the template
    S M Lambda."""
    if inputs is not None:
        s = finite_width(s, inputs)
    t = s.seq
    k = batch * t
    m = g if mixing is None else mixing
    bs, bg, bm = Block.of(s, batch), Block.of(g, batch), Block.of(m, batch)
    effective = (bg @ bs).trace()
    sm = bs @ bm
    yy, ysy_extra = _spread_terms(s, m, g, batch)
    tr_sm = sm.trace()
    tr_smsm = (sm @ sm).trace() + yy
    ysy = (bm @ bs @ bg @ bs).trace() + ysy_extra
    sign_action = float(ysy / (k * effective)) if effective > 1e-12 else 1.0 / k
    shared = float(k * tr_smsm / tr_sm ** 2) if tr_sm > 0 else 1.0
    mixed = float(tr_sm / k) if tr_sm > 0 else 1.0
    template = sm
    if loss is not None:
        bl = Block.of(loss, batch)
        template = sm @ bl
        bms = Block(sm.e.T, sm.f.T, batch)
        tr_t = template.trace()
        if tr_t > 0:
            shared = float(k * ((template @ bms).trace() + yy) / tr_t ** 2)
    return Coherence(float(effective), sign_action, max(shared, 1.0), mixed, s, g, batch, template, loss, sm)


def project(matrix: np.ndarray, batch: int) -> Block:
    """The Block (I_B (x) E + 1 1^T (x) F) nearest to a K x K matrix over sequence-major uses: F the mean of its between-sequence
    T x T blocks, E + F the mean of its within-sequence ones (the model is exchangeable over sequences)."""
    t = matrix.shape[0] // batch
    blocks = matrix.reshape(batch, t, batch, t).transpose(0, 2, 1, 3)
    within = np.mean([blocks[b, b] for b in range(batch)], axis=0)
    across = (blocks.sum(axis=(0, 1)) - batch * within) / (batch * (batch - 1)) if batch > 1 else np.zeros((t, t))
    return Block(within - across, across, batch)


def cross_shared(a: Block, b: Block, b_kernel: Block, uses: float) -> float:
    """K tr(A B'^T) / (tr A tr B) for two parameters' templates S M Lambda (`Coherence.template`; B' = S' M', b's `kernel`): the
    overlap of their coherent logit changes over the uses relative to their aligned parts (for one parameter it is
    `Coherence.shared` at the mean correlations)."""
    bt = Block(b_kernel.e.T, b_kernel.f.T, b_kernel.batch)
    ta, tb = a.trace(), b.trace()
    return float(uses * (a @ bt).trace() / (ta * tb)) if ta > 0 and tb > 0 else 1.0


def draw(u: Uses, batch: int, rows: int, rng: np.random.Generator, spectrum: np.ndarray | None = None) -> np.ndarray:
    """A (rows x K) Gaussian matrix whose K columns (uses, sequence-major) have the correlation structure ``u``: every
    sequence shares one vector (weight across) and adds its own colouring of independent noise (the within-sequence
    correlation less the shared part, clipped to be positive semidefinite). ``spectrum`` (one entry per row, mean 1): the
    rows' variances, the eigenvalues of the feature covariance in its own basis (None: independent unit-variance rows).
    Correlated draws materialize all K uses: O(rows * K) memory, with no large-K independence fallback."""
    t = u.seq
    if np.ndim(u.across):
        covariance = dense(u, batch)
        w, v = np.linalg.eigh((covariance + covariance.T) / 2)
        out = rng.standard_normal((rows, batch * t)) @ (v * np.sqrt(np.clip(w, 0.0, None))).T
        return out if spectrum is None else np.sqrt(spectrum)[:, None] * out
    inner = u.within - u.across * np.ones((t, t))
    w, v = np.linalg.eigh((inner + inner.T) / 2)
    colour = v * np.sqrt(np.clip(w, 0.0, None))
    shared = rng.standard_normal((rows, 1)) * np.sqrt(max(u.across, 0.0))
    out = np.concatenate([shared + rng.standard_normal((rows, t)) @ colour.T for _ in range(batch)], axis=1)
    return out if spectrum is None else np.sqrt(spectrum)[:, None] * out


def across_matrix(u: Uses, spread: bool = False) -> np.ndarray:
    """Return the between-sequence kernel as a position-by-position matrix."""
    value = u.spread_across if spread else u.across
    return np.broadcast_to(np.asarray(value, dtype=float), (u.seq, u.seq))


def across_mean(u: Uses, spread: bool = False) -> float:
    """Mean of the between-sequence kernel over both positions."""
    return float(np.mean(across_matrix(u, spread)))
