"""Correlation of a weight's K uses (batch x positions), and what it does to a step's size in function space.

A weight used at K = B T positions has a correlation structure across its uses. Within a sequence, ``within`` is
normalized to unit variance on average; ``across`` is the mean between-sequence covariance. Forward: the correlation
of the weight's input x. Backward: the correlation of its
backward signals delta for an i.i.d. loss gradient (a skewed target law adds a shared part: `step_constants._loss_stat`).

For a use structure S (input) and Gamma (backward), both of the block form I_B (x) X' + a 1 1^T (X' = within - a 1 1^T):
  * the summed gradient G_ij = Sum_u delta_ui x_uj has variance ms_delta ms_x sum(Gamma o S) (Hadamard sum) instead of
    K ms_delta ms_x: `Coherence.effective_uses` is that sum, the number of independent uses of equal total variance;
  * a step acts on the input of use q through its share along the gradient, gamma_q = Sum_k g_k S_qk against
    w = Var G (claim `positions_sign_action`): `UseSpectrum.share` is E gamma_q^2 w^(p - 1) / E w^p averaged over q
    for a step of degree p in G (`action`);
  * the function-space change summed over uses is the aligned part (the gain) plus a part coherent across uses through a
    Jacobian shared between uses (claim `step_function_space_coherent`), whose size relative to the aligned part is
    ``Coherence.shared``: K tr((S Gamma)^2) / tr(S Gamma)^2 (1 when the uses are uncorrelated; K when fully coherent).
All of these are Gaussian-model identities of the T3 positions model (`AdamPositions`) with the index q running over uses.
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np
from scipy.integrate import quad

from .errors import FirstStepRefused


def equicorrelated(t: int, rho: float) -> np.ndarray:
    """(1 - rho) I + rho 1 1^T: t positions with pairwise correlation rho."""
    return (1.0 - rho) * np.eye(t) + rho * np.ones((t, t))


def mean_offdiagonal(m: np.ndarray) -> float:
    """The mean of the off-diagonal entries (0 for one position)."""
    t = m.shape[0]
    return float((m.sum() - np.trace(m)) / (t * (t - 1))) if t > 1 else 0.0


@dataclass(frozen=True)
class Uses:
    """Within- and between-sequence normalized covariance across a tensor's position uses."""
    within: np.ndarray
    across: float | np.ndarray
    spread_within: np.ndarray | None = None
    spread_across: float | np.ndarray = 0.0

    @property
    def seq(self) -> int:
        return self.within.shape[0]

    @property
    def uncorrelated(self) -> bool:
        """S = I: distinct uses uncorrelated, exactly (no spread)."""
        return (self.spread_within is None and not np.any(self.spread_across)
                and np.array_equal(self.within, np.eye(self.seq)) and not np.any(self.across_matrix))

    @property
    def mean(self) -> float:
        """The mean correlation of two distinct uses in one sequence."""
        return mean_offdiagonal(self.within)

    @property
    def across_matrix(self) -> np.ndarray:
        """The between-sequence covariance as a position-by-position matrix."""
        if np.ndim(self.across) == 0:
            return np.full((self.seq, self.seq), float(self.across))
        across = np.asarray(self.across, dtype=float)
        if across.shape != self.within.shape:
            raise ValueError(f"between-sequence covariance has shape {across.shape}; expected {self.within.shape}")
        return across

    @property
    def across_mean(self) -> float:
        """The mean of the between-sequence covariance over position pairs."""
        return float(self.across_matrix.mean())

    @property
    def spread_across_matrix(self) -> np.ndarray:
        """The spread of the between-sequence covariance as a position-by-position matrix."""
        if np.ndim(self.spread_across) == 0:
            return np.full((self.seq, self.seq), float(self.spread_across))
        spread = np.asarray(self.spread_across, dtype=float)
        if spread.shape != self.within.shape:
            raise ValueError(f"between-sequence covariance spread has shape {spread.shape}; expected {self.within.shape}")
        return spread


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
        across = u.across_matrix
        return cls(u.within - across, across, batch)

    def __matmul__(self, other: "Block") -> "Block":
        return Block(self.e @ other.e, self.e @ other.f + self.f @ other.e + self.batch * self.f @ other.f, self.batch)

    def trace(self):
        return self.batch * (np.trace(self.e) + np.trace(self.f))


@dataclass(frozen=True)
class Template:
    """The uses' weights S Gamma (S M without a kernel) of a step's coherent logit change at the mean correlations,
    S M (with the Jacobian Gram) and tr(S Gamma) as decided (`_variance`; 0: no aligned part, never reread), whose
    overlap between two parameters is their cross coherence (`cross_shared`)."""
    weights: Block
    sm: Block
    trace: float


def _spread_terms(s: Uses, m: Uses, g: Uses, batch: int) -> tuple[float, float]:
    """The excess of E tr(S M S M) and E tr(M S G S) over their values at the mean correlations, when the pairs' correlations
    S_ab are random (variance ``spread``) and equal to themselves: Sum_{a != b} Var(S_ab) (M_aa M_bb + M_ab^2) and
    Sum_{a != b} Var(S_ab) (1 + M_ab G_ab)."""
    if s.spread_within is None:
        return 0.0, 0.0
    cross_pairs = batch * (batch - 1)
    yy = (batch * float((s.spread_within * (1.0 + m.within ** 2)).sum())
          + cross_pairs * float((s.spread_across_matrix * (1.0 + m.across_matrix ** 2)).sum()))
    ysy = (batch * float((s.spread_within * (1.0 + m.within * g.within)).sum())
           + cross_pairs * float((s.spread_across_matrix * (1.0 + m.across_matrix * g.across_matrix)).sum()))
    return yy, ysy


@dataclass(frozen=True)
class UseSpectrum:
    """A pair of quadratic forms d^T A d and d^T B d of Gaussian signals d ~ N(0, Gamma) over K uses, in the eigenbasis of
    C = Gamma^1/2 B Gamma^1/2: its eigenvalues ``values`` with ``counts`` (multiplicities) and the diagonal ``weights``
    of Gamma^1/2 A Gamma^1/2 there, per eigenvector."""
    values: np.ndarray
    counts: np.ndarray
    weights: np.ndarray
    uses: float

    def copied(self, copies: float) -> "UseSpectrum":
        """``copies`` independent copies of its uses (`GradientLaw.copies`)."""
        return UseSpectrum(self.values, self.counts * copies, self.weights, self.uses * copies)

    def share(self, degree: int) -> float:
        """E (d^T A d) (d^T B d)^(p - 1) / (K E (d^T B d)^p) for p = ``degree``: tr(Gamma A) / (K tr(Gamma B)) at 1; at 0
        the exact mean of the ratio, E [p / q] = Int_0^inf E [p e^(-t q)] dt = Int_0^inf det(I + 2 t C)^-1/2
        tr(Gamma^1/2 A Gamma^1/2 (I + 2 t C)^-1) dt, a one-dimensional quadrature (B's scale divided out first)."""
        lam, n, w = self.values, self.counts, self.weights
        if degree == 1:
            return float(np.sum(n * w) / (self.uses * np.sum(n * lam)))
        top = float(lam.max())
        lam = lam / top
        rate = float(np.sum(n * lam))      # the integrand decays over t ~ 1 / tr C: integrate in s = t tr C

        def integrand(s):
            t = s / rate
            return math.exp(-0.5 * float(np.sum(n * np.log1p(2 * t * lam)))) * float(np.sum(n * w / (1 + 2 * t * lam)))

        value, _ = quad(integrand, 0.0, np.inf, limit=200, epsabs=0.0, epsrel=1e-10)
        return value / (rate * top * self.uses)


def equicorrelated_spectrum(uses: float, rho: float) -> UseSpectrum:
    """The `UseSpectrum` of K equicorrelated uses (S = (1 - rho) I + rho 1 1^T) and independent signals, A = S^2: S's two
    eigenvalues 1 + (K - 1) rho (the uses' mean) and 1 - rho (K - 1 times)."""
    values = np.array([1.0 + (uses - 1.0) * rho, 1.0 - rho])
    return UseSpectrum(values, np.array([1.0, uses - 1.0]), values ** 2, uses)


def _sectors(b: Block) -> tuple[tuple[np.ndarray, float], ...]:
    """A `Block` I_B (x) E + 1 1^T (x) F on its invariant sectors: E + B F on the mean over the sequences (once) and E on
    the B - 1 directions orthogonal to it; products and sums act sector by sector."""
    return ((b.e + b.batch * b.f, 1.0), (b.e, b.batch - 1.0))


def _band(lam: np.ndarray) -> float:
    """The rounding of a symmetric eigendecomposition's eigenvalues: 16 n eps max |lambda|."""
    return 16 * len(lam) * np.finfo(float).eps * float(np.abs(lam).max(initial=0.0))


def _psd(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The eigenvalues and eigenvectors of a symmetric positive semidefinite matrix: a negative eigenvalue within its
    rounding (`_band`) is read as 0, one beyond it refused (not a covariance)."""
    lam, v = np.linalg.eigh(_symmetric(m))
    if lam.size and lam.min() < -_band(lam):
        raise FirstStepRefused(f"a use structure with eigenvalue {lam.min():g}: not a covariance")
    return np.clip(lam, 0.0, None), v


def _psd_root(m: np.ndarray) -> np.ndarray:
    lam, v = _psd(m)
    return (v * np.sqrt(lam)) @ v.T


def rank(s: Uses, batch: int, g: Uses | None = None) -> int:
    """The rank over the K uses of S, or with ``g`` of Gamma S (that of Gamma^1/2 S Gamma^1/2), sector by sector
    (`_sectors`); eigenvalues within rounding (`_band`) read as 0."""
    signals = None if g is None else _sectors(Block.of(g, batch))
    total = 0
    for i, (ss, count) in enumerate(_sectors(Block.of(s, batch))):
        if count == 0:
            continue
        if signals is not None:
            root = _psd_root(signals[i][0])
            ss = root @ ss @ root
        lam, _ = _psd(ss)
        total += int(count) * int(np.count_nonzero(lam > _band(lam)))
    return total


def use_spectrum(s: Uses, g: Uses, batch: int) -> UseSpectrum:
    """The `UseSpectrum` of inputs ``s`` and signals ``g`` (Gamma) with A = S^2, so d^T A d = Sum_q gamma_q^2 (one use's
    action, averaged over the uses), averaged over a random S (`Uses.spread_within`, variance V, independent pairs):
    E[S^2] = S^2 + diag(V 1)."""
    bs, bg = Block.of(s, batch), Block.of(g, batch)
    a = bs @ bs
    if s.spread_within is not None:
        diagonal = (s.spread_within + (batch - 1) * s.spread_across_matrix).sum(axis=1)
        a = _sum(a, Block(np.diag(diagonal), np.zeros((s.seq, s.seq)), batch))
    values, counts, weights = [], [], []
    for (sa, count), (ss, _), (sg, _) in zip(_sectors(a), _sectors(bs), _sectors(bg)):
        if count == 0:
            continue
        root = _psd_root(sg)
        lam, v = _psd(root @ ss @ root)
        values.append(lam)
        weights.append(np.einsum("ji,jk,ki->i", v, root @ sa @ root, v))
        counts.append(np.full(len(lam), count))
    return UseSpectrum(np.concatenate(values), np.concatenate(counts), np.concatenate(weights), batch * s.seq)


def _sum(a: Block, b: Block) -> Block:
    return Block(a.e + b.e, a.f + b.f, a.batch)


def _symmetric(m: np.ndarray) -> np.ndarray:
    return (m + m.T) / 2


@dataclass(frozen=True)
class Coherence:
    """What the use correlations do to a weight's step (see the module docstring)."""
    effective_uses: float       # tr(Gamma S) = sum(Gamma o S): the gradient's variance over ms_delta ms_x
    shared: float               # K tr(M S Gamma S) / tr(S Gamma)^2 (Gamma = M without a kernel), at least 1
    mixed_uses: float = 1.0     # tr(S M) / K: the cross-use terms of E sum_uu' M_uu' <x_u, x_u'> over the diagonal's (1: none)
    # the structures it was computed from: the model's input correlations (no finite-width spread) and the signals'
    inputs: Uses | None = field(default=None, compare=False, repr=False)
    signals: Uses | None = field(default=None, compare=False, repr=False)
    batch: int = 0
    template: "Template | None" = field(default=None, compare=False, repr=False)
    gamma: Uses | None = field(default=None, compare=False, repr=False)     # the signals' covariance Gamma it used, if given
    rounded: bool = False       # a trace within the entries' rounding read as 0 though not exactly 0 (`_variance`)

    @functools.cached_property
    def spectrum(self) -> UseSpectrum:
        """`use_spectrum` of its model structures, one copy of the uses."""
        return use_spectrum(self.inputs, self.signals, self.batch)


def dense(u: Uses, batch: int) -> np.ndarray:
    """The K x K matrix of a use structure (sequence-major uses): within-sequence blocks ``within``, ``across`` elsewhere."""
    b = Block.of(u, batch)
    return np.kron(np.eye(batch), b.e) + np.kron(np.ones((batch, batch)), b.f)


def finite_width(s: Uses, n: float) -> Uses:
    """The realised correlation of two uses' inputs over n coordinates, r_ab = x_a . x_b / (n ms), is random around the
    correlation of the model with variance (1 + S_ab^2) / n (Gaussian coordinates): the step depends on the realised Gram
    matrix, whose fluctuation (a step on K >> n uses is dominated by it) the limit n -> infinity at fixed K drops."""
    t = s.seq
    off = np.ones((t, t)) - np.eye(t)
    spread = off * (1.0 + s.within ** 2) / n
    if s.spread_within is not None:
        spread = spread + s.spread_within
    return Uses(s.within, s.across_matrix, spread, (1.0 + s.across_matrix ** 2) / n + s.spread_across_matrix)


def _block(u: Uses, batch: int, absolute: bool, exact: bool) -> Block:
    """`Block.of`, over the exact rationals of the floats where ``exact``; ``absolute``: the bound (|within| +
    |across|, |across|)."""
    read = np.vectorize(Fraction, otypes=[object]) if exact else np.asarray
    within, across = read(u.within), read(u.across_matrix)
    return Block(abs(within) + abs(across), abs(across), batch) if absolute else Block(within - across, across, batch)


def _variance(trace: float, a: Uses, b: Uses, batch: int, name: str) -> tuple[float, bool]:
    """(tr(A B), whether it was read as 0 though not exactly 0): a variance (>= 0) of order K for unit-diagonal
    structures, decided on the exact rationals of the floats given. A structural zero (sum-zero signals on a constant
    input, a key bias) reaches here through float-computed structures, so a trace within 2^-48 of the absolute trace
    tr(|A||B|) (a few dozen ulps) is read as 0: a true variance that small is read as 0 too, a limit the flag reports
    (`USE_TRACE_ROUNDING`); anything beyond it is its sign, a negative one refused (not covariances). The float trace
    decides where it lies outside the band by more than its rounding bound (gamma_m tr(|A||B|), m a generous count
    of the products each entry sums), returning that float; only the rest is computed exactly, returning its exact value."""
    absolute = float((_block(a, batch, True, False) @ _block(b, batch, True, False)).trace())
    # each entry sums at most m ~ 4 T + 8 rounded products (T positions); 16 (T + 2) eps = 32 (T + 2) u is 8x slack
    gamma = 16 * (len(a.within) + 2) * np.finfo(float).eps
    if trace - gamma * absolute * (1 + gamma) > absolute * (1 + gamma) / 2 ** 48:     # certainly past the band
        return float(trace), False
    exact = (_block(a, batch, False, True) @ _block(b, batch, False, True)).trace()
    band = (_block(a, batch, True, True) @ _block(b, batch, True, True)).trace() / 2 ** 48
    if exact < -band:
        raise ValueError(f"negative variance {name} = {float(exact):g}: the use structures are not covariances")
    return (0.0, exact != 0) if exact <= band else (float(exact), False)


def coherence(s: Uses, g: Uses, batch: int, mixing: Uses | None = None, inputs: float | None = None,
              gamma: Uses | None = None) -> Coherence:
    """The coherence of the uses with input structure ``s`` and backward-signal structure ``g`` (``batch`` sequences).
    ``mixing``: the Gram matrix of the weight's Jacobian to the logits across uses, M = A^T A (the backward structure of an
    i.i.d. loss gradient: attention reads each value at many queries); None: ``g`` (an i.i.d. loss gradient).
    ``inputs``: the number n of the weight's dense input coordinates (None: a lookup, or the limit n -> infinity).
    ``gamma``: the covariance of the weight's backward signals delta_u = Sum_v J_vu^T l_v at the data's loss law
    (None: an i.i.d. loss, Gamma = M). Derivation: a step dW = -eta G, G = Sum_u delta_u x_u^T, changes the logits by
    dz_v = Sum_u J_vu dW x_u; its aligned part <l, dz> = -eta |G|^2 has mean ~ tr(S Gamma), its energy |dz|^2 =
    eta^2 Sum_uu' M_uu' x_u^T G^T G x_u' has mean ~ tr(M S Gamma S) (Gaussian factorisation of the inputs and signals, a
    Jacobian isotropic over features, J_vu^T J_vu' = M_uu' I); so the coherent energy over the aligned one is
    K tr(M S Gamma S) / tr(S Gamma)^2, invariant to the scale of M and Gamma (both carried at unit mean diagonal, as every
    `Uses`)."""
    model = s
    if inputs is not None:
        s = finite_width(s, inputs)
    t = s.seq
    k = batch * t
    m = g if mixing is None else mixing
    bs, bg, bm = Block.of(s, batch), Block.of(g, batch), Block.of(m, batch)
    effective, zeroed = _variance((bg @ bs).trace(), g, s, batch, "tr(Gamma S)")
    sm = bs @ bm
    yy, _ = _spread_terms(s, m, g, batch)
    tr_sm, zeroed_sm = _variance(sm.trace(), s, m, batch, "tr(S M)")
    rounded = zeroed or zeroed_sm
    tr_smsm = (sm @ sm).trace() + yy
    shared = float(k * tr_smsm / tr_sm ** 2) if tr_sm > 0 else 1.0
    mixed = float(tr_sm / k) if tr_sm > 0 else 1.0
    template = Template(sm, sm, tr_sm)
    if gamma is not None:
        bk = Block.of(gamma, batch)
        weights = bs @ bk
        tr_t, zeroed_t = _variance(weights.trace(), s, gamma, batch, "tr(S Gamma)")
        template = Template(weights, sm, tr_t)
        rounded = rounded or zeroed_t
        _, kernel_extra = _spread_terms(s, m, gamma, batch)
        # tr(S Gamma) = 0: the gradient has no aligned part against these inputs (e.g. sum-zero signals on a constant
        # input), so no coherent excess over it is defined: 1, as for tr(S M) = 0 above
        shared = float(k * ((bm @ bs @ bk @ bs).trace() + kernel_extra) / tr_t ** 2) if tr_t > 0 else 1.0
    return Coherence(float(effective), max(shared, 1.0), mixed, model, g, batch, template, gamma, rounded)


def project(matrix: np.ndarray, batch: int) -> Block:
    """The Block (I_B (x) E + 1 1^T (x) F) nearest to a K x K matrix over sequence-major uses: F the mean of its between-sequence
    T x T blocks, E + F the mean of its within-sequence ones (the model is exchangeable over sequences)."""
    t = matrix.shape[0] // batch
    blocks = matrix.reshape(batch, t, batch, t).transpose(0, 2, 1, 3)
    within = np.mean([blocks[b, b] for b in range(batch)], axis=0)
    across = (blocks.sum(axis=(0, 1)) - batch * within) / (batch * (batch - 1)) if batch > 1 else np.zeros((t, t))
    return Block(within - across, across, batch)


def cross_shared(a: Template, b: Template, uses: float) -> float:
    """K tr(A B'^T) / (tr A tr B) for two parameters' templates (A = S Gamma, B' = S' M'): the overlap of their coherent
    logit changes over the uses relative to their aligned parts (for one parameter it is `Coherence.shared` at the mean
    correlations); 1 where either decided trace is 0 (no aligned part, as `coherence`)."""
    bt = Block(b.sm.e.T, b.sm.f.T, b.sm.batch)
    return float(uses * (a.weights @ bt).trace() / (a.trace * b.trace)) if min(a.trace, b.trace) > 0 else 1.0


def draw(u: Uses, batch: int, rows: int, rng: np.random.Generator, spectrum: np.ndarray | None = None) -> np.ndarray:
    """A (rows x K) Gaussian matrix whose K columns (uses, sequence-major) have the correlation structure ``u``: every
    sequence shares one vector (weight across) and adds its own colouring of independent noise (the within-sequence
    correlation less the shared part, clipped to be positive semidefinite). ``spectrum`` (one entry per row, mean 1): the
    rows' variances, the eigenvalues of the feature covariance in its own basis (None: independent unit-variance rows).
    Correlated draws materialize all K uses: O(rows * K) memory, with no large-K independence fallback."""
    t = u.seq
    across = (u.across_matrix + u.across_matrix.T) / 2
    inner = u.within - across
    w, v = np.linalg.eigh((inner + inner.T) / 2)
    colour = v * np.sqrt(np.clip(w, 0.0, None))
    if np.all(across == across[0, 0]):      # one shared scalar per row (the draw stream of a constant between-sequence part)
        shared = rng.standard_normal((rows, 1)) * np.sqrt(max(float(across[0, 0]), 0.0))
    else:
        wa, va = np.linalg.eigh(across)
        shared = rng.standard_normal((rows, t)) @ (va * np.sqrt(np.clip(wa, 0.0, None))).T
    out = np.concatenate([shared + rng.standard_normal((rows, t)) @ colour.T for _ in range(batch)], axis=1)
    return out if spectrum is None else np.sqrt(spectrum)[:, None] * out
