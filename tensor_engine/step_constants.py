"""First-step limit coefficients composed through a graph: each parameter's first-order function-space step per unit lr.

Exponents say how a rule scales; this module computes the O(1) constants in front of them for the first optimizer step
from the init, by composing per-primitive and per-transform rules (never a fitted number).

* Forward: each op's init statistics (RMS, cross-position correlation: `Primitive.predict`; mean absolute value and the
  rest of its first-step rule: `Primitive.first_step`) from its inputs'.
* Backward: the mean square of every gradient from the loss (cross-entropy at the logits: `constants.cross_entropy_gradient_ms`)
  back through each op's `StepRule.backward`; gradients of a tensor read by several ops add in mean square (their
  paths are uncorrelated at init).
* Parameter: each parameter use reports the law of its summed gradient (`GradientLaw`: G_ij = k Sum_u delta_ui x_uj over K
  uses, Gaussian given the forward values), and its transform (`Transform.first_step`) the first-order gain
  <G, T(G)> and the step size ||T(G)||_F per unit lr. A parameter on a normalised sphere takes steps of length lr
  ||W||_F, so its gain is rescaled by ||W||_F / ||T(G)||_F.

The gain is the first-order loss decrease: by `first_step_descent` (area Pairing) the loss changes by -lr <G, T(G)> to
first order, so each group's loss-aligned function-space learning rate (`function_space`: ``aligned``) is its total gain over
the loss gradient's norm, and "equal function-space step per group" means gains set equal (`group_constants`).
The step's whole size (``rms``) and the quadratic model of the loss along it (``curvature``, ``greedy``) need more than the
gain: the logit change of the step summed over the K uses is the independent-Jacobian energy plus a part coherent across uses
through the Jacobian they share (claim `step_function_space_coherent`; `use_kernels`, `ParamStep.shared_factor`, and for
spectral transforms `ParamStep.coupling`). The constants read from the claims (area StepConstants, proved in Lean): the sign step's
sqrt(2/pi) (`step_gaussian_atoms`), the expected gains of Gaussian backward signals (`step_gain_gaussian`), Muon's p^5(1)
(`step_first_order_gain`), the chi mean of an input norm (`step_norm_mean`), the softmax backward second moment
(`softmax_backward_second_moment`), the rank-cap bracket of a Muon step (`muon_rank_cap`).

Assumptions (each says where a mismatch with a measurement could come from): (1) coordinates of forward tensors and of
backward signals are Gaussian with the predicted second moments (the width limit at init; `gp_limit`); (2) the backward
signal at a use is independent of its forward input (gradient independence); (3) the K uses of a weight have the correlation
structure the rules compute (`use_kernels.Uses`: inputs S, signals Gamma, Jacobian Gram M, within and across sequences; independent
beyond that); (4) attention scores are i.i.d. Gaussian across keys with the RMS the forward pass predicts; (5) steps that read more of the
gradient than its entries' moments (Muon's singular values, row, column and factored normalisations, Sinkhorn) read the
deterministic equivalents of its Gaussian law (`equivalents`), whose inputs and signals have flat covariance spectra unless a
probe measured them (`assumptions.SpectralProbe`), each with its stated error; exact for one use; Gaussian entries miss
non-Gaussian signals such as the readout's; (6) the damping eps is negligible against the gradient (Adam is its
sign at step 1); (7) the data's laws are `assumptions.DataLaw`:
by default uniform tokens and targets independent of the inputs, so the batch gradient has no population part (E dL/df = 0) and
everything predicted is the first step's fit of ITS OWN batch; a skewed unigram law of the targets gives every use the same logit
gradient, whose shared part sums coherently. The law is a structural input, not derivable from the graph.

Measured limits (findings 2026-10-04, T11): the gains are accurate (hidden, lookup and readout classes within 0-25% at widths
64-256 for Adam, SGD and Muon on an MLP and a GPT; the Muon hidden gain grows to +19-27% at width 256 with flat spectra, -4% with a
probe's); these observations are not the regression acceptance bands. Tests allow model error of 15% for Adam/Muon MLP
gains and 30% for SGD, plus three measured standard errors (other fixtures declare their own bands). The vector class
(norm gains and biases) is 0.5-0.94 of the measurement at widths 64-256; ``rms`` is a lower bound
except where the rules over- or under-state the cross-use structure: Adam hidden 0.59-0.87 of the measurement, vector 0.45-0.69,
Muon / HyperP hidden 0.39-0.61 (rising with width).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Callable, Mapping, Sequence

import numpy as np

from . import constants
from .assumptions import FIRST_STEP_COHERENCE_RATIOS, GAUSSIAN_BACKWARD_LAW, DataLaw, SpectralProbe, Stated
from . import init_law
from .newton_schulz import NEWTON_SCHULZ_EPS, NEWTON_SCHULZ_STEPS
from .param_geometry import is_lookup_input
from .use_kernels import (Block, Coherence, Uses, coherence, cross_shared, equicorrelated, indicator_uses,
                          mean_offdiagonal)
from .graph import POSITION_INDEX
from .claims import (STEP_FIRST_ORDER_GAIN, STEP_FUNCTION_SPACE_COHERENT, STEP_FUNCTION_SPACE_SIGN, STEP_GAIN_GAUSSIAN,
                     MUON_RANK_CAP, READOUT_COHERENCE, QUINTIC_DIVIDED_DIFFERENCE, STEP_GAUSSIAN_ATOMS,
                     STEP_NORM_MEAN)
from .equivalents import (HAAR_FRAMES, NORMALISED_MEAN_FIELD, SPECTRAL_EQUIVALENT, Profile, Separable, SingularLaw,
                          UseBasis, balanced, divergence, divergence_traces, factored, frame_action, frame_rows,
                          frame_signs, inverse_moment, inverse_moment_factor, inverse_power_limit, moment_exponent,
                          normalised_action, root_sum, row_normalised, sign_surrogate, singular_law, zeroed_rows)
from .errors import DerivationError

if TYPE_CHECKING:
    from .primitives.softmax import ScoreClasses, ScoreRows


def sign_mean() -> float:
    """E|Z| for a standard Gaussian, sqrt(2/pi): the sign step's constant (claim `step_gaussian_atoms`)."""
    return STEP_GAUSSIAN_ATOMS.value("sign_mean")


def chi_mean(k: float) -> float:
    """E||x|| / sigma for k i.i.d. N(0, sigma^2) coordinates: sqrt(2) Gamma((k + 1) / 2) / Gamma(k / 2), exactly (claim
    `step_norm_mean`, for integer k; a non-integer k is its analytic continuation, used for effective counts)."""
    if k == 1:
        return STEP_NORM_MEAN.value("sign_mean")
    return math.sqrt(2.0) * math.exp(math.lgamma((k + 1) / 2) - math.lgamma(k / 2))


@dataclass(frozen=True)
class Stat:
    """A tensor's statistics at init, over its entries and positions: RMS, cross-position correlation (as
    `Primitive.predict`: within one sequence; ``rho_across``: between two sequences, the shared-mean part only), mean
    absolute value and kurtosis. Array-valued fields take no part in equality or repr. A score gradient's
    ``score_rows`` is dropped by every rule that changes its entries, a pairwise gradient's ``key_uses`` by
    `mixed_gaussian`; a forward tensor's ``score_classes`` is set by `StepRule.classes` and passed on by
    `StepRule.inherit`."""
    rms: float
    rho: float = 0.0
    abs_mean: float | None = None
    kurt: float = 3.0           # E x^4 / (E x^2)^2: 3 for a Gaussian; a Gamma-matched energy needs it (`gamma_root`)
    rho_across: float | None = None     # correlation of two uses in different sequences (None: as ``rho``)
    # the full correlation structure of the uses when it is not equicorrelated (`use_kernels.Uses`); None: ``rho``, ``rho_across``
    uses: Uses | None = field(default=None, compare=False, repr=False)
    # backward signals only: the cumulative ratio of how a use-independent (shared) gradient and an independent one are
    # transmitted from the loss to this tensor, i.e. the correlation between two uses' Jacobians to the logits; and whether
    # the path from the logits passed through a random linear map (False: the tensor IS the logits up to additive terms)
    share: float = 1.0
    mixed: bool = False
    # backward signals only: Sum over the random linear maps between this tensor and the logits of 1 / (their fan-in), composed
    # as Wishart matrices (`logit_moment`): how far the Gram matrix of the Jacobian to the logits is from isotropic
    inv_width: float = 0.0
    # a parameter's gradient only: the Jacobian's Gram matrix across uses, the i.i.d.-law sweep's signal covariance (None:
    # ``uses``); intermediate gradients carry none, so merges and position maps need not combine it
    gram: Uses | None = field(default=None, compare=False, repr=False)
    # the eigenvalues of the second-moment matrix of its feature vectors, descending (`assumptions.SpectralProbe`); None: flat
    spectrum: object = field(default=None, compare=False, repr=False)
    # Number of positions represented by ``uses``. This is distinct from the loss/query length for tensors on a
    # cross-attention source axis.
    positions: int | None = None
    # The loss-weighted Jacobian kernel on this tensor's position axis.
    loss_kernel: Uses | None = field(default=None, compare=False, repr=False)
    # A score gradient's: the second moments of its rows (`softmax.ScoreRows`), which carry its query-axis ``uses``, ``gram``
    # and ``loss_kernel`` to the operands' gradients on the query and the source axis
    score_rows: ScoreRows | None = field(default=None, compare=False, repr=False)
    # a pairwise (query, key) tensor's gradient: its covariance on the source (key) axis, unit mean diagonal, merged like
    # ``uses`` (None: no key-axis covariance carried)
    key_uses: np.ndarray | None = field(default=None, compare=False, repr=False)
    # scores and the softmax weights read from them: their operands' position classes (`softmax.ScoreClasses`; None: one
    # law, independent keys, or dropped by an op that is not position-wise)
    score_classes: ScoreClasses | None = field(default=None, compare=False, repr=False)

    @property
    def abs(self) -> float:
        """E|x|: given, else that of a Gaussian of this RMS."""
        return sign_mean() * self.rms if self.abs_mean is None else self.abs_mean


def gaussian(ms: float) -> Stat:
    """The statistics of a Gaussian tensor of mean square ``ms`` (a sum over many independent terms)."""
    return Stat(math.sqrt(max(ms, 0.0)))


def sum_kurtosis(a: Stat, b: Stat) -> float:
    """The kurtosis of a sum of independent tensors (odd cross moments dropped: both read as symmetric): (m4_a + 6 ms_a ms_b +
    m4_b) / (ms_a + ms_b)^2."""
    ma, mb = a.rms ** 2, b.rms ** 2
    return (a.kurt * ma ** 2 + 6 * ma * mb + b.kurt * mb ** 2) / (ma + mb) ** 2 if ma + mb > 0 else 3.0


def scaled(stat: Stat, factor: float) -> Stat:
    """``stat`` times a constant factor: RMS and mean absolute value scale, the kurtosis and the correlations do not."""
    return replace(stat, rms=abs(factor) * stat.rms, abs_mean=abs(factor) * stat.abs)


def gaussian_read(sc: "StepContext", to, g: Stat) -> Stat:
    """``g``, a gradient formed for the tensor ``to``, read as a Gaussian law (a Gaussian's E|x| and kurtosis): stated
    where a trained parameter's gradient reads it (`StepContext.reads`)."""
    if sc.reads(to, g):
        sc.state(GAUSSIAN_BACKWARD_LAW)
    return replace(g, abs_mean=None, kurt=3.0)


def mixed_gaussian(sc: "StepContext", to, g: Stat, ms: float, fan_in: float | None = None,
                   orthogonal_rows: float | None = None) -> Stat:
    """The gradient formed for ``to`` as a sum over many independent terms (e.g. a random map's transpose): Gaussian of
    mean square ``ms`` (`gaussian_read`), the correlations of the uses kept (the same matrix acts on every use), and now a
    random Jacobian. ``fan_in``: the map's input size, which it adds to the Jacobian's anisotropy (`inv_width`, the
    recursion of claim `readout_coherence`); ``orthogonal_rows``: the map is an orthogonal init matrix with that fan-out
    (`haar_inv_width`), else Gaussian."""
    out = gaussian_read(sc, to, replace(g, rms=math.sqrt(max(ms, 0.0)), mixed=True, score_rows=None, key_uses=None))
    if fan_in is None:
        return out
    w = (wishart_inv_width(g.inv_width, fan_in) if orthogonal_rows is None
         else haar_inv_width(g.inv_width, fan_in, orthogonal_rows))
    return replace(out, inv_width=w)


def restrict_gradient(sc: "StepContext", g: Stat, f: Callable[[np.ndarray], np.ndarray], positions: int) -> Stat:
    """``g`` after a linear map ``f`` of its position axis onto ``positions`` positions (a slice or a scatter of the
    covariances), renormalised to unit mean variance, the loss kernel by the signals' factor. A gradient the map leaves no
    energy stays zero."""
    u = sc.uses_of(g)
    within, across = f(u.within), f(u.across_matrix)
    scale = float(np.diag(within).mean())
    if g.rms == 0 or scale <= 1e-12:
        return replace(g, rms=0.0, uses=None, loss_kernel=None, positions=positions, score_rows=None)
    part = Uses(within / scale, across / scale)
    kernel = Uses(f(g.loss_kernel.within) / scale, f(g.loss_kernel.across_matrix) / scale) if g.loss_kernel else None
    return replace(g, rms=g.rms * math.sqrt(scale), rho=part.mean, rho_across=part.across_mean, uses=part,
                   loss_kernel=kernel, positions=positions, score_rows=None)


def wishart_inv_width(w: float, fan_in: float) -> float:
    """The anisotropy after one more random map of fan-in n (claim `readout_coherence`): with the Gram matrix H of the Jacobian
    to V logits at normalised second moment V tr(H^2) / tr(H)^2 = 1 + (V + 1) w, a Gaussian map of fan-in n gives
    1 + (V + 1) w' with w' = w (1 + 1/n) + 1/n."""
    return READOUT_COHERENCE.formula(w, fan_in)


def haar_inv_width(w: float, fan_in: float, fan_out: float) -> float:
    """`wishart_inv_width` for an orthogonal init map (`init_law`) of fan-in n, fan-out p: unchanged for n >= p (W W^T
    is a multiple of the identity), else, from a Haar rank-n projection's second moments with b = n (p - n) / (p (p - 1)
    (p + 2)), w' = (p / n - p^3 b / n^2) w + (p - n) p / (n (p - 1) (p + 2)) (dropping a relative 2 / (p (V + 1)) of the
    added constant). The bare map's ratio of expectations, within `readout_coherence`'s approximations; not proved,
    checked by simulation and on the executed model (`tests/test_init_law.py`)."""
    n, p = fan_in, fan_out
    if n >= p:
        return w
    b = n * (p - n) / (p * (p - 1) * (p + 2))
    return (p / n - p ** 3 * b / n ** 2) * w + (p - n) * p / (n * (p - 1) * (p + 2))


def logit_moment(stat: Stat, classes: int) -> float:
    """The normalised second moment V tr(H^2) / tr(H)^2 of the Gram matrix H of a backward signal's Jacobian to the V logits
    (claim `readout_coherence`; 1 when the Jacobian is isotropic): the factor by which the part of a step's logit change that
    is coherent through that Jacobian exceeds its projection on the loss gradient."""
    return 1.0 + (classes + 1) * stat.inv_width


def product_stat(sc: "StepContext", to, g: Stat, x: Stat, count: float = 1.0) -> Stat:
    """The statistics of the gradient formed for ``to``, g times an independent factor x per entry (the gradient of
    the other factor of a product), summed over ``count`` entries: the correlation of the uses is the Hadamard product
    of g's and x's, a shared gradient stays shared in proportion to x's pair correlation, E|g x| = E|g| E|x|, the
    kurtosis the product of the kurtoses; a sum of several such terms is read Gaussian (`gaussian_read`, a random
    Jacobian). The loss kernel takes the same Hadamard factor."""
    ug, ux = sc.uses_of(g), sc.uses_of(x)

    def times_x(u: Uses | None) -> Uses | None:
        return None if u is None else Uses(u.within * ux.within, u.across_matrix * ux.across_matrix)
    uses = times_x(ug)
    out = replace(g, rms=g.rms * x.rms * math.sqrt(count), abs_mean=g.abs * x.abs, kurt=g.kurt * x.kurt,
                  rho=uses.mean, rho_across=uses.across_mean, uses=uses,
                  loss_kernel=times_x(g.loss_kernel), share=g.share * sc.pair_correlation(x), score_rows=None)
    return out if count == 1 else gaussian_read(sc, to, replace(out, mixed=True))


def _correlation(mixed: np.ndarray, parts: int) -> np.ndarray:
    """A convex combination of ``parts`` correlations clipped to [-1, 1]: only its rounding is absorbed (the total's
    and the partial sums' errors grow with the parts, the weights' and products' once each: below 3 parts eps)."""
    excess = float(np.max(np.abs(mixed), initial=0.0)) - 1.0
    if not excess <= 3 * parts * np.finfo(float).eps:     # also a NaN
        raise ValueError(f"mixed use correlation exceeds 1 by {excess:.3g}: an input correlation is not one")
    return np.clip(mixed, -1.0, 1.0)


def mix_uses(sc: "StepContext", parts: Sequence[tuple[Stat, float]]) -> Uses:
    """The uses of a sum of independent tensors: the energy-weighted mean of their correlations (and of the spread of
    the correlation, with squared weights)."""
    total = sum(e for _, e in parts)
    us = [(sc.uses_of(p), e / total) for p, e in parts]
    extents = {u.seq for u, _ in us}
    if len(extents) != 1:
        raise ValueError(f"cannot mix use correlations with different position extents {sorted(extents)}")
    extent = us[0][0].seq
    within = _correlation(sum(w * u.within for u, w in us), len(us))
    across = _correlation(sum(w * u.across_matrix for u, w in us), len(us))
    spread_w = sum(w * w * (u.spread_within if u.spread_within is not None else np.zeros((extent, extent)))
                   for u, w in us)
    return Uses(within, across, spread_w, sum(w * w * u.spread_across_matrix for u, w in us))


def gamma_root_var(k: float, nu: float) -> float:
    """E sqrt(Sum_{u <= k} w_u) for k i.i.d. positive unit-mean energies w of variance ``nu``: Gamma-matched (shape k / nu, scale
    nu), sqrt(nu) Gamma(shape + 1/2) / Gamma(shape); sqrt(k) for nu = 0, the chi mean (claim `step_norm_mean`) for
    nu = 2 (a squared standard Gaussian)."""
    if k <= 0:
        return 0.0
    if nu <= 1e-12:
        return math.sqrt(k)
    if abs(nu - 2.0) < 1e-12:
        return chi_mean(k)
    shape = k / nu
    return math.sqrt(nu) * math.exp(math.lgamma(shape + 0.5) - math.lgamma(shape))


def gamma_root(k: float, rms: float, kurt: float) -> float:
    """E sqrt(Sum_{u <= k} z_u^2) for k i.i.d. entries z of RMS ``rms`` and kurtosis ``kurt``: the energy's mean k ms and variance
    k (kurt - 1) ms^2 are matched by a Gamma law (shape k / (kurt - 1), scale (kurt - 1) ms), whose root mean is
    sqrt(scale) Gamma(shape + 1/2) / Gamma(shape). For a Gaussian (kurt 3) this IS the chi mean of claim `step_norm_mean`; a
    heavier-tailed entry (a gelu output: kurtosis 7) has a smaller root mean (measured: within 0.5% at k = 8, Gaussian 7% high)."""
    return rms * gamma_root_var(k, kurt - 1.0)


@dataclass(frozen=True)
class Column:
    """``count`` input columns of a weight with the same law of their energy X = Sum_u x_uj^2 over the K uses:
    its mean ``energy`` E X, the mean of its square root ``root`` E sqrt(X), and the fraction ``active`` of them that are
    not identically zero (a one-hot input's column that no position selects has X = 0)."""
    count: float
    energy: float
    root: float
    active: float = 1.0


def dense_columns(n: int, uses: float, x: Stat) -> tuple[Column, ...]:
    """The columns of a dense input (n entries of RMS x.rms, each used at ``uses`` positions): E X = K ms, and E sqrt(X) = E|x| for
    one use, the Gamma-matched root mean for K >= 2 (`gamma_root`; the chi mean of claim `step_norm_mean` for a Gaussian)."""
    root = x.abs if uses == 1 else gamma_root(uses, x.rms, x.kurt)
    return (Column(n, uses * x.rms ** 2, root),)


def sum_root(c: int, delta: Stat, corr: float = 0.0) -> float:
    """E|Sum of c i.i.d. entries of the backward signal delta| / (sqrt(2/pi) sigma): the column root of a lookup's column that
    c positions select (its input is the constant 1, so the gradient entry is a plain sum of c signals): 0 for none; the
    exact mean absolute value for one (claim `step_first_order_gain`); sqrt(c) for several, with the first Edgeworth
    correction for the signals' kurtosis, 1 - (kurtosis - 3) / (24 c) (a sum of c i.i.d. symmetric terms), clipped to [1/2, 3/2];
    signals with pair correlation ``corr`` (a skewed target law, attention's mixing) have the variance of the sum scaled by
    1 + (c - 1) corr."""
    if c == 0:
        return 0.0
    if c == 1:
        return delta.abs / (sign_mean() * delta.rms)
    return (math.sqrt(c * max(1.0 + (c - 1) * corr, 0.0)) * min(1.5, max(0.5, 1.0 - (delta.kurt - 3.0) / (24.0 * c))))


def lookup_columns(counts: Sequence[float], delta: Stat, corr: float = 0.0) -> tuple[Column, ...]:
    """The columns of a one-hot input: column j has energy equal to the number of positions that select it (times 1 + (c - 1)
    ``corr`` for backward signals correlated across uses)."""
    counts = np.asarray(counts, dtype=float)
    return tuple(Column(1, float(c) * (1.0 + (c - 1) * corr), sum_root(int(round(c)), delta, corr), 1.0 if c > 0 else 0.0)
                 for c in counts)


def _binomial_column(n: float, k: int, p: float, delta: Stat, corr: float = 0.0) -> Column:
    pmf = np.exp(_log_binom_pmf(k, p))
    root = float(sum(pmf[c] * sum_root(c, delta, corr) for c in range(k + 1)))
    return Column(n, k * p + corr * k * (k - 1) * p * p, root, 1.0 - float(pmf[0]))


def uniform_token_columns(n: int, uses: float, delta: Stat, corr: float = 0.0) -> tuple[Column, ...]:
    """The columns of one-hot inputs drawn uniformly over n values at ``uses`` positions: the count of a column is
    Binomial(K, 1/n), E X = K / n, and the root is the expectation of `sum_root` over the binomial."""
    return (_binomial_column(n, int(round(uses)), 1.0 / n, delta, corr),)


def token_columns(probs: Sequence[float], uses: float, delta: Stat, corr: float = 0.0) -> tuple[Column, ...]:
    """The columns of one-hot inputs drawn with unigram probabilities ``probs`` at ``uses`` positions: column j's count is
    Binomial(K, p_j)."""
    k = int(round(uses))
    return tuple(_binomial_column(1, k, float(p), delta, corr) for p in probs)


def _log_binom_pmf(k: int, p: float) -> np.ndarray:
    c = np.arange(k + 1)
    if p <= 0:
        out = np.full(k + 1, -np.inf)
        out[0] = 0.0
        return out
    if p >= 1:
        out = np.full(k + 1, -np.inf)
        out[k] = 0.0
        return out
    lgam = np.array([math.lgamma(i + 1) for i in range(k + 1)])
    return lgam[k] - lgam[c] - lgam[k - c] + c * math.log(p) + (k - c) * math.log1p(-p)


@dataclass(frozen=True)
class GradientLaw:
    """The summed gradient of a stored parameter at step 1: G_ij = k Sum_u delta_ui x_uj over the K uses u (positions),
    Gaussian given the forward values with variance k^2 sigma^2 X_j per entry (`step_gain_gaussian`).

    ``rows``: m outputs of the matrix (or the coordinates of a vector parameter); ``columns``: the inputs' energies
    (`Column`; a vector parameter has one column holding its own coordinate's energy); ``multiplier``: k, the fused
    factor times the forward multiplier; ``delta``: the backward signal's statistics per use at the outputs; ``uses``: K;
    ``matrix``: whether the transform sees a rows x cols matrix (False: an elementwise vector parameter); ``x``: the
    input's statistics when it is a dense random tensor (None: a one-hot lookup or a constant); ``stored_std``: the stored
    weight's init entry std (a normalised sphere's radius is ||W||_F = stored_std sqrt(numel))."""
    rows: int
    columns: tuple[Column, ...]
    multiplier: float
    delta: Stat
    uses: float
    matrix: bool = True
    x: Stat | None = None
    stored_std: float = 0.0
    dense: bool = True
    corr: float = 0.0                       # the average correlation of the input over two distinct uses (`StepContext.pair_correlation`)
    coherence: Coherence | None = None      # what the uses' correlations (input and signals) do to the step (`use_kernels`)
    # the population gradient E_y G of every entry (the gradient of the expected loss, `population_gradient`), where it has a
    # sign shared by all entries, and the spread of that mean over the init (a part proportional to the entry's own init
    # value); 0: none modelled
    mean: float = 0.0
    mean_sd: float = 0.0
    # the step context a first step read on a deterministic equivalent states its assumption in (`equivalents`; None: none)
    context: StepContext | None = field(default=None, compare=False, repr=False)

    @property
    def effective_uses(self) -> float:
        """The number of independent uses of equal strength with the gradient's variance: ``uses`` for uncorrelated uses,
        sum(Gamma o S) (`use_kernels.Coherence`) for correlated ones, times the parameter's copies per use (a scalar gain or
        weight is summed over every entry of its op's output too, independent terms)."""
        c = self.coherence
        if c is None:
            return self.uses
        copies = self.uses / (c.batch * c.signals.seq) if c.batch and c.signals is not None else 1.0
        return c.effective_uses * copies

    @property
    def delta_ms(self) -> float:
        return self.delta.rms ** 2

    @property
    def cols(self) -> float:
        return sum(c.count for c in self.columns)

    @property
    def numel(self) -> float:
        return self.rows * self.cols

    @property
    def radius(self) -> float:
        """||W||_F of the stored parameter at init."""
        return self.stored_std * math.sqrt(self.numel)

    def grad_l1(self) -> float:
        """E ||G||_1 = the sign step's expected gain (`expected_l1`)."""
        return expected_l1(self)

    def grad_f2(self) -> float:
        """E ||G||_F^2 = SGD's expected gain (`expected_f2`)."""
        return expected_f2(self)

    def active_cols(self) -> float:
        """The number of input columns that are not identically zero."""
        return sum(c.count * c.active for c in self.columns)

    def nonzero(self) -> float:
        """The number of entries of G that are not identically zero (columns with no use have none; a gradient whose uses cancel
        exactly, a bias on the keys of a softmax, is zero: `use_kernels.coherence` makes that structural zero exact)."""
        if self.x is not None and self.uses > 0 and self.effective_uses == 0:
            return 0.0
        return self.rows * self.active_cols()


def sign_function_space(rows: float, sigma: float, ell: Sequence[float], v: int) -> tuple[float, float]:
    """The mean and second moment of a sign step's change of logit ``v`` per unit of the step's input factor (claim
    `step_function_space_sign`): Jacobian entries i.i.d. N(0, sigma^2) from ``rows`` outputs to the logits, loss gradient ``ell``:
    E D_v = m sqrt(2/pi) sigma l_v / |l| and E D_v^2 = m (m - 1) (2/pi) sigma^2 l_v^2 / |l|^2 + m sigma^2."""
    c = STEP_FUNCTION_SPACE_SIGN.value("sign_mean")
    norm_sq = sum(x * x for x in ell)
    mean = rows * c * sigma * ell[v] / math.sqrt(norm_sq)
    return mean, rows * (rows - 1) * c ** 2 * sigma ** 2 * ell[v] ** 2 / norm_sq + rows * sigma ** 2


def population_gradient(sc: "StepContext", g: Stat, energy_derivative: float, multiplier: float) -> float:
    """The mean over the targets of a parameter entry's gradient at init: the loss gradient's mean is p - pi, not 0
    (`_loss_stat`), and with the logits' dependence on the op's output y through a Jacobian J (entries of mean square
    sigma_J^2 per unit loss gradient, J^T J ~ V sigma_J^2 on the outputs) and the softmax linearised at its uniform point, the
    mean of y's backward signal is sigma_J^2 y / R (R: `StepContext.loss_rows`): the gradient of the expected loss is that
    of (sigma_J^2 / 2R) Sum_u |y_u|^2.
    ``energy_derivative``: d Sum_u |y_u|^2 / d theta_entry / 2 at init (an op's own rule: for a lerp's weight, the skip path's
    energy, -K ms(a) per output coordinate it scales); ``multiplier``: the parameter's forward multiplier."""
    sigma2 = g.rms ** 2 * sc.loss_rows ** 2 / sc.loss_energy if sc.loss_energy else 0.0
    return multiplier * sigma2 * energy_derivative / sc.loss_rows


def folded_mean(mean: float, sd: float) -> float:
    """E |mean + N(0, sd^2)|."""
    if sd <= 0:
        return abs(mean)
    z = mean / sd
    return sd * math.sqrt(2 / math.pi) * math.exp(-z * z / 2) + mean * math.erf(z / math.sqrt(2))


def expected_l1(law: GradientLaw) -> float:
    """E ||G||_1. One use: G_ij = k delta_i x_j and E|G_ij| = |k| E|delta| E|x_j| (independent factors; claim
    `step_first_order_gain`: <G, sign G> = |k| ||delta||_1 ||x||_1). K >= 2 uses of a random input: the entries are
    Gaussian scale mixtures given the energies, E|G_ij| = sqrt(2/pi) sqrt(ms_delta ms_x) E sqrt(Sum_u w_u) with w_u the unit-mean
    energy of use u (delta = s g with g Gaussian: w = s^2 x^2 / (ms_delta ms_x), variance kurt_delta kurt_x / 3 - 1),
    whose Gamma-matched root mean (`gamma_root_var`) is the chi mean of claim `step_norm_mean` for Gaussian delta and x
    and sqrt(K) for a constant input; a lookup's inputs are the given counts and the roots carry the signals' law
    (`sum_root`; claim `step_gain_gaussian`)."""
    if law.mean or law.mean_sd:
        entries = law.numel
        noise = math.sqrt(_noise_f2(law) / entries + law.mean_sd ** 2) if entries else 0.0
        return entries * folded_mean(law.mean, noise)
    k, d, x = abs(law.multiplier), law.delta, law.x
    c = STEP_GAIN_GAUSSIAN.value("sign_mean")
    columns = sum(col.count * col.root for col in law.columns)
    if x is None:
        return law.rows * k * c * d.rms * columns
    if law.uses == 1:
        return law.rows * k * d.abs * columns
    nu = max(d.kurt * x.kurt / 3.0 - 1.0, 0.0)
    return law.rows * law.cols * k * c * d.rms * x.rms * gamma_root_var(law.effective_uses, nu)


def expected_f2(law: GradientLaw) -> float:
    """E ||G||_F^2 = m k^2 sigma^2 Sum_j E X_j (claim `step_gain_gaussian`, part 4: uncorrelated uses; the constant 1 of
    this second moment has nothing to read), times sum(Gamma o S) / K for correlated uses (a lookup's columns carry it), plus
    the population gradient's square (`GradientLaw.mean`)."""
    return _noise_f2(law) + law.numel * (law.mean ** 2 + law.mean_sd ** 2)


def _noise_f2(law: GradientLaw) -> float:
    factor = 1.0 if law.x is None or law.uses == 0 else law.effective_uses / law.uses
    return factor * law.rows * law.multiplier ** 2 * law.delta_ms * sum(c.count * c.energy for c in law.columns)


def shared_factor(coh: Coherence | None, share: float) -> float:
    """The coherent function-space energy of a step over its aligned energy, 1 + share^2 (R - 1) with R = `Coherence.shared`
    (claim `step_function_space_coherent`); 1 without correlated uses."""
    return 1.0 if coh is None else STEP_FUNCTION_SPACE_COHERENT.formula(coh.shared, share)


@dataclass(frozen=True)
class StepResponse:
    """A transform's first step on a gradient law, per unit lr: ``gain`` = E <G, T(G)> (the first-order loss decrease)
    and ``fro`` = ||T(G)||_F (None: not derived, read through `size`)."""
    gain: float
    fro: float | None
    # a spectral step: the bracket of the coherence ratio R of its uses weighted by the map's partial divergence
    # (`stein_shared`; None: the law's own, `use_kernels.Coherence.shared`, which an entrywise step has)
    shared: tuple[float, float] | None = None
    template: object = field(default=None, compare=False, repr=False)   # its S_D M (`use_kernels.Coherence.template`)
    sm: object = field(default=None, compare=False, repr=False)         # its S_D M
    refused: str = ""           # why its coherence ratio is not derived (read by `ParamStep`; gain and size stand)

    @property
    def size(self) -> float:
        if self.fro is None:
            raise DerivationError("first-step size ||T(G)||_F: not derived for this transform and law")
        return self.fro

    def scaled(self, factor: float) -> "StepResponse":
        """Times a non-negative ``factor``: its coherence ratio, templates and refusal are scale-free and kept."""
        return replace(self, gain=factor * self.gain, fro=None if self.fro is None else factor * self.fro)


@dataclass(frozen=True)
class StepRule:
    """What one op contributes to the first step's coefficients, from its inputs' statistics (`Primitive.first_step`).

    ``abs_mean`` and ``kurt``: E|y| and the kurtosis of its output where they are not a Gaussian's of the predicted RMS.
    ``backward``: the statistics of its output's gradient -> those of each input's gradient. ``gradient``: the same -> the
    law of its parameter's summed gradient (None for an op without a parameter)."""
    backward: Callable[[Stat], Sequence[Stat]]
    abs_mean: float | None = None
    gradient: Callable[[Stat], GradientLaw] | None = None
    kurt: float = 3.0
    uses: Uses | None = None            # its output's correlations across uses (setting rho, rho_across), if not its input's
    inherit: bool = False               # its output's uses and score classes are its first input's (a position-wise map)
    positions: int | None = None        # output position extent when it is not the first input's
    rms: float | None = None            # output RMS where it depends on concrete position extents
    classes: ScoreClasses | None = None     # its output's score classes, if not its first input's


@dataclass
class StepContext:
    """What a first-step rule needs besides statistics: the model's context (sizes, factors, multipliers, init scales at
    the shape, `seq_len`, `notes`), the batch and the positions each op is used at, and the data's token counts."""
    ctx: object                                         # torch_ops.Context
    batch: int
    seq_len: int
    tracked: frozenset[str]                             # tensors a trained gradient reads (`onset.gradient_tracked`)
    coherent: frozenset[str] = frozenset()              # sums read coherent at init (`GraphModel.init_coherent`)
    bounded: Mapping[str, Stated] = field(default_factory=dict)  # of those, sums over copies not identical: a bound
    token_probs: Sequence[float] | None = None          # unigram probabilities of a one-hot token input (None: uniform)
    loss_energy: float = 0.0                            # E |p - onehot|^2 of one use (`_loss_stat`'s energy)
    loss_rows: int = 1                                  # the loss's rows, batch x its positions: the mean loss's divisor
    stated: dict = field(default_factory=dict)          # the assumptions the rules applied (`state`), in order

    def state(self, assumption: Stated) -> None:
        """Record an assumption a rule applied (reported by `StepConstants.stated`)."""
        self.stated[assumption] = None

    def reads(self, to, g: Stat) -> bool:
        """Whether a trained parameter's gradient reads ``g``, a nonzero gradient formed for the tensor ``to``."""
        return g.rms > 0 and to.name in self.tracked

    def extent(self, x: Stat) -> int:
        """A tensor's position extent: its own, else the sequence length."""
        return self.seq_len if x.positions is None else x.positions

    def uses(self, op, x: Stat | None = None) -> float:
        """K: the independent uses of an op's parameter per step, batch x positions (every activation has a position axis)."""
        return float(self.batch * (self.seq_len if x is None else self.extent(x)))

    def uses_of(self, x: Stat, positions: int | None = None) -> Uses:
        """The correlation structure of a tensor's uses: its own, or equicorrelated from its ``rho`` / ``rho_across``."""
        positions = self.extent(x) if positions is None else positions
        if x.uses is not None:
            if x.uses.within.shape != (positions, positions):
                raise ValueError(f"use correlation has shape {x.uses.within.shape}; expected "
                                 f"({positions}, {positions}) for this position axis")
            return x.uses
        across = x.rho if x.rho_across is None else x.rho_across
        return Uses(equicorrelated(positions, x.rho), across)

    def pair_correlation(self, x: Stat) -> float:
        """The average correlation of a tensor's values over two distinct uses of the batch: within one sequence for the fraction
        (T - 1) / (K - 1) of the pairs, the between-sequence part for the rest."""
        u = self.uses_of(x)
        k = self.batch * u.seq
        if k <= 1:
            return 0.0
        within = (u.seq - 1) / (k - 1)
        return within * u.mean + (1 - within) * u.across_mean

    def coherence(self, op, x: Stat, g: Stat, inputs: float | None = None) -> Coherence:
        """The coherence of the uses of a weight with input ``x`` (``inputs`` dense coordinates; None: a one-hot lookup or a
        constant) and backward signals ``g`` (`use_kernels.coherence`)."""
        ux, ug = self.uses_of(x), self.uses_of(g)
        if ux.seq != ug.seq:
            raise ValueError(f"parameter input has {ux.seq} positions but its gradient has {ug.seq}")
        if g.loss_kernel is None:       # the loss seeds one; every backward rule carries or transports it
            from .primitives.base import UnsupportedFirstStepError
            raise UnsupportedFirstStepError(op.kind, op, "its gradient carries no loss kernel to its position axis")
        return coherence(ux, ug, self.batch, g.gram, inputs, gamma=g.loss_kernel)

    def constant_uses(self, positions: int | None = None) -> Uses:
        """The uses of the constant 1 (a bias's input): fully correlated."""
        positions = self.seq_len if positions is None else positions
        return Uses(np.ones((positions, positions)), 1.0)

    def lookup_columns(self, tensor, uses: float, delta: Stat) -> tuple[Column, ...]:
        """The columns of a one-hot input tensor read by a lookup (`GradientLaw`): its encoding gives which index each position
        selects (tokens: i.i.d. over the unigram law, uniform by default; the position index: each of the first
        ``seq_len`` indices once per sequence)."""
        n = self.ctx.numel(tensor.dims)
        u = self.uses_of(delta)
        if tensor.encoding == POSITION_INDEX:     # the batch's signals at one position come from different sequences
            positions = _input_positions(tensor, self)
            if u.seq != positions:
                raise ValueError(f"{tensor.name}: position-index input has {positions} positions but its gradient has {u.seq}")
            used = min(positions, n)
            across = float(np.diag(u.across_matrix).mean())
            energy = self.batch * (1.0 + (self.batch - 1) * across)
            return (Column(used, energy, sum_root(self.batch, delta, across)), Column(n - used, 0.0, 0.0, 0.0))
        corr = self.pair_correlation(delta)         # the signals of two random uses
        if self.token_probs is not None:
            if len(self.token_probs) != n:
                raise ValueError(f"token_probs has {len(self.token_probs)} entries for an input of size {n}")
            return token_columns(self.token_probs, uses, delta, corr)
        return uniform_token_columns(n, uses, delta, corr)


# ----- the transforms' first steps ------------------------------------------------------------------------------------

def ns_iterate(steps: int, t: float) -> float:
    """p^steps(t): Muon's executed quintic (the coefficients of claim `step_first_order_gain`) applied ``steps`` times."""
    a, b, c = (float(STEP_FIRST_ORDER_GAIN.value(name)) for name in ("ns_a", "ns_b", "ns_c"))
    for _ in range(steps):
        t = a * t + b * t ** 3 + c * t ** 5
    return t


def ns_derivative(steps: int, t: float) -> float:
    """d p^steps(t) / dt for Muon's executed quintic (chain rule through the iterates)."""
    a, b, c = (float(STEP_FIRST_ORDER_GAIN.value(name)) for name in ("ns_a", "ns_b", "ns_c"))
    d = 1.0
    for _ in range(steps):
        d *= a + 3 * b * t ** 2 + 5 * c * t ** 4
        t = a * t + b * t ** 3 + c * t ** 5
    return d


def ns_divided_difference(steps: int, s: float, t: float) -> float:
    """The claim's composed divided difference for Muon's executed quintic."""
    from .newton_schulz import NEWTON_SCHULZ

    return QUINTIC_DIVIDED_DIFFERENCE.formula(*NEWTON_SCHULZ, steps, s, t)


def _spectrum(stat: Stat | None, n: int) -> np.ndarray:
    """The relative eigenvalues (mean 1) of the covariance of ``stat``'s ``n`` feature coordinates: the probe's measured
    spectrum when it has one for this many features, else flat (independent coordinates)."""
    s = None if stat is None else stat.spectrum
    if s is None or len(s) != n:
        return np.ones(n)
    s = np.clip(np.asarray(s, dtype=float), 0.0, None)
    return s / s.mean() if s.mean() > 0 else np.ones(n)


STEIN_BRACKET = Stated(
    "stein ratio bracket",
    "the coherence ratio of a spectral step's uses targets the ratio of expectations K E tr(H^2) / (E tr H)^2, H = "
    "M^1/2 X^T D X M^1/2, where it is finite (refused where it is not, `stein_refusal`), for a flat row profile, where "
    "the divergence D integrated equals D_R = E[F^T G | X] A^+, the one whose trace against Gamma is the gain (P124 (3); "
    "refused for a non-flat one), and is reported as a bracket (`stein_shared`): below, the mean-only K tr((E H)^2) / "
    "(tr E H)^2 on the deterministic equivalent of E X^T D X (a lower bound by Jensen for a symmetric D, a spectral "
    "map's; measured 10% short at K / cols = 1/4, 31-36% at K ~ cols, 40-60% above), widened by ((1 - e) / (1 + e))^2 "
    "for the equivalent's stated rate e on E H, and at least 1; above, the independent-input Wick value with X "
    "independent of D (P121 (45); a heuristic, not a bound: 1.2-4.4x above the target, 5-35% below it at 2-4 rows), at "
    "most its positive-semidefinite cap. The fluctuation E tr((H - E H)^2) between them is not derived: it splits "
    "between the inputs' and the signals' parts (V_X / V 0.32-0.80), and neither P123's nor P124's proved pieces close "
    "it (the V_Delta bound 1.2-36x loose here, the two-sided one vacuous, the polynomial route needing degree >= 450). "
    "rms reads the lower side; greedy the side giving the smaller lr; cross-parameter overlaps read the mean templates "
    "(no bound direction).")


def _state(law: GradientLaw, stated: Stated) -> None:
    if law.context is not None:
        law.context.state(stated)


def _no_mean(law: GradientLaw, what: str) -> None:
    if law.mean or law.mean_sd:
        raise DerivationError(f"{what} of a matrix gradient with a population mean: not derived")


def separable(law: GradientLaw) -> tuple[Separable, UseBasis | None]:
    """The law's noise as `equivalents.Separable` (G = gamma R^1/2 Z1 Sigma^1/2 Z2^T C^1/2, gamma^2 E ||G||_F^2 over
    `Separable.energy`) and its uses' basis: the probe's spectra of Delta and x (flat without one) as the row and column
    profiles; correlated uses (`use_kernels.Coherence`: Gamma the signals', S the inputs') through
    `equivalents.UseBasis`, independent ones as K unit values (None basis); a lookup's active columns with their energies
    and its inactive ones zero."""
    rows = Profile.of(_spectrum(law.delta, law.rows))
    k = int(round(law.uses))
    if law.x is None:
        active = [np.full(int(round(c.count * c.active)), c.energy / c.active) for c in law.columns if c.active]
        values = np.concatenate(active) if active else np.zeros(0)
        cols = np.concatenate([values, np.zeros(int(round(law.cols)) - values.size)])
        return Separable(rows, Profile.of(cols), None), None
    cols = Profile.of(_spectrum(law.x, int(round(law.cols))))
    coh = law.coherence
    if coh is not None and coh.inputs is not None and coh.batch * coh.inputs.seq == k:
        g, s = Block.of(coh.signals, coh.batch), Block.of(coh.inputs, coh.batch)
        basis = UseBasis.of((g.e, g.f), (s.e, s.f), coh.batch)
        return Separable(rows, cols, basis.profile, basis.inputs), basis
    return Separable(rows, cols, Profile(np.ones(1), np.full(1, float(k))), np.full(1, float(k))), None


def _scale(law: GradientLaw, sep: Separable) -> float:
    """gamma: the noise's scale over `Separable`'s unit one."""
    return math.sqrt(_noise_f2(law) / sep.energy) if sep.energy > 0 else 0.0


def gradient_spectrum(law: GradientLaw) -> SingularLaw:
    """The deterministic equivalent of the summed gradient's squared singular values over E ||G||_F^2
    (`equivalents.singular_law` of `separable`), a quadrature whose weights sum to its rank; exact for rank one or none
    (one normalised singular value 1), else stated (`SPECTRAL_EQUIVALENT`). A spectral transform's first step is a
    function of it."""
    _no_mean(law, "a spectral step")
    spectrum = singular_law(separable(law)[0])
    if spectrum.weights.sum() > 1:
        _state(law, SPECTRAL_EQUIVALENT)
    return spectrum


# the Stein ratio of expectations' finiteness (P123 (2.6)-(2.7), its referee's power-map rule), each a named rule: a map
# with r D bounded (Newton-Schulz) needs rank R x rank(Gamma^1/2 S^1/2) above STEIN_BOUNDED_RANK; s -> s^p needs 2 (1 - p)
# below P121 (22)'s exponent nu (its (m - r) s^(p - 1) terms; derived and measured for p <= 0, extended to p < 1 by the
# same divergence of s^(p - 1)). A conditionally square law (active rows = min(cols, uses)) has nu = 1; its stated reason
# is the polar factor's jump 2 v v^T delta(s_min) at p = 0, the a.e. divergence's non-integrable p s_min^(p - 1) at p < 0
# (P124 (30)-(31))
STEIN_BOUNDED_RANK = 2


def stein_refusal(sep: Separable, power: float | None) -> str:
    """Why the Stein ratio of expectations is not finite on this law (the named rules above), or ""."""
    rows, cols, uses = sep.rows.positive, sep.cols.positive, sep.uses.positive
    if power is None:
        if rows * uses <= STEIN_BOUNDED_RANK:
            return (f"Stein ratio: rank R x rank(Gamma^1/2 S^1/2) = {rows * uses:g} <= {STEIN_BOUNDED_RANK}, where its "
                    "ratio of expectations is infinite (P123 (2.6)-(2.7))")
        return ""
    if power >= 1:
        return ""
    dims = sorted([rows, cols, uses])
    nu = moment_exponent(dims[0], dims[1:])
    if 2 * (1 - power) < nu:
        return ""
    reason = ""
    if rows == min(cols, uses):
        reason = (" (conditionally square: the polar factor's jump 2 v v^T delta(s_min))" if power == 0 else
                  " (conditionally square: the a.e. divergence's p s_min^(p - 1) is not integrable, the Stein mean its "
                  "finite part)" if power < 0 else "")
    return (f"Stein ratio: s -> s^{power:g} with 2 (1 - p) = {2 * (1 - power):g} >= nu = {nu:g}, where its ratio of "
            f"expectations is infinite{reason}")


def _within_range(m: Block, gamma: Block) -> bool:
    """Whether M is zero on Gamma's null space (M <= c Gamma), on each of the block form's two parts."""
    for mp, gp in ((m.e, gamma.e), (m.e + m.batch * m.f, gamma.e + gamma.batch * gamma.f)):
        w, v = np.linalg.eigh((gp + gp.T) / 2)
        null = v[:, w <= 1e-9 * max(w.max(), 0.0)]
        if null.size and np.abs(null.T @ ((mp + mp.T) / 2) @ null).max() > 1e-9 * max(np.abs(mp).max(), 1e-300):
            return False
    return True


def stein_shared(law: GradientLaw, spectrum: SingularLaw, f: Callable, df: Callable, divided: Callable,
                 normalised: bool, power: float | None) -> dict:
    """The coherence ratio R = K E tr(H^2) / (E tr H)^2, H = M^1/2 S_D M^1/2, of a spectral step's uses (as
    `use_kernels.Coherence.shared`, with the inputs' Gram matrix S replaced by S_D = X^T D X, D the map's partial
    divergence): by Stein's lemma the mean of the step's output at use q given the loss gradient is Sum_u (x_q^T D x_u)
    times the Jacobian of use u applied to its loss gradient, so the uses' coherent change of the logits weights each
    pair by x_q^T D x_u instead of the entrywise steps' x_q . x_u. An orthogonalising map has a small divergence along the
    gradient's strong singular directions (D ~ f / s there), so a direction all uses share is suppressed. Returned as
    `StepResponse` fields: ``shared`` the bracket of `STEIN_BRACKET` (mean-only on E S_D's equivalent S^1/2 Q diag(g)
    Q^T S^1/2, `equivalents.divergence`; the independent-input value R_S + K rho_A (1 + R_S / K), R_S = K tr((S M)^2) /
    tr(S M)^2 and rho_A = tr(D C D C) / tr(D C)^2 <= tr(D^2 C^2) / tr(D C)^2, `equivalents.divergence_traces`), and the
    mean template S_D M in the uses' block form, for the overlap with other parameters' coherent changes; ``refused``
    where the ratio is infinite (`stein_refusal`; ``power`` the map's s^p, None for a map with r D bounded) or its
    equivalent's trace is not positive. Nothing where the uses are not correlated (the law's own R applies)."""
    coh = law.coherence
    sep, basis = separable(law)
    if basis is None or coh is None or spectrum.weights.sum() == 0:
        return {}
    refused = stein_refusal(sep, power)
    if refused:
        return dict(refused=refused)
    if sep.rows.values[sep.rows.values > 0].size > 1:
        # the coherent change pairs with the signals through D_R = E[F^T G | X] A^+ (P124 (3)), whose trace against Gamma
        # is the gain; the unweighted D integrated here equals it for a flat row profile only (-12% to -14% at a
        # half-trace row spike)
        return dict(refused="Stein ratio: a non-flat row profile, where the coherent change reads D_R = E[F^T G | X] "
                            "A^+ (P124 (3)), not the unweighted divergence: not derived")
    gram = Block.of(law.delta.gram if law.delta.gram is not None else coh.signals, coh.batch)
    if not _within_range(gram, Block.of(coh.signals, coh.batch)):
        return dict(refused="Stein ratio: the Jacobian Gram M weights uses outside the signals' range (range(X M^1/2) "
                            "not in range(X Gamma X^T)), where the reachable divergence does not hold (P124 (4)-(7))")
    sd = Block(*basis.weighted(divergence(spectrum, f, df, divided, normalised)), coh.batch)
    sm = sd @ gram
    tr = sm.trace()
    trace_dc, trace_d2c2 = divergence_traces(spectrum, f, df, divided, normalised)
    if tr <= 0 or trace_dc <= 0:
        # the mean is >= 0 for isotropic rows (P123 (3.3)) and no anisotropic counterexample is known: the equivalent's error
        return dict(refused="Stein ratio: the equivalent's divergence-weighted trace is not positive (its error: the "
                            "mean is not negative for isotropic rows, P123 (3.3))")
    _state(law, STEIN_BRACKET)
    k = law.uses
    s_m = Block.of(coh.inputs, coh.batch) @ gram
    own = k * (s_m @ s_m).trace() / s_m.trace() ** 2
    # the mean-only value widened by the equivalent's rate e on E H (numerator down by (1 - e)^2, denominator up by
    # (1 + e)^2), and at least 1 (K tr H^2 >= (tr H)^2 for a symmetric H, so for the ratio of expectations)
    e = spectrum.law.rate
    lower = max(float(k * (sm @ sm).trace() / tr ** 2) * ((1 - e) / (1 + e)) ** 2, 1.0) if e < 1 else 1.0
    upper = float(own + k * trace_d2c2 / trace_dc ** 2 * (1 + own / k))
    # the signals' data-law covariance Gamma is not applied here (unlike `use_kernels.coherence`): the divergence weights
    # x_q^T D x_u of an orthogonalising map are not positive (D is small, even negative, along the shared directions Gamma
    # would weight), and the gain they would normalise is the spectrum's, not tr(S_D Gamma)
    return dict(shared=(lower, upper), template=sm, sm=sm)


def muon_spectrum_response(law: GradientLaw, steps: int = 5) -> StepResponse:
    """Muon's first step on a gradient of K uses: the normalised singular values t_j = s_j / ||G||_F (`gradient_spectrum`) go
    through the executed quintic, so <G, NS(G)> = ||G||_F Sum_j t_j p^steps(t_j) and ||NS(G)||_F^2 = Sum_j p^steps(t_j)^2
    (claim `newton_schulz_spectral`; one use is rank one, t = 1, p^5(1) = 0.6964: claim `step_first_order_gain`). p^5 is
    not monotone (it oscillates between 0.6 and 1.2), so the spectrum's spread matters, not only its mean."""
    spectrum, frob = gradient_spectrum(law), math.sqrt(law.grad_f2())
    t = spectrum.values
    p = ns_iterate(steps, t)
    stein = stein_shared(law, spectrum, lambda x: ns_iterate(steps, x), lambda x: ns_derivative(steps, x),
                         lambda a, b: ns_divided_difference(steps, a, b), True, None)
    return StepResponse(frob * float(spectrum.weights @ (t * p)), math.sqrt(float(spectrum.weights @ p ** 2)), **stein)


def muon_rank_cap_range(law: GradientLaw, steps: int = NEWTON_SCHULZ_STEPS,
                        eps: float = NEWTON_SCHULZ_EPS) -> tuple[float, float]:
    """The bracket lo sqrt(#{d_j >= delta^2}) <= ||NS(G)||_F <= hi sqrt(rank G) of claim `muon_rank_cap` (any gradient;
    the lower bound needs its ``steps``, else 0), d_j = (s_j / (||G||_F + eps))^2, ``steps`` and ``eps`` by default
    `newton_schulz.orthogonalise`'s, the counts the expectations over `gradient_spectrum`. Its ||G||_F is
    sqrt(`law.grad_f2()`), the executed gradient's norm: the backward is seeded with the mean loss's gradient (loss_ms =
    raw / loss_rows^2, as `torch_model.loss_fn`), so eps is added in its units."""
    hi, lo, delta = (float(MUON_RANK_CAP.value(k)) for k in ("hi", "lo", "delta"))
    spectrum, frob = gradient_spectrum(law), math.sqrt(law.grad_f2())
    if frob <= 0:
        return 0.0, 0.0
    band = spectrum.above((delta * (frob + eps) / frob) ** 2) if steps >= MUON_RANK_CAP.value("steps") else 0.0
    return lo * math.sqrt(band), hi * math.sqrt(float(spectrum.weights.sum()))


def spectral_response(law: GradientLaw, power: float) -> StepResponse:
    """The first step of a transform that maps each singular value s_j of the gradient to s_j^power (the same singular
    vectors): <G, T(G)> = Sum_j s_j^(1 + power), ||T(G)||_F^2 = Sum_j s_j^(2 power), over the nonzero singular values of
    `gradient_spectrum`; the singular directions the gradient does not have stay zero. A negative power at or beyond
    `equivalents.inverse_power_limit` (its named thresholds) is refused; at p = -1, -2 the size is the exact finite-size
    moment (`equivalents.inverse_moment`), or the free value times the flat law's factor (`inverse_moment_factor`)."""
    sep = separable(law)[0]
    if power < 0:
        limit = inverse_power_limit(sep)
        if 2 * -power >= limit:
            raise DerivationError(f"a spectral step s -> s^{power:g}: its size reads Sum s^{2 * power:g}, at or beyond "
                                  f"{limit:.3g} (`equivalents.inverse_power_limit`: its second moment finite below half "
                                  "P121 (22)'s exponent, the equivalent's density integrable at a square hard edge): "
                                  "not derived")
    spectrum, frob = gradient_spectrum(law), math.sqrt(law.grad_f2())
    t = spectrum.values

    def divided(a, b):
        same = np.isclose(a, b, rtol=1e-12, atol=0.0)
        safe = np.where(same, 1.0, b * b - a * a)
        return np.where(same, (power + 1) * a ** (power - 1) / 2, (b ** (power + 1) - a ** (power + 1)) / safe)
    stein = stein_shared(law, spectrum, lambda x: x ** power, lambda x: power * x ** (power - 1), divided, False,
                         power)
    size = frob ** power * math.sqrt(float(spectrum.weights @ t ** (2 * power)))
    k = round(-power)
    if power < 0 and math.isclose(power, -k):
        exact = inverse_moment(sep, k)
        size = (_scale(law, sep) ** power * math.sqrt(exact) if exact is not None
                else size * math.sqrt(inverse_moment_factor(sep, k)))
    return StepResponse(frob ** (1 + power) * float(spectrum.weights @ t ** (1 + power)), size, **stein)


SIGN_FIXED_RANK = Stated(
    "sign fixed rank",
    "Newton-Schulz of Sign(G) on d isotropic uses below `FREE_SIGN_USES` reads its gain at the fixed-rank limit m, n -> "
    "infinity (P121 (75): only Sign(G)'s degree-one spherical harmonic, at singular value lambda_1 = Gamma(d/2) / "
    "(sqrt(pi) Gamma((d + 1) / 2)), meets G): relative error measured about (nu / lambda_1)^2, nu = 1 / sqrt(rows) + 1 / "
    "sqrt(cols) the sign matrix's noise floor (2-10% at d = 2-16, rows = cols = 128-512), not proved; refused where that "
    "rate exceeds 1/4; its size not derived.")
SIGN_SURROGATE = Stated(
    "sign surrogate",
    "Newton-Schulz of Sign(G) on at least `FREE_SIGN_USES` isotropic uses reads Sign(G) as the flat surrogate (alpha G / "
    "sqrt K + beta E), alpha = sqrt(2 / pi), and its gain and size on that surrogate's free spectrum (P124 (47)-(48), "
    "`equivalents.sign_surrogate`): within 1% of the executed Sign at 256-1024 and K >= m / 4, 0.7% at K = 64; a "
    "diagonal row or column profile enters exactly as its mean sqrt (P124 (56)-(57)).")
FREE_SIGN_USES = 64             # the uses from which the surrogate's free formulas hold (3.6-15% off below 16, P124 referee)


def sign_orthogonal_step(law: GradientLaw, singular_map: Callable) -> StepResponse:
    """Newton-Schulz of Sign(G) on several isotropic uses: from `FREE_SIGN_USES` uses gain and size on the surrogate's
    free spectrum (`SIGN_SURROGATE`), below it the gain at the fixed-rank limit and the size not derived
    (`SIGN_FIXED_RANK`). Refused for correlated (anisotropic) uses, inactive rows or columns, a lookup and a population
    mean."""
    _no_mean(law, "Newton-Schulz of Sign(M)")
    sep = separable(law)[0]
    d = law.uses
    if (law.x is None or sep.uses.values.size != 1 or sep.rows.positive < sep.rows.size
            or sep.cols.positive < sep.cols.size):
        raise DerivationError("first-step coefficients of Newton-Schulz of Sign(M) on several uses: derived for isotropic "
                              "uses on active rows and columns only")
    profiles = (root_sum(sep.rows) / sep.rows.size / math.sqrt(sep.rows.total / sep.rows.size)
                * root_sum(sep.cols) / sep.cols.size / math.sqrt(sep.cols.total / sep.cols.size))
    if d >= FREE_SIGN_USES:
        _state(law, SIGN_SURROGATE)
        gain, size = sign_surrogate(int(sep.rows.size), int(sep.cols.size), int(round(d)), singular_map)
        return StepResponse(math.sqrt(law.grad_f2()) * gain * profiles, size)
    lambda_1 = math.exp(math.lgamma(d / 2) - math.lgamma((d + 1) / 2)) / math.sqrt(math.pi)
    noise = 1 / math.sqrt(sep.rows.size) + 1 / math.sqrt(sep.cols.size)
    rate = (noise / lambda_1) ** 2
    if rate > 0.25:
        raise DerivationError(f"first-step gain of Newton-Schulz of Sign(M) on {d:g} uses: Sign(G)'s degree-one modes "
                              f"(singular value {lambda_1:.3g}) are near its noise floor {noise:.3g}, its stated rate "
                              f"{rate:.3g} beyond 1/4, and below {FREE_SIGN_USES} uses for the surrogate: not derived")
    _state(law, SIGN_FIXED_RANK)
    chi = math.sqrt(2) * math.exp(math.lgamma((d + 1) / 2) - math.lgamma(d / 2))
    return StepResponse(math.sqrt(law.grad_f2()) * chi ** 2 / math.sqrt(d) * float(singular_map(lambda_1)) * profiles,
                        None)


def block_rank_one_step(law: GradientLaw, rows: bool) -> StepResponse:
    """Row (``rows``) or column blocks' step on one use's gradient G = k delta x^T (m x n, at eps = 0): row i is
    sign(delta_i) x sqrt(n) / ||x||, so <G, Q(G)> = |k| ||delta||_1 sqrt(n) ||x||_2 exactly (columns: |k| ||x||_1
    sqrt(m) ||delta||_2), each nonzero row (column) of norm sqrt(n) (sqrt(m)). Its expectation takes delta and x
    independent, as `expected_l1`, with the norms' Gamma-matched root means (`gamma_root`). Every row is nonzero: the
    signal's law (`Stat`) has no atom at zero, as `GradientLaw.nonzero` reads it; columns count the inputs' zero
    columns (`active_cols`)."""
    k, d, x, m, n = abs(law.multiplier), law.delta, law.x, law.rows, law.cols
    if x is None:
        # a one-hot or constant input, entries in {0, 1}: ||x||_2 = sqrt(||x||_1); its mean sqrt(E ||x||_1) is a Jensen
        # upper bound, exact where ||x||_1 is fixed (one use of a one-hot or constant input)
        x_l1 = sum(c.count * c.energy for c in law.columns)
        x_l2 = math.sqrt(x_l1)
    else:
        x_l1, x_l2 = n * x.abs, gamma_root(n, x.rms, x.kurt)
    if rows:
        return StepResponse(k * m * d.abs * math.sqrt(n) * x_l2, math.sqrt(m * n))
    return StepResponse(k * x_l1 * math.sqrt(m) * gamma_root(m, d.rms, d.kurt), math.sqrt(m * law.active_cols()))


def block_step(law: GradientLaw, moment: str) -> StepResponse:
    """Row or column blocks' step (``moment``) on several uses, each block to unit RMS: exact over the Gaussian law
    (`equivalents.row_normalised`, the column step on the transposed law); an unresolved block is refused."""
    if moment not in ("rows", "columns"):
        raise DerivationError(f"a block step of second moment {moment!r}: resolve it to rows or columns first")
    rows = moment == "rows"
    _no_mean(law, "a block step")
    sep = separable(law)[0]
    gain, size = row_normalised(sep if rows else sep.transposed())
    return StepResponse(_scale(law, sep) * gain, size)


def factored_step(law: GradientLaw) -> StepResponse:
    """Adafactor's factored step on several uses, g_ij sqrt(Sum R) / sqrt(R_i C_j) (`equivalents.factored`, stated
    `NORMALISED_MEAN_FIELD`)."""
    _no_mean(law, "a factored step")
    sep = separable(law)[0]
    _state(law, NORMALISED_MEAN_FIELD)
    gain, size = factored(sep)
    return StepResponse(_scale(law, sep) * gain, size)


def balanced_step(law: GradientLaw, iterations: int, rows_last: bool) -> StepResponse:
    """Sinkhorn's alternating normalisations (`equivalents.balanced`, rows last, or columns on the transposed law;
    stated `NORMALISED_MEAN_FIELD` beyond one normalisation)."""
    _no_mean(law, "a balanced step")
    sep = separable(law)[0]
    if iterations > 1:
        _state(law, NORMALISED_MEAN_FIELD)
    gain, size = balanced(sep if rows_last else sep.transposed(), iterations)
    return StepResponse(_scale(law, sep) * gain, size)


SINKHORN_THRESHOLD = Stated(
    "sinkhorn threshold",
    "Sinkhorn's rows below tau x the mean row norm, zeroed before balancing, are read as kept: their expected fraction "
    "is at most p (`equivalents.zeroed_rows`, a bound with the realised mean row norm read at its expectation), which "
    "moves the size by at most p / (1 + sqrt(1 - p)) and the gain by the zeroed rows' own part, at most tau x the mean "
    "row norm x sqrt(cols) x rows x p, plus the other rows' through the column normalisations, whose energies lose at "
    "most a share tau^2 p (`sinkhorn_threshold`); refused where either exceeds the mean field's resolution 1 / rows + "
    "1 / cols.")


def sinkhorn_threshold(law: GradientLaw, response: StepResponse, tau: float, rows_last: bool) -> None:
    """Bound Sinkhorn's ``tau`` threshold's effect on ``response`` (`SINKHORN_THRESHOLD`): stated where it is within the
    mean field's resolution, refused beyond."""
    if tau == 0:
        return
    sep = separable(law)[0]
    side = sep if rows_last else sep.transposed()
    p, mean = zeroed_rows(side, tau)
    rows, cols = side.rows.positive, side.cols.positive
    size = p / (1 + math.sqrt(1 - p))
    own = tau * _scale(law, sep) * mean * math.sqrt(side.cols.size) * rows * p / response.gain if response.gain else 0.0
    gain = own + tau ** 2 * p
    resolution = 1 / rows + 1 / cols
    if max(size, gain) > resolution:
        raise DerivationError(f"Sinkhorn's tau = {tau:g} zeroes up to {p:.3g} of the rows, moving the first step by up "
                              f"to {max(size, gain):.3g}, beyond the mean field's resolution {resolution:.3g}: not derived")
    _state(law, SINKHORN_THRESHOLD)


# the mean-field action ratios' row and column factors (`equivalents.normalised_action`): row blocks, column blocks,
# factored
ACTIONS = {"rows": ((0, 1), (2, 0)), "columns": ((1, 0), (1, 1)), "factored": ((0, 1), (1, 1))}


def normalised_action_ratio(law: GradientLaw, kind: str) -> float:
    """`Transform.action_ratio` of a row, column or factored normalisation on several uses (`ACTIONS`;
    `NORMALISED_MEAN_FIELD`); a lookup's is 1."""
    if kind not in ACTIONS:
        raise DerivationError(f"action ratio of second moment {kind!r}: resolve it to rows or columns first")
    if law.x is None:
        return 1.0
    _no_mean(law, "an action ratio")
    _state(law, NORMALISED_MEAN_FIELD)
    return normalised_action(separable(law)[0], *ACTIONS[kind])


def frame_step(law: GradientLaw, singular_map: Callable, block: str) -> tuple[float, float]:
    """A spectral step Q = U f(t) V^T normalised per row, per column or per entry (`equivalents.frame_rows`,
    `frame_signs`; `HAAR_FRAMES`): (gain, size) of the row or column step at unit block RMS, or (the signs' agreement
    <G, sign Q> / ||G||_1, Q's nonzero count) per entry."""
    _no_mean(law, "a step on a spectral step's blocks")
    sep = separable(law)[0]
    spectrum = gradient_spectrum(law)
    _state(law, HAAR_FRAMES)
    if block == "entry":
        return frame_signs(spectrum, singular_map), sep.rows.positive * sep.cols.positive
    side = sep if block == "rows" else sep.transposed()
    gain = frame_rows(spectrum, singular_map, side.rows, side.cols.size)
    return math.sqrt(law.grad_f2()) * gain, math.sqrt(side.cols.size * side.rows.positive)


def frame_action_ratio(law: GradientLaw, singular_map: Callable) -> float:
    """`Transform.action_ratio` of a spectral step Q = U f(t) V^T with its rows each at unit RMS, D Q: U's rows Haar and
    independent of (S, V, X) (`HAAR_FRAMES`), so E ||D Q x||^2 = n m Sum_k e_k f_k^2 E ||X^T v_k||^2 with e_k = E[g_k^2 /
    Sum g^2 f^2] and the inputs' energy along singular direction k from the uses' equivalent
    (`equivalents.use_densities`, `equivalents.frame_action`)."""
    if law.x is None:
        return 1.0
    _no_mean(law, "an action ratio")
    sep, _ = separable(law)
    spectrum = gradient_spectrum(law)
    _state(law, HAAR_FRAMES)
    return frame_action(spectrum, singular_map, sep.inputs)


# ----- the composition -------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class ParamStep:
    """One parameter's first step per unit BASE lr: ``lr`` the engine's per-parameter lr factor, ``response`` its transform's
    step on its gradient law, ``sphere`` whether it is kept on a normalised sphere (the step then has length lr ||W||_F),
    ``jacobian_ms``: sigma_J^2, the mean square of the loss-gradient-to-parameter-output Jacobian per unit loss gradient
    (so a backward signal has mean square sigma_J^2 |l|^2)."""
    name: str
    layer: int
    law: GradientLaw
    response: StepResponse
    lr: float
    sphere: bool
    transform: str
    jacobian_ms: float = 0.0
    action_ratio: float = 1.0
    mixed: bool = False                 # the Jacobian to the logits is a random matrix (False: the identity, e.g. a readout)
    share: float = 1.0                  # correlation between two uses' Jacobians to the logits (`Stat.share`)
    coherence: Coherence | None = None
    spectral: bool = False              # the transform is U f(S) V^T (`Transform.spectral`)
    logit_moment: float = 1.0           # V tr(H^2) / tr(H)^2 of the Gram matrix H of its Jacobian to the logits (`logit_moment`)
    anisotropic: bool = False           # that Jacobian passed a random map (`Stat.inv_width` > 0): logit_moment reads a ratio

    @property
    def coupling(self) -> float:
        """The factor of a spectral step's non-aligned energy from the cross-use terms: its Gram T^T T acts on the span of the
        inputs as a scalar, so the change at use u has inner product c <x_u, x_u'> with the change at use u', and the
        logits' change sums them through the Jacobians' Gram M (correlation ``share`` between two uses): E ||f'||^2 =
        (incoherent energy per use) K (1 + share (tr(S M) / K - 1)) for a random Jacobian, 1 for the readout's identity.
        (Sign and SGD steps do not have this form: their coherent energy goes through the aligned part, `shared_factor`.)"""
        if not self.mixed or self.coherence is None:
            return 1.0
        return 1.0 + self.share * (self.coherence.mixed_uses - 1.0)

    @property
    def ratio_closure(self) -> bool:
        """Whether its function-space factors read a ratio of random quantities as a ratio of expectations: gamma^2 / w
        (`shared_factor`), the Wishart anisotropy (`logit_moment`), or a spectral step's divided-difference response."""
        own = self.response.shared is not None or bool(self.response.refused)
        shared = self.share != 0.0 and (own or self.coherence is not None)
        return (self.mixed and (shared or self.anisotropic)) or (self.spectral and own)

    def shared_factor(self, side: int = 0) -> float:
        """The coherent function-space energy over the aligned energy: 1 + share^2 (R - 1) with R = K tr((S Gamma)^2) /
        tr(S Gamma)^2 (`use_kernels.Coherence.shared`; for a spectral step its divergence-weighted bracket, `stein_shared`,
        at ``side`` 0 (lower) or 1 (upper)): the step's change of the logits adds across uses through the Jacobian they
        share (claim `step_function_space_coherent`); 1 for uncorrelated uses or independent Jacobians."""
        if self.response.refused:
            raise DerivationError(f"{self.name}: {self.response.refused}")
        if self.response.shared is not None:
            return STEP_FUNCTION_SPACE_COHERENT.formula(self.response.shared[side], self.share)
        return shared_factor(self.coherence, self.share)

    @property
    def template(self):
        """The uses' weights S Gamma of its coherent logit change and S M (`use_kernels.Coherence.template`, `sm`; a
        spectral step's S_D M for both)."""
        if self.response.template is not None:
            return self.response.template, self.response.sm
        return (None, None) if self.coherence is None else (self.coherence.template, self.coherence.sm)

    def cross_factor(self, other: "ParamStep", uses: float, side: int = 0) -> float:
        """The overlap of two parameters' coherent logit changes over their aligned parts: 1 + s s' (R' - 1) with R' the
        overlap of their templates (`use_kernels.cross_shared`) and s, s' their Jacobians' sharing across uses; for the parameter
        itself, `shared_factor` at ``side``."""
        if other is self:
            return self.shared_factor(side)
        for p in (self, other):
            if p.response.refused:
                raise DerivationError(f"{p.name}: {p.response.refused}")
        (a, _), (b, b_sm) = self.template, other.template
        if a is None or b is None:
            return 1.0
        return 1.0 + self.share * other.share * (cross_shared(a, b, b_sm, uses) - 1.0)

    @property
    def gain(self) -> float:
        """E <G, step> per unit base lr: the first-order loss decrease. On a normalised sphere the step is lr ||W||_F
        T(G) / ||T(G)||_F (its retraction only acts at second order)."""
        scale = self.law.radius / self.response.size if self.sphere else 1.0
        return self.lr * self.response.gain * scale

    @property
    def step_fro(self) -> float:
        """||step||_F per unit base lr."""
        return self.lr * (self.law.radius if self.sphere else self.response.size)

    @property
    def input_energy(self) -> float:
        """E ||dW x||^2 / ||dW||_F^2 for an update dW independent of the input x of one use: the input's mean square for a dense
        input, 1 / (selected columns) for a lookup (the use reads one column of the step)."""
        return self.law.x.rms ** 2 if self.law.x is not None else 1.0 / max(self.law.active_cols(), 1.0)

    def incoherent(self, classes: int) -> float:
        """The part of the step's function-space change that is not aligned with the loss gradient, summed over the V logits
        of one use and per unit base lr squared: V sigma_J^2 k^2 ||step||_F^2 E ||dW x||^2 / ||dW||_F^2. The update is read as
        independent of a use's input beyond its aligned share (isotropic: for the sign step exactly claim
        `positions_sign_action`'s second term n S_qq per output), and the logit Jacobian as independent of it (claim
        `step_function_space_sign`'s second term m sigma^2 per logit)."""
        return (classes * self.jacobian_ms * self.law.multiplier ** 2 * self.step_fro ** 2 * self.input_energy
                * self.action_ratio)


@dataclass
class StepConstants:
    """The result: every parameter use's first step, the forward / backward statistics and the loss gradient's statistics:
    ``loss_gradient_ms`` the mean square of the cross-entropy gradient per logit and use (the mean loss over the batch and
    positions), ``classes`` the logits V."""
    params: dict[tuple[str, int], ParamStep]
    forward: dict[str, list[Stat]] = field(default_factory=dict)
    backward: dict[str, list[float]] = field(default_factory=dict)
    loss_gradient_ms: float = 0.0
    batch: int = 1
    seq_len: int = 1
    classes: int = 1
    data: DataLaw = field(default_factory=DataLaw)
    input_laws: Mapping[str, Stat] = field(default_factory=dict)
    validation_probe: bool = False
    theory: StepConstants | None = field(default=None, repr=False)
    overridden_inputs: frozenset[str] = field(default_factory=frozenset)
    betas: tuple[float, float] = field(kw_only=True)        # the betas the first steps were rendered at
    init_stated: tuple[Stated, ...] = ()         # what the init law's limits assume (`init_law.stated`)
    rules_stated: tuple[Stated, ...] = ()        # the assumptions the first-step rules applied (`StepContext.state`)

    @property
    def stated(self) -> tuple[Stated, ...]:
        """What the constants were computed under: the data's laws, the first-step rules' assumptions, the input laws,
        the init law, the betas (always stated: any transform's first step may read them)."""
        def summary(value, correlation=False):
            if value is None or np.ndim(value) == 0:
                return str(value)
            array = np.asarray(value)
            entries = array[~np.eye(array.shape[0], dtype=bool)] if correlation else array.ravel()
            if not entries.size:
                return f"shape={array.shape}, off-diagonal empty"
            return (f"shape={array.shape}, mean={entries.mean():.6f}, "
                    f"min={entries.min():.6f}, max={entries.max():.6f}")

        def input_statement(name, law):
            source = ("overridden moments" if name in self.overridden_inputs else
                      "independent zero-mean Gaussian coordinates")
            across = law.rho if law.rho_across is None else law.rho_across
            correlations = (f"rho={law.rho:g}, rho_across={across:g}" if law.uses is None else
                            f"within={summary(law.uses.within, correlation=True)}, across={summary(law.uses.across)}, "
                            f"spread_within={summary(law.uses.spread_within)}, spread_across={summary(law.uses.spread_across)}")
            statement = f"{name}: {source}; RMS {law.rms:g}, mean absolute {law.abs:g}, kurtosis {law.kurt:g}; {correlations}"
            return Stated("dense input law" if name not in self.overridden_inputs else "input law override", statement)
        inputs = tuple(input_statement(name, law) for name, law in self.input_laws.items())
        probes = (Stated("validation-only spectra", "measured spectra affect diagnostic gains; group constants use unprobed theory"),) if self.validation_probe else ()
        ratios = (FIRST_STEP_COHERENCE_RATIOS,) if any(p.ratio_closure for p in self.params.values()) else ()
        betas = Stated("first-step betas",
                       f"base betas={self.betas}, rendered per group by its clock rules; a momentum filter's first "
                       "step reads them")
        return self.data.statements() + self.rules_stated + ratios + inputs + probes + self.init_stated + (betas,)

    @property
    def uses(self) -> float:
        return float(self.batch * self.seq_len)

    def _selected(self, names):
        return [p for key, p in self.params.items() if names is None or key[0] in names]

    def gain(self, names=None) -> float:
        """Total first-order loss decrease per unit base lr of the parameters ``names`` (default all)."""
        return sum(p.gain for p in self._selected(names))

    def function_space(self, names=None) -> dict[str, float]:
        """The function-space step of the parameters ``names`` stepped together, per unit base lr, over the K uses and V logits
        of the batch. ``gain``: the first-order loss decrease. ``aligned`` = gain / ||dL/df||: the part of the change of the logits
        along -dL/df (exact to first order, `first_step_descent`; validated). ``rms``: the RMS of the whole change over uses
        and logits, from the aligned part and the incoherent parts of the parameters (`ParamStep.incoherent`: independent
        uses; a LOWER bound where the uses are correlated, which they are across positions and for repeated inputs: measured
        up to 3x low for matrices that feed attention or are fed by repeated tokens, 0.9 for the readout and the vector
        parameters). ``curvature``: the second-order term of the loss along the step, per unit lr squared, at vanishing logits
        (p = 1/V, so the mean cross-entropy's Hessian on the logits is (1/K V) (I - 11'/V) per use) for an isotropic change:
        (1 - 1/V) rms^2 (a lower bound, as rms is). ``greedy``: gain / curvature, the lr that minimises the quadratic model
        of the loss along the step: the best one-step lr of the group alone (above the true one by rms's lower bound).
        A spectral step's coherence ratio is a bracket (`STEIN_BRACKET`): rms and curvature read its lower side; greedy is
        gain over the larger curvature of the two sides (the ratio raises the coherent energy and lowers the incoherent
        remainder, so either side can be the larger), the bracket's conservative end."""
        params = self._selected(names)
        k, v = self.uses, self.classes
        gain = sum(p.gain for p in params)
        grad_sq = k * v * self.loss_gradient_ms                          # ||dL/df||^2 over the batch
        aligned_sq = gain ** 2 / grad_sq if grad_sq else 0.0
        # the coherent part: parameters with a random Jacobian add their aligned changes and the parts shared by all uses
        # (aligned energy x shared_factor), along H l rather than l itself: H, the Gram matrix of the Jacobian to the logits,
        # is the readout's (shared by every such parameter), anisotropic when it is narrower than the logits, which multiplies
        # the coherent energy by its normalised second moment (`logit_moment`, claim `readout_coherence`); a readout's
        # (Jacobian = identity) is inside its incoherent term. Each parameter's incoherent term already holds the fluctuation
        # of its own Jacobian around the coherent part, as for an isotropic V x rows Jacobian ((V + 1) / rows times the
        # coherent energy, the same claim): replaced by the shared one, so it is taken out
        mixed = [p for p in params if p.mixed and grad_sq]
        aligned = {id(p): p.gain / math.sqrt(grad_sq) for p in mixed}
        # two parameters' coherent changes overlap through their templates (`ParamStep.cross_factor`) and through the part of
        # their paths to the logits they share, at least as anisotropic as the less anisotropic of the two
        def rms_sq(side):
            coherent = sum(aligned[id(p)] * aligned[id(q)] * p.cross_factor(q, k, side) * min(p.logit_moment, q.logit_moment)
                           for p in mixed for q in mixed)
            own = [max(k * p.incoherent(v) * (p.coupling if p.spectral else 1.0)
                       - (aligned[id(p)] ** 2 * p.shared_factor(side) * (v + 1) / p.law.rows if id(p) in aligned else 0.0),
                       0.0)
                   for p in params]
            return (coherent + sum(own)) / (k * v)
        low = rms_sq(0)
        curvature = (1 - 1 / v) * low if v > 1 else 0.0
        safe = (1 - 1 / v) * max(low, rms_sq(1)) if v > 1 else 0.0
        return dict(gain=gain, aligned=math.sqrt(aligned_sq), rms=math.sqrt(low), curvature=curvature,
                    greedy=gain / safe if safe else math.inf)

    def group_constants(self, groups: Mapping[str, Sequence[str]], reference: str) -> dict[str, float]:
        """The lr multiplier of each group relative to ``reference`` for an equal aligned step (`function_space`
        ``gain``): m_g = gain_ref / gain_g, so a group with twice the gain gets half the lr."""
        if self.theory is not None:
            return self.theory.group_constants(groups, reference)
        gains = {g: self.gain(set(names)) for g, names in groups.items()}
        return {g: gains[reference] / gains[g] for g in gains}


def step_constants(model, optimizer, *, betas: tuple[float, float], batch: int = 1, seq_len: int = 1,
                   data: DataLaw | None = None, probe: SpectralProbe | None = None, base_lr: float = 1.0,
                   input_stats: Mapping[str, Stat] | None = None) -> StepConstants:
    """The first step of a `GraphModel`'s parameters under an engine optimizer descriptor, composed from the
    primitives' and transforms' rules (module docstring). ``betas``: the group betas the first steps are read at (a momentum
    filter's first step depends on them; reported in ``stated``). ``batch``, ``seq_len``: the sequences and positions of the
    batch the mean loss averages over (`torch_model.loss_fn`, as `validate.measure`'s step: the mean over a parameter's
    uses, `rules.param_activation`);
    ``data``: the data's laws (`assumptions.DataLaw`: the tokens' unigram law and the targets' law, default uniform), a
    structural input not derivable from the graph; a skewed target law gives every use the same loss gradient, whose shared
    part sums coherently. ``probe``: measured covariance spectra of activations and backward signals
    (`assumptions.SpectralProbe`), which spectral transforms read for validation-only diagnostics; default flat.
    Group constants always use the unprobed theory. Dense inputs default to independent zero-mean Gaussian coordinates
    with their encoding's RMS; ``input_stats`` supplies named input moments and correlations instead. These laws are
    reported in ``stated``. Output scaling of ops that publish prediction metadata is rejected until that metadata
    can represent the scale. Shared parameters across depth are unsupported until their joint gradient laws are composed."""
    from .onset import gradient_tracked
    from .provenance import coherent_copies_stated, copy_sums
    from .primitives import of
    from .primitives.base import pairwise_contractions
    from .torch_model import param_groups
    from .torch_optim import DEFAULT_EPS

    graph = model.graph
    if graph.depth_tied:
        raise DerivationError("first-step constants for depth-tied parameters require aggregation of shared-use gradient laws")
    ctx = replace(model.ctx, seq_len=seq_len, notes={})
    data = data or DataLaw()
    sc = StepContext(ctx, batch, seq_len,
                     tracked=frozenset(name for name, flag in gradient_tracked(graph).items() if flag),
                     coherent=model.init_coherent,
                     bounded={c.site: coherent_copies_stated(c) for c in copy_sums(graph)
                              if not c.identical and c.site in model.init_coherent},
                     token_probs=data.tokens)
    state: dict = {}                        # tensor -> instance id of its current producer (None: a graph input)
    instances: list[tuple] = []             # (op, layer, input instance ids)
    for t in graph.tensors.values():
        if t.producer is None:
            state[t] = None

    def record(op, layer):
        instances.append((op, layer, [state.get(t) for t in op.inputs]))
        state[op.output] = len(instances) - 1
    model._walk(record, state)
    stats: list[Stat] = []
    rules_: list[StepRule] = []
    input_stats = input_stats or {}
    input_names = {t.name for t in graph.tensors.values() if t.producer is None}
    unknown = input_stats.keys() - input_names
    if unknown:
        raise ValueError(f"unknown graph input names in input_stats: {sorted(unknown)}")
    inputs = {t: (_correlated(replace(input_stats[t.name], positions=_input_positions(t, sc)))
                  if t.name in input_stats else _input_stat(t, sc))
              for t in graph.tensors.values() if t.producer is None}
    forward: dict[str, list[Stat]] = {}
    ctx1 = replace(ctx, seq_len=1, notes={})          # one position per sequence: the correlation between two sequences
    for op, layer, ins in instances:
        xs = [inputs[t] if i is None else stats[i] for t, i in zip(op.inputs, ins)]
        row = model.own_rows.get(op.output.name)
        if row is not None:
            p = op.param.name
            moment = "derived" if row.missing is None else f"not derived ({row.missing})"
            raise DerivationError(
                f"first-step constants of {op.output.name}: it reads {p}'s own rows (`own_rows`); its init moment is "
                f"{moment}, and neither the first step's joint gradient law of {p}'s two uses (whose sum this use's "
                f"input correlates with the rows) nor its backward through them is: untie {p} for first-step constants")
        for c in model.correlated.get(op.output.name, ()):   # the rules' kurtosis and use mixing read independence
            c.reject("first-step constant")
        y = of(op).predict(op, [(x.rms, x.rho) for x in xs], ctx)
        y1 = of(op).predict(op, [(x.rms, x.rho if x.rho_across is None else x.rho_across) for x in xs], ctx1)
        rule = of(op).first_step(op, xs, y, sc)
        factor = model.op_scale.get((op, layer), 1.0)
        if factor != 1.0:
            if op.output in ctx.notes:
                raise DerivationError(f"{op.output.name}: executed output scale {factor:g} cannot be composed with "
                                      "prediction metadata; its consumers reconstruct unscaled moments")
            original = rule
            rule = replace(rule,
                           backward=lambda g, r=original, f=factor: r.backward(scaled(g, f)),
                           gradient=None if original.gradient is None else
                           lambda g, r=original, f=factor: r.gradient(scaled(g, f)),
                           abs_mean=None if rule.abs_mean is None else abs(factor) * rule.abs_mean)
            y = (abs(factor) * y[0], y[1])
        uses = rule.uses if rule.uses is not None else xs[0].uses if rule.inherit else None
        classes = rule.classes if rule.classes is not None else xs[0].score_classes if rule.inherit else None
        positions = rule.positions if rule.positions is not None else (xs[0].positions if xs else sc.seq_len)
        stat = _correlated(Stat(y[0] if rule.rms is None else rule.rms, y[1], rule.abs_mean, rule.kurt, y1[1], uses,
                                spectrum=None if probe is None else probe.forward.get((op.output.name, layer)),
                                positions=positions, score_classes=classes))
        stats.append(stat)
        rules_.append(rule)
        forward.setdefault(op.output.name, []).append(stat)
    if len(graph.loss_inputs) != 1:
        raise DerivationError("first-step coefficients of a graph with several loss inputs")
    (t,) = graph.loss_inputs
    if pairwise_contractions(t):
        raise DerivationError(f"first-step coefficients of the pairwise (query, key) loss input {t.name}: its "
                              "cross-entropy over the keys has no derived gradient law")
    classes = ctx.numel(t.dims)
    if classes == 1:
        raise DerivationError(f"first-step coefficients of loss input {t.name}: cross-entropy over one class has an "
                              "identically zero gradient, so there is no first step")
    raw = constants.cross_entropy_gradient_ms(classes, stats[state[t]].rms)
    logits = stats[state[t]]
    sc.loss_rows = batch * (seq_len if logits.positions is None else logits.positions)
    loss_ms = raw / sc.loss_rows ** 2
    # claim `cross_entropy_uniform_gradient`: mean |p - onehot(y)| per class is 2 (V - 1) / V^2 whatever p (uniform y)
    seed = _loss_stat(classes, loss_ms, sc.loss_rows, logits.positions, data.targets, classes * raw, logits, sc.uses_of(logits))
    sc.loss_energy = classes * raw

    def sweep(seed_stat: Stat) -> list[Stat]:
        """The gradient statistics of every op instance's output, from the loss backwards."""
        grads: list[list[Stat]] = [[] for _ in instances]
        grads[state[t]].append(seed_stat)
        totals: list[Stat] = []
        for iid in range(len(instances) - 1, -1, -1):
            op, layer, ins = instances[iid]
            g = _total(grads[iid])
            totals.append(g)
            if g.rms == 0.0:
                continue
            for i, gi in zip(ins, rules_[iid].backward(g)):
                if i is not None:
                    grads[i].append(gi)
        return totals[::-1]
    totals = sweep(seed)
    # the Jacobian's Gram matrix across uses is the backward structure of an i.i.d. loss gradient; it differs from the signals'
    # when the targets' law is skewed (the signals then share a part)
    iid = _loss_stat(classes, loss_ms, sc.loss_rows, logits.positions, None, classes * raw)
    grams = sweep(iid) if (seed.rho > 0 or seed.rho_across > 0) else totals
    out: dict[tuple[str, int], ParamStep] = {}
    backward: dict[str, list[float]] = {}
    loss_unit = loss_ms * classes                       # |l|^2 of one use: a backward signal has mean square sigma_J^2 |l|^2
    # eps unused: only transform / lr / sphere / step are read
    groups = {g["name"]: g for g in param_groups(model, base_lr, DEFAULT_EPS, optimizer=optimizer,
                                                 base_betas=betas)}
    for iid in range(len(instances) - 1, -1, -1):
        op, layer, ins = instances[iid]
        g = totals[iid]
        backward.setdefault(op.output.name, []).append(g.rms ** 2)
        if g.rms == 0.0:
            continue
        rule = rules_[iid]
        if op.param is not None and rule.gradient is not None:
            key = (op.param.name, layer)
            if key in out:
                raise DerivationError(f"{op.param.name}: a parameter used by several ops (tied weights)")
            group = groups.get(model.key(op.param.name, layer))
            if group is None:                    # frozen
                continue
            law = rule.gradient(replace(g, gram=grams[iid].uses if grams is not totals else None,
                                        spectrum=None if probe is None else probe.backward.get((op.output.name, layer))))
            if group["step"] == "tangent":
                raise DerivationError(f"{op.param.name}: a tangent step's first step is not its transform's "
                                      "(`Transform.first_step`)")
            transform = group["transform"]
            jacobian = g.rms ** 2 * model.op_scale.get((op, layer), 1.0) ** 2 / loss_unit if loss_unit else 0.0
            rendered = group["betas"]                       # the user's, by the group's clock rules
            in_context = replace(law, context=sc)          # a step read on an equivalent states its assumption in sc
            response, ratio = transform.first_step(in_context, rendered), transform.action_ratio(in_context, rendered)
            out[key] = ParamStep(op.param.name, layer, law, response, group["lr"] / base_lr,
                                 bool(group["sphere"]) and group["step"] == "normalized", transform.name, jacobian,
                                 ratio, g.mixed, g.share, law.coherence, transform.spectral,
                                 logit_moment(g, classes) if g.mixed else 1.0, g.mixed and g.inv_width > 0.0)
    reported_inputs = {t.name: stat for t, stat in inputs.items()
                       if not is_lookup_input(t) or t.name in input_stats}
    theory = None if probe is None else step_constants(model, optimizer, betas=betas, batch=batch, seq_len=seq_len,
                                                       data=data, base_lr=base_lr, input_stats=input_stats)
    return StepConstants(out, forward, backward, loss_ms, batch, seq_len, classes, data, reported_inputs,
                         probe is not None, theory, overridden_inputs=frozenset(input_stats),
                         init_stated=init_law.stated(model.ctx.init_law, model.graph), rules_stated=tuple(sc.stated),
                         betas=tuple(betas))


def _loss_stat(classes: int, ms: float, rows: int, positions: int = 1, target_probs: Sequence[float] | None = None,
               energy: float | None = None, logits: Stat | None = None, uses: Uses | None = None) -> Stat:
    """The mean cross-entropy gradient's entries (p - onehot(y)) / rows (mean |.| 2 (V - 1) / V^2 at a uniform p, claim
    `cross_entropy_uniform_gradient`; the kurtosis of that two-point law). Its mean over the targets is not zero: E l = p - pi,
    with pi the targets' law (uniform by default), a POPULATION gradient (the gradient of the expected loss) that each use
    has on top of its target noise e_y - pi (independent across uses). It has two parts: 1/V - pi, the same for every use (a
    skewed target law; energy Sum pi^2 - 1/V), and p - 1/V, which follows the use's logits (energy E |p|^2 - 1/V, zero at
    vanishing logits, the infinite-width limit of a muP readout, but not at a finite base width: logits of RMS 1 at init
    give (e - 1) / V of the energy of one use, which K correlated uses sum coherently). For logits Gaussian per class with
    variance s^2 and correlation r between two uses, the softmax deviations have correlation (e^(s^2 r) - 1) / (e^(s^2) - 1)
    (log-normal). ``energy``: E |p - onehot|^2 of one use before the mean's normalisation; ``logits``: the logits' statistics
    and ``uses`` their correlation structure (None: the population part's logit-following share is not included, as for an
    i.i.d. loss gradient)."""
    v = classes
    m2 = ((1 - 1 / v) ** 2 / v + (1 - 1 / v) / v ** 2)
    m4 = ((1 - 1 / v) ** 4 / v + (1 - 1 / v) / v ** 4)
    energy = energy if energy else 1.0 - 1.0 / v
    skew = 0.0
    if target_probs is not None:
        if len(target_probs) != v:
            raise ValueError(f"target_probs has {len(target_probs)} entries for {v} classes")
        skew = max(sum(float(p) ** 2 for p in target_probs) - 1.0 / v, 0.0)
    follow = 0.0
    if logits is not None and uses is not None:
        follow = max(energy - (1.0 - 1.0 / v), 0.0)          # E |p|^2 - 1/V: the energy's excess over a uniform p
    s2 = 0.0 if logits is None else logits.rms ** 2

    def deviation(r):
        return np.expm1(s2 * np.asarray(r)) / math.expm1(s2) if s2 > 1e-12 else np.asarray(r) * 1.0
    t = positions
    if uses is None:
        within = equicorrelated(t, 0.0)
        across = 0.0
    else:
        within, across = deviation(uses.within), deviation(uses.across_matrix)
    noise = max(energy - follow - skew, 0.0)                    # E |e_y - pi|^2 = 1 - Sum pi^2: independent across uses
    w_within = (noise * np.eye(t) + follow * within + skew * np.ones((t, t))) / energy
    w_across = (follow * across + skew) / energy
    rho = mean_offdiagonal(w_within)
    kernel = Uses(w_within, w_across)
    return Stat(math.sqrt(ms), rho, 2 * (v - 1) / v ** 2 / rows, m4 / m2 ** 2, float(np.asarray(w_across).mean()),
                kernel, positions=positions, loss_kernel=kernel)


def _correlated(stat: Stat) -> Stat:
    """``stat`` with its uses' mean correlations (within: off-diagonal) as ``rho`` / ``rho_across`` when they span several
    positions; one position has no within-sequence pair, so its scalar readings stand."""
    if stat.uses is None or stat.uses.seq == 1:
        return stat
    return replace(stat, rho=stat.uses.mean, rho_across=stat.uses.across_mean)


def _total(parts: list[Stat]) -> Stat:
    """The gradient of a tensor read by several ops: independent paths add in mean square (a single path keeps its mean absolute
    value, several are read as Gaussian); the use correlations, the Jacobian sharing and its anisotropy are the energy-weighted
    means (the paths end in the same readout, whose anisotropy they share: not that of independent Jacobians, which would
    average out)."""
    if not parts:
        return Stat(0.0)
    if len(parts) == 1:
        return parts[0]
    energy = [p.rms ** 2 for p in parts]
    total = sum(energy)
    active = [(p, e) for p, e in zip(parts, energy) if e > 0]
    extent_parts = parts if total == 0 else [p for p, _ in active]
    extents = {p.positions for p in extent_parts if p.positions is not None}
    if len(extents) > 1:
        raise ValueError(f"gradient paths have different position extents {sorted(extents)}")
    positions = next(iter(extents), None)
    if total == 0:
        return Stat(0.0, positions=positions)
    if len(active) == 1:
        return active[0][0]
    active_parts, active_energy = zip(*active)
    w = [e / total for e in active_energy]
    uses = None
    if all(p.uses is not None for p in active_parts):
        uses = Uses(sum(wi * p.uses.within for wi, p in zip(w, active_parts)),
                    sum(wi * p.uses.across_matrix for wi, p in zip(w, active_parts)))
    def merged(field: str, combine):
        carried = [getattr(p, field) is not None for p in active_parts]
        if any(carried) and not all(carried):
            raise ValueError(f"merged gradient paths: some carry a {field} and some do not")
        return combine([getattr(p, field) for p in active_parts]) if all(carried) else None
    loss_kernel = merged("loss_kernel", lambda ks: Uses(sum(wi * k.within for wi, k in zip(w, ks)),
                                                        sum(wi * k.across_matrix for wi, k in zip(w, ks))))
    key_uses = merged("key_uses", lambda vs: sum(wi * v for wi, v in zip(w, vs)))
    return Stat(math.sqrt(total), sum(wi * p.rho for wi, p in zip(w, active_parts)), None, 3.0,
                sum(wi * (p.rho if p.rho_across is None else p.rho_across)
                    for wi, p in zip(w, active_parts)), uses,
                sum(wi * p.share for wi, p in zip(w, active_parts)), any(p.mixed for p in active_parts),
                sum(wi * p.inv_width for wi, p in zip(w, active_parts)), positions=positions,
                loss_kernel=loss_kernel, key_uses=key_uses)


def _input_stat(t, sc) -> Stat:
    """A graph input's statistics: its encoding's moments (`torch_ops.ENCODINGS`); a one-hot input has one entry of size 1
    per position (mean absolute value 1 over that entry) and holds the same index at two uses with the probability the
    encoding gives (two tokens: sum of the squared unigram probabilities; two positions of different sequences: 1 / seq),
    which is the mean of its correlation and its second moment (`use_kernels.indicator_uses`)."""
    from .torch_ops import ENCODINGS
    enc = ENCODINGS[t.encoding]
    n = sc.ctx.numel(t.dims)
    rms, rho = enc.moments(n, None)
    positions = _input_positions(t, sc)
    if not is_lookup_input(t):
        return Stat(rms, rho, positions=positions)
    if enc.from_ids and sc.token_probs is not None:
        if len(sc.token_probs) != n:
            raise ValueError(f"{t.name}: token_probs has {len(sc.token_probs)} entries for a vocabulary of {n}")
        rho = across = sum(float(p) ** 2 for p in sc.token_probs)
    else:
        across = enc.identical_across(n, positions)
    return Stat(rms, rho, rms, 1.0, across, indicator_uses(positions, rho, across), positions=positions)


def _input_positions(t, sc) -> int:
    """Concrete position extent of a graph input, or the loss/query extent when it has no traced position lineage."""
    extents = sc.ctx.input_extents(t.name)
    if len(extents) > 1:        # its uses are their product, with a correlation over several axes: not derived
        raise DerivationError(f"first-step coefficients of {t.name}: an input with several position axes "
                              f"(extents {extents})")
    return extents[0] if extents else sc.seq_len
