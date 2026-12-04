"""First-step limit coefficients composed through a graph: each parameter's first-order function-space step per unit lr.

Exponents say how a rule scales; this module computes the O(1) constants in front of them for the first optimizer step
from the init, by composing per-primitive and per-transform rules (never a fitted number). A normalisation's statistic
carrying per-use factors (`Stat.gated`) is read conditioned on their fixed-size Gaussian latent (`latent`).

* Forward: each op's init statistics (RMS, cross-position correlation: `Primitive.predict`; mean absolute value and the
  rest of its first-step rule: `Primitive.first_step`) from its inputs'.
* Backward: the mean square of every gradient from the loss (its objective's law at the boundary, times its seed:
  `constants.cross_entropy_gradient_ms` for a cross-entropy, 4 (ms(y) + ms(targets)) for a squared error) back through
  each op's `StepRule.backward`; gradients of a tensor read by several ops add in mean square (their paths are
  uncorrelated at init). A feature slice's zero padding gives its gradient a per-coordinate scale fixed across uses
  (`Stat.profile`), which the gradient law reads per row.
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
(`softmax_backward_second_moment`, a sink row's `sink_softmax_backward_second_moment`), the rank-cap bracket of a Muon
step (`muon_rank_cap`).

Assumptions (each says where a mismatch with a measurement could come from): (1) coordinates of forward tensors and of
backward signals are Gaussian with the predicted second moments (the width limit at init; `gp_limit`); (2) the backward
signal at a use is independent of its forward input (gradient independence); (3) the K uses of a weight have the correlation
structure the rules compute (`use_kernels.Uses`: inputs S, signals Gamma, Jacobian Gram M, within and across sequences; independent
beyond that); (4) attention scores are i.i.d. Gaussian across keys with the RMS the forward pass predicts; (5) a step without a
closed form over its law's entries (Muon's singular values, a row, column or factored normalisation, a post-step moment,
a Sinkhorn balance) reads the deterministic equivalent of the law's Gaussian ensemble, whose inputs and signals have flat
covariance spectra unless a probe measured them (`assumptions.SpectralProbe`; `spectral_law`, `use_limit`; random matrix
theory, not proved here; exact for one use of flat spectra; its Gaussian entries miss non-Gaussian signals such as the readout's:
`GRADIENT_ENSEMBLE`); (6) the damping eps is negligible against the gradient (Adam is its
sign at step 1); (7) the data's laws are `assumptions.DataLaw`:
by default uniform tokens and targets independent of the inputs, so the batch gradient has no population part (E dL/df = 0) and
everything predicted is the first step's fit of ITS OWN batch; a skewed unigram law of the targets gives every use the same logit
gradient, whose shared part sums coherently. The law is a structural input, not derivable from the graph.

Measured limits (findings 2026-10-04, T11): the gains are accurate (hidden, lookup and readout classes within 0-25% at widths
64-256 for Adam, SGD and Muon on an MLP and a GPT; the Muon hidden gain grows to +19-27% at width 256 with flat spectra, -4% with a
probe's); these observations are not the regression acceptance bands. Tests allow model error of 15% for Adam/Muon MLP
gains and 30% for SGD, plus three measured standard errors (other fixtures declare their own bands). The vector class
(norm gains and biases) is 0.5-0.94 of the measurement at widths 64-256; ``rms`` is an estimate, low where the rules
under-state the cross-use structure and not a bound (`StepConstants.function_space`): Adam hidden 0.59-0.87 of the measurement, vector 0.45-0.69,
Muon / HyperP hidden 0.39-0.61 (rising with width).
"""
from __future__ import annotations

import collections
import math
from dataclasses import InitVar, dataclass, field, replace
from fractions import Fraction
from typing import TYPE_CHECKING, Callable, Mapping, Sequence

import numpy as np
from scipy.special import gammaln

from . import constants
from .assumptions import (FIRST_STEP_COHERENCE_RATIOS, GAUSSIAN_BACKWARD_LAW, USE_TRACE_ROUNDING, DataLaw,
                          SpectralProbe, Stated)
from . import init_law, measurable
from .along import INDEPENDENT, Along, structured
from .exponents import ONE, Mono
from .newton_schulz import NEWTON_SCHULZ_EPS, NEWTON_SCHULZ_STEPS
from .param_geometry import is_lookup_input
from .gaussian_moments import power_bounds, trace_moments
from .spectral_law import SpectralLaw, Spectrum, moment_bounds, resolved, spectral_law
from .use_kernels import (Block, Coherence, Template, Uses, coherence, cross_shared, equicorrelated, indicator_uses,
                          mean_offdiagonal)
from .graph import DENSE, POSITION_INDEX, Tensor
from .claims import (STEP_FIRST_ORDER_GAIN, STEP_FUNCTION_SPACE_COHERENT, STEP_FUNCTION_SPACE_SIGN, STEP_GAIN_GAUSSIAN,
                     MUON_RANK_CAP, READOUT_COHERENCE, STEP_GAUSSIAN_ATOMS,
                     STEP_NORM_MEAN)
from .errors import FirstStepRefused
from .objectives import law as objective_law
from .objectives import at_shape as objective_at_shape

if TYPE_CHECKING:
    from .primitives.softmax import ScoreClasses, ScoreRows


def sign_mean() -> float:
    """E|Z| for a standard Gaussian, sqrt(2/pi): the sign step's constant (claim `step_gaussian_atoms`)."""
    return STEP_GAUSSIAN_ATOMS.value("sign_mean")


GAUSSIAN_ROWS = "gaussian"
SCALED_ROWS = "scaled gaussian"
IID_ROWS = "iid"
FIXED_ROWS = "fixed norm"
INDEPENDENT_ROWS = (GAUSSIAN_ROWS, IID_ROWS)    # the row laws of independent coordinates of one law


# a_j = B_2j (2^(1-2j) - 2) / (2j (2j - 1)): log(Gamma(s + 1/2) / (Gamma(s) sqrt(s))) ~ sum_j a_j s^(1-2j)
RATIO_SERIES = tuple(float(a) for a in (Fraction(-1, 8), Fraction(1, 192), Fraction(-1, 640), Fraction(17, 14336),
                                        Fraction(-31, 18432), Fraction(691, 180224)))
RATIO_SERIES_FROM = 12.0


def gamma_ratio(s):
    """Gamma(s + 1/2) / (Gamma(s) sqrt(s)) for s > 0 (an array too), to a relative error of 1e-14 below
    ``RATIO_SERIES_FROM`` (Gamma(s + 1/2) / Gamma(s + 1), its log-gamma difference O(1) there, times sqrt(s)) and 2e-16
    from it: the series' next term, a_7 s^-13, is below 1.3e-16 there (a_j in `RATIO_SERIES`); the log-gamma
    difference cancels all digits at large s."""
    s = np.asarray(s, dtype=float)
    if not np.all(s > 0):
        raise ValueError("Gamma(s + 1/2) / (Gamma(s) sqrt(s)) needs s > 0")
    series = s >= RATIO_SERIES_FROM
    inverse_square = 1.0 / np.where(series, s, 1.0) ** 2
    odd = sum(a * inverse_square ** (j - 1) for j, a in enumerate(RATIO_SERIES, start=1))
    log_series = odd * np.sqrt(inverse_square)
    small = np.where(series, 1.0, s)
    direct = np.exp(gammaln(small + 0.5) - gammaln(small + 1)) * np.sqrt(small)     # Gamma(s) = Gamma(s + 1) / s
    out = np.where(series, np.exp(log_series), direct)
    return float(out) if out.ndim == 0 else out


def chi_mean(k: float) -> float:
    """E||x|| / sigma for k i.i.d. N(0, sigma^2) coordinates: sqrt(2) Gamma((k + 1) / 2) / Gamma(k / 2), exactly (claim
    `step_norm_mean`, for integer k; a non-integer k is its analytic continuation, used for effective counts)."""
    if k == 1:
        return STEP_NORM_MEAN.value("sign_mean")
    return math.sqrt(k) * gamma_ratio(k / 2)


@dataclass(frozen=True)
class Coupling:
    """A backward signal correlated with ``input``, the input of the linear map producing its tensor: that map's gradient
    energy is ``energy`` times the independent reading's, with Monte Carlo standard error ``energy_se``."""
    input: object
    energy: float
    energy_se: float = 0.0


@dataclass(frozen=True)
class PointMass:
    """An atom: an entry (`Stat.atom`) or a whole row at once (`Stat.row_atom`) sits at a constant with probability
    ``mass``, where the rows' mean square is at least ``floor``; ``zero``: that constant is known to be 0."""
    mass: float
    floor: float = 0.0
    zero: bool = False


def raised(x: "Stat", floor: float) -> dict:
    """``x``'s atoms with ``floor`` added (an independent summand or shift of that mean square)."""
    return {k: None if a is None else replace(a, floor=a.floor + floor, zero=False)
            for k, a in (("atom", x.atom), ("row_atom", x.row_atom))}


class _KeyUses(np.ndarray):
    """Key covariance with its originating value operand and cross-sequence cotangent flag."""
    source: tuple[Tensor, bool] | None = None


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
    # Attach provenance to the covariance at construction, so dropping or replacing the covariance drops it too.
    key_source: InitVar[tuple[Tensor, bool] | None] = None
    # scores and the softmax weights read from them: their operands' position classes (`softmax.ScoreClasses`; None: one
    # law, independent keys, or dropped by an op that is not position-wise)
    score_classes: ScoreClasses | None = field(default=None, compare=False, repr=False)
    # its entries' second moments over its fixed-size feature axes (`along.Along`; None: not derived, possibly correlated)
    along: Along | None = field(default=Along(), compare=False, repr=False)
    # a gradient's: E (g . x)^2 / E g^2 per unit vector x along its forward tensor (1: independent of it; 0: orthogonal
    # to it at every use, as a normalisation's input gradient; None: not derived). ``projected``: a computed or
    # underived share (a direction removed upstream, or the share reweighted); False: exactly 1 by structure, which
    # rules branch on, never on the share's value (`UNPROJECTED`); radial None and ``oblique`` imply projected.
    # ``oblique``: that share came from a summand split with a cross term of means, so its lost direction is not the
    # tensor's own (`summand_gradient`)
    radial: float | None = 1.0
    projected: bool = False
    oblique: bool = False
    # its rows' per-use mean square carries per-use random factors (`varies`) shared along its growing axes or weighing
    # a fixed number of streams: over any group the statistic's relative variance is not small at the shape, so a
    # normalisation reads it conditioned on the factors' latent (`latent`)
    gated: bool = False
    # forward tensors only: its inner products across positions are a function of a fixed-size random draw (a random
    # fixed-size tensor varying per use, or one read through it), so they keep a Theta(1) spread over inits at any width
    random_gram: bool = False
    # read where the tensor is a parameter's input: its uses' realised Gram is the one it carries, random by its own
    # coordinates alone (i.i.d. draws: a dense input, a lookup of independent Gaussian rows; the constant 1); False:
    # not derived
    white: bool = False
    atom: PointMass | None = None        # its entries' atom, each on its own (a dropout mask, relu of a Gaussian)
    row_atom: PointMass | None = None    # its whole rows' atom (a linear map of entries with an atom)
    # backward signals only: each feature coordinate's mean square over ``rms``^2 (row-major over the tensor's dims, mean
    # 1), the same at every use (a slice's zero padding, `Reshape.first_step`); coordinate i is sqrt(profile_i) times a
    # variable with this Stat's other moments. None: alike. Each primitive declares its map (`Primitive.first_step_profile`)
    profile: np.ndarray | None = field(default=None, compare=False, repr=False)
    # the law of each row's mean square, a certificate its readers admit a side on (`norm_shape`): derived from
    # structure for a forward tensor, `GAUSSIAN_ROWS` (entries i.i.d. Gaussian of one fixed variance: a group of n has
    # m ~ ms chi^2_n / n), `SCALED_ROWS` (the same given the input row of a linear map, of a variance that row's
    # `GAUSSIAN_ROWS` mean square scales), or a frozenset of dims over whose groups m is fixed (a normalised or
    # one-hot row); declared with a law, `IID_ROWS` (entries i.i.d. draws of the one law whose moments this Stat
    # gives); on a gradient law's side, `FIXED_ROWS` (the side's squared norm is fixed: its builder placed the fixed
    # groups inside it). None: not derived, as every backward signal's
    row: object = field(default=None, compare=False, repr=False)
    # backward signals only: (tensor, dims, directions) the signal has no part along, per group of ``dims`` of ``tensor``'s
    # rows (a normalisation's backward: "radial", LayerNorm's also "constant"); None: read as uncorrelated with them
    removed: tuple | None = field(default=None, compare=False, repr=False)
    # backward signals only: its correlation with the input of the linear map producing its tensor; None: independent
    coupled: Coupling | None = field(default=None, compare=False, repr=False)
    # forward tensors only: deterministic given the per-use latent the step is conditioned on (`latent`): its entries
    # over its fixed axes (flattened), the same at every use; None: not conditioned
    value: np.ndarray | None = field(default=None, compare=False, repr=False)

    def __post_init__(self, key_source):
        if key_source is not None and self.key_uses is not None:
            uses = np.asarray(self.key_uses).view(_KeyUses)
            uses.source = key_source
            object.__setattr__(self, "key_uses", uses)

    @property
    def known_abs(self) -> float | None:
        """E|x| as a rule declares it of this tensor downstream: declared; the RMS at kurtosis 1 (one magnitude: E x^4
        = (E x^2)^2 only then); a Gaussian's at kurtosis 3 without an atom, the law such a tensor is read as
        (`_uncontradicted`); None for any other law that declares none. A reading, not a certificate: the one-use
        action ratios read `own_magnitude`."""
        if self.abs_mean is not None:
            return self.abs_mean
        if math.isclose(self.kurt, 1.0):
            return self.rms
        gaussian = math.isclose(self.kurt, 3.0) and self.atom is None and self.row_atom is None
        return sign_mean() * self.rms if gaussian else None

    @property
    def abs(self) -> float:
        """E|x| as the gain reads it: `known_abs`, else that of a Gaussian of this RMS (an undeclared law's is not
        known: nothing may declare it from here)."""
        known = self.known_abs
        return sign_mean() * self.rms if known is None else known


def profile_root(stat: Stat) -> float:
    """The mean over coordinates of sqrt(``profile``): E|x_i| over i is this times ``abs`` (1 without a profile)."""
    return 1.0 if stat.profile is None else float(np.sqrt(stat.profile).mean())


def profile_square(stat: Stat) -> float:
    """The mean over coordinates of ``profile``^2: a coordinate-mixture's fourth moment over its shape's (1 without one)."""
    return 1.0 if stat.profile is None else float(np.square(stat.profile).mean())


def profile_active(stat: Stat) -> float:
    """The fraction of coordinates that are not identically zero."""
    return 1.0 if stat.profile is None else float(np.count_nonzero(stat.profile)) / len(stat.profile)


def with_profile(stat: Stat, ms: np.ndarray) -> Stat:
    """``stat``'s per-use law with coordinate mean squares ``ms`` (over ``stat.rms``^2, any mean): its RMS rescaled to
    their mean, a flat profile dropped."""
    mean = float(np.mean(ms))
    if mean <= 0:
        return replace(stat, rms=0.0, abs_mean=0.0, profile=None)
    profile = np.asarray(ms, dtype=float) / mean
    flat = np.allclose(profile, 1.0, rtol=0.0, atol=1e-12)
    return replace(scaled(stat, math.sqrt(mean)), profile=None if flat else profile)


# a gradient whose radial share is exactly 1 by structure (`Stat.projected`)
UNPROJECTED = {"radial": 1.0, "projected": False, "oblique": False}


def summand_gradient(g: Stat, cosine: tuple[float | None, bool]) -> Stat:
    """``g`` handed to one summand of its forward tensor (``cosine``: its squared cosine with the sum and whether the
    split is oblique, `along.summand_cosines`): g's lost radial share times that cosine. Not derived (None) where either
    is not, or where g's share already came from an oblique split: its lost direction is then not its tensor's, and a
    radial share does not record which it is."""
    value, oblique = cosine
    if not g.projected:
        return g
    if g.radial is None or value is None or g.oblique:
        return replace(g, radial=None)
    return replace(g, radial=1.0 - (1.0 - g.radial) * value, oblique=oblique)


def gaussian(ms: float) -> Stat:
    """The statistics of a Gaussian tensor of mean square ``ms`` (a sum over many independent terms)."""
    return Stat(math.sqrt(max(ms, 0.0)))


def sum_kurtosis(a: Stat, b: Stat) -> float:
    """The kurtosis of a sum of independent tensors (odd cross moments dropped: both read as symmetric): (m4_a + 6 ms_a ms_b +
    m4_b) / (ms_a + ms_b)^2."""
    ma, mb = a.rms ** 2, b.rms ** 2
    return (a.kurt * ma ** 2 + 6 * ma * mb + b.kurt * mb ** 2) / (ma + mb) ** 2 if ma + mb > 0 else 3.0


def scaled(stat: Stat, factor: float) -> Stat:
    """``stat`` times a constant factor: RMS, a declared mean absolute value (an undeclared one stays undeclared) and
    atom floor scale, the kurtosis and the correlations do not."""
    atoms = {k: None if a is None else replace(a, floor=factor * factor * a.floor)
             for k, a in (("atom", stat.atom), ("row_atom", stat.row_atom))}
    return replace(stat, rms=abs(factor) * stat.rms, abs_mean=passed_abs(stat, factor), **atoms)


def passed_abs(stat: Stat, factor: float = 1.0) -> float | None:
    """The E|x| a pass-through of ``stat`` times ``factor`` declares: ``stat``'s declared one at that scale, none
    where ``stat`` declares none (a Gaussian's filled in would be read as evidence of its law, `use_law`)."""
    return None if stat.abs_mean is None else abs(factor) * stat.abs_mean


def product_abs(*factors: Stat, scale: float = 1.0) -> float | None:
    """The E|x| a product of independent factors times ``scale`` declares, E|a| E|b| ... (`Stat.known_abs`); none
    where a factor's is not known, or where at most one factor varies in magnitude (kurtosis not 1) and it declares
    none: the product is then that factor's law at another scale, a pass-through (`passed_abs`)."""
    varying = [f for f in factors if not math.isclose(f.kurt, 1.0)]
    known = [f.known_abs for f in factors]
    if None in known or (len(varying) <= 1 and all(f.abs_mean is None for f in varying)):
        return None
    return abs(scale) * math.prod(known)


def mixture_abs(parts: Sequence[Stat], mean: Callable = np.mean) -> float | None:
    """The E|x| a mixture of ``parts`` declares, the ``mean`` of theirs (`Stat.known_abs`); none where one is not
    known."""
    known = [part.known_abs for part in parts]
    return None if None in known else float(mean(known))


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
    # the map's input gradient: coupling is read at uniform weights only, W_z zero there
    out = gaussian_read(sc, to, replace(g, rms=math.sqrt(max(ms, 0.0)), mixed=True, score_rows=None, key_uses=None,
                                        along=INDEPENDENT, profile=None, coupled=None, **UNPROJECTED))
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
    out = replace(g, rms=g.rms * x.rms * math.sqrt(count), abs_mean=product_abs(g, x), kurt=g.kurt * x.kurt,
                  rho=uses.mean, rho_across=uses.across_mean, uses=uses,
                  loss_kernel=times_x(g.loss_kernel), share=g.share * sc.pair_correlation(x), score_rows=None)
    return out if count == 1 else gaussian_read(sc, to, replace(out, mixed=True))


def _unit_diagonal(m) -> np.ndarray:
    m = np.array(m, dtype=float)
    np.fill_diagonal(m, 1.0)
    return m


def mapped_uses(z: Uses, h: Callable) -> Uses:
    """The uses of a position-wise map's output whose correlation across uses is ``h`` (vectorised) of its input's ``z``,
    entry by entry (a use stays fully correlated with itself): two uses that held the same index (correlation 1) still do,
    two that did not now share only h(0), so the spread of the correlation shrinks by (1 - h(0))^2."""
    shrink = (1.0 - float(h(0.0))) ** 2
    spread = None if z.spread_within is None else shrink * z.spread_within
    return Uses(_unit_diagonal(h(z.within)), h(z.across_matrix), spread, shrink * z.spread_across)


def mapped_signal(sc: "StepContext", g: Stat, z: Uses, hd: Callable, factor: float, abs_mean: float,
                  kurt: float) -> Stat:
    """``g`` through a position-wise map's backward factor independent of it: RMS times ``factor``, the given mean absolute
    value and kurtosis, the correlation of two uses times that of their factors (``hd`` of the inputs' ``z``; a use's
    factor is fully correlated with itself, so the gradient's own diagonal stays), and a shared gradient keeps hd(0)."""
    gu = sc.uses_of(g)
    within, across = gu.within * _unit_diagonal(hd(z.within)), gu.across_matrix * hd(z.across_matrix)
    return replace(g, rms=g.rms * factor, abs_mean=abs_mean, kurt=kurt, rho=mean_offdiagonal(within),
                   rho_across=float(across.mean()), uses=Uses(within, across), share=g.share * float(hd(0.0)),
                   score_rows=None)


def _correlation(mixed: np.ndarray, parts: int) -> np.ndarray:
    """A combination of ``parts`` use correlations, its rounding clipped to [-1, 1] (the total's and the partial sums'
    errors grow with the parts, the weights' and products' once each: below 3 parts eps); beyond rounding the parts
    are no correlations of one law, refused."""
    excess = float(np.max(np.abs(mixed), initial=0.0)) - 1.0
    if not excess <= 3 * parts * np.finfo(float).eps:     # also a NaN
        raise FirstStepRefused(f"a mixed use correlation exceeds 1 by {excess:.3g}: its parts' correlations are not "
                               "of one law")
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
    if nu <= 0:
        return math.sqrt(k)
    if abs(nu - 2.0) < 1e-12:
        return chi_mean(k)
    return math.sqrt(k) * gamma_ratio(k / nu)


def varies(x: Stat) -> bool:
    """Whether ``x``'s entries vary per use: rms^2 (1 - mean^2) > 0 (an underived along or mean: read as varying); a
    value conditioned on the latent (`Stat.value`) does not."""
    # a deterministic tensor's mean ratio E y / RMS rounds within a few ulps of 1 (its square within 8)
    return x.rms > 0 and x.value is None and (x.along is None or x.along.mean is None
                          or x.along.mean ** 2 < 1.0 - 8 * np.finfo(float).eps)


def sum_flags(parts: Sequence[Stat], scales: Sequence[Mono | None] | None = None, ctx=None) -> dict:
    """`Stat.gated`, `Stat.random_gram`, `Stat.atom` and `Stat.row_atom` of a sum of independent tensors: gated where a
    nonzero part is; a random Gram where a nonzero part's is unless its init scale (``scales``, None: not derived)
    vanishes against another nonzero part's (`vanishes`); each kind of atom where a part has one (any part at it), its
    floor the parts' floors (a part without one: its other atom's floor, else its mean square)."""
    scales = [None] * len(parts) if scales is None else scales
    live = [(x, scale) for x, scale in zip(parts, scales) if x.rms > 0]

    def outweighed(scale):
        return scale is not None and any(other is not None and vanishes(ctx, scale - other) for _, other in live)

    def summed(kind, other):
        atoms = [getattr(x, kind) for x, _ in live if getattr(x, kind) is not None]
        if not atoms:
            return None
        floors = (getattr(x, kind) or getattr(x, other) or PointMass(0.0, x.rms ** 2) for x, _ in live)
        return PointMass(union_mass(atoms), sum(a.floor for a in floors))
    return {"gated": any(x.gated for x, _ in live),
            "random_gram": any(x.random_gram and not outweighed(scale) for x, scale in live),
            "atom": summed("atom", "row_atom"), "row_atom": summed("row_atom", "atom")}


def fixed_draw(op, rms: float) -> bool:
    """Whether ``op``'s own parameter makes its nonzero output's cross-position inner products a function of a
    fixed-size random draw (`Stat.random_gram`): a parameter drawn at init (not zero, constant, kept or pretrained)
    that is itself of fixed size (a bias over fixed dims, the same draw along every growing output dim; a fixed-size
    map on a growing carried axis, its Gram tr(W^T W S)) or whose outputs are (a fixed number of random features,
    whatever the input). Conservative where such a draw leaves the Gram alike (over-gates, never under)."""
    from .graph import total_size
    from .primitives import differs_at_init
    from .primitives.linear import drawn
    p = op.param
    return (p is not None and p.pretrained is None and differs_at_init(op) and drawn(p) and rms > 0
            and (not total_size(p.shape).powers or not total_size(op.output.dims).powers))


def vanishes(ctx, share: Mono | None) -> bool:
    """Whether a relative init scale ``share`` (None: not derived) vanishes along every axis the model grows along (its
    ratios' and the share's own)."""
    axes = set(ctx.ratios) | share.axes if share is not None else set()
    return bool(axes) and all(share.get(axis) < 0 for axis in axes)


def vanishing(ctx, tensor) -> bool:
    """Whether ``tensor``'s init scale under the model's rules vanishes (`vanishes`; not derived: False)."""
    return ctx.forward_scale is not None and vanishes(ctx, ctx.forward_scale(tensor.name))


def summand_scales(ctx, summands: Sequence[str], factor: Mono = ONE) -> list[Mono | None]:
    """Each summand tensor's init scale (`GraphModel.init_growth`; ``factor``: the last summand's multiplier), None
    where not derived."""
    scales = [None if ctx.init_growth is None else ctx.init_growth(name) for name in summands]
    scales[-1] = None if scales[-1] is None else scales[-1] + factor
    return scales


def union_mass(atoms: Sequence[PointMass]) -> float:
    """The probability that one of independent atoms is hit."""
    return 1.0 - math.prod(1.0 - a.mass for a in atoms)


def gamma_root(k: float, rms: float, kurt: float) -> float:
    """E sqrt(Sum_{u <= k} z_u^2) for k i.i.d. entries z of RMS ``rms`` and kurtosis ``kurt``: the energy's mean k ms and variance
    k (kurt - 1) ms^2 are matched by a Gamma law (shape k / (kurt - 1), scale (kurt - 1) ms), whose root mean is
    sqrt(scale) Gamma(shape + 1/2) / Gamma(shape). For a Gaussian (kurt 3) this IS the chi mean of claim `step_norm_mean`; a
    heavier-tailed entry (a gelu output: kurtosis 7) has a smaller root mean (measured: within 0.5% at k = 8, Gaussian 7% high)."""
    return rms * gamma_root_var(k, kurt - 1.0)


def chi2_mean(h: Callable[[float], float], ms: float, dof: float, eps: float) -> float:
    """E h(m) for m ~ ms chi^2_dof / dof (the mean square of dof i.i.d. Gaussian entries of mean square ``ms``) and h
    varying on the scale of m + eps (as 1 / (m + eps)). Quadrature over w = log(m / ms), whose density is proportional to
    exp(k (w - e^w + 1)), k = dof / 2: normalised by its own quadrature, split at the peak (w = 0), at +-1 and +-5 of
    its width 1/sqrt(k) and at m = eps. The limits drop under e^-40 of the density's mass (and, without eps, of E 1/m:
    w < -40 / (k - 1); m above 1e-300 ms cuts this short only for dof < 2.12). Without eps, E 1/m is infinite for
    dof <= 2 (refused)."""
    from scipy import integrate
    k = dof / 2.0
    if eps == 0 and k <= 1.0:
        raise FirstStepRefused(f"E 1/m of the mean square of {dof:g} Gaussian entries is infinite under the chi^2 law")
    width = 1.0 / math.sqrt(k)
    left = 40.0 / (k - 1.0 if eps == 0 else k) + 40.0 * width
    low = max(-left, math.log(1e-300))
    high = math.log1p(40.0 / k + 40.0 * width)
    cuts = {w for w in (-5 * width, -width, 0.0, width, 5 * width) if low < w < high}
    if eps > 0 and low < math.log(eps / ms) < high:
        cuts.add(math.log(eps / ms))
    bounds = [low, *sorted(cuts), high]

    def density(w):
        return math.exp(k * (w - math.expm1(w)))

    def integral(f):
        return sum(integrate.quad(f, a, b, epsabs=0.0, epsrel=1e-11, limit=400)[0] for a, b in zip(bounds, bounds[1:]))
    return integral(lambda w: h(ms * math.exp(w)) * density(w)) / integral(density)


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


def _binomial_column(n: float, k: int, p: float, delta: Stat, corr: float = 0.0, fixed: int = 0) -> Column:
    """``n`` columns each selected by ``fixed`` uses and a Binomial(k, p) count of others."""
    pmf = np.exp(_log_binom_pmf(k, p))
    root = float(sum(pmf[c] * sum_root(fixed + c, delta, corr) for c in range(k + 1)))
    pairs = k * (k - 1) * p * p + 2 * fixed * k * p + fixed * (fixed - 1)
    return Column(n, fixed + k * p + corr * pairs, root, 1.0 if fixed else 1.0 - float(pmf[0]))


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
    # E sqrt(Sum_u w_u) / sqrt(E w) of the uses' energies where integrated over a per-use latent (`latent.mixed_law`;
    # None: Gamma-matched from the kurtoses)
    root: float | None = None
    # the step context a first step read on the law's Gaussian ensemble states `GRADIENT_ENSEMBLE` in (None: none)
    context: StepContext | None = field(default=None, compare=False, repr=False)

    def __post_init__(self):
        p = self.delta.profile
        if p is not None and len(p) != self.rows:
            raise FirstStepRefused(f"a gradient law of {self.rows} rows whose signal has a profile over {len(p)} "
                                      "coordinates: its rows are not the signal's features")
        if p is not None and (self.mean or self.mean_sd):
            raise FirstStepRefused("a population gradient with a signal profile: its mean per row is not derived")

    @property
    def effective_uses(self) -> float:
        """The number of independent uses of equal strength with the gradient's variance: ``uses`` for uncorrelated uses,
        sum(Gamma o S) (`use_kernels.Coherence`) for correlated ones, times the parameter's copies per use (a scalar gain or
        weight is summed over every entry of its op's output too, independent terms)."""
        return self.uses if self.coherence is None else self.coherence.effective_uses * self.copies

    @property
    def copies(self) -> float:
        """The parameter's copies per use the coherence counts (`effective_uses`)."""
        c = self.coherence
        return self.uses / (c.batch * c.signals.seq) if c is not None and c.batch and c.signals is not None else 1.0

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
        return self.rows * profile_active(self.delta) * self.active_cols()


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
    mean of y's backward signal is sigma_J^2 y / R (R: `StepContext.loss_rows` over its `loss_seed`): the gradient of
    the expected loss is that of (sigma_J^2 / 2R) Sum_u |y_u|^2. A cross-entropy's softmax: other laws raise.
    ``energy_derivative``: d Sum_u |y_u|^2 / d theta_entry / 2 at init (an op's own rule: for a lerp's weight, the skip path's
    energy, -K ms(a) per output coordinate it scales); ``multiplier``: the parameter's forward multiplier."""
    if sc.law != "cross_entropy":
        raise FirstStepRefused(f"a population gradient under law {sc.law!r}: its linearisation reads a softmax")
    rows = sc.loss_rows / sc.loss_seed
    sigma2 = g.rms ** 2 * rows ** 2 / sc.loss_energy if sc.loss_energy else 0.0
    return multiplier * sigma2 * energy_derivative / rows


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
    and sqrt(K) for a constant input, or the law's own root over a latent (`GradientLaw.root`); a lookup's inputs are
    the given counts and the roots carry the signals' law (`sum_root`; claim `step_gain_gaussian`)."""
    if law.mean or law.mean_sd:
        entries = law.numel
        noise = math.sqrt(_noise_f2(law) / entries + law.mean_sd ** 2) if entries else 0.0
        return entries * folded_mean(law.mean, noise)
    k, d, x = abs(law.multiplier), law.delta, law.x
    c = STEP_GAIN_GAUSSIAN.value("sign_mean")
    columns = sum(col.count * col.root for col in law.columns)
    rows = law.rows * profile_root(d)                   # Sum_i sqrt(profile_i): row i's entries scale by its root
    if x is None:
        return rows * k * c * d.rms * columns
    if law.uses == 1:
        return rows * k * d.abs * columns
    root = gamma_root_var(law.effective_uses, max(d.kurt * x.kurt / 3.0 - 1.0, 0.0)) if law.root is None else law.root
    return rows * law.cols * k * c * d.rms * x.rms * root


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
    and ``fro`` = ||T(G)||_F."""
    gain: float
    fro: float
    # a spectral step: the coherence ratio R of its uses weighted by the map's mean response (`mean_response`; None: the
    # law's own, `use_kernels.Coherence.shared`, which an entrywise step has)
    shared: float | None = None
    template: Template | None = field(default=None, compare=False, repr=False)     # its S_D M for both blocks


INHERITED = object()        # a `StepRule` atom its output takes from its inputs (`inherited_atoms`)


def inherited_atoms(xs: Sequence[Stat]) -> dict:
    """An op's output atoms by default: each kind where an input has one, at their union mass with floor 0."""
    def kind(name):
        atoms = [getattr(x, name) for x in xs if getattr(x, name) is not None]
        return PointMass(union_mass(atoms)) if atoms else None
    return {"atom": kind("atom"), "row_atom": kind("row_atom")}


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
    # the rule derives its output's `Stat.along` (``along``) and its backward's along and radial; otherwise an output or
    # input gradient is independent along its fixed axes where all it is computed from is, and not derived else
    structured: bool = False
    along: Along | None = None
    gated: bool | None = None           # its output's `Stat.gated` (None: any input's)
    random_gram: bool | None = None     # its output's `Stat.random_gram` (None: any input's)
    atom: PointMass | None | object = INHERITED      # its output's `Stat.atom` (`INHERITED`: `inherited_atoms`)
    row_atom: PointMass | None | object = INHERITED  # its output's `Stat.row_atom` (likewise)
    row: object = None                  # its output's row law (`Stat.row`)
    white: bool = False                 # its output's `Stat.white`
    spectrum: np.ndarray | None = None  # its output's `Stat.spectrum` where no probe measured the output itself


def identity_rule(x: Stat, **rule) -> StepRule:
    """The rule of an op that executes as its input ``x``: every law declared or derived of x is its output's."""
    return StepRule(lambda g: (g,), abs_mean=x.abs_mean, kurt=x.kurt, inherit=True, structured=True, along=x.along,
                    row=x.row, white=x.white, spectrum=x.spectrum, **rule)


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
    loss_seed: float | None = None                      # its objective's seed at the shape (`objectives.at_shape`)
    law: str | None = None                              # its objective's law (`objectives.law`); None: not read
    stated: dict = field(default_factory=dict)          # the assumptions the rules applied (`state`), in order
    graph_inputs: dict = field(default_factory=dict)    # graph input tensor -> its statistics
    overridden_inputs: frozenset[str] = frozenset()      # graph inputs supplied through input_stats
    facts: object = None                                # the graph's `measurable.Facts` (`Primitive.certificates`)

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
        out = coherence(ux, ug, self.batch, g.gram, inputs, gamma=g.loss_kernel)
        if out.rounded:
            self.state(USE_TRACE_ROUNDING)
        return out

    def constant_uses(self, positions: int | None = None) -> Uses:
        """The uses of the constant 1 (a bias's input): fully correlated."""
        positions = self.seq_len if positions is None else positions
        return Uses(np.ones((positions, positions)), 1.0)

    def ones(self, positions: int | None = None) -> Stat:
        """The constant 1 as a parameter's input (a bias's): one magnitude, the same at every use."""
        positions = self.seq_len if positions is None else positions
        return Stat(1.0, 1.0, 1.0, 1.0, 1.0, self.constant_uses(positions), positions=positions, white=True,
                    row=IID_ROWS)

    def lookup_columns(self, tensor, uses: float, delta: Stat) -> tuple[Column, ...]:
        """The columns of a one-hot input tensor read by a lookup (`GradientLaw`): its encoding gives which index each position
        selects (tokens: i.i.d. over the unigram law, uniform by default, computed ids through their map; the position
        index: each of the first ``seq_len`` indices once per sequence)."""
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
        if tensor.ids is not None:      # computed ids: their map's rows, grouped by law and fixed reads; the rest none
            from .torch_ops import id_reads
            if (positions := round(uses / self.batch)) != _input_positions(tensor, self):
                raise ValueError(f"{tensor.name}: computed ids executed at {_input_positions(tensor, self)} positions, "
                                 f"read at {positions}")
            law, pads = id_reads(tensor, lambda d: self.ctx.numel((d,)), self.token_probs, positions)
            steady = int(round(uses)) - self.batch * sum(pads.values())    # the uses at a token's position
            groups = collections.Counter((float(p), self.batch * pads.get(row, 0)) for row, p in enumerate(law.tolist())
                                         if p > 0 or row in pads)
            active = sum(groups.values())
            return (*(_binomial_column(count, steady, p, delta, corr, fixed) for (p, fixed), count in groups.items()),
                    Column(n - active, 0.0, 0.0, 0.0))
        if self.token_probs is not None:
            if len(self.token_probs) != n:
                raise ValueError(f"token_probs has {len(self.token_probs)} entries for an input of size {n}")
            return token_columns(self.token_probs, uses, delta, corr)
        return uniform_token_columns(n, uses, delta, corr)


# ----- the transforms' first steps ------------------------------------------------------------------------------------

def ns_iterate(steps: int, t):
    """p^steps(t): Muon's executed quintic (the coefficients of claim `step_first_order_gain`) applied ``steps`` times
    (an array too)."""
    a, b, c = (float(STEP_FIRST_ORDER_GAIN.value(name)) for name in ("ns_a", "ns_b", "ns_c"))
    for _ in range(steps):
        t = a * t + b * t ** 3 + c * t ** 5
    return t


def _spectrum(stat: Stat | None, n: int) -> np.ndarray:
    """The relative eigenvalues (mean 1) of the covariance of ``stat``'s ``n`` feature coordinates: the probe's measured
    spectrum when it has one for this many features, else flat (independent coordinates)."""
    s = None if stat is None else stat.spectrum
    if s is None or len(s) != n:
        return np.ones(n)
    s = resolved(s)
    return s / s.mean() if s.mean() > 0 else np.ones(n)


GRADIENT_ENSEMBLE = Stated(
    "gradient ensemble equivalent",
    "a first step that reads more of its gradient than its entries' law (a spectral map's singular values and mean "
    "response; a row, column or factored normalisation, a post-step second moment or a Sinkhorn balance, and their "
    "action ratios) reads the deterministic equivalent of the law's Gaussian ensemble (`spectral_law`, "
    "`use_limit`): a row or column normalisation by a formula exact at every size (its forms by quadrature, no "
    "enclosure), the rest exact as rows and cols grow (a spectral map at fixed uses or in proportion to them; a "
    "post-step moment at fixed uses, refused past min(rows, cols) of them) and off by O(1 / size) at the shape's "
    "sizes, unbounded but for the power statistics, held inside the enclosure of the ensemble's exact moments "
    "(`gain_bounds`); a post-step moment over Muon's quintic is a few percent off at practical sizes, measured, "
    "not derived (tests/test_use_limit.py). The equivalent is normalised at E ||G||_F^2: a step that divides by "
    "each realisation's ||G||_F is refused where it holds singular values above it. A spectral step's coherence "
    "ratio reads the mean response alone: an estimate, not a bound (the response's fluctuation, of relative order "
    "uses / min(rows, cols) and the larger part past it, is not derived, and two parameters' overlap drops a "
    "covariance of either sign), as the energy, curvature and lr readings it enters. A width limit over rows or "
    "columns is off by O(1 / m_eff + 1 / n_eff) (effective counts (Sum v)^2 / Sum v^2), refused at 2 or fewer: a "
    "gate, not an accuracy. A row's or column's own use vector, a rank-one gradient's norm over several uses and "
    "an inverse step's size are read under `GAUSSIAN_USES`; other sums over independent rows, columns or entries "
    "are read Gaussian; a scale a row or column shares across uses is missed (docs/findings_log.md, 2026-11-04)")

GAUSSIAN_USES = Stated(
    "Gaussian use vectors",
    "a first step's gain, size or action ratio that reads a side's K-use vectors beyond second moments "
    "(`use_limit`'s readers, the sign and SGD steps' action ratios, an inverse step's size, a rank-one gradient's "
    "norm over several uses) takes them Gaussian. Assumed: no sum over the other axis averages a violation away. "
    "The law's statistics can only contradict it (`use_law`: kurtosis, a declared E|x| or atom; one magnitude on "
    "uncorrelated uses reads its constants); a violation at a Gaussian's kurtosis passes undeclared")

ISOTROPIC_ACTION = Stated(
    "isotropic action ratio",
    "a transform without a rule for its step's action on a use's input (`Transform.action_ratio`) reads the step as "
    "independent of that input, ratio 1: not derived for it, and low wherever the step keeps the gradient's row "
    "space (a row-normalised step on K flat independent uses of n inputs has 1 + (n - 1) / K)")

WHITE_USES = Stated(
    "uses' inputs white at the read",
    "a parameter's rms, curvature and greedy lr (its action ratio and coherent energy) read its inputs' coordinates "
    "as i.i.d. at the correlations S its uses carry. Derived for i.i.d. draws (a dense input, a lookup of "
    "independent Gaussian rows) and the constant 1 (`Stat.white`); assumed behind any other layer (a frozen map "
    "passes on its n_prev inputs' realised correlations, variance (1 + S^2) / n_prev more, not read). The ratios "
    "that read the coordinates' second moments admit them on a certificate (`white_inputs`)")

ISOLATED_VALUE = Stated(
    "isolated singular value fluctuation",
    "a singular value alone in its support component of the gradient's deterministic equivalent is read with an "
    "approximate finite-size motion (`SpectralLaw.values`): a rank-one gradient's norm is a Gamma at its Gaussian "
    "forms' mean and variance, its own law (a chi^2) only for flat parts (`GAUSSIAN_USES`); a value above a bulk "
    "moves as the product of the norms along its direction, Gaussian forms whatever the sides' statistics (unlike "
    "the rank-one norm, not refused off them), to leading order, the bulk's coupling to it dropped, and its "
    "component's unit mass is the equivalent's evidence that it is one value, not a proof (near the transition "
    "where it joins the bulk neither holds); no error bound")

KURTOSIS_NORM = Stated(
    "rank-one norm at a side's kurtosis",
    "on one use ||G||_F is |k| ||delta|| ||x||, the sides independent; a side of i.i.d. coordinates that are not "
    "Gaussian (`IID_ROWS`) has its squared norm's mean and variance exactly, from its RMS and kurtosis, and is "
    "read Gamma at them: an approximation inside the two-moment enclosure (`spectral_law.moment_bounds`), exact "
    "for one magnitude")

EXACT_MOMENTS = 6       # the ensemble's exact trace moments the enclosed bounds read (`gaussian_moments`)


def _row_scale(law: GradientLaw) -> np.ndarray:
    """The rows' relative variances in the ensemble: the signal's coordinate profile, else its covariance spectrum
    (`_spectrum`)."""
    spectrum = _spectrum(law.delta, law.rows)
    if law.delta.profile is None:
        return spectrum
    if not np.allclose(spectrum, 1.0):
        raise FirstStepRefused("a probe's covariance spectrum of a signal with a coordinate profile: not composed")
    return law.delta.profile


def _psd(matrix: np.ndarray) -> np.ndarray:
    """A use covariance's positive semidefinite part (its rounding and a clipped model's negative directions dropped)."""
    w, v = np.linalg.eigh((matrix + matrix.T) / 2)
    return (v * np.clip(w, 0.0, None)) @ v.T


@dataclass(frozen=True)
class UseSpace:
    """An invariant subspace of the K x K use covariances I_B (x) E + 1 1^T (x) F (`use_kernels.Block`): they act on
    it, ``count`` times, as the T x T matrices ``signals`` and ``inputs``. ``root`` and ``inverse_root`` take the
    signals' range to and from its whitened coordinates, in which the population C_d^1/2 C_x C_d^1/2 has
    eigenvalues ``population`` and eigenvectors ``basis``; an eigenvalue the eigensolver cannot tell from zero is
    zero (`spectral_law.resolved`), every other positive one a mode."""
    count: float
    signals: np.ndarray
    inputs: np.ndarray
    root: np.ndarray
    inverse_root: np.ndarray
    population: np.ndarray
    basis: np.ndarray


def use_spaces(law: GradientLaw) -> list[UseSpace]:
    """The invariant subspaces of a dense law's uses: the differences between sequences (B - 1 times) and their mean
    (once); one flat space of K where the law carries no correlations of its uses."""
    k = int(round(law.uses))
    coh = law.coherence
    if coh is None or coh.inputs is None or coh.batch * coh.inputs.seq != k:
        blocks = [(float(k), np.eye(1), np.eye(1))]
    else:
        d, x = Block.of(coh.signals, coh.batch), Block.of(coh.inputs, coh.batch)
        blocks = [(coh.batch - 1.0, _psd(d.e), _psd(x.e)),
                  (1.0, _psd(d.e + coh.batch * d.f), _psd(x.e + coh.batch * x.f))]
    out = []
    for count, signals, inputs in blocks:
        if count > 0:
            w, v = np.linalg.eigh(signals)
            kept = resolved(w) > 0
            root, inverse_root = v[:, kept] * np.sqrt(w[kept]), v[:, kept] / np.sqrt(w[kept])
            population, basis = np.linalg.eigh(root.T @ inputs @ root)
            out.append(UseSpace(count, signals, inputs, root, inverse_root, resolved(population), basis))
    return out


def _side_forms(law: GradientLaw) -> tuple[np.ndarray, ...]:
    """The relative variances of the ensemble's sides: the rows' (a lookup's: the signal's coordinate profile), and a
    dense law's inputs'."""
    if law.x is None:
        return (np.ones(int(law.rows)) if law.delta.profile is None else law.delta.profile,)
    return _row_scale(law), _spectrum(law.x, int(law.cols))


def gradient_ensemble(law: GradientLaw) -> tuple[Spectrum, tuple[Spectrum, ...]] | None:
    """The Gaussian ensemble of the summed gradient as `spectral_law.spectral_law` takes it: G = k Delta X^T with
    Delta (rows x K) and X (cols x K) Gaussian over the K uses, their use covariances the law's (the population is
    that of C_d^1/2 C_x C_d^1/2), their rows' variances the signal's coordinate profile or a probe's covariance
    spectrum (`_row_scale`, `_spectrum`); a lookup: independent Gaussian columns with the active columns' energies.
    None: the gradient is zero."""
    if law.x is None:
        base = Spectrum.of([c.energy / c.active if c.active else 0.0 for c in law.columns],
                           [round(c.count * c.active) for c in law.columns])
    else:
        spaces = use_spaces(law)
        base = Spectrum.of(np.concatenate([s.population for s in spaces]),
                           np.concatenate([np.full(len(s.population), s.count) for s in spaces]))
    factors = tuple(Spectrum.of(form) for form in _side_forms(law))
    return (base, factors) if base.values and all(x.values for x in factors) else None


def gradient_spectrum(law: GradientLaw) -> tuple[SpectralLaw | None, float]:
    """The law of the summed gradient's singular values (`spectral_law.SpectralLaw`: squared, over ||G||_F^2) and
    sqrt(E ||G||_F^2): the deterministic equivalent of its Gaussian ensemble (`gradient_ensemble`); None for a zero
    gradient. A spectral transform's first step is a function of it. States `GRADIENT_ENSEMBLE` in the law's step
    context, and `ISOLATED_VALUE` where a single value's motion is approximate (`SpectralLaw.matched`). A population mean
    (`GradientLaw.mean`) is a rank-one part the ensemble does not carry: refused."""
    if law.mean or law.mean_sd:
        raise FirstStepRefused("a spectral first step of a gradient with a population mean: its rank-one part is "
                               "not in the gradient's ensemble")
    frob = math.sqrt(law.grad_f2())
    ensemble = gradient_ensemble(law)
    if ensemble is None or frob <= 0:
        return None, 0.0
    spectrum = spectral_law(*ensemble)
    if spectrum.single.any():
        spectrum = _single_norms(law, spectrum)
    if law.context is not None:
        law.context.state(GRADIENT_ENSEMBLE)
        if spectrum.matched:
            law.context.state(ISOLATED_VALUE)
    return spectrum, frob


def _one_use(law: GradientLaw) -> bool:
    """Whether the gradient is one outer product |k| delta x^T: one use (a lookup's: one live column, of a fixed
    entry), ||G||_F then |k| ||delta|| ||x|| on each side's own coordinates."""
    live = 1 if law.x is not None else sum(round(c.count * c.active) for c in law.columns)
    return round(law.uses) <= 1 and live == 1       # the uses the ensemble holds (`use_spaces`)


def norm_shape(stat: Stat, name: str, form: np.ndarray, shape: float) -> float:
    """The Gamma shape of one use's squared norm over a side (``name``) whose Gaussian form has ``shape``, admitted on
    the side's row law alone (`Stat.row`): a fixed norm (`FIXED_ROWS`: infinite), i.i.d. Gaussian coordinates (the
    form's chi^2), i.i.d. coordinates of another law (`IID_ROWS`: the form's variance times (kurt - 1) / 2, exact;
    one magnitude: fixed), the last two on their own coordinates (a coordinate profile scales them; a probe
    spectrum's eigenbasis mixes them). Any other side is refused: its squared norm's law is not derived."""
    if stat.row == FIXED_ROWS:
        return math.inf
    if stat.row not in INDEPENDENT_ROWS:
        raise FirstStepRefused(
            f"a rank-one gradient's norm over {name} whose squared norm's law is not derived (row law {stat.row!r}: "
            "neither a fixed norm nor i.i.d. coordinates; a scale they share or a covariance moves its variance)")
    if stat.spectrum is not None and not np.allclose(form, form[0]):
        raise FirstStepRefused(f"a rank-one gradient's norm over {name} of i.i.d. coordinates under a probe spectrum: "
                               "its eigenbasis mixes them")
    if stat.row == GAUSSIAN_ROWS:
        return shape
    return math.inf if math.isclose(stat.kurt, 1.0) else shape * 2 / (stat.kurt - 1)


def _single_norms(law: GradientLaw, spectrum: SpectralLaw) -> SpectralLaw:
    """``spectrum`` at the law's sides where it is a rank-one gradient's (a value above a bulk keeps its Gaussian
    forms on any sides, a leading-order reading already: `ISOLATED_VALUE`). Its forms are Gaussian ones: over several
    uses they mix a side's coordinates, so every side is judged (`gaussian_sides`). On one use each squared norm is
    its side's own (`norm_shape`), nothing assumed of it: `KURTOSIS_NORM` states the Gamma read at an exact mean and
    variance, ``matched`` a Gaussian side's under a coordinate profile."""
    from .use_limit import SIDES
    if spectrum.rank != 1:
        return spectrum
    if not _one_use(law):
        gaussian_sides(law, "a rank-one gradient's norm over several uses")
        return spectrum
    sides = (law.delta,) if law.x is None else (law.delta, law.x)
    forms = _side_forms(law)
    norms = tuple(norm_shape(stat, name, form, shape)
                  for stat, name, form, shape in zip(sides, SIDES[:len(sides)], forms, spectrum.norms, strict=True))
    if law.context is not None and any(stat.row == IID_ROWS and math.isfinite(shape)
                                       for stat, shape in zip(sides, norms, strict=True)):
        law.context.state(KURTOSIS_NORM)
    matched = any(stat.row == GAUSSIAN_ROWS and not np.allclose(form, form[0])
                  for stat, form in zip(sides, forms, strict=True))
    return replace(spectrum, norms=norms, matched=matched)


def _own_norm(law: GradientLaw, spectrum: SpectralLaw, step: str) -> None:
    """Refuses ``step``, which divides the gradient by each realisation's ||G||_F, where the equivalent holds
    singular values above ||G||_F: it is normalised at E ||G||_F^2, which the realisations' norms do not
    concentrate at there (few singular values at small sizes), and the step's map is its executed one on
    s / ||G||_F <= 1 only. A single value is read at its own realisation's norm (`SpectralLaw.values`)."""
    above = float(spectrum.weights[spectrum.tau > 1.0].sum())
    if above > 0:
        raise FirstStepRefused(
            f"{step} on a {law.rows:g} x {law.cols:g} gradient of {law.uses:g} uses: its deterministic equivalent, "
            f"normalised at E ||G||_F^2, holds {above:.2g} of its {spectrum.rank:g} singular values above ||G||_F, "
            "and the step divides by each realisation's own norm (the law normalised per realisation is not derived)")


def gain_bounds(law: GradientLaw, exponent: float) -> tuple[float, float] | None:
    """An enclosure of E Sum_j s_j^(2 exponent) over the gradient's Gaussian ensemble at its finite sizes: the
    Gauss and Gauss-Radau rules of its `EXACT_MOMENTS` exact trace moments (`gaussian_moments.power_bounds`), for
    the ensemble whose spectra and E ||G||_F^2 are exactly the floats given (their rationals throughout). The
    Gaussian ensemble's alone: a side of another kurtosis moves the moments at O((kurt - 3) / size), the order of the
    equivalent's own error (`GRADIENT_ENSEMBLE`). One use (`_one_use`) is enclosed on its sides' own laws instead:
    E ||G||_F^(2 exponent) is the product of the sides' moments, each between the two-moment ends of its exact
    variance (`norm_shape`, `spectral_law.moment_bounds`; a fixed norm: one value). None for a zero gradient or an
    exponent <= 0; refused where the moments do not enclose it (ill-conditioned, or an exponent past them)."""
    ensemble = gradient_ensemble(law)
    if ensemble is None or exponent <= 0:
        return None
    if _one_use(law):
        spectrum, frob = gradient_spectrum(law)
        if spectrum is None:
            return None
        try:
            ends = [moment_bounds(shape, exponent) for shape in spectrum.norms]
        except ValueError as error:
            raise FirstStepRefused(
                f"no enclosure of E ||G||_F^{2 * exponent:g} from a side's variance: {error}") from error
        return tuple(frob ** (2 * exponent) * math.prod(end) for end in zip(*ends, strict=True))
    base, factors = ensemble
    rows, cols, *uses = ((x.values, x.counts) for x in (*factors, base))
    moments = trace_moments(EXACT_MOMENTS, rows, cols, *uses)
    unit = Fraction(law.grad_f2()) / moments[0]
    rank = min(base.size, *(x.size for x in factors))
    try:
        return power_bounds(exponent, rank, [moment * unit ** k for k, moment in enumerate(moments, start=1)])
    except ValueError as error:
        raise FirstStepRefused(f"no enclosure of E Sum_j s_j^{2 * exponent:g} from the gradient ensemble's "
                               f"{EXACT_MOMENTS} exact moments: {error}") from error


def inverse_square_sum(law: GradientLaw) -> float:
    """E Sum_j s_j^-2 of the gradient's Gaussian ensemble, exactly, where its uses (a lookup's live columns) are its
    rank and its factors flat: each Gaussian factor's Gram is a Wishart of d degrees on those N directions, whose
    inverse has mean 1 / (d - N - 1), so E tr (G G^T)^-1 = tr(C^-1) / prod_i x_i (d_i - N - 1) on the population C.
    Infinite for d <= N + 1, and no closed form past the rank or under a non-flat factor: refused. The identity is
    the Gaussian factors' alone (an inverse moment reads the smallest singular values, which no sum averages), so
    every side is judged (`gaussian_sides`)."""
    base, factors = gradient_ensemble(law)
    margins = [x.size - base.size - 1 for x in factors]
    if min(margins) <= 0 or any(len(x.values) > 1 for x in factors):
        raise FirstStepRefused(f"the expected size of an inverse spectral step on {base.size:g} uses of factors of "
                               f"sizes {', '.join(f'{x.size:g}' for x in factors)}: infinite within one of the rank "
                               "plus one, and not derived past the rank or under a non-flat factor")
    gaussian_sides(law, "the expected size of an inverse spectral step")
    inverse = sum(c / v for v, c in zip(base.values, base.counts)) / math.prod(
        m * x.values[0] for m, x in zip(margins, factors))
    energy = base.size * base.moment(1) * math.prod(x.size * x.values[0] for x in factors)
    return inverse * energy / law.grad_f2()


def mean_response(law: GradientLaw, spectrum: SpectralLaw, chi: Callable,
                  power: float) -> tuple[float | None, Template | None]:
    """The coherence ratio R = K tr((S M)^2) / tr(S M)^2 of a spectral step F = U f(S) V^T on correlated uses (as
    `use_kernels.Coherence.shared`, the inputs' Gram S replaced by the step's mean response) and its template S M.
    By Stein's lemma the mean of the step's output at use q given the loss gradient is Sum_u (x_q^T D x_u) times the
    Jacobian of use u applied to its loss gradient, D_jl = Sum_i dF_ij / dG_il the map's partial divergence; over the
    signals, C_d E[X^T D X] = E[Delta^T R^-1 F(G) X] exactly (R the rows' variances), which for flat rows is
    E chi(W_d W_x), chi(s^2) = s f(s), W = Delta^T Delta, X^T X. Its deterministic equivalent is chi over the
    singular values each population eigenvector carries, weighted as the rows' response (`SpectralLaw.carried`), so
    S = C_d^-1/2 chi^(C_d^1/2 C_x C_d^1/2) C_d^-1/2: an orthogonalising map responds little along a direction all
    uses share. S is this mean, never a mean of per-draw X^T D X (infinite for f(0) != 0 where the singular values
    reach 0). ``chi``: of tau, at any scale, times (||G||_F^2 / E ||G||_F^2)^``power``.
    The mean response alone, so R is an estimate, not a bound (`GRADIENT_ENSEMBLE`), read at least 1 as
    `Coherence.shared`. None where the law carries no correlations of its uses (its own R applies)."""
    coh = law.coherence
    if law.x is None or coh is None or coh.inputs is None or coh.batch * coh.inputs.seq != int(round(law.uses)):
        return None, None
    carried = dict(zip(spectrum.population.values, spectrum.carried(chi, power)))
    gram = Block.of(law.delta.gram if law.delta.gram is not None else coh.signals, coh.batch)
    spaces = use_spaces(law)
    grams = [gram.e, gram.e + coh.batch * gram.f][-len(spaces):]
    responses = []
    for space, m in zip(spaces, grams):
        to_basis = space.inverse_root @ space.basis
        values = np.array([carried.get(float(c), 0.0) for c in space.population])
        responses.append((to_basis * values) @ to_basis.T @ m)
    tr = sum(space.count * float(np.trace(sm)) for space, sm in zip(spaces, responses))
    if tr <= 0:
        return None, None
    square = sum(space.count * float(np.trace(sm @ sm)) for space, sm in zip(spaces, responses))
    mean = responses[-1]
    differences = responses[0] if len(responses) > 1 else mean
    block = Block(differences, (mean - differences) / coh.batch, coh.batch)
    return max(law.uses * square / tr ** 2, 1.0), Template(block, block, tr)


def muon_spectrum_response(law: GradientLaw, steps: int = 5) -> StepResponse:
    """Muon's first step on a gradient of K uses: the gradient's singular values s_j (`gradient_spectrum`) go through the
    executed quintic, so <G, NS(G)> = Sum_j s_j p^steps(t_j) and ||NS(G)||_F^2 = Sum_j p^steps(t_j)^2 with t_j = s_j / ||G||_F
    (claim `newton_schulz_spectral`; one use is rank one, t = 1, p^5(1) = 0.6964: claim `step_first_order_gain`). p^5 is not
    monotone (it oscillates between 0.6 and 1.2), so the spectrum's spread matters, not only its mean."""
    spectrum, frob = gradient_spectrum(law)
    if spectrum is None:
        return StepResponse(0.0, 0.0)
    _own_norm(law, spectrum, "Muon's quintic")

    def gain(tau):
        return np.sqrt(tau) * ns_iterate(steps, np.sqrt(tau))
    shared, template = mean_response(law, spectrum, gain, 0.5)
    size = math.sqrt(spectrum.sum(lambda tau: ns_iterate(steps, np.sqrt(tau)) ** 2))
    return StepResponse(frob * spectrum.sum(gain, 0.5), size, shared, template)


def muon_rank_cap_range(law: GradientLaw, steps: int = NEWTON_SCHULZ_STEPS,
                        eps: float = NEWTON_SCHULZ_EPS) -> tuple[float, float]:
    """The bracket lo sqrt(E #{d_j >= delta^2}) <= sqrt(E ||NS(G)||_F^2) <= hi sqrt(rank G) of claim `muon_rank_cap`
    (any gradient; the lower bound needs its ``steps``, else 0), d_j = (s_j / (||G||_F + eps))^2, ``steps`` and
    ``eps`` by default `newton_schulz.orthogonalise`'s. The upper end is the claim's; the lower end is an estimate
    of the claim's, its count read on `gradient_spectrum`'s law (not bounded; 1-4% high on flat ensembles of 8-32
    uses, rows and cols against the executed count, tests/test_executed_norm.py) with the damping
    ||G||_F / (||G||_F + eps) at the gradient's rms norm sqrt(`law.grad_f2()`): the backward is seeded with the
    mean loss's gradient (loss_ms = raw / (loss_rows D)^2, as `torch_model.loss_fn`), so eps is added in its
    units."""
    hi, lo, delta = (float(MUON_RANK_CAP.value(k)) for k in ("hi", "lo", "delta"))
    spectrum, frob = gradient_spectrum(law)
    if spectrum is None:
        return 0.0, 0.0
    _own_norm(law, spectrum, "Muon's rank cap")
    damped = (frob / (frob + eps)) ** 2
    band = spectrum.sum(lambda tau: tau * damped >= delta ** 2) if steps >= MUON_RANK_CAP.value("steps") else 0.0
    return lo * math.sqrt(band), hi * math.sqrt(spectrum.rank)


def spectral_response(law: GradientLaw, power: float) -> StepResponse:
    """The first step of a transform that maps each singular value s_j of the gradient to s_j^power (the same singular
    vectors): <G, T(G)> = Sum_j s_j^(1 + power), ||T(G)||_F^2 = Sum_j s_j^(2 power), over the law of `gradient_spectrum`;
    the singular directions the gradient does not have stay zero. The gain, and the size of a positive power, are
    held inside their enclosures (`gain_bounds`). A negative power reads the smallest singular values, whose
    law at the sizes the equivalent does not carry (its error there is O(1 / gap), gap the next size less the rank):
    power -1 is exact instead (gain the rank, size `inverse_square_sum`), any other refused."""
    spectrum, frob = gradient_spectrum(law)
    if spectrum is None:
        return StepResponse(0.0, 0.0)
    if power < 0:
        if power != -1:
            raise FirstStepRefused(f"a spectral step s -> s^{power:g}: a negative power's size reads the smallest "
                                   "singular values, whose law at the gradient's sizes is derived for power -1 only")
        return StepResponse(spectrum.rank, math.sqrt(inverse_square_sum(law)),
                            *mean_response(law, spectrum, np.ones_like, 0.0))
    exponent = (1 + power) / 2

    def gain(tau):
        return tau ** exponent
    value = frob ** (1 + power) * spectrum.sum(gain, exponent)
    bounds = gain_bounds(law, exponent)
    if bounds is not None:
        value = min(max(value, bounds[0]), bounds[1])
    size = spectrum.rank if power == 0 else frob ** (2 * power) * spectrum.sum(lambda tau: tau ** power, power)
    size_bounds = gain_bounds(law, power)
    if size_bounds is not None:
        size = min(max(size, size_bounds[0]), size_bounds[1])
    shared, template = mean_response(law, spectrum, gain, exponent)
    return StepResponse(value, math.sqrt(size), shared, template)


def _use_ensemble(law: GradientLaw):
    """The law's Gaussian ensemble as `use_limit` reads it, (spaces, rows, cols, scale): its uses' invariant subspaces
    (`use_spaces`; None for a lookup's independent columns), the rows' and columns' relative variances (as
    `gradient_ensemble`'s; a lookup's active columns' energies, zero for the rest) and the gradient's scale per unit
    of them, sqrt(E ||G||_F^2 over the unit ensemble's): |k| rms(delta) rms(x) for a dense law, and a lookup's whole
    energy on its rounded count of active columns; None for a zero gradient. States `GRADIENT_ENSEMBLE`."""
    if law.mean or law.mean_sd:
        raise FirstStepRefused("a first step read in its uses' width limit (`use_limit`) of a gradient with a "
                               "population mean: its rows' norms are noncentral, whose means are no Gaussian "
                               "quadratic form's")
    if law.grad_f2() <= 0:
        return None
    if law.context is not None:
        law.context.state(GRADIENT_ENSEMBLE)
    if law.x is not None:
        spaces = use_spaces(law)
        rows, cols = _row_scale(law), _spectrum(law.x, int(law.cols))
        energy = rows.sum() * cols.sum() * sum(space.count * space.population.sum() for space in spaces)
        return [(space.count, space.signals, space.inputs) for space in spaces], rows, cols, math.sqrt(
            law.grad_f2() / energy)
    cols = np.zeros(int(round(law.cols)))
    active = [c.energy / c.active for c in law.columns for _ in range(round(c.count * c.active))]
    if not active:
        return None
    cols[:len(active)] = active
    rows = np.ones(law.rows) if law.delta.profile is None else law.delta.profile
    return None, rows, cols, math.sqrt(law.grad_f2() / (rows.sum() * cols.sum()))


def _mean_abs(stat: Stat, ratio: float) -> bool:
    """``stat``'s declared E|x| is ``ratio`` times its RMS (none declared: no evidence against it)."""
    return stat.abs_mean is None or math.isclose(stat.abs_mean, ratio * stat.rms)


def _uncontradicted(stat: Stat) -> str | None:
    """`use_law`'s reading of one side's statistics, None where they contradict both readings."""
    from .use_limit import CONSTANT, GAUSSIAN
    atom = stat.atom or stat.row_atom
    if math.isclose(stat.kurt, 1.0) and _mean_abs(stat, 1.0) and atom is None and stat.spectrum is None:
        return CONSTANT
    if math.isclose(stat.kurt, 3.0) and _mean_abs(stat, sign_mean()) and atom is None:
        return GAUSSIAN
    return None


def gaussian_sides(law: GradientLaw, reading: str, sides: tuple[int, ...] | None = None) -> None:
    """``reading`` takes the law's use vectors Gaussian on ``sides`` (None: each side it has, the signals' and a
    dense law's inputs'): judged as the readers of `use_limit` are (`use_law`; a side of one magnitude refused too,
    the reading having no form for it), `GAUSSIAN_USES` stated."""
    from .use_limit import GAUSSIAN, SIDES
    for side in range(1 if law.x is None else 2) if sides is None else sides:
        if use_law(law, side) != GAUSSIAN:
            raise FirstStepRefused(f"{reading}: read for Gaussian {SIDES[side]} only, not ones of constant magnitude")
    if law.context is not None:
        law.context.state(GAUSSIAN_USES)


def _own_basis(stat: Stat) -> bool:
    """Whether nothing declared mixes or rescales ``stat``'s coordinates: no probe spectrum or profile that is not
    flat (a spectrum of any length: its eigenbasis is not the coordinates')."""
    return all(part is None or np.allclose(part, np.mean(part), atol=0.0) for part in (stat.spectrum, stat.profile))


def own_fourth(law: GradientLaw) -> float:
    """E ||x||^4 / (E ||x||^2)^2 of one dense use's inputs, on their row law alone (`norm_shape`: 1 for a fixed
    norm, 1 + (kurt - 1) / n for i.i.d. coordinates) in their own basis; refused otherwise."""
    if not _own_basis(law.x):
        raise FirstStepRefused("SGD's action ratio on one use of inputs under a probe spectrum or profile that is "
                               "not flat: their squared norm's law in that basis is not derived")
    return 1.0 + 1.0 / norm_shape(law.x, "inputs", np.ones(int(law.cols)), law.cols / 2)


def own_magnitude(law: GradientLaw, reading: str) -> float:
    """E|x| / rms of one dense use's inputs for ``reading``, which sums their magnitudes: admitted on i.i.d.
    coordinates (`INDEPENDENT_ROWS`) in their own basis whose E|x| the law fixes (declared, one magnitude's, a
    Gaussian's for `GAUSSIAN_ROWS`); refused otherwise, a Gaussian's kurtosis making no law Gaussian."""
    x = law.x
    gaussian = x.row == GAUSSIAN_ROWS
    known = x.abs_mean if x.abs_mean is not None else x.rms if math.isclose(x.kurt, 1.0) else None
    if x.row not in INDEPENDENT_ROWS or not _own_basis(x) or not x.rms or not (gaussian or known is not None):
        raise FirstStepRefused(
            f"{reading} on one use: it reads (Sum_j |x_j|)^2 on the inputs' own coordinates, i.i.d. with a known "
            f"E|x| (row law {x.row!r}, E|x| " + ("not declared" if known is None else f"{known:.3g}") + "): not "
            "derived for these inputs")
    return sign_mean() if gaussian else known / x.rms


def white_inputs(law: GradientLaw, reading: str) -> None:
    """Admits ``reading``, which takes the inputs' coordinates white, on a certificate: one column, or i.i.d.
    coordinates (`INDEPENDENT_ROWS`) of zero mean (Gaussian rows'; a declared law's by `Stat.along`) in their own
    basis (`_own_basis`). Refused otherwise: uncorrelated coordinates may share a scale, and centred ones a mean."""
    x = law.x
    if law.cols == 1:
        return
    mean = x.along.mean if x.row == IID_ROWS and x.along is not None and x.along.cov is None else None
    centred = x.row == GAUSSIAN_ROWS or (mean is not None and math.isclose(mean, 0.0, abs_tol=1e-12))
    if not centred or not _own_basis(x):
        raise FirstStepRefused(
            f"{reading} on inputs not derived white: it admits i.i.d. coordinates of zero mean in their own basis "
            f"(row law {x.row!r}, " + ("no probe spectrum" if x.spectrum is None else "a probe spectrum")
            + "); coordinates that are only uncorrelated may share a scale, and a mean is a raw second moment")


def nowhere_zero(stat: Stat) -> bool:
    """Whether every entry of ``stat`` is nonzero at every draw, by its row law: i.i.d. Gaussian entries, or i.i.d.
    draws of a declared law of one magnitude or without an atom."""
    atomless = stat.atom is None and stat.row_atom is None
    return bool(stat.rms) and (stat.row == GAUSSIAN_ROWS and atomless
                               or stat.row == IID_ROWS and (atomless or math.isclose(stat.kurt, 1.0)))


def never_zero(stat: Stat) -> bool:
    """Whether ``stat``'s row is a nonzero vector at every draw: a fixed norm, or entries `nowhere_zero`."""
    return bool(stat.rms) and (stat.row == FIXED_ROWS or nowhere_zero(stat))


def one_magnitude(stat: Stat) -> bool:
    """Whether every entry of ``stat`` has the same magnitude at every draw: i.i.d. draws of a law of kurtosis 1."""
    return bool(stat.rms) and stat.row == IID_ROWS and math.isclose(stat.kurt, 1.0)


def one_dense_use(law: GradientLaw, certified: Callable[[Stat], bool]) -> bool:
    """Whether ``law`` is one dense use whose signals and inputs both hold the certificate ``certified``."""
    return law.x is not None and law.uses == 1 and certified(law.delta) and certified(law.x)


def fixed_support(law: GradientLaw, reading: str, sides: tuple[int, ...] = (0, 1)) -> None:
    """Admits ``reading``, of a step that is a sign step rescaled by the realised count of nonzero entries on
    ``sides`` (0: the signals, 1: the inputs), where each such side's entries are `nowhere_zero`: the count is then
    the side's size at every draw. Refused otherwise (the inputs' count changes the ratio; the signals' cancels in
    it, but the step vanishes where every signal is zero, which its size does not read)."""
    from .use_limit import SIDES
    for side in sides:
        if not nowhere_zero((law.delta, law.x)[side]):
            raise FirstStepRefused(
                f"{reading}: the step is the sign step over the root of its {SIDES[side]}' realised nonzero count, "
                "fixed only where no entry can be zero (i.i.d. Gaussian entries, or a declared i.i.d. law without "
                f"an atom; row law {(law.delta, law.x)[side].row!r}); the ratio under that per-draw normalisation "
                "is not derived")


def use_law(law: GradientLaw, side: int) -> str:
    """The signals' (``side`` 0) or the inputs' (1) use-vector law as `use_limit` takes it, from the dense law's
    statistics: `use_limit.CONSTANT` for entries of one magnitude (kurtosis 1: E x^4 = (E x^2)^2 only then) in their
    own coordinates (no probe spectrum, whose eigenbasis mixes them), `use_limit.GAUSSIAN` where nothing contradicts
    it (`GAUSSIAN_USES`: assumed); refused where the kurtosis, the mean absolute value or a declared atom does, the
    vectors' law not being carried."""
    from .use_limit import SIDES
    stat = (law.delta, law.x)[side]
    if (taken := _uncontradicted(stat)) is not None:
        return taken
    atom = stat.atom or stat.row_atom
    raise FirstStepRefused(
        f"a first step read on the use vectors of {law.uses:g} uses whose {SIDES[side]} have kurtosis "
        f"{stat.kurt:.3g}" + ("" if stat.abs_mean is None else f", E|x| / rms {stat.abs_mean / stat.rms:.3g}")
        + ("" if atom is None else f", an atom of mass {atom.mass:.3g}") + ": neither a Gaussian's (3, "
        f"{sign_mean():.3g}, no atom) nor one magnitude's in its own coordinates; the reading is a function "
        "of each row's and column's use vector, whose law is not derived (Gaussian premise contradicted)")


@dataclass
class UseLaws:
    """A dense law's use-vector laws, asked side by side as a `use_limit` formula reads them (`use_law`; of G^T where
    ``transposed``): a side no formula reads is never judged. ``gaussian``: whether a side read so far was taken
    Gaussian, which the reader states (`GAUSSIAN_USES`)."""
    law: GradientLaw
    transposed: bool = False
    gaussian: bool = False

    def __getitem__(self, side: int) -> str:
        from .use_limit import GAUSSIAN
        taken = use_law(self.law, 1 - side if self.transposed else side)
        self.gaussian = self.gaussian or taken == GAUSSIAN
        return taken


def _read(law: GradientLaw, read: Callable, transposed: bool = False):
    """``read(spaces, rows, cols, laws=)`` (`use_limit`) on the law's ensemble (`_use_ensemble`; of G^T where
    ``transposed``) and the ensemble's scale, None for a zero gradient; a dense law's sides are judged as the formula
    reads them (`UseLaws`), `GAUSSIAN_USES` stated where it took one Gaussian. Independent entries carry no use
    vectors."""
    from . import use_limit
    ensemble = _use_ensemble(law)
    if ensemble is None:
        return None
    spaces, rows, cols, scale = ensemble
    laws = use_limit.BOTH_GAUSSIAN if spaces is None else UseLaws(law, transposed)
    if transposed:
        spaces, rows, cols = use_limit.transposed(spaces), cols, rows
    value = read(spaces, rows, cols, laws=laws)
    if law.context is not None and spaces is not None and laws.gaussian:
        law.context.state(GAUSSIAN_USES)
    return value, scale


def use_step(law: GradientLaw, read: Callable, transposed: bool = False) -> StepResponse:
    """``read``'s (gain, size) on the law's ensemble (`_read`), the gain in the law's units; a zero gradient steps by
    zero."""
    found = _read(law, read, transposed)
    if found is None:
        return StepResponse(0.0, 0.0)
    (gain, size), scale = found
    return StepResponse(float(scale * gain), float(size))


def use_action(law: GradientLaw, read: Callable) -> float:
    """``read``'s action ratio on the law's ensemble (`_read`), its premise gated as the gains' (`UseLaws`)."""
    found = _read(law, read)
    if found is None:
        raise FirstStepRefused("the action ratio of a zero first step: it acts on no input")
    return float(found[0])


def block_rank_one_step(law: GradientLaw, rows: bool) -> StepResponse:
    """Row (``rows``) or column blocks' step on one use's gradient G = k delta x^T (m x n, at eps = 0): row i is
    sign(delta_i) x sqrt(n) / ||x||, so <G, Q(G)> = |k| ||delta||_1 sqrt(n) ||x||_2 exactly (columns: |k| ||x||_1
    sqrt(m) ||delta||_2), each nonzero row (column) of norm sqrt(n) (sqrt(m)). Its expectation takes delta and x
    independent, as `expected_l1`, with the norms' Gamma-matched root means (`gamma_root`; a signal profile's rows add
    its spread to the energy's variance). A row is nonzero unless the signal's profile zeroes it (the law has no other
    atom at zero), as `GradientLaw.nonzero` reads it; columns count the inputs' zero columns (`active_cols`). The
    Gaussian ensemble (`use_step`) would read ||delta||_1 / ||delta||_2 over m Gaussian entries, not the signal's law."""
    k, d, x, m, n = abs(law.multiplier), law.delta, law.x, law.rows, law.cols
    if x is None:
        # a one-hot or constant input, entries in {0, 1}: ||x||_2 = sqrt(||x||_1); its mean sqrt(E ||x||_1) is a Jensen
        # upper bound, exact where ||x||_1 is fixed (one use of a one-hot or constant input)
        x_l1 = sum(c.count * c.energy for c in law.columns)
        x_l2 = math.sqrt(x_l1)
    else:
        x_l1, x_l2 = n * x.abs, gamma_root(n, x.rms, x.kurt)
    if rows:
        return StepResponse(k * m * profile_root(d) * d.abs * math.sqrt(n) * x_l2,
                            math.sqrt(m * profile_active(d) * n))
    # ||delta||^2 = Sum_i profile_i z_i^2: mean m ms, variance m (kurt - 1) ms^2 mean(profile^2), Gamma-matched
    delta_l2 = d.rms * gamma_root_var(m, (d.kurt - 1.0) * profile_square(d))
    return StepResponse(k * x_l1 * math.sqrt(m) * delta_l2, math.sqrt(m * law.active_cols()))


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
    action_ratio: float | FirstStepRefused = 1.0    # its transform's, or the refusal `incoherent` raises
    mixed: bool = False                 # the Jacobian to the logits is a random matrix (False: the identity, e.g. a readout)
    share: float = 1.0                  # correlation between two uses' Jacobians to the logits (`Stat.share`)
    coherence: Coherence | None = None
    spectral: bool = False              # the transform is U f(S) V^T (`Transform.spectral`)
    logit_moment: float = 1.0           # V tr(H^2) / tr(H)^2 of the Gram matrix H of its Jacobian to the logits (`logit_moment`)
    anisotropic: bool = False           # that Jacobian passed a random map (`Stat.inv_width` > 0): logit_moment reads a ratio
    # over a per-use latent (`latent`): the step at each draw (its law, coherence, Jacobian readings and action ratio the
    # draw's, its response the mixed law's) and the draw's weight; the function-space readings average over them
    drawn: tuple[tuple[float, "ParamStep"], ...] = field(default=(), compare=False, repr=False)
    # its gain's relative randomized-QMC standard error over that latent (None: not over one)
    quadrature_error: float | None = field(default=None, compare=False)

    def over_draws(self, f: Callable[["ParamStep"], float]) -> float:
        """``f`` of the step, averaged over its latent's draws (`drawn`)."""
        return sum(w * f(d) for w, d in self.drawn) if self.drawn else f(self)

    def paired(self, other: "ParamStep", f: Callable[["ParamStep", "ParamStep"], float]) -> float:
        """``f`` of two steps, averaged over their latent's common draws weighted by sqrt(w w') (a pairing weight not
        derived: the energies' covariance with the coherence is open, `LATENT_QUADRATURE`)."""
        if bool(self.drawn) != bool(other.drawn) or len(self.drawn) != len(other.drawn):
            raise FirstStepRefused(f"{self.name} and {other.name}: steps over different latent draws")
        if not self.drawn:
            return f(self, other)
        pairs = [(math.sqrt(w * v), a, b) for (w, a), (v, b) in zip(self.drawn, other.drawn)]
        total = sum(c for c, _, _ in pairs)
        if not total:
            raise FirstStepRefused(f"{self.name} and {other.name}: no latent draw where both have a gradient")
        return sum(c * f(a, b) for c, a, b in pairs) / total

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
        (`shared_factor`), the Wishart anisotropy (`logit_moment`), or a spectral step's mean response (`mean_response`)."""
        shared = self.share != 0.0 and (self.response.shared is not None or self.coherence is not None)
        return (self.mixed and (shared or self.anisotropic)) or (self.spectral and self.response.shared is not None)

    @property
    def shared_factor(self) -> float:
        """The coherent function-space energy over the aligned energy: 1 + share^2 (R - 1) with R = K tr((S Gamma)^2) /
        tr(S Gamma)^2 (`use_kernels.Coherence.shared`; for a spectral step the divergence-weighted R of its response,
        `mean_response`): the step's change of the logits adds across uses through the Jacobian they share (claim
        `step_function_space_coherent`); 1 for uncorrelated uses or independent Jacobians."""
        if self.response.shared is not None:
            return STEP_FUNCTION_SPACE_COHERENT.formula(self.response.shared, self.share)
        return shared_factor(self.coherence, self.share)

    @property
    def template(self):
        """Its `use_kernels.Template` (`Coherence.template`; a spectral step's S_D M)."""
        if self.response.template is not None:
            return self.response.template
        return None if self.coherence is None else self.coherence.template

    def cross_factor(self, other: "ParamStep", uses: float) -> float:
        """The overlap of two parameters' coherent logit changes over their aligned parts: 1 + s s' (R' - 1) with R' the
        overlap of their templates (`use_kernels.cross_shared`) and s, s' their Jacobians' sharing across uses; for the parameter
        itself, `shared_factor`. The templates are mean responses: the covariance of the two steps' responses, of
        either sign, is dropped, so the overlap is an estimate."""
        if other is self:
            return self.shared_factor
        a, b = self.template, other.template
        if a is None or b is None:
            return 1.0
        if a.weights.e.shape != b.weights.e.shape:      # e.g. a parameter before a pool and one after it, or the pool's bias
            raise FirstStepRefused(f"{self.name} and {other.name} are used at {len(a.weights.e)} and "
                                   f"{len(b.weights.e)} positions: "
                                   "the overlap of their coherent logit changes needs both templates on the "
                                   "loss's positions, not derived")
        return 1.0 + self.share * other.share * (cross_shared(a, b, uses) - 1.0)

    @property
    def gain(self) -> float:
        """E <G, step> per unit base lr: the first-order loss decrease. On a normalised sphere the step is lr ||W||_F
        T(G) / ||T(G)||_F (its retraction only acts at second order)."""
        scale = self.law.radius / self.response.fro if self.sphere else 1.0
        return self.lr * self.response.gain * scale

    @property
    def step_fro(self) -> float:
        """||step||_F per unit base lr."""
        return self.lr * (self.law.radius if self.sphere else self.response.fro)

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
        `step_function_space_sign`'s second term m sigma^2 per logit). A refused action ratio (`_Entry.action`) is
        refused here, where it is read."""
        if isinstance(self.action_ratio, FirstStepRefused):
            raise self.action_ratio
        return (classes * self.jacobian_ms * self.law.multiplier ** 2 * self.step_fro ** 2 * self.input_energy
                * self.action_ratio)


@dataclass(frozen=True, eq=False)
class Readings(Mapping):
    """`StepConstants.function_space`'s readings by name: a mapping whose refused reading (a refused action ratio or
    overlap) raises its refusal when read, by any access to its value."""
    _values: Mapping[str, float | FirstStepRefused]

    def __getitem__(self, name: str) -> float:
        value = self._values[name]
        if isinstance(value, FirstStepRefused):
            raise value
        return value

    def __iter__(self):
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __contains__(self, name) -> bool:
        return name in self._values


@dataclass
class StepConstants:
    """The result: every parameter use's first step, the forward / backward statistics and the loss gradient's statistics:
    ``loss_gradient_ms`` the mean square of the cross-entropy gradient per logit and use (the mean loss over the batch and
    positions), ``classes`` the logits V, ``loss_rows`` the uses the loss reads (batch x the logits' positions)."""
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
    loss_rows: int = field(kw_only=True)
    loss_seed: float = field(kw_only=True)      # the loss's objective seed at the shape (`StepContext`)
    law: str = field(kw_only=True)              # the loss's objective law (`StepContext`)
    init_stated: tuple[Stated, ...] = ()         # what the init law's limits assume (`init_law.stated`)
    rules_stated: tuple[Stated, ...] = ()        # the assumptions the first-step rules applied (`StepContext.state`)

    @property
    def quadrature_error(self) -> dict[tuple[str, int], float]:
        """Each parameter use's `ParamStep.quadrature_error` (empty: no latent)."""
        return {key: step.quadrature_error for key, step in self.params.items() if step.quadrature_error is not None}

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
        return float(self.loss_rows)

    def _selected(self, names):
        return [p for key, p in self.params.items() if names is None or key[0] in names]

    def gain(self, names=None) -> float:
        """Total first-order loss decrease per unit base lr of the parameters ``names`` (default all)."""
        return sum(p.gain for p in self._selected(names))

    def function_space(self, names=None) -> "Readings":
        """The function-space step of the parameters ``names`` stepped together, per unit base lr, over the K uses and V
        logits of the batch. ``gain``: the first-order loss decrease. ``aligned`` = gain / ||dL/df||: the part of the
        change of the logits along -dL/df (exact to first order, `first_step_descent`). ``rms``: the RMS of the whole
        change over uses and logits, from the aligned part and the parameters' incoherent parts
        (`ParamStep.incoherent`): an estimate, not a bound (`mean_response`, `GRADIENT_ENSEMBLE`, `WHITE_USES`; two
        parameters' overlap drops a covariance of either sign; measured errors: docs/findings_log.md, 2026-12-03).
        ``curvature``: the Gauss-Newton second-order term of the loss along the step, per unit lr squared, for a
        change isotropic over the classes and independent of p: (1 - E|p|^2) s rms^2 for the mean cross-entropy (s
        its objective's seed, E|p|^2 from the loss gradient's mean square), 2 V s rms^2 for a squared error.
        ``greedy``: gain / curvature, the lr that minimises this quadratic model. What ``rms``, ``curvature`` and
        ``greedy`` alone read (the action ratios, two parameters' overlap) refuses them when read (`Readings`), not
        ``gain`` or ``aligned``."""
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
        first_order = dict(gain=gain, aligned=math.sqrt(aligned_sq))
        try:
            coherent = sum(aligned[id(p)] * aligned[id(q)] * p.paired(q, lambda a, b: a.cross_factor(b, k) * min(
                a.logit_moment, b.logit_moment)) for p in mixed for q in mixed)
            own = [max(k * p.over_draws(lambda s: s.incoherent(v) * (s.coupling if s.spectral else 1.0))
                       - (aligned[id(p)] ** 2 * p.over_draws(lambda s: s.shared_factor) * (v + 1) / p.law.rows
                          if id(p) in aligned else 0.0), 0.0)
                   for p in params]
        except FirstStepRefused as refusal:
            return Readings(first_order | dict.fromkeys(("rms", "curvature", "greedy"), refusal))
        total = coherent + sum(own)
        rms_sq = total / (k * v)
        # the seed s multiplies the gradient (its mean square by s^2) and the Hessian: a squared error's is 2 s / K per
        # use; a cross-entropy's (diag p - pp') s / K, E |p|^2 from the loss gradient's mean square per use,
        # (E |p|^2 - 2 / V + 1) / V (`cross_entropy_gradient_ms`)
        if self.law == "mse":
            curvature = 2 * v * rms_sq * self.loss_seed
        else:
            p_sq = v * self.loss_gradient_ms * (self.loss_rows / self.loss_seed) ** 2 - 1 + 2 / v
            curvature = (1 - p_sq) * rms_sq * self.loss_seed if v > 1 else 0.0
        return Readings(first_order | dict(rms=math.sqrt(rms_sq), curvature=curvature,
                                           greedy=gain / curvature if curvature else math.inf))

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
    from .latent import conditioned
    from .onset import gradient_tracked
    from .primitives.base import GatedStatistic, pairwise_contractions
    from .provenance import coherent_copies_stated, copy_sums
    from .torch_model import _measuring_param_groups
    from .torch_optim import DEFAULT_EPS

    graph = model.graph
    if graph.depth_tied:
        raise FirstStepRefused("first-step constants for depth-tied parameters require aggregation of shared-use gradient laws")
    ctx = replace(model.ctx, seq_len=seq_len, notes={})
    data = data or DataLaw()
    state: dict = {}                        # tensor -> instance id of its current producer (None: a graph input)
    instances: list[tuple] = []             # (op, layer, input instance ids)
    for t in graph.tensors.values():
        if t.producer is None:
            state[t] = None

    def record(op, layer):
        instances.append((op, layer, [state.get(t) for t in op.inputs]))
        state[op.output] = len(instances) - 1
    model._walk(record, state)
    input_stats = input_stats or {}
    overridden_inputs = frozenset(input_stats)
    input_names = {t.name for t in graph.tensors.values() if t.producer is None}
    unknown = input_stats.keys() - input_names
    if unknown:
        raise ValueError(f"unknown graph input names in input_stats: {sorted(unknown)}")
    if len(graph.loss_inputs) != 1:
        raise FirstStepRefused("first-step coefficients of a graph with several loss inputs")
    (t,) = graph.loss_inputs
    law = objective_law(graph, t)
    if law not in ("cross_entropy", "mse"):
        raise FirstStepRefused(f"first-step coefficients of loss input {t.name} under law {law!r}: its moments are "
                               "derived for cross_entropy and mse")
    if pairwise_contractions(t):
        raise FirstStepRefused(f"first-step coefficients of the pairwise (query, key) loss input {t.name}: its "
                               "cross-entropy over the keys has no derived gradient law")
    if law == "cross_entropy" and ctx.numel(t.dims) == 1:
        raise FirstStepRefused(f"first-step coefficients of loss input {t.name}: cross-entropy over one class has an "
                               "identically zero gradient, so there is no first step")
    tracked = frozenset(name for name, flag in gradient_tracked(graph).items() if flag)
    bounded = {c.site: coherent_copies_stated(c) for c in copy_sums(graph)
               if not c.identical and c.site in model.init_coherent}
    facts = measurable.analyse(graph)
    # eps unused: only transform / lr / sphere / step are read
    groups = {g["name"]: g for g in _measuring_param_groups(model, base_lr, DEFAULT_EPS, optimizer=optimizer,
                                                            base_betas=betas)}

    def compose(latent=None) -> _Composition:
        sc = StepContext(ctx, batch, seq_len, tracked=tracked, coherent=model.init_coherent, bounded=bounded,
                         token_probs=data.tokens, facts=facts, overridden_inputs=overridden_inputs, law=law)
        return _compose(model, instances, state[t], sc, input_stats, data, probe, groups, base_lr, latent)
    try:
        composed = compose()
        laws, errors = {key: entry.law for key, entry in composed.entries.items()}, {}
    except GatedStatistic as refused:
        composed, laws, errors = conditioned(model, instances, compose, refused)
    sc = composed.sc
    for key, entry in composed.entries.items():
        _law_entries(entry.op, laws[key], entry.transform.entrywise)
    out = {key: replace(entry.step(key, laws[key], sc), quadrature_error=errors.get(key))
           for key, entry in composed.entries.items()}
    reported_inputs = {t.name: stat for t, stat in composed.inputs.items()
                       if not is_lookup_input(t) or t.name in input_stats}
    theory = None if probe is None else step_constants(model, optimizer, betas=betas, batch=batch, seq_len=seq_len,
                                                       data=data, base_lr=base_lr, input_stats=input_stats)
    return StepConstants(out, composed.forward, composed.backward, composed.loss_ms, batch, seq_len, composed.classes,
                         data, reported_inputs, probe is not None, theory, overridden_inputs=overridden_inputs,
                         init_stated=init_law.stated(model.ctx.init_law, model.graph), rules_stated=tuple(sc.stated),
                         betas=tuple(betas), loss_rows=sc.loss_rows, loss_seed=sc.loss_seed, law=sc.law)


@dataclass(frozen=True)
class _Entry:
    """A parameter use's gradient law and what its `ParamStep` reads besides its transform's response."""
    op: object
    law: GradientLaw
    transform: object
    betas: object
    lr: float
    sphere: bool
    jacobian: float
    mixed: bool
    share: float
    logit_moment: float
    anisotropic: bool
    draws: tuple[tuple[float, "_Entry"], ...] = ()      # over a per-use latent: each draw's entry and weight (`latent`)

    def action(self, law: GradientLaw, sc: StepContext) -> float | FirstStepRefused:
        """The transform's action ratio on ``law``, or its refusal: the gain does not read the ratio, so the refusal
        is raised by the readings that do (`ParamStep.incoherent`). A ratio read states what those readings assume of
        the inputs' realised Gram (`WHITE_USES`)."""
        try:
            ratio = self.transform.action_ratio(replace(law, context=sc), self.betas)
        except FirstStepRefused as refusal:
            return refusal
        if law.x is not None and not law.x.white:
            sc.state(WHITE_USES)
        return ratio

    def response(self, law: GradientLaw, sc: StepContext) -> StepResponse:
        """The transform's first step on ``law`` (a step read on the gradient's ensemble states it in ``sc``)."""
        return self.transform.first_step(replace(law, context=sc), self.betas)

    def step(self, key: tuple[str, int], law: GradientLaw, sc: StepContext) -> ParamStep:
        """The parameter's step on ``law``. Over a latent's draws the energy readings average each draw's own action
        ratio (`ParamStep.drawn`), so the pooled law's is not computed: read without its draws, it refuses."""
        pooled = self.action(law, sc) if not self.draws else FirstStepRefused(
            "the action ratio of a law pooled over a latent's draws: the readings average each draw's own")
        step = ParamStep(key[0], key[1], law, self.response(law, sc), self.lr, self.sphere, self.transform.name, self.jacobian,
                         pooled, self.mixed, self.share, law.coherence, self.transform.spectral,
                         self.logit_moment, self.anisotropic)
        return replace(step, drawn=tuple(
            (w, replace(step, law=e.law, coherence=e.law.coherence, jacobian_ms=e.jacobian, mixed=e.mixed, share=e.share,
                        logit_moment=e.logit_moment, anisotropic=e.anisotropic, action_ratio=self.action(e.law, sc)))
            for w, e in self.draws))


@dataclass(frozen=True)
class _Composition:
    """One composition of the first step through the graph: its context, input laws, forward statistics, backward mean
    squares, each parameter use's `_Entry`, the loss gradient's mean square and the logits' count."""
    sc: StepContext
    inputs: dict
    forward: dict[str, list[Stat]]
    backward: dict[str, list[float]]
    entries: dict[tuple[str, int], _Entry]
    loss_ms: float
    classes: int


def _compose(model, instances, logits, sc: StepContext, input_stats, data: DataLaw, probe, groups, base_lr: float,
             latent) -> _Composition:
    """The forward statistics, the backward sweep and every parameter use's gradient law (`step_constants`), the per-use
    latent's sources set to its values and the ops on its values executed (``latent``: `latent.Latent`, None: none)."""
    from .latent import row_origin
    from .primitives import of
    graph, ctx = model.graph, sc.ctx
    inputs = {t: (_correlated(replace(input_stats[t.name], positions=_input_positions(t, sc)))
                  if t.name in input_stats else _input_stat(t, sc))
              for t in graph.tensors.values() if t.producer is None}
    sc.graph_inputs = inputs
    stats: list[Stat] = []
    rules_: list[StepRule] = []
    forward: dict[str, list[Stat]] = {}
    ctx1 = replace(ctx, seq_len=1, notes={})          # one position per sequence: the correlation between two sequences
    for iid, (op, layer, ins) in enumerate(instances):
        xs = [inputs[t] if i is None else stats[i] for t, i in zip(op.inputs, ins)]
        row = model.own_rows.get(op.output.name)
        if row is not None:
            p = op.param.name
            moment = "derived" if row.missing is None else f"not derived ({row.missing})"
            raise FirstStepRefused(
                f"first-step constants of {op.output.name}: it reads {p}'s own rows (`own_rows`); its init moment is "
                f"{moment}, and neither the first step's joint gradient law of {p}'s two uses (whose sum this use's "
                f"input correlates with the rows) nor its backward through them is: untie {p} for first-step constants")
        reads = of(op).first_step_reads_along(op, xs)
        if correlated := [c for c in model.correlated.get(op.output.name, ()) if c.along not in reads]:
            raise FirstStepRefused(correlated[0].refusal("first-step constant"))  # the rules read independence
        factor = model.op_scale.get((op, layer), 1.0)
        if latent is not None and latent.executes(op, xs):
            rule, stat = latent.executed(op, xs, factor, sc)
        else:
            if latent is not None:
                latent.admit(op, xs)
            rule, stat = _rule(op, xs, factor, sc, ctx1, probe, layer)
            if latent is not None and iid in latent.sources:
                (i,) = [i for t, i in zip(op.inputs, ins) if any(d.size.powers for d in t.dims)]
                origin = op.inputs[ins.index(i)].name if i is None else row_origin(i, instances, stats, ctx)
                stat = latent.condition(iid, op, xs, stat, sc, origin)
        stats.append(stat)
        rules_.append(rule)
        forward.setdefault(op.output.name, []).append(stat)
    classes = ctx.numel(instances[logits][0].output.dims)
    logit_stat = stats[logits]
    sc.loss_rows = sc.batch * (sc.seq_len if logit_stat.positions is None else logit_stat.positions)
    sc.loss_seed = objective_at_shape(model.graph, instances[logits][0].output, classes,
                                      sc.loss_rows // sc.batch, sc.batch)
    rows = sc.loss_rows / sc.loss_seed
    if sc.law == "mse":
        sc.state(data.mse_targets())
        raw = 4 * (logit_stat.rms ** 2 + data.gaussian_target_rms ** 2)      # E (2 (y - t))^2 per entry

        def loss_stat(uses):
            return _mse_stat(raw / rows ** 2, rows, logit_stat, data.gaussian_target_rms, uses)
    else:
        raw = constants.cross_entropy_gradient_ms(classes, logit_stat.rms)

        def loss_stat(uses):
            # claim `cross_entropy_uniform_gradient`: mean |p - onehot(y)| per class is 2 (V - 1) / V^2 whatever p
            return _loss_stat(classes, raw / rows ** 2, rows, logit_stat.positions,
                              None if uses is None else data.targets, classes * raw,
                              None if uses is None else logit_stat, uses)
    loss_ms = raw / rows ** 2
    seed = loss_stat(sc.uses_of(logit_stat))
    sc.loss_energy = classes * raw

    def sweep(seed_stat: Stat) -> list[Stat]:
        """The gradient statistics of every op instance's output, from the loss backwards."""
        grads: list[list[Stat]] = [[] for _ in instances]
        grads[logits].append(seed_stat)
        totals: list[Stat] = []
        for iid in range(len(instances) - 1, -1, -1):
            op, layer, ins = instances[iid]
            g = _total(grads[iid])
            totals.append(g)
            if g.rms == 0.0:
                continue
            for i, gi in zip(ins, rules_[iid].backward(g) if g.profile is None else _profiled(op, g, rules_[iid], sc)):
                if i is not None:
                    grads[i].append(gi if rules_[iid].structured else
                                    replace(gi, along=None if structured(g.along) else INDEPENDENT, **UNPROJECTED))
        return totals[::-1]
    totals = sweep(seed)
    # the Jacobian's Gram matrix across uses is the backward structure of an i.i.d. loss gradient; it differs from the signals'
    # when the targets' law is skewed (the signals then share a part)
    iid_seed = loss_stat(None)
    grams = sweep(iid_seed) if (seed.rho > 0 or seed.rho_across > 0) else totals
    entries: dict[tuple[str, int], _Entry] = {}
    backward: dict[str, list[float]] = {}
    loss_unit = loss_ms * classes                       # |l|^2 of one use: a backward signal has mean square sigma_J^2 |l|^2
    for iid in range(len(instances) - 1, -1, -1):
        op, layer, ins = instances[iid]
        g = totals[iid]
        backward.setdefault(op.output.name, []).append(g.rms ** 2)
        if g.rms == 0.0:
            continue
        rule = rules_[iid]
        if op.param is not None and rule.gradient is not None:
            key = (op.param.name, layer)
            if key in entries:
                raise FirstStepRefused(f"{op.param.name}: a parameter used by several ops (tied weights)")
            group = groups.get(model.key(op.param.name, layer))
            if group is None:                    # frozen
                continue
            law = rule.gradient(replace(g, gram=grams[iid].uses if grams is not totals else None,
                                        spectrum=None if probe is None else probe.backward.get((op.output.name, layer))))
            if group["step"] == "tangent":
                raise FirstStepRefused(f"{op.param.name}: a tangent step's first step is not its transform's "
                                          "(`Transform.first_step`)")
            transform = group["transform"]
            jacobian = g.rms ** 2 * model.op_scale.get((op, layer), 1.0) ** 2 / loss_unit if loss_unit else 0.0
            if law.delta.coupled is not None and not transform.entrywise:
                raise FirstStepRefused(f"{op.param.name}: a gradient coupled to its input (`Stat.coupled`) under "
                                       f"{transform.name}: its coherent part's spectrum is not derived, only its energy")
            entries[key] = _Entry(op, law, transform, group["betas"], group["lr"] / base_lr,
                                  bool(group["sphere"]) and group["step"] == "normalized", jacobian, g.mixed, g.share,
                                  logit_moment(g, classes) if g.mixed else 1.0, g.mixed and g.inv_width > 0.0)
    return _Composition(sc, inputs, forward, backward, entries, loss_ms, classes)


def _rule(op, xs: Sequence[Stat], factor: float, sc: StepContext, ctx1, probe, layer) -> tuple[StepRule, Stat]:
    """An op's first-step rule on its inputs' statistics (`Primitive.first_step`), with the executed output scale
    ``factor``, and its output's statistics."""
    from .primitives import of
    ctx = sc.ctx
    y = of(op).predict(op, [(x.rms, x.rho) for x in xs], ctx)
    y1 = of(op).predict(op, [(x.rms, x.rho if x.rho_across is None else x.rho_across) for x in xs], ctx1)
    rule = of(op).first_step(op, xs, y, sc)
    if factor != 1.0:
        if op.output in ctx.notes:
            raise FirstStepRefused(f"{op.output.name}: executed output scale {factor:g} cannot be composed with "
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
    along = rule.along if rule.structured else _undeclared(xs)
    if factor < 0 and along is not None and along.mean:
        along = replace(along, mean=-along.mean)
    inherited = inherited_atoms(xs)
    atoms = {k: inherited[k] if getattr(rule, k) is INHERITED else getattr(rule, k) for k in inherited}
    if factor != 1.0:           # the executed output scale scales the atoms' floors
        atoms = {k: None if a is None else replace(a, floor=factor * factor * a.floor) for k, a in atoms.items()}
    spectrum = rule.spectrum if probe is None else probe.forward.get((op.output.name, layer), rule.spectrum)
    stat = _correlated(Stat(y[0] if rule.rms is None else rule.rms, y[1], rule.abs_mean, rule.kurt, y1[1], uses,
                            spectrum=spectrum,
                            positions=positions, score_classes=classes, along=along,
                            gated=any(x.gated for x in xs) if rule.gated is None else rule.gated,
                            random_gram=(rule.random_gram if rule.random_gram is not None
                                         else fixed_draw(op, y[0]) or any(x.random_gram for x in xs)),
                            row=rule.row, white=rule.white and spectrum is None, **atoms))
    return rule, stat


def _profiled(op, g: Stat, rule: StepRule, sc: StepContext) -> list[Stat]:
    """The input gradients of ``rule`` handed a profiled ``g`` (`Stat.profile`), as its primitive declares
    (`Primitive.first_step_profile`): carried onto inputs of the output's dims, or its rule's own, over each input's
    features. A primitive that declares nothing refuses."""
    from .primitives import of
    from .primitives.base import CARRIES, MAPS, UnsupportedFirstStepError
    mode = of(op).first_step_profile
    if mode not in (CARRIES, MAPS):
        raise UnsupportedFirstStepError(op.kind, op, "its first-step rule declares no map of a gradient's per-coordinate "
                                                     "scale (`Stat.profile`, a feature slice's zero padding)")
    out = []
    for x, gi in zip(op.inputs, rule.backward(g)):
        if mode == CARRIES:
            if x.dims != op.output.dims:
                raise UnsupportedFirstStepError(op.kind, op, f"{x.name} has other features than its output: the "
                                                             "gradient's profile is not carried onto it")
            gi = replace(gi, profile=g.profile)
        if gi.profile is not None and len(gi.profile) != sc.ctx.numel(x.dims):
            raise UnsupportedFirstStepError(op.kind, op, f"{x.name}'s gradient profile is not over its features")
        out.append(gi)
    return out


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


def _mse_stat(ms: float, rows: float, logits: Stat, gaussian_target_rms: float, uses: Uses | None) -> Stat:
    """The mean squared error's gradient entries 2 (y - t) / rows (mean square ``ms``): the predictions' part follows
    the logits' correlation across uses (``uses``; None: independent, as for an i.i.d. loss gradient), the targets'
    (Gaussian, RMS ``gaussian_target_rms``, independent of the inputs: `DataLaw.mse_targets`) is independent; the
    kurtosis of that sum (the targets' 3), its mean absolute value read as a Gaussian's."""
    follow, noise = logits.rms ** 2, gaussian_target_rms ** 2
    energy = follow + noise
    t = logits.positions
    within = equicorrelated(t, 0.0) if uses is None else np.asarray(uses.within)
    across = 0.0 if uses is None else np.asarray(uses.across_matrix)
    kernel = Uses((noise * np.eye(t) + follow * within) / energy, follow * across / energy)
    kurt = (logits.kurt * follow ** 2 + 6 * follow * noise + 3 * noise ** 2) / energy ** 2
    return Stat(math.sqrt(ms), mean_offdiagonal(kernel.within), None, kurt, float(np.asarray(kernel.across).mean()),
                kernel, positions=t, loss_kernel=kernel)


def _undeclared(xs: Sequence[Stat]) -> Along | None:
    """The along of a tensor computed by a rule that derives none from ``xs``: independent entries (their mean not
    derived) where every one of ``xs`` has independent entries, else not derived."""
    return None if any(structured(x.along) for x in xs) else Along()


def _law_entries(op, law: GradientLaw, entrywise: bool) -> None:
    """Refuses a law whose input or signal entries may be correlated along fixed axes (`along.structured`: a derived
    covariance, or none derived after one) for a step that is not ``entrywise`` (spectral maps, row and column
    normalisations read independent entries), and for an entrywise one where a derived covariance's mean squares
    differ: it reads each entry's marginal law, the same for every entry."""
    from .primitives.base import UnsupportedFirstStepError
    for what, stat in (("input", law.x), ("signal", law.delta)):
        if stat is None or not structured(stat.along):
            continue
        if not entrywise:
            raise UnsupportedFirstStepError(op.kind, op, f"its gradient's {what} entries may be correlated along "
                                            "fixed axes (copies or mixed streams), which a step that is not entrywise "
                                            "does not read")
        if stat.along is None:
            continue
        diagonal = np.diag(stat.along.cov) + (stat.along.mean or 0.0) ** 2
        # one mean square up to the rounding of moments composed through cancelling sums (a 1e-6 spread moves the
        # entrywise gain, a sum of square roots, by ~1e-12)
        if not np.allclose(diagonal, diagonal.mean(), rtol=1e-6, atol=0.0):
            raise UnsupportedFirstStepError(op.kind, op, f"its gradient's {what} entries along fixed axes are not of "
                                            "one mean square")


def _correlated(stat: Stat) -> Stat:
    """``stat`` with its uses' mean correlations (within: off-diagonal) as ``rho`` / ``rho_across`` when they span several
    positions; one position has no within-sequence pair, so its scalar readings stand."""
    if stat.uses is None or stat.uses.seq == 1:
        return stat
    return replace(stat, rho=stat.uses.mean, rho_across=stat.uses.across_mean)


def _merged_radial(parts: Sequence[Stat], energy: Sequence[float], total: float) -> float | None:
    """The merged paths' radial share: 1 minus their lost energy e (1 - q) over ``total``, the sum of every e in order,
    an unprojected path's loss exactly 0. In [0, 1] in floats for shares in [0, 1]: each lost term rounds to at most its
    e, and a float sum is monotone in its terms, so the losses' sum is at most ``total`` (equal when every path is
    orthogonal: share exactly 0) and at least 0 (exactly 0 with no projected path: share exactly 1)."""
    if any(p.radial is None for p in parts):
        return None
    return 1.0 - sum(e * (1.0 - p.radial) if p.projected else 0.0 for p, e in zip(parts, energy)) / total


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
    if any(p.coupled is not None for p, _ in active):
        raise FirstStepRefused("a gradient correlated with its map's input (`Stat.coupled`) merged with other paths: "
                               "their joint law with that input is not derived")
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
    key_uses = merged("key_uses", lambda vs: sum(wi * np.asarray(v) for wi, v in zip(w, vs)))
    out = Stat(math.sqrt(total), sum(wi * p.rho for wi, p in zip(w, active_parts)), None, 3.0,
               sum(wi * (p.rho if p.rho_across is None else p.rho_across)
                   for wi, p in zip(w, active_parts)), uses,
               sum(wi * p.share for wi, p in zip(w, active_parts)), any(p.mixed for p in active_parts),
               sum(wi * p.inv_width for wi, p in zip(w, active_parts)), positions=positions,
               loss_kernel=loss_kernel, key_uses=key_uses, along=_merged_along(active_parts, w),
               radial=_merged_radial(active_parts, active_energy, total),
               projected=any(p.projected for p in active_parts), oblique=any(p.oblique for p in active_parts))
    profiles = [p.profile for p in active_parts if p.profile is not None]
    if not profiles:
        return out
    if len({len(q) for q in profiles}) > 1:
        raise ValueError(f"merged gradient paths have coordinate profiles of lengths {sorted({len(q) for q in profiles})}")
    # each coordinate's mean square is the paths' sum (uncorrelated paths; disjoint ones, a split's slices, exactly)
    return with_profile(out, sum(wi * (np.ones(len(profiles[0])) if p.profile is None else p.profile)
                                 for wi, p in zip(w, active_parts)))


def _merged_along(parts: Sequence[Stat], weights: Sequence[float]) -> Along | None:
    """The along of a sum of independent zero-mean gradients: their covariances weighted by energy (not derived where
    one's is not)."""
    if any(p.along is None for p in parts):
        return None
    sizes = {len(p.along.cov) for p in parts if p.along.cov is not None}
    if not sizes:
        return INDEPENDENT
    if len(sizes) > 1:
        raise ValueError(f"merged gradient paths carry covariances over different fixed sizes {sorted(sizes)}")
    (size,) = sizes
    return Along(0.0, sum(wi * replace(p.along, mean=0.0).fluctuation_cov(size) for wi, p in zip(weights, parts)))


def _input_stat(t, sc) -> Stat:
    """A graph input's statistics: its encoding's moments (`torch_ops.ENCODINGS`); a one-hot input has one entry of size 1
    per position (mean absolute value 1 over that entry) and holds the same index at two uses with the probability the
    encoding gives (two tokens: sum of the squared unigram probabilities; two positions of different sequences: 1 / seq),
    which is the mean of its correlation and its second moment (`use_kernels.indicator_uses`); computed ids
    (`graph.IdMap`) by their map's law."""
    from .torch_ops import ENCODINGS, id_law
    enc = ENCODINGS[t.encoding]
    n = sc.ctx.numel(t.dims)
    rms, rho = enc.moments(n, None)
    positions = _input_positions(t, sc)
    if not is_lookup_input(t):           # dense inputs are drawn i.i.d. standard normal
        dense = t.encoding == DENSE
        return Stat(rms, rho, positions=positions, row=GAUSSIAN_ROWS if dense else None, white=dense)
    if t.ids is not None:
        rho = across = float((id_law(t, lambda d: sc.ctx.numel((d,)), sc.token_probs, positions) ** 2).sum())
    elif enc.from_ids and sc.token_probs is not None:
        if len(sc.token_probs) != n:
            raise ValueError(f"{t.name}: token_probs has {len(sc.token_probs)} entries for a vocabulary of {n}")
        rho = across = sum(float(p) ** 2 for p in sc.token_probs)
    else:
        across = enc.identical_across(n, positions)
    return Stat(rms, rho, rms, 1.0, across, indicator_uses(positions, rho, across), positions=positions,
                row=frozenset(t.dims))


def _input_positions(t, sc) -> int:
    """Concrete position extent of a graph input, or the loss/query extent when it has no traced position lineage."""
    extents = sc.ctx.input_extents(t.name)
    if len(extents) > 1:        # its uses are their product, with a correlation over several axes: not derived
        raise FirstStepRefused(f"first-step coefficients of {t.name}: an input with several position axes "
                                  f"(extents {extents})")
    return extents[0] if extents else sc.seq_len
