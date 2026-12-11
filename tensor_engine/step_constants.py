"""First-step limit coefficients composed through a graph: each parameter's first-order function-space step per unit lr.

Exponents say how a rule scales; this module computes the O(1) constants in front of them for the first optimizer step
from the init, by composing per-primitive and per-transform rules (never a fitted number). A normalisation's statistic
carrying per-use factors (`Stat.gated`) is read conditioned on their fixed-size Gaussian latent (`latent`).

* Forward: each op's init statistics (RMS, cross-position correlation: `Primitive.predict`; mean absolute value and the
  rest of its first-step rule: `Primitive.first_step`) from its inputs'.
* Backward: the mean square of every gradient from the loss (its objective's law at the boundary, times its seed:
  `constants.cross_entropy_gradient_ms` for a cross-entropy, 4 (ms(y) + ms(targets)) for a squared error) back through
  each op's `StepRule.backward`. Base covariances add at a merge (base paths are uncorrelated at init, with
  coefficients created on different paths uncorrelated when the paths are otherwise independent). A feature slice's
  zero padding gives its gradient a per-coordinate scale fixed across uses (`Stat.profile`), which the gradient law
  reads per row.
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
beyond that); (4) attention scores are i.i.d. Gaussian across keys with the RMS the forward pass predicts; (5) Muon's gain needs
the gradient's singular values: those of one fixed-seed draw of the Gaussian ensemble of its law, whose inputs and signals have flat
covariance spectra unless a probe measured them (`assumptions.SpectralProbe`; random matrix theory, not proved here; exact for one
use; the steps without a closed form over the law, `drawn_step`, are the executed steps on that draw, whose Gaussian
entries miss non-Gaussian signals such as the readout's); (6) the damping eps is negligible against the gradient (Adam is its
sign at step 1); (7) the data's laws are `assumptions.DataLaw`:
by default uniform tokens and targets independent of the inputs. Rules that read a population gradient use the Gaussian
head's input energy (`population_gradient`). A skewed target law also gives every
use the same logit gradient, which sums coherently. The data law is a structural input.

Measured limits (findings 2026-10-04, T11): the gains are accurate (hidden, lookup and readout classes within 0-25% at widths
64-256 for Adam, SGD and Muon on an MLP and a GPT; the Muon hidden gain grows to +19-27% at width 256 with flat spectra, -4% with a
probe's); these observations are not the regression acceptance bands. Tests allow model error of 15% for Adam/Muon MLP
gains and 30% for SGD, plus three measured standard errors (other fixtures declare their own bands). The vector class
(norm gains and biases) is 0.5-0.94 of the measurement at widths 64-256; ``rms`` is a lower bound
except where the rules over- or under-state the cross-use structure: Adam hidden 0.59-0.87 of the measurement, vector 0.45-0.69,
Muon / HyperP hidden 0.39-0.61 (rising with width).
"""
from __future__ import annotations

import collections
import math
from dataclasses import InitVar, dataclass, field, replace
from fractions import Fraction
from typing import TYPE_CHECKING, Callable, Mapping, Sequence

import numpy as np
from scipy import integrate
from scipy.special import erf, gammaln, polygamma
from scipy.stats import binom

from . import constants, core, init_law, lost, measurable
from .along import INDEPENDENT, Along, fixed_size, nonnegative, of_second, structured
from .assumptions import (FIRST_STEP_COHERENCE_RATIOS, GAUSSIAN_BACKWARD_LAW, USE_TRACE_ROUNDING, DataLaw,
                          SpectralProbe, Stated)
from .exponents import ONE, Mono
from .lost import Lost
from .newton_schulz import NEWTON_SCHULZ_EPS, NEWTON_SCHULZ_STEPS
from .param_geometry import is_lookup_input
from .use_kernels import (Coherence, Template, Uses, coherence, cross_shared, dense, draw, equicorrelated, indicator_uses,
                          mean_offdiagonal, project)
from .graph import DENSE, POSITION_INDEX, Op, Tensor
from .claims import (STEP_FIRST_ORDER_GAIN, STEP_FUNCTION_SPACE_COHERENT, STEP_FUNCTION_SPACE_SIGN, STEP_GAIN_GAUSSIAN,
                     MUON_RANK_CAP, READOUT_COHERENCE, QUINTIC_DIVIDED_DIFFERENCE, STEP_GAUSSIAN_ATOMS,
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


@dataclass(frozen=True)
class GaussianProduct:
    """`Stat.row`: each entry its RMS times a product of ``factors`` independent standard Gaussians, entries independent
    along the growing dims; along fixed axes as `Stat.along` says (copies, possibly)."""
    factors: int


def gaussian_factors(x: "Stat") -> int | None:
    """The independent standard Gaussians each entry of ``x`` is a product of (`GaussianProduct`; `GAUSSIAN_ROWS`: 1)."""
    return 1 if x.row == GAUSSIAN_ROWS else x.row.factors if isinstance(x.row, GaussianProduct) else None


UNKNOWN_DIRECTION_DROPPED = Stated(
    "unknown lost direction dropped at a random linear map",
    "a private random weight's backward W^T g reads an unknown lost direction of g (`lost.Unknown`) as absent: it maps "
    "onto the input's own row, O(1/rows) of the gradient's mean square; its effect on a read along that row is not "
    "bounded")
LOST_DIRECTIONS_DROPPED = Stated(
    "lost directions dropped",
    "where a map does not transport derived lost directions, later reads treat the gradient as uncorrelated with "
    "them: its mean square stays exact, but its moment along each dropped probe, near 0, is read as the isotropic "
    "share (the removed mean square they carried is `Lost.removed_ms`)")
NORMALISED_COORDINATES = Stated(
    "normalised coordinates read as Gaussian",
    "a rule reading entries as Gaussian (not `Primitive.reads_moments`, or a drawn step's inputs; products of "
    "Gaussians are refused there) reads a normalisation's coordinates over n > 2 Gaussian degrees of freedom "
    "(`Stat.direction`: kurtosis 3n / (n + 2)), or a fixed sum of them, as Gaussian of their RMS: an O(1/n) error, a "
    "constant factor over a fixed group (a tanh after a norm over n = 4: the readout's SGD gain 0.85 of the executed "
    "step); refused at n <= 2")
LOST_CROSS_PATHS = Stated(
    "lost directions across paths",
    "gradient paths merged at a fan-out carry uncorrelated lost coefficients on keys they do not share: E[c_k c_l] = "
    "0 and E[b c_l] = 0 for a key l of one path and a coefficient c_k or base b of another (`lost.merged`)")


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
class SharedScale:
    """One independent scale's E|s| / rms and E s^4 / rms^4, with s identical along `axes`."""
    axes: frozenset[int]
    abs_ratio: float
    kurt: float

    def remap(self, axis_map, new_axes=()) -> SharedScale:
        return replace(self, axes=frozenset(j for i, j in axis_map if i in self.axes) | frozenset(new_axes))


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
    # Fixed-axis moments of the values or the gradient's base (None: underived).
    along: Along | None = field(default=Along(), compare=False, repr=False)
    # Gradient moments in the removed row directions. None means underived.
    lost: Lost | None = field(default=Lost(), compare=False, repr=False)
    lost_reason: str | None = field(default=None, compare=False, repr=False)
    # its rows' per-use mean square carries per-use random factors (`varies`) shared along its growing axes or weighing
    # a fixed number of streams: over any group the statistic's relative variance is not small at the shape, so a
    # normalisation reads it conditioned on the factors' latent (`latent`)
    gated: bool = False
    # forward tensors only: its inner products across positions are a function of a fixed-size random draw (a random
    # fixed-size tensor varying per use, or one read through it), so they keep a Theta(1) spread over inits at any width
    random_gram: bool = False
    atom: PointMass | None = None        # its entries' atom, each on its own (a dropout mask, relu of a Gaussian)
    row_atom: PointMass | None = None    # its whole rows' atom (a linear map of entries with an atom)
    # backward signals only: each feature coordinate's mean square over ``rms``^2 (row-major over the tensor's dims, mean
    # 1), the same at every use (a slice's zero padding, `Reshape.first_step`); coordinate i is sqrt(profile_i) times a
    # variable with this Stat's other moments. None: alike. Each primitive declares its map (`Primitive.first_step_profile`)
    profile: np.ndarray | None = field(default=None, compare=False, repr=False)
    # forward tensors only: the law of each row's mean square, derived from structure: `GAUSSIAN_ROWS` (entries i.i.d.
    # Gaussian of one fixed variance: a group of n has m ~ ms chi^2_n / n), `SCALED_ROWS` (the same given the input
    # row of a linear map, of a variance that row's `GAUSSIAN_ROWS` mean square scales), a `GaussianProduct`, or a
    # frozenset of dims over whose groups m is fixed (a normalised or one-hot row); None: not derived
    row: object = field(default=None, compare=False, repr=False)
    # forward tensors only: the degrees of freedom of a normalisation over Gaussian rows it is (or is read from
    # entrywise): each entry a coordinate of a uniform direction times its length, not Gaussian; None: not marked. A
    # forward entry law, beside the backward's `lost` (a gradient's removed directions), which it does not affect
    direction: float | None = None
    # backward signals only: (tensor, dims, directions) the signal has no part along, per group of ``dims`` of ``tensor``'s
    # rows (a normalisation's backward: "radial", LayerNorm's also "constant"); None: read as uncorrelated with them
    removed: tuple | None = field(default=None, compare=False, repr=False)
    # backward signals only: its correlation with the input of the linear map producing its tensor; None: independent
    coupled: Coupling | None = field(default=None, compare=False, repr=False)
    # A forward tensor's realised fixed entries at this latent draw, repeated over any growing axes.
    value: np.ndarray | None = field(default=None, compare=False, repr=False)
    # equally weighted draws of fixed entries
    fixed_samples: np.ndarray | None = field(default=None, compare=False, repr=False)
    shared_scale: tuple[SharedScale, ...] = ()     # independent gradient scale factors shared along fixed axes

    @property
    def base_ms(self) -> float:
        return self.rms ** 2 + (0.0 if self.lost is None else self.lost.removed_ms)

    def stored_second(self, size: int) -> np.ndarray:
        second = self.along.second(size)
        if self.lost is not None and self.lost.stored:
            return self.lost.covariance(self.base_ms * second) / self.rms ** 2
        return second

    def with_lost(self, moments: Lost | None, reason: str) -> Stat:
        return replace(self, lost=moments, lost_reason=(self.lost_reason or reason) if moments is None else None)

    def __post_init__(self, key_source):
        if key_source is not None and self.key_uses is not None:
            uses = np.asarray(self.key_uses).view(_KeyUses)
            uses.source = key_source
            object.__setattr__(self, "key_uses", uses)

    @property
    def abs(self) -> float:
        """E|x|: given, else that of a Gaussian of this RMS."""
        return sign_mean() * self.rms if self.abs_mean is None else self.abs_mean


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
        return replace(stat, rms=0.0, abs_mean=0.0, profile=None, lost=lost.Lost())
    profile = np.asarray(ms, dtype=float) / mean
    flat = np.allclose(profile, 1.0, rtol=0.0, atol=1e-12)
    out = scaled(stat, math.sqrt(mean))
    return (replace(out, profile=None) if flat else
            replace(out, profile=profile).with_lost(lost.only_if_empty(out.lost),
                                                    "an entrywise profile rescales the rows"))


def summand_gradients(op: Op, g: Stat, projections: Sequence[float | None], sc: "StepContext",
                      *summands: tuple[Tensor | Op, ...], values: Sequence[Stat]) -> tuple[Stat, ...]:
    """Keep each summand's component of the probe when the other components can be dropped."""
    from .primitives import of
    from .primitives.base import UnsupportedFirstStepError
    from .draws import summands_apart

    if g.lost is None or g.lost.unknown or g.lost.empty or g.lost.stored:     # an unknown loss is every summand's
        return (g,) * len(projections)
    active = tuple(part for part, scale2 in zip(summands, projections) if part and scale2 != 0)
    if len(active) > 1:
        if not fresh_summands(sc, active):
            reason = "summand freshness is not established"
            if not of(op).first_step_requires_lost or summands_apart(active, sc.provenance):
                dropped = sc.drop_lost(op, g, reason)
                return (dropped,) * len(projections)
            raise UnsupportedFirstStepError(op.kind, op,
                                            f"lost directions for shared summands are not derived ({reason})")
        sc.state(POPULATION_FRESH_SUM)

    def project(scale2, value, part):
        operand = part[-1] if part else None
        if isinstance(operand, Op):
            operand = operand.output
        if scale2 == 0 or value.rms == 0:     # a zero summand's probe component is 0; g's own deficit stays
            return replace(g, lost=lost.transformed(g.lost, lambda a: 0 * a))
        if has_zero_rows(value, check_fixed=operand is not None and any(d.size.powers for d in operand.dims)):
            return replace(g, lost=None, lost_reason="a zero-valued summand row has no direction")
        if scale2 == 1:
            return g
        if scale2 is None:
            return replace(g, lost=None, lost_reason="the summand's projection onto the sum is underived")
        if g.lost.own_only:
            return replace(g, lost=None, lost_reason="only the sum's own row direction is derived")
        ratio = math.sqrt(scale2)
        return replace(g, lost=lost.transformed(g.lost, lambda a: ratio * a))

    return tuple(map(project, projections, values, summands))


def fresh_summands(sc: "StepContext", summands: tuple[tuple[Tensor | Op, ...], ...]) -> bool:
    """`draws.fresh` of ``summands``, cached on ``sc`` (shared by the latent's draws)."""
    from . import draws
    found = sc.fresh_sums.get(summands)
    if found is None:
        found = sc.fresh_sums[summands] = draws.fresh(summands, sc.provenance, sc.ctx.init_law)
    return found


def summand_energy(sc: "StepContext", summands: tuple[tuple[Tensor | Op, ...], ...], scales: tuple[float, ...]) -> dict:
    """A sum's half-energy pullback to its summands, each its squared factor ``scales``, where they are fresh
    (`POPULATION_FRESH_SUM`); else underived."""
    if not fresh_summands(sc, summands):
        return {}
    return {"input_energy_scales": scales, "input_energy_stated": POPULATION_FRESH_SUM}


def has_zero_rows(x: Stat, *, check_fixed: bool = True) -> bool:
    a = x.along
    return x.rms == 0 or (check_fixed and a is not None and a.cov is not None and a.mean is not None
                            and bool(np.any(np.diag(a.cov) + a.mean ** 2 <= 0.0)))


def gaussian(ms: float) -> Stat:
    """The statistics of a Gaussian tensor of mean square ``ms`` (a sum over many independent terms)."""
    return Stat(math.sqrt(max(ms, 0.0)))


def sum_kurtosis(a: Stat, b: Stat) -> float:
    """The kurtosis of a sum of independent tensors (odd cross moments dropped: both read as symmetric): (m4_a + 6 ms_a ms_b +
    m4_b) / (ms_a + ms_b)^2."""
    ma, mb = a.rms ** 2, b.rms ** 2
    return (a.kurt * ma ** 2 + 6 * ma * mb + b.kurt * mb ** 2) / (ma + mb) ** 2 if ma + mb > 0 else 3.0


def scaled(stat: Stat, factor: float) -> Stat:
    """Scale the signal and its absolute moments."""
    atoms = {k: None if a is None else replace(a, floor=factor * factor * a.floor)
             for k, a in (("atom", stat.atom), ("row_atom", stat.row_atom))}
    return replace(stat, rms=abs(factor) * stat.rms, abs_mean=abs(factor) * stat.abs,
                   lost=lost.scaled(stat.lost, factor), **atoms)


def gaussian_read(sc: "StepContext", to, g: Stat) -> Stat:
    """``g``, a gradient formed for the tensor ``to``, read as a Gaussian law (a Gaussian's E|x| and kurtosis): stated
    where a trained parameter's gradient reads it (`StepContext.reads`)."""
    if sc.reads(to, g):
        sc.state(GAUSSIAN_BACKWARD_LAW)
    return replace(g, abs_mean=None, kurt=3.0, shared_scale=())


def summed_gradient(sc: "StepContext", to, g: Stat, axes, axis_map=(), new_axes=()) -> Stat:
    """Read a sum (RMS already computed) as Gaussian conditional on its common scales."""
    axes = frozenset(axes)
    shared = tuple(s.remap(axis_map, new_axes) for s in g.shared_scale if axes <= s.axes)
    if not shared:
        return gaussian_read(sc, to, g)
    sc.state(SHARED_SCALE_SUM)
    return replace(g, abs_mean=g.rms * sign_mean() * math.prod(s.abs_ratio for s in shared),
                   kurt=3.0 * math.prod(s.kurt for s in shared), shared_scale=tuple(s for s in shared if s.axes))


SHARED_SCALE_SUM = Stated(
    "shared gradient scale",
    "a gradient sum over fixed axes is Gaussian conditional on the independent scale factors common to its terms; "
    "their normalised first absolute and fourth moments multiply")


def mixed_gaussian(sc: "StepContext", to, g: Stat, ms: float, fan_in: float | None = None,
                   orthogonal_rows: float | None = None, *, summed=None, axis_map=(), new_axes=()) -> Stat:
    """The gradient formed for ``to`` as a sum over many independent terms (e.g. a random map's transpose): Gaussian of
    mean square ``ms`` (`gaussian_read`), the correlations of the uses kept (the same matrix acts on every use), and now a
    random Jacobian. ``fan_in``: the map's input size, which it adds to the Jacobian's anisotropy (`inv_width`, the
    recursion of claim `readout_coherence`); ``orthogonal_rows``: the map is an orthogonal init matrix with that fan-out
    (`haar_inv_width`), else Gaussian."""
    # the map's input gradient: coupling is read at uniform weights only, W_z zero there
    out = replace(g, rms=math.sqrt(max(ms, 0.0)), mixed=True, score_rows=None, key_uses=None,
                  along=INDEPENDENT, profile=None, coupled=None)
    out = out.with_lost(lost.only_if_empty(g.lost), "the Gaussian sum does not transport lost directions")
    out = gaussian_read(sc, to, out) if summed is None else summed_gradient(sc, to, out, summed, axis_map, new_axes)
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
    gain = math.sqrt(scale)
    return replace(g, rms=g.rms * gain, lost=lost.scaled(g.lost, gain), rho=part.mean, rho_across=part.across_mean,
                   uses=part, loss_kernel=kernel, positions=positions, score_rows=None)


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


def product_stat(sc: "StepContext", to, g: Stat, x: Stat, count: float = 1.0, *, shared=(), summed=None,
                 axis_map=()) -> Stat:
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
                  loss_kernel=times_x(g.loss_kernel), share=g.share * sc.pair_correlation(x), score_rows=None,
                  shared_scale=shared)
    out = out.with_lost(lost.only_if_empty(g.lost), "the product does not transport lost directions")
    if count == 1:
        return out if summed is None else replace(out, shared_scale=tuple(s.remap(axis_map) for s in shared))
    out = replace(out, mixed=True)
    return gaussian_read(sc, to, out) if summed is None else summed_gradient(sc, to, out, summed, axis_map)


def shared_factor_of(x: Stat, axes) -> tuple[SharedScale, ...]:
    """The scale from an independent operand replicated along `axes`."""
    return (SharedScale(frozenset(axes), x.abs / x.rms, x.kurt),) if axes and x.rms and x.kurt != 1 else ()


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
                   score_rows=None, shared_scale=())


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


def fixed_values(x: Stat, rows: int) -> np.ndarray | None:
    """Realised fixed entries, including a uniform deterministic value."""
    if x.value is not None:
        return x.value
    if x.rms == 0:
        return np.zeros(rows)
    if (not x.gated and x.along is not None and x.along.mean in (-1, 1)
            and (x.along.cov is None or not np.any(x.along.cov))):
        return np.full(rows, x.rms * x.along.mean)
    return None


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
    dof <= 2 (refused); so is an integral past its relative error tolerance (a cancelling ``h``)."""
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

    def integral(f):        # refused past quad's own error estimate, relative 1e-8
        parts = [integrate.quad(f, a, b, epsabs=0.0, epsrel=1e-11, limit=400, full_output=True)
                 for a, b in zip(bounds, bounds[1:])]
        value, error = sum(part[0] for part in parts), sum(part[1] for part in parts)
        if any(len(part) > 3 for part in parts) or not (math.isfinite(value) and error <= 1e-8 * abs(value)):
            raise FirstStepRefused("a chi^2 average's quadrature did not meet its relative error tolerance")
        return value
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
    input's statistics when it is a dense random tensor (None: a one-hot lookup or a constant); ``stored_rms``: the
    stored weight's init entry RMS (a normalised sphere's radius is ||W||_F = stored_rms sqrt(numel))."""
    rows: int
    columns: tuple[Column, ...]
    multiplier: float
    delta: Stat
    uses: float
    matrix: bool = True
    x: Stat | None = None
    stored_rms: float = 0.0
    dense: bool = True
    corr: float = 0.0                       # the average correlation of the input over two distinct uses (`StepContext.pair_correlation`)
    coherence: Coherence | None = None      # what the uses' correlations (input and signals) do to the step (`use_kernels`)
    # The population gradient and its init spread, per entry at unit signal profile (`population_gradient`).
    mean: float = 0.0
    mean_sd: float = 0.0
    # E sqrt(Sum_u w_u) / sqrt(E w) of the uses' energies where integrated over a per-use latent (`latent.mixed_law`;
    # None: Gamma-matched from the kurtoses)
    root: float | None = None
    # The rule carries one untransformed signal per output coordinate.
    output_signal: bool = False
    # Direct cross-entropy signal: class count and target probabilities (None for uniform targets).
    loss_hits: tuple[int, tuple[float, ...] | None] | None = None
    # the step context a first step read on the law's draw states `DRAWN_STEP` in (`_gradient_draw`; None: none)
    context: StepContext | None = field(default=None, compare=False, repr=False)
    # Equal multiplicity of each fixed-axis signal row among the stored rows.
    row_repeats: int = 1

    def __post_init__(self):
        p = self.delta.profile
        if p is not None and len(p) != self.rows:
            raise FirstStepRefused(f"a gradient law of {self.rows} rows whose signal has a profile over {len(p)} "
                                      "coordinates: its rows are not the signal's features")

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
        return self.stored_rms * math.sqrt(self.numel)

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


@dataclass(frozen=True)
class PopulationPath:
    coefficient: float
    classes: int
    radial: bool = False
    negligible_radial: bool = False    # every live contribution passes through a negligible epsilon share
    omitted_radial: bool = False
    stated: frozenset[Stated] = frozenset()


@dataclass(frozen=True)
class Unavailable:
    reason: str
    divergence: float | None = None     # the loss's divergence over its outputs per R (None: the law's is underived)


def population_gradient(sc: "StepContext", op: Op, g: Stat, energy_derivative: float, multiplier: float) -> float:
    """Stein gives the head's divergence times sigma_W^2 x / R at the head input x (`POPULATION_GRADIENT`,
    `POPULATION_GRADIENT_MSE`); each rule supplies its half-energy derivative. Where that pullback is underived, the
    logits' Jacobian from the op's output y stands in for the head (`POPULATION_LINEARISED`)."""
    path = sc.population
    if isinstance(path, Unavailable):
        if path.divergence is None:
            raise FirstStepRefused(f"{op.output.name}: a population gradient where {path.reason}")
        sc.state(POPULATION_LINEARISED)
        sigma2 = g.rms ** 2 * (sc.loss_rows / sc.loss_seed) ** 2 / sc.loss_energy if sc.loss_energy else 0.0
        return multiplier * sigma2 * path.divergence * energy_derivative
    if path.omitted_radial:
        sc.state(POPULATION_NEGLIGIBLE_RADIAL)
    if not path.coefficient:
        return 0.0
    for assumption in sorted(path.stated, key=lambda s: (s.name, s.statement)):
        sc.state(assumption)
    if path.radial:
        sc.state(POPULATION_RADIAL)
    return path.coefficient * energy_derivative * multiplier


POPULATION_GRADIENT = Stated(
    "first-step population gradient",
    "independent targets and an untied i.i.d. Gaussian head: the head input's energy derivative sums over uses with "
    "coefficient sigma_W^2 (1 - E|p|^2) / R, reading softmax at the predicted logit RMS where row energies vary")

POPULATION_GRADIENT_MSE = Stated(
    "first-step population gradient under a squared error",
    "targets independent of an untied i.i.d. Gaussian linear head: by Stein the head input's energy derivative sums "
    "over uses with coefficient 2 V sigma_W^2 / R (the squared error's divergence 2 V over V outputs), exact")

POPULATION_FRESH_SUM = Stated(
    "first-step population sum",
    "a sum's half-energy pulls back to each summand with its squared factor: all but one summand carry a private "
    "zero-mean draw linearly (`draws.fresh`), so the cross terms E[a_i . d a_j] vanish relative to the diagonal ones at "
    "growing width (the verified core proves only that the init values' cross terms average to zero over the draws' "
    "sign flips; the relative vanishing at growing width is an approximation)")

POPULATION_CROSS_PATHS = Stated(
    "first-step population fan-out",
    "the head input's energy pulled back along several paths adds their contributions (`_merge_population`): the "
    "paths' cross terms are read as zero")
POPULATION_LINEARISED = Stated(
    "first-step population gradient linearised",
    "where the head input's energy pullback is underived, the logits' Jacobian J from an op's output y reads as i.i.d. "
    "entries of mean square sigma_J^2 = |g|^2 R^2 / |l|^2 (y's backward signal per unit loss gradient), the loss "
    "linearised at the predicted logits: y's mean backward signal is sigma_J^2 times the loss's divergence times y / R")

POPULATION_RADIAL = Stated(
    "first-step population radial share",
    "a normalisation without centring pulls back energy by gain² d(m / divisor(m))/dm / scale (RMS: gain² "
    "eps/(m+eps)²), exact for a fixed statistic m.")

POPULATION_NEGLIGIBLE_RADIAL = Stated(
    "negligible first-step population gradient",
    "An underived population pullback behind a normalisation of radial share eps/(m+eps) ≤ FIXED_EPS/(1+FIXED_EPS) "
    "at the statistic's mean m is read as zero: that factor scales its mean over the head draw only, and bounds no "
    "gain (the term given the head draw: `POPULATION_COHERENT`).")

POPULATION_COHERENT = Stated(
    "first-step coherent population term",
    "A parameter use's gradient carries the head draw's population term through its derived mean and spread "
    "(`POPULATION_SPREAD`) only; where it carries no spread, the term given the head draw is omitted. Every one of "
    "the K = batch·seq uses shares it, so its share of the gradient's energy grows linearly in K: not bounded.")

POPULATION_SPREAD = Stated(
    "first-step population spread",
    "Population variance uses squared pair angles and the head's (or linearised Jacobian's) projection by the loss's "
    "curvature at uniform softmax (a Wishart of V - 1 draws; a squared error's of V), with independent target noise "
    "and no higher softmax terms.")

POPULATION_SPREAD_UNDERIVED = "first-step population spread underived"


def broadcast_gain_probe(op, g: Stat) -> None:
    if lost.only_if_empty(g.lost) is not None or not any(
            d.size.powers and d not in op.param.shape for d in op.output.dims):
        return
    from .primitives.base import UnsupportedFirstStepError

    detail = (f"lost directions are not derived ({g.lost_reason or 'missing row moments'})" if g.lost is None
              else g.lost.refusal if g.lost.unknown else "the probe does not read the derived nonempty lost directions")
    raise UnsupportedFirstStepError(op.kind, op, f"the broadcast gain's probe is unsupported: {detail}")


def gain_population(sc: "StepContext", op: Op, g: Stat, x: Stat, energy: float, multiplier: float,
                    dof: float | None, *, gaussian: bool = False) -> tuple[float, float, Stat]:
    mean = population_gradient(sc, op, g, energy, multiplier)
    if not mean:
        sc.state(Stated(POPULATION_SPREAD_UNDERIVED, "Population variance is omitted: a zero population mean."))
        return mean, 0.0, g
    path = sc.population
    reasons = [reason for applies, reason in (
        (isinstance(path, PopulationPath) and path.radial, "radial normalisation pullback"),
        (dof is None and not gaussian, "no isotropic row law"),
        (g.profile is not None, "coordinate-dependent gradient profile"),
    ) if applies]
    if reasons:
        for reason in reasons:
            sc.state(Stated(POPULATION_SPREAD_UNDERIVED, f"Population variance is omitted: {reason}."))
        return mean, 0.0, g

    uses = sc.uses_of(x)
    # Average squared angles. Isotropic independent rows contribute 1/dof and coincident rows contribute 1.
    within = uses.within ** 2 + (0.0 if uses.spread_within is None else uses.spread_within)
    across = uses.across_matrix ** 2 + uses.spread_across_matrix
    k = sc.batch * uses.seq
    pair = (within.sum() + (sc.batch - 1) * across.sum()) / (uses.seq * k)
    n = sc.ctx.numel(op.output.dims)
    if gaussian:
        entry_var, off_column = 2 * pair, (n - 1) * pair
    else:
        angle2 = pair + (1.0 - pair) / dof
        # E[y_ui^2 y_vi^2] / E[y_ui^2]^2 - 1 = d (1 + 2 cos^2(u,v)) / (d + 2) - 1 = 2 pair (d - 1) / (d + 2)
        entry_var = 2 * pair * (dof - 1) / (dof + 2)
        off_column = float(nonnegative(n * angle2 - 1 - entry_var, n * angle2 + 1 + entry_var,
                                       within.size + across.size + 8, "the population's off-column variance"))
    # The loss's curvature projects the logits: a cross entropy's centring leaves a Wishart matrix of V - 1 draws
    # (raw column variance 2/V plus the centring correction), a squared error's identity one of V.
    draws = sc.classes - 1 if sc.law == "cross_entropy" else sc.classes
    relative_var = entry_var + (2 * (1 + entry_var) + off_column) / draws
    sc.state(POPULATION_SPREAD)
    # Replace the loss kernel's logit-following part; the target noise and the shared target skew keep their energies.
    energy = sc.target_energy
    noise = scaled(g, math.sqrt(energy / sc.loss_energy))
    skew = sc.target_skew / energy
    kernel = Uses(equicorrelated(uses.seq, skew), skew)
    return mean, abs(mean) * math.sqrt(relative_var), replace(noise, rho=skew, rho_across=skew, uses=kernel,
                                                            loss_kernel=kernel)


def folded_mean(mean: float, sd: float) -> float:
    """E |mean + N(0, sd^2)|, elementwise over an array ``mean``."""
    if sd <= 0:
        return abs(mean)
    z = mean / sd
    return sd * math.sqrt(2 / math.pi) * np.exp(-z * z / 2) + mean * erf(z / math.sqrt(2))


LOSS_HIT_UNIFORM = Stated(
    "first-step loss hits",
    "The two-point cross-entropy closure reads softmax at uniform, its input's fluctuations as a Gamma scale mixture "
    "of Gaussians matched to their fourth moment, lighter tails as a fair coin plus a Gaussian matched to it (kurtosis "
    "3 - 2 f^2 for the coin's share f of the variance; exact at kurtosis 1, a two-point law).")


def _log1p(w):
    """log(1 + w) for complex ``w``, accurate near 0 (numpy's complex log1p is not)."""
    with np.errstate(divide="ignore"):
        return 0.5 * np.log1p(2 * w.real + np.abs(w) ** 2) + 1j * np.arctan2(w.imag, 1 + w.real)


def _loss_hit_l1(law: GradientLaw, count: float) -> float:
    """Mean absolute gradient per entry in units of |k| rms(delta) rms(x), with uniform softmax probabilities."""
    classes, targets = law.loss_hits
    miss = 1 / classes
    p = np.array([miss] if targets is None else targets)
    uses = count * (law.effective_uses / law.uses)
    if uses <= 0:
        return 0.0
    x = law.x
    mean = x.along.mean
    m2 = miss * (1 - miss)
    skew = float(np.mean((p - miss) ** 2)) / m2
    tol = 8 * np.finfo(float).eps
    if not abs(mean) <= 1.0 + tol:
        raise FirstStepRefused("the loss-hit input's mean is nonfinite or exceeds its RMS")
    across = x.rho if x.rho_across is None else x.rho_across
    if math.isclose(abs(mean), 1.0, rel_tol=0.0, abs_tol=tol) or all(
            math.isclose(m, 1.0, rel_tol=0.0, abs_tol=tol) for m in (x.kurt, x.rho, across)):
        # A constant input sums signed signals, with the skew already contributing to the sum's second moment.
        n = math.floor(count)
        fraction = count - n

        def absolute(k):
            if k == 0:
                return 0.0
            cut = k * miss
            below = math.floor(cut)
            l1 = k * p - cut + 2 * (cut * binom.cdf(below, k, p) - k * p * binom.cdf(below - 1, k - 1, p))
            return float(l1.mean())

        l1 = (1 - fraction) * absolute(n) + fraction * absolute(n + 1)
        energy = m2 * (count + n * (n - 1 + 2 * fraction) * skew)
        return l1 * math.sqrt(uses / energy)

    # x = mean + s Z: match the scale energy of the symmetric fluctuations using their fourth moment.
    variance = 1 - mean * mean
    fourth = x.kurt - mean ** 4 - 6 * mean * mean * variance
    kurt = fourth / variance ** 2
    nu = max(kurt / 3 - 1, 0.0)
    coin = math.sqrt((3 - max(kurt, 1.0)) / 2) if kurt < 3 else 0.0   # lighter tails' coin share (`LOSS_HIT_UNIFORM`)
    atoms = np.array([miss - 1, miss]) / math.sqrt(m2 * uses)
    squares = variance * atoms ** 2
    n = math.floor(uses)
    fraction = uses - n
    # The effective count already carries the cross-use energy from target skew.
    energy = uses + n * (n - 1 + 2 * fraction) * mean ** 2 * skew

    def deficit(t):
        """1 - Re phi_Y(sqrt(2) t), elementwise over an array ``t``."""
        energy = np.multiply.outer(t * t, squares)
        log_atoms = -np.log1p(nu * energy) / nu if nu else -(1 - coin) * energy
        if coin:        # the fair coin's transform, cos (a t), beside its Gaussian part
            log_atoms = log_atoms + _log1p(-2 * np.sin(np.sqrt(coin * energy / 2)) ** 2 + 0j)    # log cos, exact at 0
        if mean:
            log_atoms = log_atoms + 1j * math.sqrt(2) * mean * np.multiply.outer(t, atoms)
        hit_log, miss_log = log_atoms[..., :1], log_atoms[..., 1:]
        # The binomial theorem sums the conditional transforms over the hit count (a log-sum-exp, both may underflow).
        top = np.maximum(hit_log.real, miss_log.real)
        with np.errstate(invalid="ignore"):
            log_draw = top + _log1p((1 - p) * np.expm1(miss_log - top) + p * np.expm1(hit_log - top))
        gone = np.isneginf(top)         # a transform underflowed to 0
        log_draw = np.where(gone, 0.0, log_draw)
        out = np.where(gone, 1.0, -np.expm1(n * log_draw) if n else 0.0)
        # A fractional effective count mixes its neighbouring integers, preserving its mean energy.
        out -= fraction * (1 - out) * np.where(gone, -1.0, np.expm1(log_draw))
        return np.mean(out, axis=-1).real

    # E|Y| = sqrt(2)/pi times the integral of (1 - Re phi_Y(sqrt(2) t)) / t^2.
    rtol = 1e-9
    if not coin or not n:
        integrand, upper, extra = (lambda t: float(deficit(np.array(t))) / (t * t)), np.inf, 0.0
    else:
        # a coin's transform does not decay: fold Int_0^inf over periods P of the miss atom's cosine, Sum_j g(t + j P),
        # to J periods where the Gaussian part's damping (|phi| <= e^(-n (1 - coin) a^2 t^2)) bounds the rest, beyond
        # which 1 - Re phi reads 1 (trigamma); a two-point input without a mean is periodic (J = 0, every period alike)
        period = 2 * math.pi / math.sqrt(2 * coin * squares[1])
        damping = n * (1 - coin) * squares[1]
        periodic = coin == 1 and not mean
        tail = 30.0     # e^-30: the folded remainder's relative size
        if not periodic and not (damping > 0 and math.sqrt(tail / damping) / period * len(p) <= 2 ** 22):
            raise FirstStepRefused("the loss-hit closure's coin transform decays too slowly to fold "
                                   f"(coin share {coin:.6g}{', a mean' if mean else ''})")
        folds = 0 if periodic else math.ceil(math.sqrt(tail / damping) / period)
        shifts = np.arange(folds + 1) * period

        def integrand(t):
            if periodic:
                return float(deficit(np.array([t]))[0]) * polygamma(1, t / period) / period ** 2
            at = t + shifts
            return float(np.sum(deficit(at) / at ** 2)) + polygamma(1, folds + 1 + t / period) / period ** 2
        upper = period
        extra = 0.0 if periodic else math.exp(-tail) / (folds * period)    # Int_0^P Sum_(j > J) |phi| / (t + j P)^2
    # a fold's features sit at every scale below P (the hit atom's cosine, both dampings): octaves resolve them
    edges = [0.0, np.inf] if upper == np.inf else [0.0, *np.geomspace(upper * 2.0 ** -60, upper, 61)]
    root, error, failure = 0.0, extra, []
    for lo, hi in zip(edges, edges[1:]):
        # each piece to rtol relative, or to its share of rtol absolute (a piece far below the integral's size)
        part, part_error, _, *failed = integrate.quad(integrand, lo, hi, epsabs=rtol / len(edges), epsrel=rtol,
                                                      limit=400, full_output=True)
        root, error, failure = root + part, error + part_error, failure + failed
    if failure or not (0.0 < root < math.inf and error <= rtol * root):
        raise FirstStepRefused("the two-point loss-hit quadrature did not meet its relative error tolerance")
    return sign_mean() * uses / math.sqrt(math.pi * energy) * root


def _independent_loss_uses(law: GradientLaw) -> bool:
    if law.corr != 0 or law.effective_uses != law.uses:
        return False
    coherence = law.coherence
    if coherence is None:
        return True
    inputs = coherence.inputs
    return coherence.mixed_uses == 1 and (inputs is None or (
        np.array_equal(inputs.within, np.diag(np.diag(inputs.within)))
        and (coherence.batch == 1 or not np.any(inputs.across_matrix))))


def expected_l1(law: GradientLaw) -> float:
    """E ||G||_1. One use: G_ij = k delta_i x_j and E|G_ij| = |k| E|delta| E|x_j| (independent factors; claim
    `step_first_order_gain`: <G, sign G> = |k| ||delta||_1 ||x||_1). K >= 2 uses of a random input: the entries are
    Gaussian scale mixtures given the energies, E|G_ij| = sqrt(2/pi) sqrt(ms_delta ms_x) E sqrt(Sum_u w_u) with w_u the unit-mean
    energy of use u (delta = s g with g Gaussian: w = s^2 x^2 / (ms_delta ms_x), variance kurt_delta kurt_x / 3 - 1),
    whose Gamma-matched root mean (`gamma_root_var`) is the chi mean of claim `step_norm_mean` for Gaussian delta and x
    and sqrt(K) for a constant input. With independent input uses and uncorrected coherence, a direct loss signal uses
    binomial target hits and Gamma-matched input scale energies,
    approximating softmax probabilities as uniform at finite logits. A supplied latent root takes precedence; lookups
    use their column counts and signal moments (`sum_root`; claim `step_gain_gaussian`)."""
    if law.mean or law.mean_sd:
        entries = law.numel
        noise = _noise_f2(law) / entries if entries else 0.0
        if law.delta.profile is None:
            return entries * folded_mean(law.mean, math.sqrt(noise + law.mean_sd ** 2))
        return law.cols * sum(folded_mean(p * law.mean, math.sqrt(p * noise + (p * law.mean_sd) ** 2))
                              for p in law.delta.profile)
    k, d, x = abs(law.multiplier), law.delta, law.x
    c = STEP_GAIN_GAUSSIAN.value("sign_mean")
    columns = sum(col.count * col.root for col in law.columns)
    rows = law.rows * profile_root(d)                   # Sum_i sqrt(profile_i): row i's entries scale by its root
    if x is None:
        return rows * k * c * d.rms * columns
    if law.uses == 1:
        return rows * k * d.abs * columns
    if (law.loss_hits is not None and law.root is None and law.uses > 0 and x.rms > 0
            and x.along is not None and x.along.mean is not None
            and _independent_loss_uses(law)):
        ms = x.rms ** 2
        absolute = sum(col.count * _loss_hit_l1(law, col.energy / ms if ms else law.uses) for col in law.columns)
        return rows * k * d.rms * x.rms * absolute
    root = gamma_root_var(law.effective_uses, max(d.kurt * x.kurt / 3.0 - 1.0, 0.0)) if law.root is None else law.root
    return rows * law.cols * k * c * d.rms * x.rms * root


def expected_f2(law: GradientLaw) -> float:
    """E ||G||_F^2 = m k^2 sigma^2 Sum_j E X_j (claim `step_gain_gaussian`, part 4: uncorrelated uses; the constant 1 of
    this second moment has nothing to read), times sum(Gamma o S) / K for correlated uses (a lookup's columns carry it), plus
    the population part's mean square (`GradientLaw.mean`^2 + `GradientLaw.mean_sd`^2)."""
    noise = _noise_f2(law)
    if not (law.mean or law.mean_sd):
        return noise
    return noise + law.numel * profile_square(law.delta) * (law.mean ** 2 + law.mean_sd ** 2)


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
    # a spectral step: the coherence ratio R of its uses weighted by the map's partial divergence (`stein_shared`; None: the
    # law's own, `use_kernels.Coherence.shared`, which an entrywise step has)
    shared: float | None = None
    template: Template | None = field(default=None, compare=False, repr=False)     # its S_D M for both blocks


INHERITED = object()        # a `StepRule` atom its output takes from its inputs (`inherited_atoms`)


def fewest_dof(xs: Sequence[Stat]) -> float | None:
    """The fewest degrees of freedom of the inputs' `Stat.direction` marks (None: none marked)."""
    return min((x.direction for x in xs if x.direction is not None), default=None)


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
    # the rule derives its output's `Stat.along` (``along``) and its backward's along and lost moments; otherwise an
    # output or input gradient is independent along its fixed axes where all it is computed from is, and not derived
    # else
    structured: bool = False
    fixed_directions: bool = False      # carries lost moments on fixed-size tensors
    along: Along | None = None
    gated: bool | None = None           # its output's `Stat.gated` (None: any input's)
    random_gram: bool | None = None     # its output's `Stat.random_gram` (None: any input's)
    atom: PointMass | None | object = INHERITED      # its output's `Stat.atom` (`INHERITED`: `inherited_atoms`)
    row_atom: PointMass | None | object = INHERITED  # its output's `Stat.row_atom` (likewise)
    row: object = None                  # its output's row law (`Stat.row`)
    direction: float | None | object = INHERITED    # its output's `Stat.direction` (`INHERITED`: `fewest_dof`)
    value: np.ndarray | None = field(default=None, compare=False, repr=False)
    fixed_samples: np.ndarray | None = field(default=None, compare=False, repr=False)
    head_variance: float | None = None     # effective entry variance of a private Gaussian map of a whole row
    energy_scale: float | None = None      # scalar pullback of the half-energy to its sole input
    input_energy_scales: tuple[float | None, ...] | None = None   # optional scalar pullback for each input
    input_energy_stated: Stated | None = None
    energy_norm_negligible: bool | None = None   # radial pullback of a normalisation, with negligible positive eps


@dataclass
class StepContext:
    """What a first-step rule needs besides statistics: the model's context (sizes, factors, multipliers, init scales at
    the shape, `seq_len`, `notes`), the batch and the positions each op is used at, and the data's token counts."""
    ctx: object                                         # torch_ops.Context
    batch: int
    seq_len: int
    tracked: frozenset[str]                             # tensors a trained gradient reads (`onset.gradient_tracked`)
    coherent: frozenset[str] = frozenset()              # sums over copies read coherent at init (`coherent_copy_sums`)
    bounded: Mapping[str, Stated] = field(default_factory=dict)  # of those, sums over copies not identical: a bound
    token_probs: Sequence[float] | None = None          # unigram probabilities of a one-hot token input (None: uniform)
    loss_energy: float = 0.0                            # E |p - onehot|^2 of one use (`_loss_stat`'s energy)
    loss_rows: int = 1                                  # the loss's rows, batch x its positions: the mean loss's divisor
    loss_seed: float | None = None                      # its objective's seed at the shape (`objectives.at_shape`)
    law: str | None = None                              # its objective's law (`objectives.law`); None: not read
    target_skew: float = 0.0                            # ||pi - uniform||^2
    target_energy: float = 0.0                          # the loss gradient's part not following the logits, of one use
    classes: int = 0                                    # the loss's outputs V
    population: PopulationPath | Unavailable = Unavailable("the head input's energy path is unavailable")
    stated: dict = field(default_factory=dict)          # the assumptions the rules applied (`state`), in order
    lost_drops: dict[str, set[tuple[str, str]]] = field(default_factory=dict)   # reason -> (op kind, output)
    graph_inputs: dict = field(default_factory=dict)    # graph input tensor -> its statistics
    overridden_inputs: frozenset[str] = frozenset()      # graph inputs supplied through input_stats
    facts: object = None                                # the graph's `measurable.Facts` (`Primitive.certificates`)
    provenance: object = None
    fresh_sums: dict[tuple[tuple[Tensor | Op, ...], ...], bool] = field(default_factory=dict, repr=False, compare=False)
    layer: int = 0

    def state(self, assumption: Stated) -> None:
        """Record an assumption a rule applied (reported by `StepConstants.stated`)."""
        self.stated[assumption] = None

    def drop_lost(self, op: Op, g: Stat, reason: str, *, entries: int | None = None) -> Stat:
        """``g`` past a map that does not transport its lost directions: derived ones whose removed mean square is
        known (`Lost.deficit`) are dropped under `LOST_DIRECTIONS_DROPPED`; underived ones stay underived, so a later
        read requiring them refuses; `lost.Unknown` ones are carried."""
        if lost.only_if_empty(g.lost) is not None or (g.lost is not None and g.lost.unknown):
            return g
        if g.lost is None or g.lost.deficit is None:
            return g.with_lost(None, reason)
        self.state(LOST_DIRECTIONS_DROPPED)
        self.lost_drops.setdefault(reason, set()).add((op.kind, op.output.name))
        along = g.along
        if entries is not None and g.lost is not None and g.lost.stored and along is not None:
            _, along = of_second(g.stored_second(entries), 0.0)
        return replace(g, along=along, lost=lost.Lost(), lost_reason=None, removed=None)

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
    return QUINTIC_DIVIDED_DIFFERENCE.evaluate(steps=steps, s=s, t=t)


def _spectrum(stat: Stat | None, n: int) -> np.ndarray:
    """The relative eigenvalues (mean 1) of the covariance of ``stat``'s ``n`` feature coordinates: the probe's measured
    spectrum when it has one for this many features, else flat (independent coordinates)."""
    s = None if stat is None else stat.spectrum
    if s is None or len(s) != n:
        return np.ones(n)
    s = np.clip(np.asarray(s, dtype=float), 0.0, None)
    return s / s.mean() if s.mean() > 0 else np.ones(n)


DRAWN_STEP = Stated(
    "drawn first step",
    "a first step without a closed form over its gradient's law (a spectral map's singular values and Stein ratio, "
    "unless the gradient is a single rank-one pair; a row, column or factored normalisation, Newton-Schulz of Sign(G), "
    "a post-step second moment, a Sinkhorn balance not reduced to a sign step) is read on one fixed-seed draw of the "
    "law's Gaussian ensemble (`_gradient_draw`): within O(1 / sqrt(rows cols)) of the ensemble's expectation by random "
    "matrix theory (not proved); its i.i.d. Gaussian entries miss non-Gaussian signals and inputs and a scale a row or "
    "column shares across uses: on K << rows, cols uses the factored gain goes as rho = E||a|| / sqrt(E||a||^2) of a "
    "row's (column's) K-use vector, which the draw reads as a Gaussian's (docs/findings_log.md, 2026-11-04)")


def _row_scale(law: GradientLaw) -> np.ndarray:
    """The rows' relative variances in a draw: the signal's coordinate profile, else its covariance spectrum (`_spectrum`)."""
    spectrum = _spectrum(law.delta, law.rows)
    if law.delta.profile is None:
        return spectrum
    if not np.allclose(spectrum, 1.0):
        raise FirstStepRefused("a probe's covariance spectrum of a signal with a coordinate profile: not composed")
    return law.delta.profile


def _gradient_draw(law: GradientLaw, rng: np.random.Generator, spectral: bool = False):
    """One draw of the assumed ensemble of the summed gradient (`gradient_spectrum`): (Delta, X) with G = Delta X^T when the uses
    are drawn (signals rows x K and inputs cols x K: correlated, or few independent ones), else (G, None). Correlated draws require
    O((rows + cols) * K) memory; they never replace large-K correlations with independence. States `DRAWN_STEP` in the
    law's step context, except for a ``spectral`` read of a single rank-one pair (or none): its spectrum is exact."""
    a, b = _draw(law, rng)
    if law.context is not None and not (spectral and (a is None or a.shape[1] == 1)):
        law.context.state(DRAWN_STEP)
        if law.x is not None:      # the draw's inputs are i.i.d. Gaussian
            _read_as_gaussian("drawn first step", None, [law.x], "a gradient's input", law.context)
    return a, b


def _draw(law: GradientLaw, rng: np.random.Generator):
    k, m = int(round(law.uses)), law.rows
    coh = law.coherence
    if law.x is None:                                    # a lookup: independent Gaussian columns with the given energies
        cols = [c for c in law.columns for _ in range(int(round(c.count * c.active)))]
        if not cols:
            return None, None
        scale = np.sqrt(np.array([c.energy / c.active for c in cols]))
        rows = 1.0 if law.delta.profile is None else np.sqrt(law.delta.profile)[:, None]
        return rng.standard_normal((m, len(cols))) * scale * rows, None
    if coh is not None and coh.inputs is not None and coh.batch * coh.inputs.seq == k:
        # the uses' correlations are colourings of the Gaussian signals and inputs: G = Delta X^T with both coloured, so a
        # part shared by all uses is a spike above the bulk
        return (draw(coh.signals, coh.batch, m, rng, _row_scale(law)),
                draw(coh.inputs, coh.batch, int(law.cols), rng, _spectrum(law.x, int(law.cols))))
    if k > 8 * max(m, int(law.cols)):                    # many uses: the sum is an i.i.d. Gaussian matrix
        g = rng.standard_normal((m, int(law.cols)))
        return g * np.sqrt(np.outer(_row_scale(law), _spectrum(law.x, int(law.cols)))), None
    return (rng.standard_normal((m, k)) * np.sqrt(_row_scale(law))[:, None],
            rng.standard_normal((int(law.cols), k)) * np.sqrt(_spectrum(law.x, int(law.cols)))[:, None])


def gradient_spectrum(law: GradientLaw) -> tuple[np.ndarray, float]:
    """The singular values of the summed gradient of K uses and its Frobenius norm: those of one fixed-seed draw from the
    assumed ensemble, G = k Delta X^T with Delta (rows x K) i.i.d. N(0, sigma^2) and X (cols x K) i.i.d. with the input's RMS
    (a lookup: the active columns with their energies; correlated uses: `use_kernels.draw`; a probe's covariance spectra of x and
    Delta, `assumptions.SpectralProbe`, colour the rows), rescaled to the predicted ||G||_F (random matrix theory: the draw's
    spectrum is within O(1/min(rows, cols)) of the ensemble's; not proved). A spectral transform's first step is a function
    of it."""
    frob = math.sqrt(law.grad_f2())
    a, b = _gradient_draw(law, np.random.default_rng(0), spectral=True)
    if a is None:
        return np.zeros(0), 0.0
    s = np.linalg.svd(a if b is None else a @ b.T, compute_uv=False)
    return s * (frob / np.linalg.norm(s)), frob


def spectral_divergence(g: np.ndarray, f: Callable, df: Callable, normalised: bool,
                        divided_difference: Callable | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The partial divergence of a spectral map F(G) = U f(S) V^T (with ``normalised``, f(S / ||G||_F), as Newton-Schulz
    after its normalisation): the n x n matrix D_jl = Sum_i dF_ij / dG_il, which Stein's lemma turns into the part of a step's
    output coherent with its own backward signals (`stein_shared`). It is diagonal in G's right singular basis, D = V diag(c)
    V^T, by the Daleckii-Krein derivative of a singular value function: for k <= r = min(m, n),
    c_k = f'(s_k) + Sum_{l != k} (s_l f(s_l) - s_k f(s_k)) / (s_l^2 - s_k^2) + (m - r) f(s_k) / s_k, and c_k = Sum_l f(s_l) / s_l
    for the n - r null directions of a wide G; the normalisation adds -t_k^2 f'(t_k) / ||G||_F with t = s / ||G||_F (and f'
    is taken in t). Checked against autograd of the executed `newton_schulz.orthogonalise` (tests). Returns (V, c)."""
    m, n = g.shape
    _, s, vt = np.linalg.svd(g, full_matrices=True)
    r = min(m, n)
    s = s[:r]
    norm = float(np.linalg.norm(s)) if normalised else 1.0
    if normalised and norm == 0.0:
        raise ValueError("spectral_divergence cannot normalise a zero matrix")
    t = s / norm
    fs, dfs = f(t), df(t) / norm                  # f and its derivative in s
    c = np.zeros(n)
    zero = s == 0
    if np.any(zero) and (not np.all(np.isfinite(dfs[zero])) or np.any(fs[zero] != 0)):
        raise ValueError(
            "spectral_divergence requires f(0) = 0 and finite f'(0) at a zero singular value"
        )
    for k in range(r):
        terms = []
        for ell in range(r):
            if ell == k:
                continue
            if divided_difference is not None:
                terms.append(divided_difference(float(t[k]), float(t[ell])) / norm)
            elif s[ell] == s[k]:
                terms.append(dfs[k] if s[k] == 0 else (fs[k] + s[k] * dfs[k]) / (2.0 * s[k]))
            else:
                terms.append((s[ell] * fs[ell] - s[k] * fs[k]) / (s[ell] ** 2 - s[k] ** 2))
        radial = dfs[k] if s[k] == 0 else fs[k] / s[k]
        c[k] = dfs[k] + sum(terms) + (m - r) * radial
        if normalised:
            c[k] -= t[k] ** 2 * dfs[k]
    if n > r:
        ratios = dfs.copy()
        np.divide(fs, s, out=ratios, where=~zero)
        c[r:] = np.sum(ratios)
    return vt.T, c


def stein_shared(law: GradientLaw, f: Callable, df: Callable, normalised: bool,
                 divided_difference: Callable | None = None) -> tuple[float | None, Template | None]:
    """The coherence ratio R = K tr((S_D M)^2) / tr(S_D M)^2 of a spectral step's uses (as `use_kernels.Coherence.shared`, with
    the inputs' Gram matrix S replaced by S_D = X^T D X, D the map's partial divergence, `spectral_divergence`): by Stein's
    lemma the mean of the step's output at use q given the loss gradient is Sum_u (x_q^T D x_u) times the Jacobian of use u
    applied to its loss gradient (the derivative of the step with respect to the backward signal of use u), so the uses'
    coherent change of the logits weights each pair by x_q^T D x_u instead of the entrywise steps' x_q . x_u. An orthogonalising
    map has a small divergence along the gradient's strong singular directions (D ~ f / s there), so a direction all uses
    share is suppressed. Computed on one fixed-seed draw of the gradient's ensemble (the one `gradient_spectrum` uses); None
    where the uses' correlations are not drawn (the law's own R applies). Also returns the template S_D M projected on the
    uses' block form (`use_kernels.project`), for the overlap with other parameters' coherent changes."""
    coh = law.coherence
    a, b = _gradient_draw(law, np.random.default_rng(0), spectral=True)
    if b is None or coh is None:
        return None, None
    v, c = spectral_divergence(a @ b.T, f, df, normalised, divided_difference)
    xv = v.T @ b
    s_d = xv.T @ (c[:, None] * xv)
    gram = law.delta.gram if law.delta.gram is not None else coh.signals
    sm = s_d @ dense(gram, coh.batch)
    tr = float(np.trace(sm))
    if tr <= 0:
        return None, None
    # the signals' data-law covariance Gamma is not applied here (unlike `use_kernels.coherence`): the divergence weights
    # x_q^T D x_u of an orthogonalising map are not positive (D is small, even negative, along the shared directions Gamma
    # would weight), and the gain they would normalise is the spectrum's, not tr(S_D Gamma)
    block = project(sm, coh.batch)
    return max(float(law.uses * np.sum(sm * sm.T) / tr ** 2), 1.0), Template(block, block, tr)


def muon_spectrum_response(law: GradientLaw, steps: int = 5) -> StepResponse:
    """Muon's first step on a gradient of K uses: the gradient's singular values s_j (`gradient_spectrum`) go through the
    executed quintic, so <G, NS(G)> = Sum_j s_j p^steps(t_j) and ||NS(G)||_F^2 = Sum_j p^steps(t_j)^2 with t_j = s_j / ||G||_F
    (claim `newton_schulz_spectral`; one use is rank one, t = 1, p^5(1) = 0.6964: claim `step_first_order_gain`). p^5 is not
    monotone (it oscillates between 0.6 and 1.2), so the spectrum's spread matters, not only its mean."""
    s, frob = gradient_spectrum(law)
    p = np.array([ns_iterate(steps, float(t)) for t in s / frob]) if frob > 0 else np.zeros(0)
    gain = float(np.sum(s * p))
    shared, template = stein_shared(law, lambda t: np.array([ns_iterate(steps, float(x)) for x in t]),
                                    lambda t: np.array([ns_derivative(steps, float(x)) for x in t]), normalised=True,
                                    divided_difference=lambda s, t: ns_divided_difference(steps, s, t))
    return StepResponse(gain, math.sqrt(float(np.sum(p ** 2))), shared, template)


def muon_rank_cap_range(law: GradientLaw, steps: int = NEWTON_SCHULZ_STEPS,
                        eps: float = NEWTON_SCHULZ_EPS) -> tuple[float, float]:
    """The bracket lo sqrt(#{d_j >= delta^2}) <= ||NS(G)||_F <= hi sqrt(rank G) of claim `muon_rank_cap` (any gradient;
    the lower bound needs its ``steps``, else 0), d_j = (s_j / (||G||_F + eps))^2, ``steps`` and ``eps`` by default
    `newton_schulz.orthogonalise`'s, on `gradient_spectrum`'s draw. Its ||G||_F is sqrt(`law.grad_f2()`), the executed
    gradient's norm: the backward is seeded with the mean loss's gradient (loss_ms = raw / (loss_rows D)^2, as
    `torch_model.loss_fn`), so eps is added in its units."""
    hi, lo, delta = (float(MUON_RANK_CAP.value(k)) for k in ("hi", "lo", "delta"))
    s, frob = gradient_spectrum(law)
    if frob <= 0:
        return 0.0, 0.0
    d = (s / (frob + eps)) ** 2
    rank = int(np.sum(s > 1e-12 * s.max()))
    band = float(np.sum(d >= delta ** 2)) if steps >= MUON_RANK_CAP.value("steps") else 0.0
    return lo * math.sqrt(band), hi * math.sqrt(rank)


def spectral_response(law: GradientLaw, power: float) -> StepResponse:
    """The first step of a transform that maps each singular value s_j of the gradient to s_j^power (the same singular
    vectors): <G, T(G)> = Sum_j s_j^(1 + power), ||T(G)||_F^2 = Sum_j s_j^(2 power), over the spectrum of `gradient_spectrum`;
    the singular directions the gradient does not have stay zero."""
    s, _ = gradient_spectrum(law)
    s = s[s > 1e-12 * s.max()] if s.size else s
    gain = float(np.sum(s ** (1 + power)))
    shared, template = stein_shared(law, lambda t: np.maximum(t, 1e-300) ** power,
                                    lambda t: power * np.maximum(t, 1e-300) ** (power - 1), normalised=False)
    return StepResponse(gain, math.sqrt(float(np.sum(s ** (2 * power)))), shared, template)


# the largest (rows, cols) a drawn step materialises: the draw, its noise, the executed step and the transform's
# temporaries are each an array of this many float64 entries
DRAWN_ENTRIES = 1 << 24


def gradient_matrix(law: GradientLaw) -> tuple[np.ndarray, np.ndarray | None]:
    """One fixed-seed draw of the summed gradient as its (rows, cols) matrix: the noise of `gradient_spectrum`'s draw
    rescaled to E ||noise||_F^2, zero columns for a lookup's inactive ones, plus the population mean and its spread
    (`GradientLaw.mean`); and the uses' inputs (cols x K) where the draw has them (None: a lookup, or many i.i.d. uses).
    Refused above `DRAWN_ENTRIES` entries."""
    cols = int(round(law.cols))
    if law.rows * cols > DRAWN_ENTRIES:
        raise FirstStepRefused(f"a drawn first step of a {law.rows} x {cols} gradient: {law.rows * cols} entries "
                                  f"exceed the draw's cap of {DRAWN_ENTRIES}")
    a, b = _gradient_draw(law, np.random.default_rng(0))
    g = np.zeros((law.rows, cols))
    if a is not None:
        noise = a if b is None else a @ b.T
        norm = float(np.linalg.norm(noise))
        g[:, :noise.shape[1]] = noise * (math.sqrt(_noise_f2(law)) / norm if norm > 0 else 0.0)
    if law.mean or law.mean_sd:
        population = law.mean + law.mean_sd * np.random.default_rng(1).standard_normal(g.shape)
        g += population if law.delta.profile is None else population * law.delta.profile[:, None]
    return g, b


def _executed_first(transform, g: np.ndarray, betas) -> np.ndarray:
    """``transform``'s executed step at t = 1 on the (rows, cols) gradient g at eps = 0 (`Transform.execute`). An entry
    in an identically zero row or column of g may be 0 / 0 there; it is 0 for every eps > 0, so its limit is taken. Any
    other non-finite entry is an error."""
    import torch

    u = transform.execute(torch.from_numpy(g), {}, 1, betas, 0.0).numpy()
    bad = ~np.isfinite(u)
    dead = ~(g.any(axis=1)[:, None] & g.any(axis=0)[None, :])
    if np.any(bad & ~dead):
        raise FirstStepRefused(f"{transform.name}: a non-finite first-step entry off the gradient's zero rows and "
                               "columns")
    return np.where(bad, 0.0, u)


def drawn_step(law: GradientLaw, transform, betas) -> StepResponse:
    """The first step of a transform whose step is a map of the whole gradient matrix without a closed form over the
    law (a row, column or factored normalisation, Newton-Schulz of Sign(G), a post-step second moment): its executed
    step at t = 1 (eps = 0) on one fixed-seed draw of the gradient's assumed ensemble (`gradient_matrix`), as
    `gradient_spectrum` reads Muon's spectrum (random matrix theory: the draw is within O(1 / sqrt(rows cols)) of the
    ensemble's expectation; not proved)."""
    g, _ = gradient_matrix(law)
    u = _executed_first(transform, g, betas)
    return StepResponse(float(np.sum(g * u)), float(np.linalg.norm(u)))


def block_rank_one_step(law: GradientLaw, rows: bool) -> StepResponse:
    """Row (``rows``) or column blocks' step on one use's gradient G = k delta x^T (m x n, at eps = 0): row i is
    sign(delta_i) x sqrt(n) / ||x||, so <G, Q(G)> = |k| ||delta||_1 sqrt(n) ||x||_2 exactly (columns: |k| ||x||_1
    sqrt(m) ||delta||_2), each nonzero row (column) of norm sqrt(n) (sqrt(m)). Its expectation takes delta and x
    independent, as `expected_l1`, with the norms' Gamma-matched root means (`gamma_root`; a signal profile's rows add
    its spread to the energy's variance). A row is nonzero unless the signal's profile zeroes it (the law has no other
    atom at zero), as `GradientLaw.nonzero` reads it; columns count the inputs' zero columns (`active_cols`). The draw
    would read ||delta||_1 / ||delta||_2 on one Gaussian draw of m entries, neither the signal's law nor its
    expectation."""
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


def drawn_signs(law: GradientLaw, transform, betas) -> tuple[float, int]:
    """The signs of a transform's first step Q on the gradient's draw (`drawn_step`): their agreement with G, <G, sign Q>
    / ||G||_1 (scale-free, so free of the draw's Gaussian magnitudes; 0 for a zero gradient, whose gain is 0), and Q's
    nonzero count."""
    g, _ = gradient_matrix(law)
    q = _executed_first(transform, g, betas)
    l1 = float(np.sum(np.abs(g)))
    return (float(np.sum(g * np.sign(q))) / l1 if l1 > 0 else 0.0), int(np.count_nonzero(q))


def drawn_action(law: GradientLaw, transform, betas) -> float:
    """`Transform.action_ratio` of a drawn step (`drawn_step`): E_u ||U x_u||^2 / (||U||_F^2 E x^2) on the draw's own
    inputs x_u, which carry the uses' correlations. A draw of many i.i.d. uses keeps no inputs, and a zero step weighs
    no input: both refused."""
    g, x = gradient_matrix(law)
    if x is None:
        raise FirstStepRefused(f"action ratio of {transform.name}: the gradient's draw keeps no per-use inputs "
                                  "(an i.i.d. draw of many uses)")
    u = _executed_first(transform, g, betas)
    total = float(np.sum(u ** 2)) * float(np.mean(x ** 2))
    if total <= 0:
        raise FirstStepRefused(f"action ratio of {transform.name}: a zero first step (or zero inputs) has none")
    return float(np.mean(np.sum((u @ x) ** 2, axis=0))) / total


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
    # over a per-use latent (`latent`): the step at each draw (its law, coherence, Jacobian readings and action ratio the
    # draw's, its response the mixed law's) and the draw's weight; the function-space readings average over them
    drawn: tuple[tuple[float, "ParamStep"], ...] = field(default=(), compare=False, repr=False)
    # the relative half-width of its gain's randomized-QMC interval over that latent (`latent`; None: not over one)
    quadrature_error: float | None = field(default=None, compare=False)

    def over_draws(self, f: Callable[["ParamStep"], float]) -> float:
        """``f`` of the step, averaged over its latent's draws (`drawn`)."""
        return sum(w * f(d) for w, d in self.drawn) if self.drawn else f(self)

    def paired(self, other: "ParamStep", f: Callable[["ParamStep", "ParamStep"], float]) -> float:
        """``f`` of two steps, averaged over their latent's common draws weighted by sqrt(w w') (a pairing weight not
        derived: the energies' covariance with the coherence is open, `LATENT_DRAWN_MEANS`)."""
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
        (`shared_factor`), the Wishart anisotropy (`logit_moment`), or a spectral step's divided-difference response."""
        shared = self.share != 0.0 and (self.response.shared is not None or self.coherence is not None)
        return (self.mixed and (shared or self.anisotropic)) or (self.spectral and self.response.shared is not None)

    @property
    def shared_factor(self) -> float:
        """The coherent function-space energy over the aligned energy: 1 + share^2 (R - 1) with R = K tr((S Gamma)^2) /
        tr(S Gamma)^2 (`use_kernels.Coherence.shared`; for a spectral step the divergence-weighted R of its response,
        `stein_shared`): the step's change of the logits adds across uses through the Jacobian they share (claim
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
        itself, `shared_factor`."""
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
        scale = self.law.radius / self.response.fro if self.sphere and self.response.fro else 1.0
        return self.lr * self.response.gain * scale

    @property
    def step_fro(self) -> float:
        """||step||_F per unit base lr."""
        return self.lr * (self.law.radius if self.sphere and self.response.fro else self.response.fro)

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
    """The result: every parameter use's first step (or why it is refused, ``refused``), the forward / backward
    statistics (one entry per op instance, its `Refusal` where refused) and the loss gradient's statistics:
    ``loss_gradient_ms`` the mean square of the cross-entropy gradient per logit and use (the mean loss over the batch
    and positions), ``classes`` the logits V, ``loss_rows`` the uses the loss reads (batch x the logits' positions)."""
    params: dict[tuple[str, int], ParamStep]
    forward: dict[str, list[Stat | Refusal]] = field(default_factory=dict)
    backward: dict[str, list[float | Refusal]] = field(default_factory=dict)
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
    # the parameter uses refused, each with why: a refused statistic their forward input or gradient reads (`Refusal`;
    # an op's refused backward refuses the gradient of every input it does not cut, `_backward`)
    refused: Mapping[tuple[str, int], FirstStepRefused] = field(default_factory=dict, kw_only=True)
    # the parameter uses whose gradient is identically zero: no first step, gain 0
    zero: frozenset[tuple[str, int]] = field(default_factory=frozenset, kw_only=True)
    init_stated: tuple[Stated, ...] = ()         # what the init law's limits assume (`init_law.stated`)
    rules_stated: tuple[Stated, ...] = ()        # the assumptions the first-step rules applied (`StepContext.state`)
    lost_drops: Mapping[str, frozenset[tuple[str, str]]] = field(default_factory=dict)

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

    @property
    def p_sq(self) -> float:
        """The loss rule's E |softmax(logits)|^2."""
        return _p_sq(self.classes, self.classes * self.loss_gradient_ms * (self.loss_rows / self.loss_seed) ** 2)

    def _selected(self, names):
        """The steps of ``names`` (None: all); a refused one among them refuses (never left out of a total)."""
        if refused := next((e for key, e in self.refused.items() if names is None or key[0] in names), None):
            raise refused
        return [p for key, p in self.params.items() if names is None or key[0] in names]

    def gain(self, names=None) -> float:
        """Total first-order loss decrease per unit base lr of the parameters ``names`` (default all)."""
        return sum(p.gain for p in self._selected(names))

    def function_space(self, names=None) -> dict[str, float]:
        """The function-space step of the parameters ``names`` stepped together, per unit base lr, over the K uses and V
        logits of the batch. ``gain``: the first-order loss decrease. ``aligned`` = gain / ||dL/df||: the part of the
        change of the logits along -dL/df (exact to first order, `first_step_descent`; validated). ``rms``: the RMS of
        the whole change over uses and logits, from the aligned part and the incoherent parts of the parameters
        (`ParamStep.incoherent`: independent uses; a LOWER bound where the uses are correlated, which they are across
        positions and for repeated inputs: measured up to 3x low for matrices that feed attention or are fed by repeated
        tokens, 0.9 for the readout and the vector parameters). ``curvature``: the Gauss-Newton second-order term of the
        loss along the step, per unit lr squared, at the logits the gain reads (the mean cross-entropy's Hessian on them
        is (diag p - pp') s / K per use, s its objective's seed) for a change isotropic over the classes and independent
        of p: (1 - E|p|^2) s rms^2, E|p|^2 from the loss gradient's mean square ((1 - 1/V) rms^2 at vanishing logits); a
        squared error's is 2 s / K, so 2 V s rms^2; a lower bound on that term, as rms is. ``greedy``: gain / curvature,
        the lr that minimises this quadratic model: the best one-step lr of the group alone, an upper bound by the same
        lower bound (the dropped term dL/df . d2f[u, u] has either sign)."""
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
        coherent = sum(aligned[id(p)] * aligned[id(q)] * p.paired(q, lambda a, b: a.cross_factor(b, k) * min(
            a.logit_moment, b.logit_moment)) for p in mixed for q in mixed)
        own = [max(k * p.over_draws(lambda s: s.incoherent(v) * (s.coupling if s.spectral else 1.0))
                   - (aligned[id(p)] ** 2 * p.over_draws(lambda s: s.shared_factor) * (v + 1) / p.law.rows
                      if id(p) in aligned else 0.0), 0.0)
               for p in params]
        total = coherent + sum(own)
        rms_sq = total / (k * v)
        # the seed s multiplies the gradient (its mean square by s^2) and the Hessian: a squared error's is 2 s / K per
        # use; a cross-entropy's (diag p - pp') s / K, E |p|^2 from the loss gradient's mean square per use,
        # (E |p|^2 - 2 / V + 1) / V (`cross_entropy_gradient_ms`)
        if self.law == "mse":
            curvature = 2 * v * rms_sq * self.loss_seed
        else:
            curvature = (1 - self.p_sq) * rms_sq * self.loss_seed if v > 1 else 0.0
        return dict(gain=gain, aligned=math.sqrt(aligned_sq), rms=math.sqrt(rms_sq), curvature=curvature,
                    greedy=gain / curvature if curvature else math.inf)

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
    from .provenance import coherent_copies_stated, copy_sums, init_provenance, scoped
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
    loss_inputs = frozenset(state[t] for t in graph.loss_inputs)
    tracked = frozenset(name for name, flag in gradient_tracked(graph).items() if flag)
    with scoped(model.derivation_init):
        bounded = {c.site: coherent_copies_stated(c) for c in copy_sums(graph) if c.site in model.bounded_copies}
    facts = measurable.analyse(graph)
    # eps unused: only transform / lr / sphere / step are read
    groups = {g["name"]: g for g in _measuring_param_groups(model, base_lr, DEFAULT_EPS, optimizer=optimizer,
                                                            base_betas=betas)}

    source_provenance = init_provenance(graph, model.derivation_init)
    fresh_sums = {}     # structural verdicts shared by the latent draws

    def compose(latent=None) -> _Composition:
        sc = StepContext(ctx, batch, seq_len, tracked=tracked, coherent=model.coherent_copies, bounded=bounded,
                         token_probs=data.tokens, facts=facts, overridden_inputs=overridden_inputs, law=law,
                         provenance=source_provenance, fresh_sums=fresh_sums)
        return _compose(model, instances, loss_inputs, sc, input_stats, data, probe, groups, base_lr, latent)
    try:
        composed = compose()
        laws, errors = {key: entry.law for key, entry in composed.entries.items()}, {}
    except GatedStatistic as refused:
        composed, laws, errors = conditioned(model, instances, compose, refused)
    sc = composed.sc
    for key, entry in composed.entries.items():
        _law_entries(entry.op, laws[key], entry.transform.entrywise)
    out, refusals = {}, dict(composed.refused)
    for key, entry in composed.entries.items():
        step = _attempt(sc, entry.step, key, laws[key], sc)       # its transform's refusal: this use's alone
        if isinstance(step, Refusal):
            refusals[key] = step.error
        else:
            out[key] = replace(step, quadrature_error=errors.get(key))
    reported_inputs = {t.name: stat for t, stat in composed.inputs.items()
                       if not is_lookup_input(t) or t.name in input_stats}
    theory = None if probe is None else step_constants(model, optimizer, betas=betas, batch=batch, seq_len=seq_len,
                                                       data=data, base_lr=base_lr, input_stats=input_stats)
    return StepConstants(out, composed.forward, composed.backward, composed.loss_ms, batch, seq_len, composed.classes,
                         data, reported_inputs, probe is not None, theory, overridden_inputs=overridden_inputs,
                         init_stated=init_law.stated(model.ctx.init_law, model.graph),
                         rules_stated=(*sc.stated, *(() if core.available() else (core.UNAVAILABLE,))),
                         lost_drops={reason: frozenset(sites) for reason, sites in sc.lost_drops.items()},
                         betas=tuple(betas), loss_rows=sc.loss_rows, loss_seed=sc.loss_seed, law=sc.law,
                         refused=refusals, zero=composed.zero)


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

    def response(self, law: GradientLaw, sc: StepContext) -> tuple[StepResponse, float]:
        """The transform's first step on ``law`` and its action ratio (a step read on a draw states it in ``sc``)."""
        in_context = replace(law, context=sc)
        return self.transform.first_step(in_context, self.betas), self.transform.action_ratio(in_context, self.betas)

    def step(self, key: tuple[str, int], law: GradientLaw, sc: StepContext) -> ParamStep:
        response, ratio = self.response(law, sc)
        step = ParamStep(key[0], key[1], law, response, self.lr, self.sphere, self.transform.name, self.jacobian, ratio,
                         self.mixed, self.share, law.coherence, self.transform.spectral, self.logit_moment,
                         self.anisotropic)
        return replace(step, drawn=tuple(
            (w, replace(step, law=e.law, coherence=e.law.coherence, jacobian_ms=e.jacobian, mixed=e.mixed, share=e.share,
                        logit_moment=e.logit_moment, anisotropic=e.anisotropic,
                        action_ratio=self.transform.action_ratio(replace(e.law, context=sc), self.betas)))
            for w, e in self.draws))


@dataclass(frozen=True)
class _Composition:
    """One composition of the first step through the graph: its context, input laws, forward statistics, backward mean
    squares (each per instance, a `Refusal` where refused), each parameter use's `_Entry` or refusal, the loss
    gradient's mean square, the logits' count and the parameter uses of identically zero gradient."""
    sc: StepContext
    inputs: dict
    forward: dict[str, list[Stat | Refusal]]
    backward: dict[str, list[float | Refusal]]
    entries: dict[tuple[str, int], _Entry]
    loss_ms: float
    classes: int
    refused: dict[tuple[str, int], FirstStepRefused]
    zero: frozenset[tuple[str, int]]


def _p_sq(classes: int, loss_energy: float) -> float:
    return loss_energy - 1 + 2 / classes


def _population_paths(instances, rules, logits, coefficient, classes, stated: Stated):
    """Pull the head's energy back over each input edge and add the contributions at shared producers."""
    missing = Unavailable("the loss has no untied, input-independent i.i.d. Gaussian head with a derived input energy",
                          coefficient)
    paths = [None] * len(instances)
    head, scale = logits, 1.0
    while rules[head].head_variance is None:
        rule = rules[head]
        ins = instances[head][2]
        if rule.energy_scale is None or rule.energy_norm_negligible is not None or len(ins) != 1 or ins[0] is None:
            return [missing] * len(instances)
        scale *= rule.energy_scale
        head = ins[0]
    (source,) = instances[head][2]
    if source is None:
        return [missing] * len(instances)
    paths[source] = PopulationPath(coefficient * scale * rules[head].head_variance, classes, stated=frozenset({stated}))
    for iid in range(source, -1, -1):
        path = paths[iid]
        if path is None:
            continue
        op, _, ins = instances[iid]
        rule = rules[iid]
        scales = rule.input_energy_scales if rule.input_energy_scales is not None else (rule.energy_scale,) * len(ins)
        for i, edge_scale in zip(ins, scales):
            if i is not None:
                pulled = path
                if isinstance(path, PopulationPath) and path.coefficient:
                    negligible = path.negligible_radial or bool(rule.energy_norm_negligible)
                    if edge_scale is not None:
                        stated = path.stated
                        if rule.input_energy_stated is not None:
                            stated |= {rule.input_energy_stated}
                        pulled = replace(path, coefficient=path.coefficient * edge_scale, negligible_radial=negligible,
                                         radial=path.radial or rule.energy_norm_negligible is not None, stated=stated)
                    elif negligible:
                        pulled = replace(path, coefficient=0.0, omitted_radial=True)
                    else:
                        pulled = Unavailable(f"the head input's energy pullback through {op.kind} at "
                                             f"{op.output.name} is underived", coefficient)
                paths[i] = _merge_population(paths[i], pulled)
    return [missing if path is None else path for path in paths]


def _merge_population(previous, incoming):
    if isinstance(previous, Unavailable):
        return previous
    if previous is None or isinstance(incoming, Unavailable):
        return incoming
    return replace(previous, coefficient=previous.coefficient + incoming.coefficient,
                   radial=(bool(previous.coefficient) and previous.radial) or
                          (bool(incoming.coefficient) and incoming.radial),
                   negligible_radial=(not previous.coefficient or previous.negligible_radial) and
                                     (not incoming.coefficient or incoming.negligible_radial),
                   omitted_radial=previous.omitted_radial or incoming.omitted_radial,
                   stated=previous.stated | incoming.stated | {POPULATION_CROSS_PATHS})


def _compose(model, instances, loss_inputs: frozenset[int], sc: StepContext, input_stats, data: DataLaw, probe, groups,
             base_lr: float, latent) -> _Composition:
    """The forward statistics, the backward sweep and every parameter use's gradient law (`step_constants`), the per-use
    latent's sources set to its values and the ops on its values executed (``latent``: `latent.Latent`, None: none)."""
    from .latent import fixed_lost, row_origin
    from .primitives import of
    from .primitives.base import UnsupportedFirstStepError, backward_cuts
    graph, ctx = model.graph, sc.ctx
    inputs = {t: (_correlated(replace(input_stats[t.name], positions=_input_positions(t, sc)))
                  if t.name in input_stats else _input_stat(t, sc))
              for t in graph.tensors.values() if t.producer is None}
    sc.graph_inputs = inputs
    stats: list[Stat | Refusal] = []
    rules_: list[StepRule | None] = []
    forward: dict[str, list[Stat | Refusal]] = {}
    ctx1 = replace(ctx, seq_len=1, notes={})          # one position per sequence: the correlation between two sequences
    for iid, (op, layer, ins) in enumerate(instances):
        sc.layer = layer
        xs = [inputs[t] if i is None else stats[i] for t, i in zip(op.inputs, ins)]
        row = model.own_rows.get(op.output.name)
        if row is not None:
            p = op.param.name
            moment = "derived" if row.missing is None else f"not derived ({row.missing})"
            raise FirstStepRefused(
                f"first-step constants of {op.output.name}: it reads {p}'s own rows (`own_rows`); its init moment is "
                f"{moment}, and neither the first step's joint gradient law of {p}'s two uses (whose sum this use's "
                f"input correlates with the rows) nor its backward through them is: untie {p} for first-step constants")
        if refused := next((x for x in xs if isinstance(x, Refusal)), None):
            stats.append(refused)       # its input's law is not derived: nor is its own
            rules_.append(None)
            forward.setdefault(op.output.name, []).append(refused)
            continue
        reads = of(op).first_step_reads_along(op, xs)
        if correlated := [c for c in model.correlated.get(op.output.name, ()) if c.along not in reads]:
            raise FirstStepRefused(correlated[0].refusal("first-step constant"))  # the rules read independence
        factor = model.op_scale.get((op, layer), 1.0)
        if latent is not None and latent.executes(op, xs):
            rule, stat = latent.executed(op, xs, factor, sc)
        else:
            if latent is not None:
                latent.admit(op, xs, sc)
            ruled = _attempt(sc, _rule, op, xs, factor, sc, ctx1, probe, layer)
            if isinstance(ruled, Refusal):
                stats.append(ruled)
                rules_.append(None)
                forward.setdefault(op.output.name, []).append(ruled)
                continue
            rule, stat = ruled
            if latent is not None and iid in latent.sources:
                (i,) = [i for t, i in zip(op.inputs, ins) if any(d.size.powers for d in t.dims)]
                origin = op.inputs[ins.index(i)].name if i is None else row_origin(i, instances, stats, ctx)
                stat = latent.condition(iid, op, xs, stat, sc, origin)
        stats.append(stat)
        rules_.append(rule)
        forward.setdefault(op.output.name, []).append(stat)
    (logits,) = loss_inputs
    if isinstance(stats[logits], Refusal):      # the loss's law reads it: every gradient is refused
        raise stats[logits].error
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
    sc.classes = classes
    # E |e_y - 1/V|^2 for a cross entropy; E |2 t|^2 for a squared error's targets t
    sc.target_energy = 4 * classes * data.gaussian_target_rms ** 2 if sc.law == "mse" else 1 - 1 / classes
    if data.targets is not None:
        sc.target_skew = sum((p - 1 / classes) ** 2 for p in data.targets)
    # the head's divergence over its outputs: a cross entropy's 1 - E|p|^2, a squared error's 2 V
    divergence = {"cross_entropy": (1 - _p_sq(classes, sc.loss_energy), POPULATION_GRADIENT),
                  "mse": (2 * classes, POPULATION_GRADIENT_MSE)}.get(sc.law)
    populations = ([Unavailable(f"a population gradient under law {sc.law!r}: its divergence is not derived")]
                   * len(instances) if divergence is None else
                   _population_paths(instances, rules_, logits, divergence[0] / rows, classes, divergence[1]))

    def sweep(seed_stat: Stat) -> list[Stat]:
        """The gradient statistics of every op instance's output, from the loss backwards."""
        grads: list[list[Stat | Refusal]] = [[] for _ in instances]
        grads[logits].append(seed_stat)
        totals: list[Stat | Refusal] = []
        for iid in range(len(instances) - 1, -1, -1):
            op, layer, ins = instances[iid]
            g = _attempt(sc, total, op, grads[iid], stats[iid])
            totals.append(g)
            if not isinstance(g, Refusal) and g.rms == 0.0:
                continue
            sent = g if isinstance(g, Refusal) else _attempt(sc, through, op, ins, g, rules_[iid])
            if isinstance(sent, Refusal):       # every input it does not cut (`backward_cuts`) reads the refusal
                for i, cut in zip(ins, backward_cuts(op)[0]):
                    if i is not None:
                        grads[i].append(Stat(0.0) if cut else sent)
                continue
            for i, gi in sent:
                grads[i].append(gi)
        return totals[::-1]

    def total(op, parts: list[Stat | Refusal], value: Stat | Refusal) -> Stat | Refusal:
        """The gradient of an instance's output from its readers' parts: a `Refusal` where a part is, or where its own
        forward law is and a nonzero part reaches it."""
        if refused := next((p for p in parts if isinstance(p, Refusal)), None):
            return refused
        if isinstance(value, Refusal):
            return value if any(p.rms for p in parts) else Stat(0.0)
        if len(parts) > 1 and value.value is not None and any(p.lost is not None and p.lost.stored for p in parts):
            parts = [fixed_lost(op, p, value.value, sc) for p in parts]
        g = _total(parts, value, ctx.numel(op.output.dims))
        active = [p for p in parts if p.rms > 0.0]
        derived = [p.lost for p in active if p.lost is not None and not p.lost.unknown]
        if (len(active) > 1 and all(p.lost is not None for p in active) and any(not d.empty for d in derived)
                and not any(d.flat or d.opaque for d in derived)):
            sc.state(LOST_CROSS_PATHS)       # `_total` merges their coefficients (`lost.merged`)
        if g.lost is not None and g.lost.opaque and g.rms > 0.0:
            # no map carries them (only their removed mean square is derived) and every read upstream reads them
            raise UnsupportedFirstStepError(op.kind, op, f"lost directions are not derived ({g.lost_reason})")
        return g

    def through(op, ins, g: Stat, rule: StepRule) -> list[tuple[int, Stat]]:
        """``rule``'s gradients of the instance's inputs (by instance id) on its output gradient ``g``."""
        from .primitives.base import UnsupportedFirstStepError
        try:
            return transported(op, ins, g, rule)
        except lost.UnknownRead as read:        # the rule read the directions of a `lost.Unknown` loss
            raise UnsupportedFirstStepError(op.kind, op, str(read)) from read

    def transported(op, ins, g: Stat, rule: StepRule) -> list[tuple[int, Stat]]:
        sent = []
        requires_lost = of(op).first_step_requires_lost
        incoming = g
        if (not requires_lost and not rule.fixed_directions and not any(d.size.powers for d in op.output.dims)
                and lost.only_if_empty(g.lost) is None):
            incoming = sc.drop_lost(op, g, g.lost_reason or "no adjoint probe map on fixed entries",
                                    entries=ctx.numel(op.output.dims))
        backward = rule.backward(incoming) if g.profile is None else _profiled(op, incoming, rule, sc)
        untransported = [gi.lost_reason for gi in backward if gi.rms > 0.0 and gi.lost is None]
        if (untransported and not requires_lost and incoming.lost is not None and not incoming.lost.unknown
                and incoming.lost.deficit is not None):
            # drop the derived directions before the map, where their removed mean square is known
            incoming = sc.drop_lost(op, incoming, untransported[0] or "no adjoint probe map")
            backward = rule.backward(incoming) if g.profile is None else _profiled(op, incoming, rule, sc)
        for t, i, gi in zip(op.inputs, ins, backward):
            if i is not None:
                growing = any(d.size.powers for d in t.dims)
                if not rule.structured:
                    gi = replace(gi, along=None if structured(g.along) else INDEPENDENT)
                if gi.rms == 0:
                    gi = replace(gi, lost=lost.Lost(), lost_reason=None)
                elif (growing and lost.only_if_empty(gi.lost) is None and not (gi.lost is not None and gi.lost.unknown)
                      and not lost.supported(fixed_size(t.dims, ctx))):
                    gi = gi.with_lost(None, "too many fixed rows to transport lost directions")
                elif not rule.structured and incoming.lost is not None and incoming.lost.unknown:
                    gi = gi.with_lost(None, incoming.lost.refusal)      # underived, as a derived loss here
                elif not rule.structured:
                    gi = gi.with_lost(lost.only_if_empty(incoming.lost),
                                      incoming.lost_reason or "the primitive does not transport lost directions")
                if gi.rms > 0.0 and gi.lost is None:
                    reason = gi.lost_reason or "no adjoint probe map"
                    if requires_lost:
                        if lost.only_if_empty(incoming.lost) is None:
                            raise UnsupportedFirstStepError(op.kind, op,
                                                            f"lost directions are not derived ({reason})")
                    else:
                        gi = sc.drop_lost(op, gi, reason)
                elif gi.rms > 0.0 and not requires_lost and not rule.fixed_directions and not growing:
                    gi = sc.drop_lost(op, gi, "no adjoint probe map on fixed entries", entries=ctx.numel(t.dims))
                if (gi.lost is not None and not gi.lost.unknown and not gi.lost.empty and not gi.lost.stored
                        and stats[i].rms == 0):
                    gi = replace(gi, lost=lost.transformed(gi.lost, lambda a: 0 * a))   # its probe component: 0
                sent.append((i, gi))
        return sent
    totals = sweep(seed)
    # the Jacobian's Gram matrix across uses is the backward structure of an i.i.d. loss gradient; it differs from the signals'
    # when the targets' law is skewed (the signals then share a part)
    iid_seed = loss_stat(None)
    grams = sweep(iid_seed) if (seed.rho > 0 or seed.rho_across > 0) else totals
    entries: dict[tuple[str, int], _Entry] = {}
    refusals: dict[tuple[str, int], FirstStepRefused] = {}
    zero: set[tuple[str, int]] = set()
    backward: dict[str, list[float | Refusal]] = {}
    loss_unit = loss_ms * classes                       # |l|^2 of one use: a backward signal has mean square sigma_J^2 |l|^2
    for iid in range(len(instances) - 1, -1, -1):
        op, layer, ins = instances[iid]
        g, rule = totals[iid], rules_[iid]
        # one entry per instance: a refused gradient (in either sweep) or forward law is kept as its `Refusal`
        refused = next((s for s in (grams[iid], g, stats[iid]) if isinstance(s, Refusal)), None)
        backward.setdefault(op.output.name, []).append(g if isinstance(g, Refusal) else g.rms ** 2)
        if not isinstance(g, Refusal) and g.rms == 0.0:
            if op.param is not None:
                zero.add((op.param.name, layer))
            continue
        if op.param is not None and (rule is None or rule.gradient is not None):
            key = (op.param.name, layer)
            if key in entries or key in refusals:
                raise FirstStepRefused(f"{op.param.name}: a parameter used by several ops (tied weights)")
            group = groups.get(model.key(op.param.name, layer))
            if group is None:                    # frozen
                continue
            if refused is not None:
                refusals[key] = refused.error
                continue
            sc.population = populations[iid]
            factor = model.op_scale.get((op, layer), 1.0)
            if isinstance(sc.population, PopulationPath) and factor != 1:
                sc.population = replace(sc.population, coefficient=sc.population.coefficient * factor ** 2)
            law = _attempt(sc, rule.gradient, replace(g, gram=grams[iid].uses if grams is not totals else None,
                                                      spectrum=None if probe is None else
                                                      probe.backward.get((op.output.name, layer))))
            if isinstance(law, Refusal):
                refusals[key] = law.error
                continue
            if divergence is not None and not law.mean_sd:
                sc.state(POPULATION_COHERENT)
            if law.output_signal:
                law = replace(law, row_repeats=law.rows // fixed_size(op.output.dims, ctx))
                if iid in loss_inputs:
                    law = replace(law, loss_hits=(classes, data.targets))
                    sc.state(LOSS_HIT_UNIFORM)
            if group["step"] == "tangent":
                refusals[key] = FirstStepRefused(f"{op.param.name}: a tangent step's first step is not its "
                                                 "transform's (`Transform.first_step`)")
                continue
            transform = group["transform"]
            jacobian = g.rms ** 2 * factor ** 2 / loss_unit if loss_unit else 0.0
            if law.delta.coupled is not None and not transform.entrywise:
                refusals[key] = FirstStepRefused(f"{op.param.name}: a gradient coupled to its input (`Stat.coupled`) "
                                                 f"under {transform.name}: its coherent part's spectrum is not "
                                                 "derived, only its energy")
                continue
            entries[key] = _Entry(op, law, transform, group["betas"], group["lr"] / base_lr,
                                  bool(group["sphere"]) and group["step"] == "normalized", jacobian, g.mixed, g.share,
                                  logit_moment(g, classes) if g.mixed else 1.0, g.mixed and g.inv_width > 0.0)
    return _Composition(sc, inputs, forward, backward, entries, loss_ms, classes, refusals,
                        frozenset(zero - entries.keys() - refusals.keys()))     # a shared weight's live use steps it


def _rule(op, xs: Sequence[Stat], factor: float, sc: StepContext, ctx1, probe, layer) -> tuple[StepRule, Stat]:
    """An op's first-step rule on its inputs' statistics (`Primitive.first_step`), with the executed output scale
    ``factor``, and its output's statistics."""
    from .primitives import of
    from .primitives.base import UnsupportedFirstStepError
    ctx = sc.ctx
    if not of(op).reads_moments:
        _read_as_gaussian(op.kind, op, xs, "an input", sc)
    y = of(op).predict(op, [(x.rms, x.rho) for x in xs], ctx)
    y1 = of(op).predict(op, [(x.rms, x.rho if x.rho_across is None else x.rho_across) for x in xs], ctx1)
    if op.param is not None and op.output.name in sc.coherent:
        raise UnsupportedFirstStepError(op.kind, op, "its parameter's broadcast copies are read coherent at init "
                                        "(`provenance.coherent_copy_sums`: identical, or a bound); its gradient law "
                                        "sums them as independent uses (CLT), which neither reading is")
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
                       abs_mean=None if rule.abs_mean is None else abs(factor) * rule.abs_mean,
                       rms=None if rule.rms is None else abs(factor) * rule.rms,
                       head_variance=None if rule.head_variance is None else factor ** 2 * rule.head_variance,
                       energy_scale=None if rule.energy_scale is None else factor ** 2 * rule.energy_scale,
                       input_energy_scales=None if rule.input_energy_scales is None else
                       tuple(None if s is None else factor ** 2 * s for s in rule.input_energy_scales))
        y = (abs(factor) * y[0], y[1])
    uses = rule.uses if rule.uses is not None else xs[0].uses if rule.inherit else None
    classes = rule.classes if rule.classes is not None else xs[0].score_classes if rule.inherit else None
    positions = rule.positions if rule.positions is not None else (xs[0].positions if xs else sc.seq_len)
    along = rule.along if rule.structured else undeclared_along(xs)
    if factor < 0 and along is not None and along.mean:
        along = replace(along, mean=-along.mean)
    inherited = inherited_atoms(xs)
    atoms = {k: inherited[k] if getattr(rule, k) is INHERITED else getattr(rule, k) for k in inherited}
    if factor != 1.0:           # the executed output scale scales the atoms' floors
        atoms = {k: None if a is None else replace(a, floor=factor * factor * a.floor) for k, a in atoms.items()}
    direction = fewest_dof(xs) if rule.direction is INHERITED else rule.direction
    stat = _correlated(Stat(y[0] if rule.rms is None else rule.rms, y[1], rule.abs_mean, rule.kurt, y1[1], uses,
                            spectrum=None if probe is None else probe.forward.get((op.output.name, layer)),
                            positions=positions, score_classes=classes, along=along,
                            gated=any(x.gated for x in xs) if rule.gated is None else rule.gated,
                            random_gram=(rule.random_gram if rule.random_gram is not None
                                         else fixed_draw(op, y[0]) or any(x.random_gram for x in xs)),
                            row=rule.row, direction=direction,
                            value=None if rule.value is None else factor * rule.value,
                            fixed_samples=None if rule.fixed_samples is None else factor * rule.fixed_samples, **atoms))
    if of(op).reads_moments and rule.abs_mean is None:     # `Stat.abs`: a Gaussian's
        _read_as_gaussian(op.kind, op, [stat], "its output, whose E|y| is a Gaussian's,", sc)
    return rule, stat


def _read_as_gaussian(kind: str, op, xs: Sequence[Stat], what: str, sc: StepContext) -> None:
    """``what``, the entries of ``xs``, read as Gaussian by ``kind``'s rule (of ``op``, if any), by their law: each a
    product of k > 1 Gaussians (`GaussianProduct`, kurtosis 3^k at any width) refused; coordinates of a uniform
    direction over dof (`Stat.direction`) refused at dof <= 2, else stated (`NORMALISED_COORDINATES`)."""
    from .primitives.base import UnsupportedFirstStepError
    if (factors := max(gaussian_factors(x) or 1 for x in xs)) > 1:
        raise UnsupportedFirstStepError(kind, op, f"{what} with entries each a product of {factors} Gaussians "
                                        f"(`GaussianProduct`: kurtosis 3^{factors} at any width), read as Gaussian: "
                                        "a constant-factor error, its law not derived")
    if (dof := fewest_dof(xs)) is None:
        return
    if dof <= 2:
        raise UnsupportedFirstStepError(kind, op, f"{what} with entries that are coordinates of a uniform direction "
                                        f"over {dof:g} degrees of freedom (`Stat.direction`), read as Gaussian: its "
                                        "law is not derived (`NORMALISED_COORDINATES`)")
    sc.state(NORMALISED_COORDINATES)


@dataclass(frozen=True)
class Refusal:
    """A forward or backward statistic the rules refused (``error``): every statistic read from it is refused, and so
    is the first step of every parameter use whose forward input or gradient reads it."""
    error: FirstStepRefused


def _attempt(sc: StepContext, f: Callable, *args):
    """``f(*args)``, or the `Refusal` of the `FirstStepRefused` it raises, the assumptions it stated and the lost
    directions it dropped meanwhile undone; a `GatedStatistic` propagates (`step_constants` conditions on its
    latent)."""
    from .primitives.base import GatedStatistic
    stated, drops = len(sc.stated), {reason: set(sites) for reason, sites in sc.lost_drops.items()}
    try:
        return f(*args)
    except GatedStatistic:
        raise
    except FirstStepRefused as refused:
        for assumption in list(sc.stated)[stated:]:
            del sc.stated[assumption]
        sc.lost_drops = drops
        return Refusal(refused)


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
    reason = "the entrywise gradient profile does not transport lost directions"
    for x, gi in zip(op.inputs, rule.backward(g.with_lost(lost.only_if_empty(g.lost), reason))):
        if mode == CARRIES:
            if x.dims != op.output.dims:
                raise UnsupportedFirstStepError(op.kind, op, f"{x.name} has other features than its output: the "
                                                             "gradient's profile is not carried onto it")
            gi = replace(gi, profile=g.profile)
        if gi.profile is not None and len(gi.profile) != sc.ctx.numel(x.dims):
            raise UnsupportedFirstStepError(op.kind, op, f"{x.name}'s gradient profile is not over its features")
        out.append(gi.with_lost(lost.only_if_empty(gi.lost), reason))
    return out


def _loss_stat(classes: int, ms: float, rows: int, positions: int = 1, target_probs: Sequence[float] | None = None,
               energy: float | None = None, logits: Stat | None = None, uses: Uses | None = None) -> Stat:
    """The mean cross-entropy gradient's entries (p - onehot(y)) / rows (mean |.| 2 (V - 1) / V^2, claim
    `cross_entropy_uniform_gradient`; kurtosis at uniform p). Its mean over the targets is not zero: E l = p - pi,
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


def undeclared_along(xs: Sequence[Stat]) -> Along | None:
    """The along of a tensor computed by a rule that derives none from ``xs``: independent entries (their mean not
    derived) where every one of ``xs`` has independent entries, else not derived."""
    return None if any(structured(x.along) for x in xs) else Along()


def _law_entries(op, law: GradientLaw, entrywise: bool) -> None:
    """Refuses a law whose input or signal entries may be correlated along fixed axes (`along.structured`: a derived
    covariance, or none derived after one) for a step that is not ``entrywise`` (spectral maps, draws, row and column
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


def _total(parts: list[Stat], value: Stat | None = None, features: float = 1.0) -> Stat:
    """Merge independent path moments and their readout anisotropy."""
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
    moments = None
    reason = next((p.lost_reason or "a merged path has underived lost directions"
                   for p in active_parts if p.lost is None), None)
    base_weights = w
    merged_ms = total
    unknown = next((p.lost for p in active_parts if p.lost is not None and p.lost.unknown), None)
    if all(p.lost is not None for p in active_parts):
        base_energy = [p.base_ms for p in active_parts]
        base_total = sum(base_energy)
        keyed = [p.lost for p in active_parts if not p.lost.unknown and not p.lost.empty]
        moments = lost.Lost()
        if any(p.flat for p in keyed):
            moments = None
            reason = "pooled normalisation probes cannot be merged"
        elif any(p.opaque for p in keyed):
            moments = None
            reason = next(p.lost_reason for p in active_parts if p.lost.opaque)
        elif keyed:
            rows, probes = keyed[0].psi.shape[1:]
            gram = None
            if probes == 1:
                gram = np.ones((1, 1))
            elif value is not None and value.along is not None and value.along.mean is not None:
                gram = value.along.second(probes)
            width = features / rows
            moments = lost.merged(keyed, gram, width)
        if moments is None:
            reason = reason or "the probe Gram for shared lost coefficients is not derived"
        else:
            if base_total > 0.0:
                base_weights = [e / base_total for e in base_energy]
            merged_ms = base_total - moments.removed_ms
            if not math.isfinite(merged_ms) or merged_ms < 0.0:
                magnitude = total + 2 * sum(float(np.abs(p.deficit.diagonal()).mean())
                                            for p in keyed if p.deficit is not None)
                depth = len(active_parts) + 3
                if keyed and len(moments.keys) < sum(len(p.keys) for p in keyed):
                    for p in (moments, *keyed):
                        cross, square = lost.row_terms(p, gram, absolute=True)
                        magnitude += float((2 * cross.diagonal() + square.diagonal()).mean()) / width
                    depth += 2 * rows + probes + len(moments.keys) + 4
                merged_ms = nonnegative(merged_ms, magnitude, depth, "the merged gradient mean square")
    if unknown is not None and moments is not None:
        moments = unknown                       # the derived parts' merge sets the mean square; the sum's stays unknown
    out = Stat(math.sqrt(merged_ms), sum(wi * p.rho for wi, p in zip(w, active_parts)), None, 3.0,
               sum(wi * (p.rho if p.rho_across is None else p.rho_across)
                   for wi, p in zip(w, active_parts)), uses,
               sum(wi * p.share for wi, p in zip(w, active_parts)), any(p.mixed for p in active_parts),
               sum(wi * p.inv_width for wi, p in zip(w, active_parts)), positions=positions,
               loss_kernel=loss_kernel, key_uses=key_uses, along=_merged_along(active_parts, base_weights),
               lost=moments, lost_reason=reason)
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
        return Stat(rms, rho, positions=positions, row=GAUSSIAN_ROWS if t.encoding == DENSE else None)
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
