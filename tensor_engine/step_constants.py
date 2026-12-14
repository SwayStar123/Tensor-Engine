"""First-step limit coefficients composed through a graph: each parameter's first-order function-space step per unit lr.

Exponents say how a rule scales; this module computes the O(1) constants in front of them for the first optimizer step
from the init, by composing per-primitive and per-transform rules (never a fitted number). A normalisation's statistic
carrying per-use factors (`Stat.gated`) is refused: its step is an expectation over their latent, none derived.

* Forward: each op's init statistics (RMS, cross-position correlation: `Primitive.predict`; mean absolute value and the
  rest of its first-step rule: `Primitive.first_step`) from its inputs'.
* Backward: the mean square of every gradient from each loss input (its objective's law at the boundary, times its seed:
  `constants.cross_entropy_gradient_ms` for a cross-entropy, 4 (ms(y) + ms(targets)) for a squared error) back through
  each op's `StepRule.backward`; gradients of a tensor read by several ops add in mean square (their paths are
  uncorrelated at init), as do several loss inputs' cotangents (`SUMMED_LOSS_COTANGENTS`). A feature slice's zero
  padding gives its gradient a per-coordinate scale fixed across uses (`Stat.profile`), which the gradient law reads per
  row.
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
beyond that); (4) attention scores are i.i.d. Gaussian across keys with the RMS the forward pass predicts; (5) the gradient
ensemble has flat covariance spectra unless a probe measured them (`assumptions.SpectralProbe`); the i.i.d. Gaussian
spectrum at fixed Frobenius norm is integrated at finite size (`step_spectrum`), products and coloured matrices
are still drawn (`DRAWN_STEP`). The Gaussian model misses non-Gaussian signals such as the readout's; (6) the damping
eps is negligible against the gradient (Adam is its sign at step 1); (7) the data's laws are `assumptions.DataLaw`:
by default uniform tokens and targets independent of the inputs, so the batch gradient's population part is its target mean
p - 1/V, zero at vanishing logits; at random logits it follows each use's input and sums coherently over the uses,
derived on Gaussian maps of a dense input (`Population`), else dropped by (2) (`TARGET_MEAN_INDEPENDENCE`; a coupled
gradient refuses, `coupled_population`); a skewed unigram law of the targets gives every use the same logit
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

import collections
import math
from dataclasses import InitVar, dataclass, field, replace
from fractions import Fraction
from functools import lru_cache
from typing import TYPE_CHECKING, Callable, Mapping, Sequence

import numpy as np
from scipy.special import gammaln

from . import constants
from .assumptions import (FIRST_STEP_COHERENCE_RATIOS, GAUSSIAN_BACKWARD_LAW, SUMMED_LOSS_COTANGENTS,
                          TARGET_MEAN_INDEPENDENCE, USE_TRACE_ROUNDING, DataLaw, SpectralProbe, Stated)
from . import init_law, measurable
from .along import INDEPENDENT, Along, structured
from .exponents import ONE, Mono
from .newton_schulz import NEWTON_SCHULZ_EPS, NEWTON_SCHULZ_STEPS
from .param_geometry import is_lookup_input
from .step_spectrum import SpectralLaw
from .use_kernels import (Coherence, Template, Uses, coherence, colour_root, cross_shared, dense, draw, equicorrelated, indicator_uses,
                          mean_offdiagonal, project, resolved_spectrum)
from .graph import DENSE, POSITION_INDEX, Tensor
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
    energy is ``energy`` times the independent reading's, for the sum of ``paths`` gradient paths carrying it.
    ``below``: (input, energy, paths) of ``input``'s gradient and the map producing it, then down its chain."""
    input: object
    energy: float
    below: tuple = ()
    paths: int = 1

    def passed(self) -> "Coupling | None":
        """The coupling of the gradient this map's transpose passes to ``input``."""
        return Coupling(*self.below[0][:2], self.below[1:], self.below[0][2]) if self.below else None


@dataclass(frozen=True)
class Population:
    """The loss gradient's target mean at ``tensor``, through a Jacobian J to the logits that no input moves: E dL/dt =
    ``slope`` J^T M J t (M = I - 11^T / V for a cross-entropy, I for a squared error; ``slope``: the target mean's
    slope in the logits times the loss's seed over its rows, `_loss_read`);
    ``square`` and ``trace``: E (tr A)^2 and E tr A^2 of A = J^T M J over the init."""
    tensor: object
    square: float
    trace: float
    slope: float

    def passed(self, to, std: float, fan_in: float) -> "Population":
        """A's moments at ``to`` through a fresh Gaussian map of entry std ``std`` from ``fan_in`` inputs
        (A' = W^T A W; Wick's theorem)."""
        s4, n = std ** 4, fan_in
        return Population(to, s4 * (n * n * self.square + 2 * n * self.trace),
                          s4 * (n * self.square + n * (n + 1) * self.trace), self.slope)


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
    # a parameter's gradient only, as ``gram``: the loss inputs whose cotangents reach it (`LossRead`)
    losses: tuple = field(default=(), compare=False, repr=False)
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
    # a signal read as 0 whose RMS is certified at most ``below`` (`_sub_damping`), stripped where the sweep collects it
    below: float = 0.0
    # its rows' per-use mean square carries per-use random factors (`varies`) shared along its growing axes or weighing
    # a fixed number of streams: over any group the statistic's relative variance is not small at the shape, so a
    # normalisation refuses it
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
    # row of a linear map, of a variance that row's `GAUSSIAN_ROWS` mean square scales), or a frozenset of dims over
    # whose groups m is fixed (a normalised or one-hot row); None: not derived
    row: object = field(default=None, compare=False, repr=False)
    # backward signals only: (tensor, dims, directions) the signal has no part along, per group of ``dims`` of ``tensor``'s
    # rows (a normalisation's backward: "radial", LayerNorm's also "constant"); None: read as uncorrelated with them
    removed: tuple | None = field(default=None, compare=False, repr=False)
    # backward signals only: its correlation with the input of the linear map producing its tensor; None: independent
    coupled: Coupling | None = field(default=None, compare=False, repr=False)
    # Forward entry law up to scale: f(r Z) for Z standard normal. None: only the moments are carried.
    activation: constants.ActivationLaw | None = None
    # Position groups with different marginal laws, e.g. a signal with zero padding.
    position_parts: tuple[Stat, ...] = field(default=(), compare=False, repr=False)
    gaussian_source: bool = False   # a Gaussian map over a concentrating row (in addition to GAUSSIAN_ROWS)

    # backward signals only: its target mean (`Population`; None: not derived)
    population: Population | None = field(default=None, compare=False, repr=False)
    # forward tensors only: (E (tr S)^2, E tr S^2) / (E tr S)^2 of its per-use covariance S over the data given the
    # weights, for a dense input and Gaussian maps of it (`gaussian_input.covariance_moments`); None: not derived
    covariance: tuple[float, float] | None = field(default=None, compare=False, repr=False)
    @property
    def uniform_positions(self) -> bool:
        return not self.position_parts and (
            self.uses is None or np.allclose(np.diag(self.uses.within), 1, atol=1e-12, rtol=0))

    @property
    def gaussian_entry(self) -> bool:
        """A forward law needs a positive source, not just the absence of contrary moments."""
        return (self.gaussian_source or self.row == GAUSSIAN_ROWS) and self.gaussian_read

    @property
    def gaussian_read(self) -> bool:
        """The centred Gaussian reading (abs_mean absent) with no contrary row, atom, mean or moment facts."""
        # Coupling a zero-row mask of mass p to the unmasked Gaussian at equal RMS costs
        # sqrt(2 - 2 sqrt(1-p)) in relative L2. Compare in p to avoid cancellation.
        tol = constants.NORM_TOLERANCE
        row = self.row_atom
        return (self.abs_mean is None and self.activation is None and self.atom is None and self.uniform_positions
                and (row is None or (row.zero and row.mass <= tol ** 2 * (1 - tol ** 2 / 4)))
                and self.row in (None, GAUSSIAN_ROWS) and not self.gated and not (self.along and self.along.mean)
                and math.isclose(self.kurt, 3.0, rel_tol=math.ulp(1.0)))

    def entry_moments(self, scale: float = 1.0) -> dict:
        """Moments and law for a StepRule preserving entries up to scale."""
        return dict(abs_mean=None if self.gaussian_read else abs(scale) * self.abs,
                    kurt=self.kurt, activation=self.activation.scaled(scale) if self.activation else None)

    def pass_entries(self, factor=1.0, gradient=None):
        """A uniform multiplier preserves the row law and scales both the entries and their atoms."""
        out = self if factor == 1 else scaled(self, factor)
        along = self.along
        if factor < 0 and along is not None and along.mean:
            along = replace(along, mean=-along.mean)
        return StepRule(lambda g: (g if factor == 1 else scaled(g, abs(factor)),), gradient=gradient,
                        abs_mean=out.abs_mean, kurt=out.kurt, activation=out.activation, inherit=True, structured=True,
                        along=along, row=out.row, atom=out.atom, row_atom=out.row_atom,
                        gaussian_source=out.gaussian_source, position_parts=out.position_parts)

    def select_entries(self, indices):
        """Restrict the marginal laws in selection order, including repeated positions. The caller maps Uses."""
        if self.uniform_positions:
            return replace(self, uses=None, positions=len(indices))
        if not self.position_parts:
            raise FirstStepRefused("nonuniform position variances: a subset needs the parts' entry laws")
        indices = np.asarray(indices)
        ends = np.cumsum([p.positions for p in self.position_parts])
        groups = np.searchsorted(ends, indices, side="right")
        parts = []
        for run in np.split(np.arange(len(groups)), np.flatnonzero(np.diff(groups)) + 1):
            i = groups[run[0]]
            start = ends[i] - self.position_parts[i].positions
            parts.append(self.position_parts[i].select_entries(indices[run] - start))
        return parts[0] if len(parts) == 1 else Stat(**position_moments(parts), positions=len(indices))

    def norm(self, count, context=None):
        """An independent-entry norm; state its reading only for an actual step using it."""
        if count == 1:
            return self.abs
        live = [part for part in self.position_parts if part.rms]
        if len(live) == 1:
            return live[0].norm(count * live[0].positions / self.positions, context)
        if context is not None and not self.gaussian_entry and count > 0 and self.rms:
            context.state(LAPLACE_ENERGY if self.activation else MATCHED_ENERGY)
        return gamma_root(count, self.rms, self.kurt, self.activation)

    def __post_init__(self, key_source):
        if self.activation is not None:
            if self.uniform_positions:
                mean, facts = self.activation.facts
                for key, value in facts.items():
                    object.__setattr__(self, key, value)
                if self.along is not None:
                    object.__setattr__(self, "along", replace(self.along, mean=mean))
            else:
                object.__setattr__(self, "activation", None)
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
    """``stat`` times a constant factor: RMS, mean absolute value and atom floor scale, the kurtosis and the
    correlations do not."""
    atoms = {k: None if a is None else replace(a, floor=factor * factor * a.floor)
             for k, a in (("atom", stat.atom), ("row_atom", stat.row_atom))}
    return replace(stat, rms=abs(factor) * stat.rms, **stat.entry_moments(factor), **atoms,
                   position_parts=tuple(scaled(part, factor) for part in stat.position_parts))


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
    # the map's input gradient: a coupling it carries is the caller's to pass (`Coupling.passed`)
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
    out = replace(g, rms=g.rms * x.rms * math.sqrt(count), abs_mean=g.abs * x.abs, kurt=g.kurt * x.kurt,
                  rho=uses.mean, rho_across=uses.across_mean, uses=uses,
                  loss_kernel=times_x(g.loss_kernel), share=g.share * sc.pair_correlation(x), score_rows=None)
    return out if count == 1 else gaussian_read(sc, to, replace(out, mixed=True))


def position_moments(parts: Sequence[Stat]) -> dict:
    """Position mixture: average raw moments, not kurtoses. Keep parts for subsequent pointwise maps."""
    parts = tuple(p for x in parts for p in (x.position_parts or (x,)))
    total = sum(x.positions for x in parts)
    ms = sum(x.positions * x.rms ** 2 for x in parts) / total
    rms = math.sqrt(ms)
    kurt = sum(x.positions * x.kurt * (x.rms / rms) ** 4 for x in parts) / total if rms else 3.0
    return dict(rms=rms, abs_mean=sum(x.positions * x.abs for x in parts) / total,
                kurt=kurt, position_parts=parts)


def _mapped_within(z: Uses, h: Callable) -> np.ndarray:
    """Map distinct uses only. A use correlates exactly with itself; mapping a rounded diagonal
    instead can ask the enclosure to resolve a spurious nonzero gap from 1."""
    distinct = ~np.eye(z.seq, dtype=bool)
    within = np.ones_like(z.within, dtype=float)
    within[distinct] = h(z.within[distinct])
    return within


def mapped_uses(z: Uses, h: Callable) -> Uses:
    """The uses of a position-wise map's output whose correlation across uses is ``h`` (vectorised) of its input's ``z``,
    entry by entry (a use stays fully correlated with itself): two uses that held the same index (correlation 1) still do,
    two that did not now share only h(0), so the spread of the correlation shrinks by (1 - h(0))^2."""
    shrink = (1.0 - float(h(0.0))) ** 2
    spread = None if z.spread_within is None else shrink * z.spread_within
    return Uses(_mapped_within(z, h), h(z.across_matrix), spread, shrink * z.spread_across)


def mapped_signal(sc: "StepContext", g: Stat, z: Uses, hd: Callable, factor: float, abs_mean: float,
                  kurt: float) -> Stat:
    """``g`` through a position-wise map's backward factor independent of it: RMS times ``factor``, the given mean absolute
    value and kurtosis, the correlation of two uses times that of their factors (``hd`` of the inputs' ``z``; a use's
    factor is fully correlated with itself, so the gradient's own diagonal stays), and a shared gradient keeps hd(0)."""
    gu = sc.uses_of(g)
    within, across = gu.within * _mapped_within(z, hd), gu.across_matrix * hd(z.across_matrix)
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
    """Whether ``x``'s entries vary per use: rms^2 (1 - mean^2) > 0 (an underived along or mean: read as varying)."""
    # a deterministic tensor's mean ratio E y / RMS rounds within a few ulps of 1 (its square within 8)
    return x.rms > 0 and (x.along is None or x.along.mean is None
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


LAPLACE_ENERGY = Stated(
    "first-step activation energy",
    "Independent copies of a Gaussian activation, with a Gaussian signal for a sign gain. Norm means use "
    "Laplace quadrature (refuse above 2% relative error, excluding roundoff); zero-row masks within 2% input "
    "RMS in L2 are neglected. Fractional k continues the integral by L(t)^k, "
    "not necessarily the norm of any random vector.")
MATCHED_ENERGY = Stated(
    "first-step matched energy",
    "Only energy moments are carried: approximate the sum by a Gamma matching mean and variance. Sign gains "
    "model the signal as a Gaussian scale mixture (negative inferred variance clipped to zero).")


def gamma_root(k: float, rms: float, kurt: float, activation: constants.ActivationLaw | None = None) -> float:
    """E norm of k i.i.d. entries: integrate a known law, otherwise match energy moments."""
    if activation is not None and rms and k > 0:
        return activation.norm(rms, k)
    return rms * gamma_root_var(k, kurt - 1.0)


@lru_cache(maxsize=4096)
def _chi2_entry(k: Fraction, damping: Fraction, j: int, level: int):
    """For u ~ Gamma(k, rate k), E[u^j/(u + damping/k)^(j+1)]. Laplace variable t = k exp(x)."""
    from .gauss_quad import Program, integral
    b = Program()
    x = b.var()
    rate = b.scaled(k + j, b.softplus(x))
    # Keep a tiny coefficient above the dyadic grid until it multiplies exp(x).
    shift = 1 << max(0, damping.denominator.bit_length() - damping.numerator.bit_length())
    decay = b.scaled(Fraction(1, shift), b.scaled(damping * shift, b.exp(x)))
    exponent = b.sub(b.sub(b.scaled(j + 1, x), rate), decay)
    centre = -math.log(float(k + damping))
    bits = max(1, math.ceil(-(j + 1) * centre / math.log(2)))
    slot = b.power(b.scaled(2, b.exp(b.scaled(Fraction(1, bits), exponent))), bits)
    slope = math.ceil(32 / (damping * shift)) * shift if k <= 1 else 0
    right = (3 + slope.bit_length() if slope else math.ceil((28 + bits) / (k - 1)))
    spread = max(0, -math.log(float(damping)) - centre) if k <= 1 else 0
    low, high = integral(b, slot, centre, spread, right, level, slope)
    factor = k * math.prod(k + i for i in range(j)) / (math.factorial(j) * 2 ** bits)
    return low * factor, high * factor


def chi2_mean(coefficients: Sequence[float], ms: float, dof: float, eps: float) -> float:
    """E[sum_j c_j (m/(m+eps))^j / (m+eps)], m ~ ms chi²_dof / dof."""
    from .gauss_quad import linear_range, refined
    k = Fraction(dof) / 2
    if eps == 0 and k <= 1:
        raise FirstStepRefused(f"E 1/m of the mean square of {dof:g} Gaussian entries is infinite under the chi^2 law")
    if eps == 0:
        return float(sum(map(Fraction, coefficients)) * k / ((k - 1) * Fraction(ms)))
    damping = k * Fraction(eps) / Fraction(ms)
    what = f"chi² mean {coefficients} at ms={ms}, dof={dof}, eps={eps}"
    return refined(what, lambda level: linear_range(
        (Fraction(c) / Fraction(ms), _chi2_entry(k, damping, j, level)) for j, c in enumerate(coefficients) if c))


@dataclass(frozen=True)
class Column:
    """``count`` input columns of a weight with the same law of their energy X = Sum_u x_uj^2 over the K uses:
    its mean ``energy`` E X, the mean of its square root ``root`` E sqrt(X), and the fraction ``active`` of them that are
    not identically zero (a one-hot input's column that no position selects has X = 0)."""
    count: float
    energy: float
    root_source: float | tuple[float, Stat]
    active: float = 1.0
    # The joint assignment law behind binomial marginals: random uses, probability, fixed hits, signal correlation.
    token: tuple[int, float, int, float] | None = None

    @property
    def root(self) -> float:
        """Defer a dense norm until it is read: SGD uses only energy, the sign gain uses its own effective count."""
        if isinstance(self.root_source, tuple):
            k, x = self.root_source
            return x.norm(k)
        return self.root_source


def dense_columns(n: int, uses: float, x: Stat) -> tuple[Column, ...]:
    """The columns of a dense input (n entries of RMS x.rms, each used at ``uses`` positions): E X = K ms, and E sqrt(X) = E|x| for
    one use, otherwise the root mean under `gamma_root` (claim `step_norm_mean` for a Gaussian)."""
    return (Column(n, uses * x.rms ** 2, (uses, x)),)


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
    return Column(n, fixed + k * p + corr * pairs, root, 1.0 if fixed else 1.0 - float(pmf[0]), (k, p, fixed, corr))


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
    # mean_sd is the target mean's coherent sum over the uses (`Population`), a matrix of rank at most the classes', not
    # i.i.d. entries: read entrywise only (`coherent_mean`)
    low_rank: bool = False
    # where a step states its matrix model (`GAUSSIAN_STEP`, `DRAWN_STEP`)
    context: StepContext | None = field(default=None, compare=False, repr=False)
    joint: str | None = None      # own norm rescaling or paired with another step on this draw

    def on_draw(self, *, paired=False):
        return replace(self, joint="pair" if paired else self.joint or "norm")

    def needs_draw(self, *, fixed_norm: bool):
        """A fixed norm factors out of a rescaling, not out of a pairing with another random norm."""
        return self.joint == "pair" or (self.joint == "norm" and (not fixed_norm or self.tokens))

    @property
    def tokens(self):
        return any(c.token is not None for c in self.columns)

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


def population_gradient(g: Stat, energy_derivative: float, multiplier: float) -> float:
    """The mean over the targets of a parameter entry's gradient at init: the loss gradient's mean is p - pi, not 0
    (`_loss_stat`), and with the logits' dependence on the op's output y through a Jacobian J (entries of mean square
    sigma_J^2 per unit loss gradient, J^T J ~ V sigma_J^2 on the outputs) and the softmax linearised at its uniform point, the
    mean of y's backward signal is sigma_J^2 y / R (R: the loss's rows over its seed, `LossRead`): the gradient of
    the expected loss is that of (sigma_J^2 / 2R) Sum_u |y_u|^2. One cross-entropy reaching ``g`` (`Stat.losses`):
    other laws raise, as do several loss inputs, whose summed signal does not separate their Jacobians.
    ``energy_derivative``: d Sum_u |y_u|^2 / d theta_entry / 2 at init (an op's own rule: for a lerp's weight, the skip path's
    energy, -K ms(a) per output coordinate it scales); ``multiplier``: the parameter's forward multiplier."""
    if len(g.losses) != 1:
        raise FirstStepRefused(f"a population gradient of a signal from the loss inputs {[t.name for t in g.losses]}: "
                               "its linearisation reads one loss's softmax and Jacobian")
    (loss,) = g.losses
    if loss.law != "cross_entropy":
        raise FirstStepRefused(f"a population gradient under law {loss.law!r}: its linearisation reads a softmax")
    rows = loss.rows / loss.seed
    sigma2 = g.rms ** 2 * rows ** 2 / loss.energy if loss.energy else 0.0
    return multiplier * sigma2 * energy_derivative / rows


def coupled_population(name: str, ceiling: float, kurtosis: float, uses: float) -> None:
    """A gradient coupled to its input (`Stat.coupled`) derives that coupling for the loss gradient's target noise
    only. Its target mean m (p - 1/V at random logits, 2 y for a squared error) is coupled to the same input x through
    the logits z and sums coherently over the ``uses``, which is not derived. By Cauchy-Schwarz over the pairs that
    part is at most (K - 1) E|m|^2|x|^2 / (E|g|^2 E|x|^2) of the independent reading's energy, the Jacobian's energy
    per unit loss gradient read as the engine reads it; with |m|^2 <= c |z|^2 (c = 1/4: the softmax is 1/2-Lipschitz;
    4 for 2 y) and a row's E|.|^4 / (E|.|^2)^2 at most its entries' kurtosis (Cauchy-Schwarz), E|m|^2|x|^2 <= c E|z|^2
    E|x|^2 sqrt(kurt_z kurt_x): ``ceiling`` is c E|z|^2 / E|g|^2, ``kurtosis`` kurt_z kurt_x. Refused where the bound
    exceeds `ENCLOSURE_TOLERANCE`. The kurtoses are the engine's predicted ones (the pool's logits read 3, measured
    4.98) and the Jacobian's independence is the engine's reading: a bound conditional on both, not certified."""
    bound = (uses - 1) * ceiling * math.sqrt(kurtosis)
    if bound > ENCLOSURE_TOLERANCE:
        raise FirstStepRefused(f"{name}: a gradient coupled to its input whose loss gradient's target mean, summed "
                               f"coherently over {uses:g} uses, is not derived and may reach {bound:.3g} of its "
                               "energy")


def coherent_mean(name: str, spread: float, low_rank: bool, entrywise: bool) -> None:
    """A spread of the target mean that is a low-rank coherent sum (`GradientLaw.low_rank`) is read per entry; a step
    that is not entrywise (spectral maps, draws, row and column blocks) reads its draw's i.i.d. entries, so it is
    refused there."""
    if spread and low_rank and not entrywise:
        raise FirstStepRefused(f"{name}: the loss gradient's target mean sums coherently over the uses into a matrix "
                               "of rank at most the classes', which a step that is not entrywise does not read")


# the widest enclosure (relative: (high - low) / (high + low)) a first-step constant is read at the midpoint of: its
# error at most 5%, a policy at a third of the 15% model error sign gains are judged by; wider ones refuse
ENCLOSURE_TOLERANCE = 0.05


def enclosed_midpoint(what: str, low, high) -> float:
    """The midpoint of an enclosure [``low``, ``high``] of the constant ``what``, refused where it is wider than
    `ENCLOSURE_TOLERANCE` (one straddling zero or below it always is)."""
    if high - low > ENCLOSURE_TOLERANCE * (high + low):
        raise FirstStepRefused(f"{what} is only enclosed in [{float(low):.9g}, {float(high):.9g}], wider than "
                               f"{ENCLOSURE_TOLERANCE:g} relative")
    return float((low + high) / 2)


def folded_mean(mean: float, sd: float) -> float:
    """E |mean + N(0, sd^2)|."""
    if sd <= 0:
        return abs(mean)
    z = mean / sd
    return sd * math.sqrt(2 / math.pi) * math.exp(-z * z / 2) + mean * math.erf(z / math.sqrt(2))


def affine_gaussian_moments(alpha: float, beta: float, sd: float) -> tuple[float, float, float]:
    """E f^2, E|f|, E f^4 of f = alpha + beta w, w ~ N(0, sd^2)."""
    from numpy.polynomial import Polynomial
    from .closed_forms import poly_mean

    f = Polynomial([alpha, beta * sd])
    return poly_mean(f ** 2), folded_mean(alpha, abs(beta) * sd), poly_mean(f ** 4)


def gaussian_moment(k: int, sd: float) -> float:
    """E w^k, w ~ N(0, sd^2): (k - 1)!! sd^k for even k, else 0."""
    from numpy.polynomial import Polynomial
    from .closed_forms import poly_mean

    return poly_mean(Polynomial([0.0, sd]) ** k)


def expected_l1(law: GradientLaw) -> float:
    """E ||G||_1. One use: G_ij = k delta_i x_j and E|G_ij| = |k| E|delta| E|x_j| (independent factors; claim
    `step_first_order_gain`: <G, sign G> = |k| ||delta||_1 ||x||_1). K >= 2 uses of a random input: the entries are
    Gaussian scale mixtures given the energies, E|G_ij| = sqrt(2/pi) sqrt(ms_delta ms_x) E sqrt(Sum_u w_u) with w_u the unit-mean
    energy of use u (delta = s g with g Gaussian: w = s^2 x^2 / (ms_delta ms_x), variance kurt_delta kurt_x / 3 - 1),
    whose root mean (`gamma_root`) is the chi mean of claim `step_norm_mean` for Gaussian delta and x
    and sqrt(K) for a constant input; a lookup's inputs are
    the given counts and the roots carry the signals' law (`sum_root`; claim `step_gain_gaussian`). With a population
    mean or spread every entry is read as a Gaussian of that mean and of the noise's and spread's variance (a folded
    Gaussian; `TARGET_MEAN_COHERENCE`), not as the scale mixture."""
    if law.mean or law.mean_sd:
        entries = law.numel
        noise = math.sqrt(_noise_f2(law) / entries + law.mean_sd ** 2) if entries else 0.0
        return entries * folded_mean(law.mean, noise)
    k, d, x = abs(law.multiplier), law.delta, law.x
    c = STEP_GAIN_GAUSSIAN.value("sign_mean")
    rows = law.rows * profile_root(d)                   # Sum_i sqrt(profile_i): row i's entries scale by its root

    def entry(col):
        if x is None:
            return c * d.rms * col.root
        if law.uses == 1:            # one outer product, independent of trace rounding
            return d.abs * col.root
        # A window's taps need not see the same number of uses. Apply the coherence ratio
        # to each column's count, just as _noise_f2 scales each column's energy.
        n, source = col.root_source if isinstance(col.root_source, tuple) else (law.uses, x)
        if not (source.rms and d.rms and n > 0 and law.effective_uses > 0):
            return 0.0
        count = n if law.coherence is None else law.effective_uses * (n / law.uses)
        if n == 1 and count == 1:
            return d.abs * col.root
        if d.gaussian_read:
            return c * d.rms * source.norm(count, law.context)
        if law.context is not None:
            law.context.state(MATCHED_ENERGY)
        variance = max(d.kurt * source.kurt / 3.0 - 1.0, 0.0)
        return c * d.rms * source.rms * gamma_root_var(count, variance)

    return rows * k * sum(col.count * entry(col) for col in law.columns)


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
    # a spectral step: the coherence ratio R of its uses weighted by the map's partial divergence (`stein_shared`; None: the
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
    activation: constants.ActivationLaw | None = None    # its output's entry law (`Stat.activation`)
    position_parts: tuple[Stat, ...] = ()
    gaussian_source: bool = False
    covariance: tuple[float, float] | None = None   # its output's `Stat.covariance`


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
    """p^steps(t): Muon's executed quintic (the coefficients of claim `step_first_order_gain`) applied ``steps`` times."""
    a, b, c = (float(STEP_FIRST_ORDER_GAIN.value(name)) for name in ("ns_a", "ns_b", "ns_c"))
    for _ in range(steps):
        t = a * t + b * t ** 3 + c * t ** 5
    return t


def ns_derivative(steps: int, t):
    """d p^steps(t) / dt for Muon's executed quintic (chain rule through the iterates)."""
    a, b, c = (float(STEP_FIRST_ORDER_GAIN.value(name)) for name in ("ns_a", "ns_b", "ns_c"))
    d = np.ones_like(t, dtype=float) if isinstance(t, np.ndarray) else 1.0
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
    s = resolved_spectrum(s)
    return s / s.mean() if s.mean() > 0 else np.ones(n)


DRAWN_STEP = Stated(
    "drawn first step",
    "A first step without a closed form is read on one fixed-seed draw of its gradient's law, with no uniform error "
    "rate. Spectral and block reads draw for population terms, finite dense products, coloured Gaussian laws, random "
    "lookups (multinomial counts then Gaussian signals; sign gain conditional on the same counts for "
    "own-norm rescaling with exchangeable signals), and joint reads before nonlinear rescaling. "
    "Dense multi-use Stein projections draw the joint product even when gain and size use the Gaussian limit. "
    "A centred single pair has an exact spectrum. Covariance modes within dimension times machine epsilon of "
    "the largest are treated as zero before colouring. Matrix draws also cover multi-use factoring and "
    "Newton-Schulz of Sign(G), balancing not reduced to signs, post-moments and sign agreement without a "
    "one-use formula, and their dense action ratios on retained inputs. Non-Gaussian scales remain unmodelled.")


def _row_scale(law: GradientLaw) -> np.ndarray:
    """The rows' relative variances in a draw: the signal's coordinate profile, else its covariance spectrum (`_spectrum`)."""
    spectrum = _spectrum(law.delta, law.rows)
    if law.delta.profile is None:
        return spectrum
    if not np.allclose(spectrum, 1.0):
        raise FirstStepRefused("a probe's covariance spectrum of a signal with a coordinate profile: not composed")
    return law.delta.profile


GAUSSIAN_STEP = Stated(
    "fixed-trace Gaussian step",
    "i.i.d. Gaussian entries on a deterministic live rectangle, rescaled to sqrt(E ||G||²): independent "
    "fixed lookup columns or the Gaussian limit for independent dense uses at rounded K > 8 max(rows, cols) "
    "(16 x 16, K = 129: quintic gain/Frobenius 3.20 vs 3.12). Real Wishart powers and block gains use closed "
    "forms; polynomial integrals check cosine tails, excluding roundoff and model error.")


def _white(u: Uses | None, batch: int) -> bool:
    return u is not None and np.array_equal(u.within, np.eye(u.seq)) and (batch == 1 or not np.any(u.across_matrix))


def _independent(law: GradientLaw) -> bool:
    coh = law.coherence
    if coh is not None:
        return (_white(coh.signals, coh.batch) and coh.batch * coh.signals.seq == round(law.uses)
                and (law.x is None or _white(coh.inputs, coh.batch)))
    return not law.corr and all(not (s.rho or s.rho_across) and
                                (s.uses is None or _white(s.uses, 2)) for s in (law.delta, law.x) if s is not None)


def _coordinate_law(law: GradientLaw):
    """Spectral steps may rotate to a covariance eigenbasis. Coordinate steps need the actual axes."""
    for stat in (law.delta, law.x):
        if stat is not None and stat.spectrum is not None and np.ptp(resolved_spectrum(stat.spectrum)) > 0:
            raise FirstStepRefused("coordinate step with a covariance spectrum but no eigenvectors")


def _lookup_colour(law: GradientLaw):
    """Fixed lookup energies. For a position index, sum that position's signals over the batch."""
    if any(c.active not in (0, 1) or c.count != int(c.count) for c in law.columns):
        raise FirstStepRefused("random lookup without a joint assignment law")
    cols = np.array([c.energy for c in law.columns if c.active and c.energy > 0 for _ in range(int(c.count))])
    if not len(cols) and _noise_f2(law) > 0:
        raise FirstStepRefused("positive lookup energy but no active column")
    if _independent(law):
        return cols
    coh = law.coherence
    if (coh is not None and coh.inputs is not None and coh.signals is not None
            and np.array_equal(coh.inputs.within, np.eye(len(cols)))):
        return coh.batch * (coh.signals.within + (coh.batch - 1) * coh.signals.across_matrix)
    raise FirstStepRefused("correlated fixed lookup without a position assignment")


def _token_hits(law: GradientLaw, rng: np.random.Generator):
    tokens = [c.token for c in law.columns if c.token is not None for _ in range(int(c.count))]
    k, _, _, corr = tokens[0]
    fixed = np.array([f for _, _, f, _ in tokens])
    hits = fixed + rng.multinomial(k, [p for _, p, _, _ in tokens])
    return hits, fixed, corr


def sign_law(law: GradientLaw) -> GradientLaw | None:
    """A sign step's norm is fixed given the live columns. For own-norm rescaling and exchangeable
    signals, condition its usual gain law on the very same counts; a pairing needs the full draw."""
    if not (law.matrix and law.uses > 1 and law.needs_draw(fixed_norm=True)):
        return law
    if law.joint == "pair" or law.mean or law.mean_sd:
        return None
    coh = law.coherence
    u = law.delta.uses if coh is None else coh.signals
    if u is not None and u.seq > 1 and not _independent(law):
        return None
    hits, _, corr = _token_hits(law, np.random.default_rng(0))
    if corr < 0:     # cancellations can change the support
        return None
    if law.context is not None:
        law.context.state(DRAWN_STEP)
    return replace(law, columns=lookup_columns(hits[hits > 0], law.delta, corr))


def _token_draw(law: GradientLaw, rng: np.random.Generator) -> np.ndarray:
    """Multinomial counts, and the signal sum at each occupied token. For correlated uses, conditionally
    permute the hits back onto the uses before summing their jointly coloured signals."""
    hits, fixed, corr = _token_hits(law, rng)
    live = hits[hits > 0]
    rows = _row_scale(law)
    if _independent(law) and not corr:
        return rng.standard_normal((law.rows, len(live))) * np.sqrt(np.outer(rows, live))
    coh = law.coherence
    u = law.delta.uses if coh is None else coh.signals
    if u is None:
        cov = (1 - corr) * np.diag(live) + corr * np.outer(live, live)
        return _coloured_matrix(rows, cov, rng)
    k = int(hits.sum())
    batch = k // u.seq if coh is None else coh.batch
    if np.any(fixed) or batch * u.seq != k:
        raise FirstStepRefused("correlated token lookup without the assignment of fixed hits to uses")
    ids = rng.permutation(np.repeat(np.arange(len(live)), live))
    signals = draw(u, batch, law.rows, rng, rows)
    out = np.zeros((len(live), law.rows))
    np.add.at(out, ids, signals.T)
    return out.T


def _coloured_matrix(rows, cols, rng):
    if cols.ndim == 1:
        return rng.standard_normal((len(rows), len(cols))) * np.sqrt(np.outer(rows, cols))
    root = colour_root(cols)
    return (rng.standard_normal((len(rows), root.shape[1])) @ root.T) * np.sqrt(rows)[:, None]


def _many(law: GradientLaw) -> bool:
    return round(law.uses) > 8 * max(law.rows, int(law.cols)) and _independent(law)


def _iid_shape(law: GradientLaw, *, fixed_norm: bool = False) -> tuple[int, int] | None:
    if law.needs_draw(fixed_norm=fixed_norm) or law.mean or law.mean_sd or law.tokens:
        return None
    if law.x is None:
        cols = _lookup_colour(law)
        if cols.ndim != 1:
            return None
    elif _many(law):
        cols = _spectrum(law.x, int(law.cols))
    else:
        return None
    rows = _row_scale(law)
    a, b = rows[rows != 0], cols[cols != 0]
    if (a.size and np.any(a != a[0])) or (b.size and np.any(b != b[0])):
        return None
    return len(a), len(b)


def gaussian_block_step(law: GradientLaw, rows: bool) -> StepResponse | None:
    """A block of d live coordinates out of D has mean norm L E chi_d / E chi_D at fixed radius L
    (Gaussian radius independent of direction). RMS division uses the stored width, including dead entries."""
    _coordinate_law(law)
    shape = _iid_shape(law, fixed_norm=True)
    if shape is None:
        return None
    count, width = shape if rows else shape[::-1]
    energy = law.grad_f2()
    if not count or not width or not energy:
        return StepResponse(0.0, 0.0)
    stored = law.cols if rows else law.rows
    gain = count * math.sqrt(stored * energy) * chi_mean(width) / chi_mean(count * width)
    if count > 1 and law.context is not None:
        law.context.state(GAUSSIAN_STEP)
    return StepResponse(gain, math.sqrt(count * stored))


def _gradient_draw(law: GradientLaw, rng: np.random.Generator):
    """One draw of the remaining matrix readings: (Delta, X) with G = Delta X^T, or (G, None)."""
    if law.context is not None:
        law.context.state(DRAWN_STEP)
    if law.tokens:
        return _token_draw(law, rng), None
    if law.x is None:
        cols = _lookup_colour(law)
        return (_coloured_matrix(_row_scale(law), cols, rng) if len(cols) else None), None
    if law.coherence is None and _many(law):
        return _coloured_matrix(_row_scale(law), _spectrum(law.x, int(law.cols)), rng), None
    k, m, coh = round(law.uses), law.rows, law.coherence
    if coh is not None and coh.inputs is not None and coh.batch * coh.inputs.seq == k:
        # the uses' correlations are colourings of the Gaussian signals and inputs: G = Delta X^T with both coloured, so a
        # part shared by all uses is a spike above the bulk
        return (draw(coh.signals, coh.batch, m, rng, _row_scale(law)),
                draw(coh.inputs, coh.batch, int(law.cols), rng, _spectrum(law.x, int(law.cols))))
    return (rng.standard_normal((m, k)) * np.sqrt(_row_scale(law))[:, None],
            rng.standard_normal((int(law.cols), k)) * np.sqrt(_spectrum(law.x, int(law.cols)))[:, None])


def _inverse_support(law: GradientLaw, power: float):
    """Finiteness uses the two smallest live dimensions, not the rank of one draw. Random occupancy:
    guard the closest possible count to the row dimension, conservatively including all smaller counts."""
    if not (law.mean or law.mean_sd or law.tokens) and law.x is None:
        cols = _lookup_colour(law)
        if cols.ndim == 2 and np.all(cols == cols[0, 0]) and cols[0, 0] > 0:
            return 1     # identical columns: exactly one live direction
    if law.mean or law.mean_sd or not _independent(law) or any(c.token and c.token[3] for c in law.columns):
        raise FirstStepRefused("negative spectral power with a population term or unresolved covariance rank")
    rows = np.count_nonzero(_row_scale(law))
    if law.tokens:
        possible = sum(int(c.count) for c in law.columns if c.token and (c.token[1] or c.token[2]))
        dims = [rows, min(rows, possible, round(law.uses))]
    elif law.x is None:
        dims = [rows, len(_lookup_colour(law))]
    else:
        dims = [rows, np.count_nonzero(_spectrum(law.x, int(law.cols)))]
        if not _many(law):
            dims.append(round(law.uses))
    r, m, *_ = sorted(dims)
    if r > 1 and m - r + 1 <= -2 * power:
        raise FirstStepRefused(f"negative spectral power {power}: squared length needs dimension gap + 1 > {-2 * power}")
    return None if law.tokens else r


def spectral_law(law: GradientLaw, power: float = 0) -> SpectralLaw:
    """Fixed-trace real Wishart law or empirical atoms. A product keeps its inputs for Stein."""
    frob = math.sqrt(law.grad_f2())
    if not frob:
        return SpectralLaw(np.empty(0), 0.0, 0)
    if (law.x is not None or law.tokens) and law.uses == 1 and not (law.mean or law.mean_sd):
        _row_scale(law)     # a profile and probe must still compose
        return SpectralLaw(np.ones(1), frob, 1)
    expected_rank = _inverse_support(law, power) if power < 0 else None
    shape = _iid_shape(law)
    if shape is not None:
        r, m = sorted(shape)
        if r <= 1:
            return SpectralLaw(np.ones(r), frob, r)
        spectrum = SpectralLaw(np.empty(0), frob, r, m)
    else:
        if law.mean or law.mean_sd:
            g, b = gradient_matrix(law)
        else:
            a, b = _gradient_draw(law, np.random.default_rng(0))
            g = a if b is None else a @ b.T
        s = np.linalg.svd(g, compute_uv=False)
        r = int(np.sum(s > 1e-12 * s.max()))
        if power < 0 and r != (min(np.count_nonzero(_row_scale(law)), g.shape[1])
                               if expected_rank is None else expected_rank):
            raise FirstStepRefused("negative spectral power with unresolved draw rank")
        spectrum = SpectralLaw(s[:r] / np.linalg.norm(s), frob, r, pair=None if b is None else (g, b))
    if r > 1 and abs(power) > 1:
        raise FirstStepRefused(f"spectral power {power} outside the supported range [-1, 1]")
    return spectrum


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


def stein_shared(law: GradientLaw, spectrum: SpectralLaw, f: Callable, df: Callable, normalised: bool,
                 divided_difference: Callable | None = None) -> tuple[float | None, Template | None]:
    """The coherence ratio R = K tr((S_D M)^2) / tr(S_D M)^2 of a spectral step's uses (as `use_kernels.Coherence.shared`, with
    the inputs' Gram matrix S replaced by S_D = X^T D X, D the map's partial divergence, `spectral_divergence`): by Stein's
    lemma the mean of the step's output at use q given the loss gradient is Sum_u (x_q^T D x_u) times the Jacobian of use u
    applied to its loss gradient (the derivative of the step with respect to the backward signal of use u), so the uses'
    coherent change of the logits weights each pair by x_q^T D x_u instead of the entrywise steps' x_q . x_u. An orthogonalising
    map has a small divergence along the gradient's strong singular directions (D ~ f / s there), so a direction all uses
    share is suppressed. Dense multi-use coherence reads the joint product even when gain and size use the
    Gaussian limit. The template projects S_D M onto the uses' block form (`use_kernels.project`) for overlap
    with other steps. Without dense multi-use coherence, at zero energy or nonpositive trace, return None
    (the law's own ratio and template apply)."""
    coh = law.coherence
    if coh is None or law.x is None or not spectrum.frob or law.uses == 1:
        return None, None
    if spectrum.pair is None:
        # The one-point Gaussian law has no joint reading with X. Keep the product for this ratio only.
        a, b = _gradient_draw(law, np.random.default_rng(0))
        g = a @ b.T
    else:
        g, b = spectrum.pair
    v, c = spectral_divergence(g, f, df, normalised, divided_difference)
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
    """Muon's first step on a gradient of K uses: the gradient's singular values s_j (`spectral_law`) go through the
    executed quintic, so <G, NS(G)> = Sum_j s_j p^steps(t_j) and ||NS(G)||_F^2 = Sum_j p^steps(t_j)^2 with t_j = s_j / ||G||_F
    (claim `newton_schulz_spectral`; one use is rank one, t = 1, p^5(1) = 0.6964: claim `step_first_order_gain`). p^5 is not
    monotone (it oscillates between 0.6 and 1.2), so the spectrum's spread matters, not only its mean."""
    spectrum = spectral_law(law)

    def f(t):
        return ns_iterate(steps, t)

    shared, template = stein_shared(law, spectrum, f, lambda t: ns_derivative(steps, t), normalised=True,
                                    divided_difference=lambda s, t: ns_divided_difference(steps, s, t))
    degree = 5 ** steps
    gain, dg = spectrum.polynomial(lambda t: spectrum.frob * t * f(t), (degree + 1) // 2)
    energy, de = spectrum.polynomial(lambda t: f(t) ** 2, degree)
    gain = enclosed_midpoint("spectral gain", gain - dg, gain + dg)
    energy = enclosed_midpoint("spectral energy", energy - de, energy + de)
    if spectrum.m is not None and law.context is not None:
        law.context.state(GAUSSIAN_STEP)
    return StepResponse(gain, math.sqrt(energy), shared, template)


def muon_rank_cap_range(law: GradientLaw, steps: int = NEWTON_SCHULZ_STEPS,
                        eps: float = NEWTON_SCHULZ_EPS) -> tuple[float, float]:
    """The bracket lo sqrt(#{d_j >= delta^2}) <= ||NS(G)||_F <= hi sqrt(rank G) of claim `muon_rank_cap` (any gradient;
    the lower bound needs its ``steps``, else 0), d_j = (s_j / (||G||_F + eps))^2, ``steps`` and ``eps`` by default
    `newton_schulz.orthogonalise`'s, integrated in square (lower count minorised by `SpectralLaw.band`). Its
    ||G||_F is sqrt(`law.grad_f2()`), the executed gradient's norm: the backward is seeded with the mean loss's
    gradient (`LossRead.ms`, as
    `torch_model.loss_fn`), so eps is added in its units."""
    hi, lo, delta = (float(MUON_RANK_CAP.value(k)) for k in ("hi", "lo", "delta"))
    spectrum = spectral_law(law)
    if not spectrum.frob:
        return 0.0, 0.0
    threshold = delta * (1 + eps / spectrum.frob)
    band = spectrum.band(threshold) if steps >= MUON_RANK_CAP.value("steps") else 0.0
    if spectrum.m is not None and law.context is not None:
        law.context.state(GAUSSIAN_STEP)
    return lo * math.sqrt(band), hi * math.sqrt(spectrum.rank)


def spectral_response(law: GradientLaw, power: float) -> StepResponse:
    """The first step of a transform that maps each singular value s_j of the gradient to s_j^power (the same singular
    vectors): <G, T(G)> = Sum_j s_j^(1 + power), ||T(G)||_F^2 = Sum_j s_j^(2 power), over the spectrum of `spectral_law`;
    the singular directions the gradient does not have stay zero."""
    spectrum = spectral_law(law, power)

    def f(t):
        return np.maximum(t, 1e-300) ** power

    shared, template = stein_shared(law, spectrum, f, lambda t: power * np.maximum(t, 1e-300) ** (power - 1),
                                    normalised=False)
    gain, energy = spectrum.moment((1 + power) / 2), spectrum.moment(power)
    if spectrum.m is not None and law.context is not None:
        law.context.state(GAUSSIAN_STEP)
    return StepResponse(gain, math.sqrt(energy), shared, template)


# the largest (rows, cols) a drawn step materialises: the draw, its noise, the executed step and the transform's
# temporaries are each an array of this many float64 entries
DRAWN_ENTRIES = 1 << 24


def gradient_matrix(law: GradientLaw) -> tuple[np.ndarray, np.ndarray | None]:
    """One fixed-seed draw of the summed gradient as its (rows, cols) matrix: the noise of `_gradient_draw`
    rescaled to E ||noise||_F^2, zero columns for a lookup's inactive ones, plus the population mean and its spread
    (`GradientLaw.mean`); and the uses' inputs (cols x K) where the draw has them (None: a lookup, or many i.i.d. uses).
    Refused above `DRAWN_ENTRIES` entries."""
    _coordinate_law(law)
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
        g += law.mean + law.mean_sd * np.random.default_rng(1).standard_normal(g.shape)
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
    step at t = 1 (eps = 0) on one fixed-seed draw of the gradient's assumed ensemble (`gradient_matrix`)."""
    g, _ = gradient_matrix(law)
    u = _executed_first(transform, g, betas)
    return StepResponse(float(np.sum(g * u)), float(np.linalg.norm(u)))


def block_rank_one_step(law: GradientLaw, rows: bool) -> StepResponse:
    """Row (``rows``) or column blocks' step on one use's gradient G = k delta x^T (m x n, at eps = 0): row i is
    sign(delta_i) x sqrt(n) / ||x||, so <G, Q(G)> = |k| ||delta||_1 sqrt(n) ||x||_2 exactly (columns: |k| ||x||_1
    sqrt(m) ||delta||_2), each nonzero row (column) of norm sqrt(n) (sqrt(m)). Its expectation takes delta and x
    independent, as `expected_l1`, with the norms' root means (`gamma_root`; a signal profile's rows add
    its spread to the energy's variance). A row is nonzero unless the signal's profile zeroes it (the law has no other
    atom at zero), as `GradientLaw.nonzero` reads it; columns count the inputs' zero columns (`active_cols`). The draw
    would read ||delta||_1 / ||delta||_2 on one Gaussian draw of m entries, neither the signal's law nor its
    expectation."""
    _coordinate_law(law)
    k, d, x, m, n = abs(law.multiplier), law.delta, law.x, law.rows, law.cols
    if x is None:
        # a one-hot or constant input, entries in {0, 1}: ||x||_2 = sqrt(||x||_1); its mean sqrt(E ||x||_1) is a Jensen
        # upper bound, exact where ||x||_1 is fixed (one use of a one-hot or constant input)
        x_l1 = sum(c.count * c.energy for c in law.columns)
    else:
        x_l1 = n * x.abs
    if rows:
        x_l2 = math.sqrt(x_l1) if x is None else x.norm(n, law.context)
        return StepResponse(k * m * profile_root(d) * d.abs * math.sqrt(n) * x_l2,
                            math.sqrt(m * profile_active(d) * n))
    # ||delta||^2 = Sum_i profile_i z_i^2: mean m ms, variance m (kurt - 1) ms^2 mean(profile^2), Gamma-matched
    if d.profile is None or m == 1:
        delta_l2 = d.norm(m, law.context)
    else:
        if law.context is not None:
            law.context.state(MATCHED_ENERGY)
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
class LossRead:
    """One loss input's cotangent at the shape: its objective law, classes V, ``rows`` K (batch x its positions: the mean
    loss's divisor), objective ``seed`` (`objectives.at_shape`), the gradient's mean square per logit and use ``ms``, and
    ``energy`` E |p - onehot|^2 of one use before the mean's normalisation (`_loss_stat`); whether its ``target_mean``
    is non-zero, its ``ceiling`` c E|z|^2 / E|g|^2 at the logits z (`coupled_population`) and their kurtosis."""
    name: str
    law: str
    classes: int
    rows: int
    seed: float
    ms: float
    energy: float
    target_mean: bool = False
    ceiling: float = 0.0
    logit_kurt: float = 3.0


@dataclass(frozen=True)
class ParamStep:
    """One parameter's first step per unit BASE lr: ``lr`` the engine's per-parameter lr factor, ``response`` its transform's
    step on its gradient law, ``sphere`` whether it is kept on a normalised sphere (the step then has length lr ||W||_F),
    ``jacobian``: sigma_J^2, the mean square of the loss-gradient-to-parameter-output Jacobian per unit loss gradient
    (so a backward signal has mean square sigma_J^2 |l|^2), and ``moment`` its `logit_moment`; None where several loss
    inputs reach it (``losses``), whose summed signal does not separate them: reading either then refuses."""
    name: str
    layer: int
    law: GradientLaw
    response: StepResponse
    lr: float
    sphere: bool
    transform: str
    jacobian: float | None = 0.0
    action_ratio: float = 1.0
    mixed: bool = False                 # the Jacobian to the logits is a random matrix (False: the identity, e.g. a readout)
    share: float = 1.0                  # correlation between two uses' Jacobians to the logits (`Stat.share`)
    coherence: Coherence | None = None
    spectral: bool = False              # the transform is U f(S) V^T (`Transform.spectral`)
    moment: float | None = 1.0          # V tr(H^2) / tr(H)^2 of the Gram H of its Jacobian to the logits (`logit_moment`)
    anisotropic: bool = False           # that Jacobian passed a random map (`Stat.inv_width` > 0): moment reads a ratio
    losses: tuple[str, ...] = ()        # the loss inputs whose cotangents reach it

    def _one_loss(self, value: float | None, what: str) -> float:
        if value is None:
            raise FirstStepRefused(f"{self.name}'s {what}: the loss inputs {list(self.losses)} reach it, and it reads "
                                   "one loss's Jacobian")
        return value

    @property
    def jacobian_ms(self) -> float:
        return self._one_loss(self.jacobian, "Jacobian mean square")

    @property
    def logit_moment(self) -> float:
        return self._one_loss(self.moment, "logit moment")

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
        `step_function_space_sign`'s second term m sigma^2 per logit)."""
        return (classes * self.jacobian_ms * self.law.multiplier ** 2 * self.step_fro ** 2 * self.input_energy
                * self.action_ratio)


@dataclass
class StepConstants:
    """The result: every parameter use's first step, the forward / backward statistics and each loss input's cotangent
    (``losses``, by name: `LossRead`)."""
    params: dict[tuple[str, int], ParamStep]
    forward: dict[str, list[Stat]] = field(default_factory=dict)
    backward: dict[str, list[float]] = field(default_factory=dict)
    batch: int = 1
    seq_len: int = 1
    data: DataLaw = field(default_factory=DataLaw)
    input_laws: Mapping[str, Stat] = field(default_factory=dict)
    validation_probe: bool = False
    theory: StepConstants | None = field(default=None, repr=False)
    overridden_inputs: frozenset[str] = field(default_factory=frozenset)
    betas: tuple[float, float] = field(kw_only=True)        # the betas the first steps were rendered at
    losses: dict[str, LossRead] = field(kw_only=True)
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
            statement = (f"The input is read as {source}: RMS {law.rms:g}, mean absolute {law.abs:g}, kurtosis "
                         f"{law.kurt:g}; {correlations}.")
            return Stated("dense input law" if name not in self.overridden_inputs else "input law override", statement,
                          at=(name,))
        inputs = tuple(input_statement(name, law) for name, law in self.input_laws.items())
        probes = (Stated("validation-only spectra", "measured spectra affect diagnostic gains; group constants use unprobed theory"),) if self.validation_probe else ()
        ratios = (FIRST_STEP_COHERENCE_RATIOS,) if any(p.ratio_closure for p in self.params.values()) else ()
        betas = Stated("first-step betas",
                       f"base betas={self.betas}, rendered per group by its clock rules; a momentum filter's first "
                       "step reads them")
        return self.data.statements() + self.rules_stated + ratios + inputs + probes + self.init_stated + (betas,)

    def _selected(self, names):
        return [p for key, p in self.params.items() if names is None or key[0] in names]

    def loss(self, names=None) -> LossRead:
        """The one loss input whose logits the parameters ``names`` (default all) move: refused where they reach several
        (a function-space reading is over one loss's logits)."""
        reached = {n for p in self._selected(names) for n in p.losses} or set(self.losses)
        if len(reached) != 1:
            raise FirstStepRefused(f"a function-space reading of a step reaching the loss inputs {sorted(reached)}: "
                                   "it reads one loss's logits")
        return self.losses[reached.pop()]

    def gain(self, names=None) -> float:
        """Total first-order loss decrease per unit base lr of the parameters ``names`` (default all)."""
        return sum(p.gain for p in self._selected(names))

    def function_space(self, names=None) -> dict[str, float]:
        """The function-space step of the parameters ``names`` stepped together, per unit base lr, over the K uses and V
        logits of the batch of the one loss input they reach (`loss`). ``gain``: the first-order loss decrease.
        ``aligned`` = gain / ||dL/df||: the part of the change of the logits along -dL/df (exact to first order,
        `first_step_descent`; validated). ``rms``: the RMS of the whole change over uses and logits, from the aligned
        part and the incoherent parts of the parameters (`ParamStep.incoherent`: independent uses; a LOWER bound where the uses are correlated, which they are across
        positions and for repeated inputs: measured up to 3x low for matrices that feed attention or are fed by repeated
        tokens, 0.9 for the readout and the vector parameters). ``curvature``: the Gauss-Newton second-order term of the
        loss along the step, per unit lr squared, at the logits the gain reads (the mean cross-entropy's Hessian on them
        is (diag p - pp') s / K per use, s its objective's seed) for a change isotropic over the classes and independent
        of p: (1 - E|p|^2) s rms^2, E|p|^2 from the loss gradient's mean square ((1 - 1/V) rms^2 at vanishing logits); a
        squared error's is 2 s / K, so 2 V s rms^2; a lower bound on that term, as rms is. ``greedy``: gain / curvature,
        the lr that minimises this quadratic model: the best one-step lr of the group alone, an upper bound by the same
        lower bound (the dropped term dL/df . d2f[u, u] has either sign)."""
        params, loss = self._selected(names), self.loss(names)
        k, v = float(loss.rows), loss.classes
        gain = sum(p.gain for p in params)
        grad_sq = k * v * loss.ms                                        # ||dL/df||^2 over the batch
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
        coherent = sum(aligned[id(p)] * aligned[id(q)] * p.cross_factor(q, k) * min(p.logit_moment, q.logit_moment)
                       for p in mixed for q in mixed)
        own = [max(k * p.incoherent(v) * (p.coupling if p.spectral else 1.0)
                   - (aligned[id(p)] ** 2 * p.shared_factor * (v + 1) / p.law.rows
                      if id(p) in aligned else 0.0), 0.0)
               for p in params]
        total = coherent + sum(own)
        rms_sq = total / (k * v)
        # the seed s multiplies the gradient (its mean square by s^2) and the Hessian: a squared error's is 2 s / K per
        # use; a cross-entropy's (diag p - pp') s / K, E |p|^2 from the loss gradient's mean square per use,
        # (E |p|^2 - 2 / V + 1) / V (`cross_entropy_gradient_ms`)
        if loss.law == "mse":
            curvature = 2 * v * rms_sq * loss.seed
        else:
            p_sq = v * loss.ms * (loss.rows / loss.seed) ** 2 - 1 + 2 / v
            curvature = (1 - p_sq) * rms_sq * loss.seed if v > 1 else 0.0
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
    from .onset import gradient_tracked
    from .primitives.base import pairwise_contractions
    from .provenance import coherent_copies_stated, copy_sums, scoped
    from .torch_model import _measuring_param_groups
    from .torch_optim import DEFAULT_EPS

    graph = model.graph
    if graph.depth_tied:
        raise FirstStepRefused("first-step constants for depth-tied parameters require aggregation of shared-use "
                               "gradient laws, which is not implemented: none exists for a depth-tied graph")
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
    if len(graph.loss_inputs) > 1 and data.targets is not None:
        raise FirstStepRefused("first-step coefficients of several loss inputs under a skewed target law: each loss's "
                               "gradient then has a shared part, whose cross term between the losses is not derived")
    laws = {t: objective_law(graph, t) for t in graph.loss_inputs}
    for t, law in laws.items():
        if law not in ("cross_entropy", "mse"):
            raise FirstStepRefused(f"first-step coefficients of loss input {t.name} under law {law!r}: its moments "
                                   "are derived for cross_entropy and mse")
        if pairwise_contractions(t):
            raise FirstStepRefused(f"first-step coefficients of the pairwise (query, key) loss input {t.name}: its "
                                   "cross-entropy over the keys has no derived gradient law")
        if law == "cross_entropy" and ctx.numel(t.dims) == 1:
            raise FirstStepRefused(f"first-step coefficients of loss input {t.name}: cross-entropy over one class has "
                                   "an identically zero gradient, so there is no first step")
    tracked = frozenset(name for name, flag in gradient_tracked(graph).items() if flag)
    with scoped():
        bounded = {c.site: coherent_copies_stated(c) for c in copy_sums(graph) if c.site in model.bounded_copies}
    facts = measurable.analyse(graph)
    # eps unused: only transform / lr / sphere / step are read
    groups = {g["name"]: g for g in _measuring_param_groups(model, base_lr, DEFAULT_EPS, optimizer=optimizer,
                                                            base_betas=betas)}

    sc = StepContext(ctx, batch, seq_len, tracked=tracked, coherent=model.coherent_copies, bounded=bounded,
                     token_probs=data.tokens, facts=facts, overridden_inputs=overridden_inputs)
    composed = _compose(model, instances, {state[t]: (t, law) for t, law in laws.items()}, sc, input_stats, data,
                        probe, groups, base_lr)
    for entry in composed.entries.values():
        _law_entries(entry.op, entry.law, entry.transform.entrywise)
    out = {key: entry.step(key, entry.law, sc) for key, entry in composed.entries.items()}
    reported_inputs = {t.name: stat for t, stat in composed.inputs.items()
                       if not is_lookup_input(t) or t.name in input_stats}
    theory = None if probe is None else step_constants(model, optimizer, betas=betas, batch=batch, seq_len=seq_len,
                                                       data=data, base_lr=base_lr, input_stats=input_stats)
    return StepConstants(out, composed.forward, composed.backward, batch, seq_len, data, reported_inputs,
                         probe is not None, theory, overridden_inputs=overridden_inputs,
                         init_stated=init_law.stated(model.ctx.init_law, model.graph), rules_stated=tuple(sc.stated),
                         betas=tuple(betas), losses=composed.losses)


@dataclass(frozen=True)
class _Entry:
    """A parameter use's gradient law and what its `ParamStep` reads besides its transform's response."""
    op: object
    law: GradientLaw
    transform: object
    betas: object
    lr: float
    sphere: bool
    jacobian: float | None
    mixed: bool
    share: float
    logit_moment: float | None
    anisotropic: bool
    losses: tuple[str, ...]

    def response(self, law: GradientLaw, sc: StepContext) -> tuple[StepResponse, float]:
        """The transform's first step on ``law`` and its action ratio (a step read on a draw states it in ``sc``)."""
        in_context = replace(law.on_draw() if self.sphere else law, context=sc)
        return self.transform.first_step(in_context, self.betas), self.transform.action_ratio(in_context, self.betas)

    def step(self, key: tuple[str, int], law: GradientLaw, sc: StepContext) -> ParamStep:
        response, ratio = self.response(law, sc)
        return ParamStep(key[0], key[1], law, response, self.lr, self.sphere, self.transform.name, self.jacobian, ratio,
                         self.mixed, self.share, law.coherence, self.transform.spectral, self.logit_moment,
                         self.anisotropic, self.losses)


@dataclass(frozen=True)
class _Composition:
    """One composition of the first step through the graph: its context, input laws, forward statistics, backward mean
    squares, each parameter use's `_Entry` and each loss input's `LossRead`."""
    sc: StepContext
    inputs: dict
    forward: dict[str, list[Stat]]
    backward: dict[str, list[float]]
    entries: dict[tuple[str, int], _Entry]
    losses: dict[str, LossRead]


def _compose(model, instances, logits, sc: StepContext, input_stats, data: DataLaw, probe, groups,
             base_lr: float) -> _Composition:
    """The forward statistics, the backward sweep and every parameter use's gradient law (`step_constants`)."""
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
        rule, stat = _rule(op, xs, factor, sc, ctx1, probe, layer)
        stats.append(stat)
        rules_.append(rule)
        forward.setdefault(op.output.name, []).append(stat)
    reads, loss_stats = {}, {}
    for iid, (t, law) in logits.items():
        reads[iid], loss_stats[iid] = _loss_read(model.graph, t, law, stats[iid], sc, data)
    if len({read.rows for read in reads.values()}) > 1:
        raise FirstStepRefused(f"first-step coefficients of loss inputs of different rows "
                               f"{ {read.name: read.rows for read in reads.values()} }: the mean loss's divisor "
                               "is ambiguous (`validate._mean`)")

    residues: list[tuple[int, Stat]] = []      # `Stat.below` signals: (instance, the bound as its RMS)

    def sweep(seeds: Mapping[int, Stat], collect: bool = False) -> tuple[list[Stat], list[frozenset[int]]]:
        """The gradient statistics of every op instance's output from the loss inputs' ``seeds`` backwards, and the loss
        inputs each one's nonzero gradient comes from."""
        grads: list[list[Stat]] = [[] for _ in instances]
        reach: list[set[int]] = [set() for _ in instances]
        for iid, seed in seeds.items():
            grads[iid].append(seed)
            reach[iid].add(iid)
        totals: list[Stat] = []
        for iid in range(len(instances) - 1, -1, -1):
            op, layer, ins = instances[iid]
            g = _total(grads[iid])
            totals.append(g)
            if g.rms == 0.0:
                continue
            for i, gi in zip(ins, rules_[iid].backward(g) if g.profile is None else _profiled(op, g, rules_[iid], sc)):
                if i is None:
                    continue
                if gi.below:
                    if collect:
                        residues.append((i, replace(gi, rms=gi.below, below=gi.below / g.rms)))
                    gi = replace(gi, below=0.0)
                grads[i].append(gi if rules_[iid].structured else
                                replace(gi, along=None if structured(g.along) else INDEPENDENT, **UNPROJECTED))
                if gi.rms > 0.0:
                    reach[i] |= reach[iid]
        return totals[::-1], [frozenset(r) for r in reach]
    seeds = {iid: loss_stat(sc.uses_of(stats[iid])) for iid, loss_stat in loss_stats.items()}
    totals, reach = sweep(seeds, collect=True)
    if any(len(r) > 1 for r in reach):
        sc.state(SUMMED_LOSS_COTANGENTS)
    # the Jacobian's Gram matrix across uses is the backward structure of an i.i.d. loss gradient; it differs from the signals'
    # when the targets' law is skewed (the signals then share a part)
    correlated = any(seed.rho > 0 or seed.rho_across > 0 for seed in seeds.values())
    grams = sweep({iid: loss_stat(None) for iid, loss_stat in loss_stats.items()})[0] if correlated else totals
    entries: dict[tuple[str, int], _Entry] = {}
    backward: dict[str, list[float]] = {}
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
            losses = tuple(reads[i] for i in sorted(reach[iid]))
            law = rule.gradient(replace(g, gram=grams[iid].uses if grams is not totals else None, losses=losses,
                                        spectrum=None if probe is None else probe.backward.get((op.output.name, layer))))
            if group["step"] == "tangent":
                raise FirstStepRefused(f"{op.param.name}: a tangent step's first step is not its transform's "
                                          "(`Transform.first_step`)")
            transform = group["transform"]
            # one loss's |l|^2 of one use: a backward signal has mean square sigma_J^2 |l|^2 (several: not separated)
            single = losses[0] if len(losses) == 1 else None
            jacobian, moment = None, None
            if single is not None:
                unit = single.ms * single.classes
                jacobian = g.rms ** 2 * model.op_scale.get((op, layer), 1.0) ** 2 / unit if unit else 0.0
                moment = logit_moment(g, single.classes)
            coherent_mean(op.param.name, law.mean_sd, law.low_rank, transform.entrywise)
            if any(read.target_mean for read in losses) and not (law.mean or law.mean_sd):
                sc.state(TARGET_MEAN_INDEPENDENCE)
            if law.delta.coupled is not None:
                if not transform.entrywise:
                    raise FirstStepRefused(f"{op.param.name}: a gradient coupled to its input (`Stat.coupled`) under "
                                           f"{transform.name}: its coherent part's spectrum is not derived, only its "
                                           "energy")
                if single is None:
                    raise FirstStepRefused(f"{op.param.name}: a gradient coupled to its input (`Stat.coupled`) from "
                                           f"the loss inputs {[read.name for read in losses]}: its target mean's "
                                           "bound reads one loss's logits")
                coupled_population(op.param.name, single.ceiling, single.logit_kurt * law.x.kurt, law.uses)
            entries[key] = _Entry(op, law, transform, group["betas"], group["lr"] / base_lr,
                                  bool(group["sphere"]) and group["step"] == "normalized", jacobian, g.mixed, g.share,
                                  moment if g.mixed else 1.0, g.mixed and g.inv_width > 0.0,
                                  tuple(read.name for read in losses))
    for start, bound in residues:
        reached = tuple(reads[i] for i in sorted(reach[start]))
        _sub_damping(model, instances, rules_, totals, groups, start, replace(bound, losses=reached), sc)
    return _Composition(sc, inputs, forward, backward, entries, {read.name: read for read in reads.values()})


def _loss_read(graph, t, law: str, logit_stat: Stat, sc: StepContext, data: DataLaw) -> tuple[LossRead, Callable]:
    """Loss input ``t``'s `LossRead` and its cotangent's statistics given its logits' use structure (None: i.i.d.)."""
    classes = sc.ctx.numel(t.dims)
    rows = sc.batch * sc.extent(logit_stat)
    seed = objective_at_shape(graph, t, classes, rows // sc.batch, sc.batch)
    per = rows / seed
    mse = law == "mse"
    if mse:
        sc.state(data.mse_targets())
        raw = 4 * (logit_stat.rms ** 2 + data.gaussian_target_rms ** 2)      # E (2 (y - t))^2 per entry

        def cotangent(uses):
            return _mse_stat(raw / per ** 2, per, logit_stat, data.gaussian_target_rms, uses)
    else:
        raw = constants.cross_entropy_gradient_ms(classes, logit_stat.rms)

        def cotangent(uses):
            # claim `cross_entropy_uniform_gradient`: mean |p - onehot(y)| per class is 2 (V - 1) / V^2 whatever p
            return _loss_stat(classes, raw / per ** 2, per, logit_stat.positions,
                              None if uses is None else data.targets, classes * raw,
                              None if uses is None else logit_stat, uses)
    # the target mean's energy: p - 1/V (E |p|^2 - 1/V of E |p - onehot|^2), 2 y (ms(y)); its slope in the logits:
    # 2, or E[diag p - p p^T] = (1 - E |p|^2) / (V - 1) (I - 11^T / V) (Stein's lemma)
    follow = logit_stat.rms ** 2 if mse else max(classes * raw - 1 + 1 / classes, 0.0)
    slope = 2.0 if mse else (1 - follow - 1 / classes) / (classes - 1) if classes > 1 else 0.0
    centred = classes - (0 if mse else 1)
    population = Population(t, centred ** 2, centred, slope / per)

    def loss_stat(uses):
        """Its cotangent at the logits' uses ``uses``, with its target mean (None: i.i.d., without)."""
        return cotangent(None) if uses is None else replace(cotangent(uses), population=population)
    ceiling = logit_stat.rms ** 2 / (raw / 4 if mse else 4 * raw) if raw else 0.0
    return LossRead(t.name, law, classes, rows, seed, raw / per ** 2, classes * raw, follow > 0, ceiling,
                    logit_stat.kurt), loss_stat


SUB_DAMPING_RESOLUTION = float(np.finfo(float).eps)     # a step part below it is below a float64 step's resolution


def _sub_damping(model, instances, rules_, totals, groups, start: int, bound: Stat, sc: StepContext) -> None:
    """Refuse a sub-damping residue (`Stat.below`: its bound ``bound`` at instance ``start``, ``bound.below`` that
    bound over the cotangent that produced it) a parameter's step could make visible. It is carried back through the
    ops whose signal is 0, checking each parameter it reaches (`_check_sub_damping`), to where it meets a nonzero
    signal: there it must be below `SUB_DAMPING_RESOLUTION` of it, and the ops beyond, linear in the cotangent, carry
    the two alike."""
    signals: dict[int, list[Stat]] = {start: [bound]}
    for iid in range(start, -1, -1):
        if iid not in signals:
            continue
        op, layer, ins = instances[iid]
        g = replace(_total(signals.pop(iid)), below=bound.below, losses=bound.losses)  # one residue, one bound
        rule = rules_[iid]
        if op.param is not None and rule.gradient is not None:
            group = groups.get(model.key(op.param.name, layer))
            if group is not None:
                _check_sub_damping(op.param.name, rule.gradient(g), g.below, group)
        if totals[iid].rms > 0.0:
            _check_meeting(op.output.name, g.rms, totals[iid].rms)
            continue
        for i, gi in zip(ins, rule.backward(g) if g.profile is None else _profiled(op, g, rule, sc)):
            if i is not None:
                signals.setdefault(i, []).append(gi)


def _check_meeting(name: str, residue: float, signal: float) -> None:
    if not residue <= SUB_DAMPING_RESOLUTION * signal:
        raise FirstStepRefused(f"{name}: a sub-damping gradient residue of RMS up to {residue:.3g} meets a signal of "
                               f"RMS {signal:.3g}: not below its resolution")


def _check_sub_damping(name: str, law: "GradientLaw", relative: float, group: dict) -> None:
    """A parameter a residue reaches steps by at most r^k of a step, k its transform's gradient degree below its
    damping (`Transform.below_damping_degree`; undamped: its step degree), r the gradient entry's bound over eps
    (undamped: ``relative``, the residue over the cotangent it came from); refused at k < 1 (a normalisation amplifying
    it), on a normalised sphere, or above `SUB_DAMPING_RESOLUTION`."""
    from .calculus import step_degree
    from .exponents import ONE, Mono
    transform = group["transform"]
    if group["sphere"] and group["step"] == "normalized":
        raise FirstStepRefused(f"{name}: a sub-damping gradient residue on a normalised sphere, whose step rescales it "
                               "to lr times the radius")
    eps = group.get("eps")          # the group's eps; None: executed undamped
    damped = eps is not None and transform.eps(Mono.of(gradient=1), ONE, ONE) is not None    # and the transform reads it
    degree = transform.below_damping_degree() if damped else step_degree(transform, None)
    if degree is None or degree < 1:
        raise FirstStepRefused(f"{name}: a sub-damping gradient residue under {transform.name}, whose step has "
                               f"gradient degree {degree} below its damping: it normalises the residue to a full step")
    entry = law.multiplier * law.delta.rms * math.sqrt(law.uses * max(c.energy for c in law.columns))
    ratio = (entry / eps if damped else relative) ** degree
    if not ratio <= SUB_DAMPING_RESOLUTION:
        raise FirstStepRefused(f"{name}: a sub-damping gradient residue of entry RMS up to {entry:.3g} moves it by up "
                               f"to {ratio:.3g} of a step under {transform.name} (eps {eps})")


def _rule(op, xs: Sequence[Stat], factor: float, sc: StepContext, ctx1, probe, layer) -> tuple[StepRule, Stat]:
    """An op's first-step rule on its inputs' statistics (`Primitive.first_step`), with the executed output scale
    ``factor``, and its output's statistics."""
    from .primitives import of
    from .primitives.base import UnsupportedFirstStepError
    ctx = sc.ctx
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
                                   "prediction metadata; its consumers reconstruct unscaled moments, so none "
                                   "exist for an op executed at an output scale other than 1")
        original = rule
        rule = replace(rule,
                       backward=lambda g, r=original, f=factor: r.backward(replace(scaled(g, f), population=None)),
                       gradient=None if original.gradient is None else
                       lambda g, r=original, f=factor: r.gradient(replace(scaled(g, f), population=None)),
                       activation=rule.activation.scaled(factor) if rule.activation else None,
                       position_parts=tuple(scaled(part, factor) for part in rule.position_parts),
                       abs_mean=None if rule.abs_mean is None else abs(factor) * rule.abs_mean,
                       rms=None if rule.rms is None else abs(factor) * rule.rms)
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
    stat = _correlated(Stat(y[0] if rule.rms is None else rule.rms, y[1], rule.abs_mean, rule.kurt, y1[1], uses,
                            spectrum=None if probe is None else probe.forward.get((op.output.name, layer)),
                            positions=positions, score_classes=classes, along=along,
                            gated=any(x.gated for x in xs) if rule.gated is None else rule.gated,
                            random_gram=(rule.random_gram if rule.random_gram is not None
                                         else fixed_draw(op, y[0]) or any(x.random_gram for x in xs)),
                            row=rule.row, activation=rule.activation, position_parts=rule.position_parts,
                            gaussian_source=rule.gaussian_source,
                            covariance=rule.covariance if factor == 1.0 else None, **atoms))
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
    if len(parts) == 1 and (parts[0].coupled is None or parts[0].coupled.paths == 1):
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
    couplings = {p.coupled for p, _ in active}
    if len(couplings) > 1 or None not in couplings and next(iter(couplings)).paths != len(active):
        raise FirstStepRefused("a gradient correlated with its map's input (`Stat.coupled`) merged with other paths "
                               "(not exactly the paths its coupling sums): their joint law with that input is not "
                               "derived")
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
    key_uses = merged("key_uses", lambda vs: sum(wi * np.asarray(v) for wi, v in zip(w, vs)))
    out = Stat(math.sqrt(total), sum(wi * p.rho for wi, p in zip(w, active_parts)), None, 3.0,
               sum(wi * (p.rho if p.rho_across is None else p.rho_across)
                   for wi, p in zip(w, active_parts)), uses,
               sum(wi * p.share for wi, p in zip(w, active_parts)), any(p.mixed for p in active_parts),
               sum(wi * p.inv_width for wi, p in zip(w, active_parts)), positions=positions,
               loss_kernel=loss_kernel, key_uses=key_uses, along=_merged_along(active_parts, w),
               radial=_merged_radial(active_parts, active_energy, total),
               projected=any(p.projected for p in active_parts), oblique=any(p.oblique for p in active_parts),
               coupled=next(iter(couplings)))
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
        return Stat(rms, rho, positions=positions, row=GAUSSIAN_ROWS if dense else None,
                    covariance=(1.0, 1.0 / n) if dense else None)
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
