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
the loss gradient's norm, and "equal function-space step per group" means gains set equal (`group_constants`, ``by="gain"``).
The step's whole size (``rms``) and the quadratic model of the loss along it (``curvature``, ``greedy``) need more than the
gain; see the measured limits below. The constants
read from the claims (area StepConstants, proved in Lean): the sign step's sqrt(2/pi) (`step_gaussian_atoms`), the expected
gains of Gaussian backward signals (`step_gain_gaussian`), Muon's p^5(1) (`step_first_order_gain`), the softmax backward
second moment (`softmax_backward_second_moment`).

Assumptions (each says where a mismatch with a measurement could come from): (1) coordinates of forward tensors and of
backward signals are Gaussian with the predicted second moments (the width limit at init; `gp_limit`); (2) the backward
signal at a use is independent of its forward input (gradient independence); (3) the K uses of a weight are independent
and of equal strength: no cross-position correlation of inputs or backward signals (the engine's P_eff = K; correlated
uses give a smaller effective K, `AdamPositions`); (4) attention scores are i.i.d. Gaussian across keys with the RMS the
forward pass predicts; (5) Muon's gain needs the gradient's singular values: those of one fixed-seed draw of the Gaussian ensemble of its law
(random matrix theory, not proved here; exact for one use); (6) the damping eps is negligible
against the gradient (Adam is its sign at step 1); (7) the targets are independent of the inputs, so the batch gradient has
no population part (E dL/df = 0): everything it predicts is the first step's fit of ITS OWN batch. On text the
population gradient is large (a skewed unigram law of the targets alone gives every use the same logit gradient), and
measured per class the gain on fresh batches is 0.65-1.0 of the own-batch gain (draft T11, `experiments/step_group_constants.py
fresh`), the own-batch gain of the vector class is several times the prediction. The data's target law is not derivable from
the graph: it is an input.

Measured limits (findings 2026-10-04, T11): the gains are accurate (hidden, lookup and readout classes within 0-25% at widths
64-256 for Adam, SGD and Muon on an MLP and a GPT; the Muon-on-sphere hidden gain grows to +24% at width 256); the vector class
(norm gains and biases) is 0.37-0.69 of the measurement at widths 64-256 (assumption 3: the backward signals of different
positions are correlated); ``rms``, ``curvature`` and ``greedy`` are LOWER bounds on the step's energy: the measured function-space
change is 2-4x the independent-uses prediction for the hidden and vector classes and 89-93% of it is a change shared by all
uses (assumption 3 again), so the quadratic one-step optimum is over-predicted by up to 3 octaves for those classes.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Mapping, Sequence

import numpy as np

from . import constants
from .claims import (STEP_FIRST_ORDER_GAIN, STEP_FUNCTION_SPACE_SIGN, STEP_GAIN_GAUSSIAN, STEP_GAUSSIAN_ATOMS,
                     STEP_NORM_MEAN)


def sign_mean() -> float:
    """E|Z| for a standard Gaussian, sqrt(2/pi): the sign step's constant (claim `step_gaussian_atoms`)."""
    return STEP_GAUSSIAN_ATOMS.value("sign_mean")


def chi_mean(k: float) -> float:
    """E||x|| / sigma for k i.i.d. N(0, sigma^2) coordinates: sqrt(2) Gamma((k + 1) / 2) / Gamma(k / 2). Claim
    `step_norm_mean` proves it is at most sqrt(k) and equals sqrt(2/pi) at k = 1; the Gamma form is classical."""
    if k == 1:
        return STEP_NORM_MEAN.value("sign_mean")
    return math.sqrt(2.0) * math.exp(math.lgamma((k + 1) / 2) - math.lgamma(k / 2))


@dataclass(frozen=True)
class Stat:
    """A tensor's statistics at init, over its entries and positions: RMS, cross-position correlation (as
    `Primitive.predict`: within one sequence; ``rho_across``: between two sequences, the shared-mean part only),
    mean absolute value and kurtosis (fourth moment over squared second moment)."""
    rms: float
    rho: float = 0.0
    abs_mean: float | None = None
    kurt: float = 3.0           # E x^4 / (E x^2)^2: 3 for a Gaussian; a Gamma-matched energy needs it (`gamma_root`)
    rho_across: float | None = None     # correlation of two uses in different sequences (None: as ``rho``)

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
    """``stat`` times a constant factor: RMS and mean absolute value scale, the kurtosis does not."""
    return Stat(abs(factor) * stat.rms, stat.rho, abs(factor) * stat.abs, stat.kurt)


def gamma_root_var(k: float, nu: float) -> float:
    """E sqrt(Sum_{u <= k} w_u) for k i.i.d. positive unit-mean energies w of variance ``nu``: Gamma-matched (shape k / nu, scale
    nu), sqrt(nu) Gamma(shape + 1/2) / Gamma(shape); sqrt(k) for nu = 0, the chi mean (claim `step_norm_mean`) for
    nu = 2 (a squared standard Gaussian)."""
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


def sum_root(c: int, delta: Stat) -> float:
    """E|Sum of c i.i.d. entries of the backward signal delta| / (sqrt(2/pi) sigma): the column root of a lookup's column that
    c positions select (its input is the constant 1, so the gradient entry is a plain sum of c signals): 0 for none; the
    exact mean absolute value for one (claim `step_first_order_gain`); sqrt(c) for several, with the first Edgeworth
    correction for the signals' kurtosis, 1 - (kurtosis - 3) / (24 c) (a sum of c i.i.d. symmetric terms), clipped to [1/2, 3/2]."""
    if c == 0:
        return 0.0
    if c == 1:
        return delta.abs / (sign_mean() * delta.rms)
    return math.sqrt(c) * min(1.5, max(0.5, 1.0 - (delta.kurt - 3.0) / (24.0 * c)))


def lookup_columns(counts: Sequence[float], delta: Stat) -> tuple[Column, ...]:
    """The columns of a one-hot input: column j has energy equal to the number of positions that select it."""
    counts = np.asarray(counts, dtype=float)
    return tuple(Column(1, float(c), sum_root(int(round(c)), delta), 1.0 if c > 0 else 0.0) for c in counts)


def _binomial_column(n: float, k: int, p: float, delta: Stat) -> Column:
    pmf = np.exp(_log_binom_pmf(k, p))
    root = float(sum(pmf[c] * sum_root(c, delta) for c in range(k + 1)))
    return Column(n, k * p, root, 1.0 - float(pmf[0]))


def uniform_token_columns(n: int, uses: float, delta: Stat) -> tuple[Column, ...]:
    """The columns of one-hot inputs drawn uniformly over n values at ``uses`` positions: the count of a column is
    Binomial(K, 1/n), E X = K / n, and the root is the expectation of `sum_root` over the binomial."""
    return (_binomial_column(n, int(round(uses)), 1.0 / n, delta),)


def token_columns(probs: Sequence[float], uses: float, delta: Stat) -> tuple[Column, ...]:
    """The columns of one-hot inputs drawn with unigram probabilities ``probs`` at ``uses`` positions: column j's count is
    Binomial(K, p_j)."""
    k = int(round(uses))
    return tuple(_binomial_column(1, k, float(p), delta) for p in probs)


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
        """The number of entries of G that are not identically zero (columns with no use have none)."""
        return self.rows * self.active_cols()


def sign_function_space(rows: float, sigma: float, ell: Sequence[float], v: int) -> tuple[float, float]:
    """The mean and second moment of a sign step's change of logit ``v`` per unit of the step's input factor (claim
    `step_function_space_sign`): Jacobian entries i.i.d. N(0, sigma^2) from ``rows`` outputs to the logits, loss gradient ``ell``:
    E D_v = m sqrt(2/pi) sigma l_v / |l| and E D_v^2 = m (m - 1) (2/pi) sigma^2 l_v^2 / |l|^2 + m sigma^2."""
    c = STEP_FUNCTION_SPACE_SIGN.value("sign_mean")
    norm_sq = sum(x * x for x in ell)
    mean = rows * c * sigma * ell[v] / math.sqrt(norm_sq)
    return mean, rows * (rows - 1) * c ** 2 * sigma ** 2 * ell[v] ** 2 / norm_sq + rows * sigma ** 2


def expected_l1(law: GradientLaw) -> float:
    """E ||G||_1. One use: G_ij = k delta_i x_j and E|G_ij| = |k| E|delta| E|x_j| (independent factors; claim
    `step_first_order_gain`: <G, sign G> = |k| ||delta||_1 ||x||_1). K >= 2 uses of a random input: the entries are
    Gaussian scale mixtures given the energies, E|G_ij| = sqrt(2/pi) sqrt(ms_delta ms_x) E sqrt(Sum_u w_u) with w_u the unit-mean
    energy of use u (delta = s g with g Gaussian: w = s^2 x^2 / (ms_delta ms_x), variance kurt_delta kurt_x / 3 - 1),
    whose Gamma-matched root mean (`gamma_root_var`) is the chi mean of claim `step_norm_mean` for Gaussian delta and x
    and sqrt(K) for a constant input; a lookup's inputs are the given counts and the roots carry the signals' law
    (`sum_root`; claim `step_gain_gaussian`)."""
    k, d, x = abs(law.multiplier), law.delta, law.x
    c = STEP_GAIN_GAUSSIAN.value("sign_mean")
    columns = sum(col.count * col.root for col in law.columns)
    if x is None:
        return law.rows * k * c * d.rms * columns
    if law.uses == 1:
        return law.rows * k * d.abs * columns
    nu = max(d.kurt * x.kurt / 3.0 - 1.0, 0.0)
    return law.rows * law.cols * k * c * d.rms * x.rms * gamma_root_var(law.uses, nu)


def expected_f2(law: GradientLaw) -> float:
    """E ||G||_F^2 = m k^2 sigma^2 Sum_j E X_j (claim `step_gain_gaussian`, part 4: uncorrelated uses; the constant 1 of
    this second moment has nothing to read)."""
    return law.rows * law.multiplier ** 2 * law.delta_ms * sum(c.count * c.energy for c in law.columns)


@dataclass(frozen=True)
class StepResponse:
    """A transform's first step on a gradient law, per unit lr: ``gain`` = E <G, T(G)> (the first-order loss decrease)
    and ``fro`` = ||T(G)||_F."""
    gain: float
    fro: float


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
    rho_across: float | None = None     # correlation of its output between two sequences where the primitive knows it


@dataclass
class StepContext:
    """What a first-step rule needs besides statistics: the model's context (sizes, factors, multipliers, init scales at
    the shape, `seq_len`, `notes`), the batch and the positions each op is used at, and the data's token counts."""
    ctx: object                                         # torch_ops.Context
    batch: int
    seq_len: int
    token_probs: Sequence[float] | None = None          # unigram probabilities of a one-hot token input (None: uniform)

    def uses(self, op) -> float:
        """K: the independent uses of an op's parameter per step, batch x positions (every activation has a position axis)."""
        return float(self.batch * self.seq_len)

    def pair_correlation(self, x: Stat) -> float:
        """The average correlation of a tensor's values over two distinct uses of the batch: within one sequence for the fraction
        (T - 1) / (K - 1) of the pairs (`Stat.rho`), the shared-mean part between sequences for the rest."""
        k = self.batch * self.seq_len
        if k <= 1:
            return 0.0
        within = (self.seq_len - 1) / (k - 1)
        across = x.rho if x.rho_across is None else x.rho_across
        return within * x.rho + (1 - within) * across

    def lookup_columns(self, tensor, uses: float, delta: Stat) -> tuple[Column, ...]:
        """The columns of a one-hot input tensor read by a lookup (`GradientLaw`): its encoding gives which index each position
        selects (tokens: i.i.d. over the unigram law, uniform by default; the position index: each of the first
        ``seq_len`` indices once per sequence)."""
        n = self.ctx.numel(tensor.dims)
        if tensor.encoding == "position_index":
            used = min(self.seq_len, n)
            return (Column(used, float(self.batch), sum_root(self.batch, delta)), Column(n - used, 0.0, 0.0, 0.0))
        if self.token_probs is not None:
            if len(self.token_probs) != n:
                raise ValueError(f"token_probs has {len(self.token_probs)} entries for an input of size {n}")
            return token_columns(self.token_probs, uses, delta)
        return uniform_token_columns(n, uses, delta)


# ----- the transforms' first steps ------------------------------------------------------------------------------------

def ns_iterate(steps: int, t: float) -> float:
    """p^steps(t): Muon's executed quintic (the coefficients of claim `step_first_order_gain`) applied ``steps`` times."""
    a, b, c = (float(STEP_FIRST_ORDER_GAIN.value(name)) for name in ("ns_a", "ns_b", "ns_c"))
    for _ in range(steps):
        t = a * t + b * t ** 3 + c * t ** 5
    return t


def muon_spectrum_response(law: GradientLaw, steps: int = 5) -> StepResponse:
    """Muon's first step on a gradient of K uses: the gradient's singular values s_j go through the executed quintic, so
    <G, NS(G)> = Sum_j s_j p^steps(t_j) and ||NS(G)||_F^2 = Sum_j p^steps(t_j)^2 with t_j = s_j / ||G||_F (claim
    `newton_schulz_spectral`; one use is rank one, t = 1, p^5(1) = 0.6964: claim `step_first_order_gain`). p^5 is not
    monotone (it oscillates between 0.6 and 1.2), so the spectrum's spread matters, not only its mean: the singular values
    are those of one fixed-seed draw from the assumed ensemble, G = k Delta X^T with Delta (rows x K) i.i.d. N(0, sigma^2) and X
    (cols x K) i.i.d. with the input's RMS (a lookup: the active columns with their energies), rescaled to the predicted
    ||G||_F (random matrix theory: the draw's spectrum is within O(1/min(rows, cols)) of the ensemble's; not proved)."""
    k, m = int(round(law.uses)), law.rows
    rng = np.random.default_rng(0)
    frob = math.sqrt(law.grad_f2())
    if law.x is None:                                    # a lookup: independent Gaussian columns with the given energies
        cols = [c for c in law.columns for _ in range(int(round(c.count * c.active)))]
        if not cols:
            return StepResponse(0.0, 0.0)
        scale = np.sqrt(np.array([c.energy / c.active for c in cols]))
        g = rng.standard_normal((m, len(cols))) * scale
    elif k > 8 * max(m, int(law.cols)):                  # many uses: the sum is an i.i.d. Gaussian matrix
        g = rng.standard_normal((m, int(law.cols)))
    else:
        g = rng.standard_normal((m, k)) @ rng.standard_normal((int(law.cols), k)).T
    s = np.linalg.svd(g, compute_uv=False)
    s = s * (frob / np.linalg.norm(s))
    p = np.array([ns_iterate(steps, float(t)) for t in s / frob])
    return StepResponse(float(np.sum(s * p)), math.sqrt(float(np.sum(p ** 2))))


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
    """The result: every parameter use's first step, the forward / backward statistics and the loss gradient's statistics:
    ``loss_gradient_ms`` the mean square of the cross-entropy gradient per logit and use (loss summed over positions, averaged
    over the batch), ``classes`` the logits V."""
    params: dict[tuple[str, int], ParamStep]
    forward: dict[str, list[Stat]] = field(default_factory=dict)
    backward: dict[str, list[float]] = field(default_factory=dict)
    loss_gradient_ms: float = 0.0
    batch: int = 1
    seq_len: int = 1
    classes: int = 1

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
        (p = 1/V, so the cross-entropy's Hessian on the logits is (1/B V) (I - 11'/V) per use) for an isotropic change:
        K (1 - 1/V) rms^2 / B (a lower bound, as rms is). ``greedy``: gain / curvature, the lr that minimises the quadratic model
        of the loss along the step: the best one-step lr of the group alone, an upper bound (by the lower bound of rms)."""
        params = self._selected(names)
        k, v = self.uses, self.classes
        gain = sum(p.gain for p in params)
        grad_sq = k * v * self.loss_gradient_ms                          # ||dL/df||^2 over the batch
        aligned_sq = gain ** 2 / grad_sq if grad_sq else 0.0
        total = aligned_sq + k * sum(p.incoherent(v) for p in params)
        rms_sq = total / (k * v)
        curvature = k * (1 - 1 / v) * rms_sq / self.batch if v > 1 else 0.0
        return dict(gain=gain, aligned=math.sqrt(aligned_sq), rms=math.sqrt(rms_sq), curvature=curvature,
                    greedy=gain / curvature if curvature else math.inf)

    def group_constants(self, groups: Mapping[str, Sequence[str]], reference: str, by: str = "gain") -> dict[str, float]:
        """The lr multiplier of each group (relative to ``reference``) under a criterion, from `function_space`:
        ``by="gain"``: equal aligned step, m_g = gain_ref / gain_g (a group with twice the gain gets half the lr); ``"rms"``:
        equal RMS step (a lower bound of the step); ``"greedy"``: each group at its own one-step optimum t*_g = gain /
        curvature, m_g = t*_g / t*_ref (the quadratic model of the loss at init; step 1, not the long horizon)."""
        if by not in ("gain", "rms", "greedy"):
            raise ValueError(f"unknown criterion {by!r}: gain, rms or greedy")
        fs = {g: self.function_space(set(names)) for g, names in groups.items()}
        if by == "greedy":
            return {g: fs[g]["greedy"] / fs[reference]["greedy"] for g in fs}
        return {g: fs[reference][by] / fs[g][by] for g in fs}


def step_constants(model, optimizer, *, batch: int = 1, seq_len: int = 1, token_probs: Sequence[float] | None = None,
                   base_lr: float = 1.0) -> StepConstants:
    """The first step of a `GraphModel`'s parameters under an engine optimizer descriptor, composed from the
    primitives' and transforms' rules (module docstring). ``batch``, ``seq_len``: the sequences and positions of the
    batch the gradient is summed over (loss summed over positions, averaged over the batch, as `validate.measure`);
    ``token_probs``: the unigram law of the token inputs (default uniform)."""
    from dataclasses import replace as _replace

    from .primitives import of
    from .torch_model import param_groups

    graph = model.graph
    ctx = _replace(model.ctx, seq_len=seq_len, notes={})
    sc = StepContext(ctx, batch, seq_len, token_probs)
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
    inputs = {t: _input_stat(t, ctx) for t in graph.tensors.values() if t.producer is None}
    forward: dict[str, list[Stat]] = {}
    ctx1 = _replace(ctx, seq_len=1, notes={})          # one position per sequence: the correlation between two sequences
    for op, layer, ins in instances:
        xs = [inputs[t] if i is None else stats[i] for t, i in zip(op.inputs, ins)]
        y = of(op).predict(op, [(x.rms, x.rho) for x in xs], ctx)
        y1 = of(op).predict(op, [(x.rms, x.rho if x.rho_across is None else x.rho_across) for x in xs], ctx1)
        rule = of(op).first_step(op, xs, y, sc)
        stat = Stat(y[0], y[1], rule.abs_mean, rule.kurt, y1[1] if rule.rho_across is None else rule.rho_across)
        stats.append(stat)
        rules_.append(rule)
        forward.setdefault(op.output.name, []).append(stat)
    grads: list[list[Stat]] = [[] for _ in instances]
    loss_ms, classes = 0.0, 0
    for t in graph.loss_inputs:
        if classes:
            raise NotImplementedError("first-step coefficients of a graph with several loss inputs")
        classes = ctx.numel(t.dims)
        ms = constants.cross_entropy_gradient_ms(classes, stats[state[t]].rms) / batch ** 2
        # claim `cross_entropy_uniform_gradient`: mean |p - onehot(y)| per class is 2 (V - 1) / V^2 whatever p (uniform y)
        grads[state[t]].append(_loss_stat(classes, ms, batch))
        loss_ms = ms
    out: dict[tuple[str, int], ParamStep] = {}
    backward: dict[str, list[float]] = {}
    loss_unit = loss_ms * classes                       # |l|^2 of one use: a backward signal has mean square sigma_J^2 |l|^2
    groups = {g["name"]: g for g in param_groups(model, base_lr, None, optimizer=optimizer)}
    for iid in range(len(instances) - 1, -1, -1):
        op, layer, ins = instances[iid]
        g = _total(grads[iid])
        backward.setdefault(op.output.name, []).append(g.rms ** 2)
        if g.rms == 0.0:
            continue
        rule = rules_[iid]
        for i, gi in zip(ins, rule.backward(g)):
            if i is not None:
                grads[i].append(gi)
        if op.param is not None and rule.gradient is not None:
            key = (op.param.name, layer)
            if key in out:
                raise NotImplementedError(f"{op.param.name}: a parameter used by several ops (tied weights)")
            group = groups.get(model.key(op.param.name, layer))
            if group is None:                    # frozen
                continue
            law = rule.gradient(g)
            transform = group["transform"]
            jacobian = g.rms ** 2 / loss_unit if loss_unit else 0.0
            out[key] = ParamStep(op.param.name, layer, law, transform.first_step(law), group["lr"] / base_lr,
                                 bool(group["sphere"]) and group["step"] == "normalized", transform.name, jacobian,
                                 transform.action_ratio(law))
    return StepConstants(out, forward, backward, loss_ms, batch, seq_len, classes)


def _loss_stat(classes: int, ms: float, batch: int) -> Stat:
    """The cross-entropy gradient's entries (p - onehot(y)) / batch at a uniform p: 1 - 1/V w.p. 1/V and -1/V otherwise (mean
    |.| 2 (V - 1) / V^2, claim `cross_entropy_uniform_gradient`); its kurtosis is that of this two-point law."""
    v = classes
    m2 = ((1 - 1 / v) ** 2 / v + (1 - 1 / v) / v ** 2)
    m4 = ((1 - 1 / v) ** 4 / v + (1 - 1 / v) / v ** 4)
    return Stat(math.sqrt(ms), 0.0, 2 * (v - 1) / v ** 2 / batch, m4 / m2 ** 2)


def _total(parts: list[Stat]) -> Stat:
    """The gradient of a tensor read by several ops: uncorrelated paths add in mean square (a single path keeps its mean absolute
    value, several are read as Gaussian)."""
    if not parts:
        return Stat(0.0)
    if len(parts) == 1:
        return parts[0]
    return gaussian(sum(p.rms ** 2 for p in parts))


def _input_stat(t, ctx) -> Stat:
    """A graph input's statistics: its encoding's moments (`torch_ops.ENCODINGS`); a one-hot input has one entry of size 1
    per position (mean absolute value 1 over that entry)."""
    from .torch_ops import ENCODINGS
    rms, rho = ENCODINGS[t.encoding].moments(ctx.numel(t.dims), None)
    return Stat(rms, rho, rms, 1.0)
