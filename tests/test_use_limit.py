"""`use_limit` against Monte Carlo of the shipped transforms executed on `step_constants.gradient_ensemble`'s Gaussian
ensemble (G = Delta X^T, the uses coloured by their covariance, `use_matrix`), its closed forms and its refusals.
Exact formulas must sit within a t-quantile band of the Monte Carlo standard error. A limit of stated order O(1/m + 1/n)
(or O(K / min(m, n))) is held to a convergence statement at sizes s, 2s, 4s of fixed aspect, with no fitted constant: its
gap at s is resolved by the draws, and the gap at 4s is at most half of that plus the draws' noise
(`test_spectral_law.convergence_excess`). Each formula also has a planted fault (a wrong covariance or a wrong map)
shown to fail its check."""
import functools
import math
from dataclasses import dataclass

import numpy as np
import pytest
import torch
from scipy import stats

from tensor_engine import use_limit
from tensor_engine.calculus import Elementwise, Orthogonal, SecondMoment
from tensor_engine.errors import FirstStepRefused
from tensor_engine.step_constants import GradientLaw, Stat, block_rank_one_step, chi_mean, dense_columns
from tensor_engine.update_norms import Balanced, PostSecondMoment
from tensor_engine.use_kernels import Block, Uses, equicorrelated
from tests.test_spectral_law import convergence_excess, resolved

BETAS = (0.9, 0.999)
POST_BETA = 0.95
SINGLE = Uses(np.ones((1, 1)), 0.0)
# batch 2 of 4 positions: within / across correlations 0.3 / 0.1 for the signals, 0.4 / 0.2 for the inputs
USES = {"correlated": (Uses(equicorrelated(4, 0.3), 0.1), Uses(equicorrelated(4, 0.4), 0.2), 2),
        "flat": (SINGLE, SINGLE, 8),
        # independent uses of unequal strengths (2 sequences of 4 positions), and inputs sharing a part across 8
        "unequal": (Uses(np.diag([0.4, 0.8, 1.2, 1.6]), 0.0), Uses(np.diag([1.5, 0.5, 1.3, 0.7]), 0.0), 2),
        "shared": (SINGLE, Uses(np.ones((1, 1)), 0.5), 8)}
INNERS = {"polar": Orthogonal(orthogonaliser="exact_polar"), "newton_schulz": Orthogonal()}
NEWTON_SCHULZ = INNERS["newton_schulz"].orthogonaliser.rules.singular_value_map
TRANSFORMS = {"rows": Elementwise(moment="rows"), "columns": Elementwise(moment="columns"), "entry": Elementwise(),
              "factored": Elementwise(power=2, moment="factored"), "balanced": Balanced(),
              "balanced_3": Balanced(tau=0.0, iterations=3), "balanced_untruncated": Balanced(tau=0.0),
              **{f"{name}_{b}": PostSecondMoment(inner, SecondMoment(b), beta=POST_BETA)
                 for name, inner in INNERS.items() for b in ("entry", "rows", "columns")}}
# a row normaliser of a matrix stored (in, out): it executes column blocks
TRANSFORMS["polar_rows_stored_transposed"] = TRANSFORMS["polar_rows"].transposed()
BAND = stats.norm.ppf(1 - 1e-4 / 2)        # two-sided 1e-4 per check

def spaces(name: str, identity_inputs: bool = False):
    """`use_kernels.Block`'s invariant subspaces of the named uses: E with multiplicity B - 1, E + B F once
    (``identity_inputs``: the planted fault C_x = I)."""
    signals, inputs, batch = USES[name]
    if identity_inputs:
        inputs = Uses(np.eye(inputs.seq), 0.0)
    e_d, f_d = signals.within - signals.across_matrix, signals.across_matrix
    e_x, f_x = inputs.within - inputs.across_matrix, inputs.across_matrix
    out = [(1, e_d + batch * f_d, e_x + batch * f_x)]
    return out + [(batch - 1, e_d, e_x)] if batch > 1 else out


def profile(n: int, shaped: bool) -> np.ndarray:
    """Flat variances, or a profile with a zero entry and a spread (mean 1)."""
    if not shaped:
        return np.ones(n)
    v = np.linspace(0.2, 1.8, n)
    v[0] = 0.0
    return v / v.mean()


@dataclass(frozen=True)
class Estimate:
    mean: float
    se: float

    def gap(self, value: float) -> float:
        return abs(value - self.mean)


def use_matrix(u: Uses, batch: int) -> np.ndarray:
    """The K x K matrix of a use structure (sequence-major uses): within-sequence blocks ``within``, ``across`` elsewhere."""
    b = Block.of(u, batch)
    return np.kron(np.eye(batch), b.e) + np.kron(np.ones((batch, batch)), b.f)


ATOM = "atom"       # 0 w.p. 2/3, +-sqrt(3) w.p. 1/6 each: unit variance, kurtosis 3, not Gaussian
ENTRIES = {use_limit.GAUSSIAN: lambda rng, shape: rng.standard_normal(shape),
           use_limit.CONSTANT: lambda rng, shape: rng.choice([-1.0, 1.0], size=shape),
           ATOM: lambda rng, shape: rng.choice([0.0, math.sqrt(3), -math.sqrt(3)], size=shape, p=[2 / 3, 1 / 6, 1 / 6])}


def draw(uses: Uses, batch: int, rows: int, rng, variances, law: str = use_limit.GAUSSIAN) -> np.ndarray:
    """A (rows x K) matrix of unit-variance `ENTRIES` whose K uses have the covariance `use_matrix` (sequence-major),
    row i scaled by variances_i^(1/2); entries that are not Gaussian on independent uses only (a colouring would mix
    them)."""
    covariance = use_matrix(uses, batch)
    w, v = np.linalg.eigh(covariance)
    assert law == use_limit.GAUSSIAN or np.array_equal(covariance, np.diag(np.diagonal(covariance)))
    colour = v * np.sqrt(np.clip(w, 0.0, None)) if law == use_limit.GAUSSIAN else np.sqrt(covariance)
    return np.sqrt(variances)[:, None] * (ENTRIES[law](rng, (rows, colour.shape[0])) @ colour.T)


def zero_denominators(transform, g: np.ndarray) -> np.ndarray:
    """Where ``transform``'s first step is 0 / 0 at eps = 0: where the second moment it divides by vanishes. That
    moment is its numerator's (g; a post-step moment's: its inner's step on g) over an entry, a row or a column of
    the matrix as stored (`SecondMoment.mean`, `PostSecondMoment.stored_block`), or the factored step's row sum times
    column sum; a balance divides by none (it leaves zero rows and columns at zero)."""
    if isinstance(transform, Balanced):
        return np.zeros(g.shape, bool)
    post = isinstance(transform, PostSecondMoment)
    numerator = transform.inner.execute(torch.from_numpy(g), {}, 1, BETAS, 0.0) if post else torch.from_numpy(g)
    block, square = transform.stored_block if post else transform.moment, numerator.square()
    if block is SecondMoment.FACTORED:
        return ((square.sum(1, keepdim=True) * square.sum(0, keepdim=True)) == 0).numpy()
    return np.broadcast_to((block.mean(square) == 0).numpy(), g.shape)


def finite_step(transform, g: np.ndarray, u: np.ndarray) -> np.ndarray:
    """``transform``'s executed step ``u`` on ``g`` with its 0 / 0 entries (`zero_denominators`) read as their
    eps > 0 limit, 0: no entry may be infinite, and none outside them NaN."""
    assert not np.isinf(u).any() and not np.isnan(u[~zero_denominators(transform, g)]).any()
    return np.nan_to_num(u, nan=0.0)


@pytest.mark.parametrize("name", TRANSFORMS)
def test_finite_step_reads_only_the_steps_own_zero_denominators(name):
    """On a matrix with a zero row, a zero column and a zero entry elsewhere, each step's NaNs lie on its own vanished
    moments (a columns step's on the zero column, not the zero row; the sign step's on every zero entry; a balance's
    nowhere) and are read as 0; a NaN planted off them fails, as an infinity does anywhere."""
    transform = TRANSFORMS[name]
    g = np.random.default_rng(0).standard_normal((5, 6))
    g[0], g[:, 0], g[2, 3] = 0.0, 0.0, 0.0
    u = transform.execute(torch.from_numpy(g), {}, 1, BETAS, 0.0).numpy()
    mask = zero_denominators(transform, g)
    assert np.array_equal(np.isnan(u), mask) and not finite_step(transform, g, u)[mask].any()
    for place, bad in ((~mask, np.nan), (~mask, np.inf), (mask, np.inf)):
        if place.any():
            planted = u.copy()
            planted[tuple(np.argwhere(place)[0])] = bad
            with pytest.raises(AssertionError):
                finite_step(transform, g, planted)


@functools.cache
def executed(transform: str, m: int, n: int, uses: str, seeds: int, shaped: bool = False,
             laws: tuple = use_limit.BOTH_GAUSSIAN) -> dict[str, Estimate]:
    """`executed_on` the flat or shaped `profile`s."""
    return executed_on(transform, tuple(profile(m, shaped)), tuple(profile(n, shaped)), uses, seeds, laws)


@functools.cache
def executed_on(transform: str, rows: tuple, cols: tuple, uses: str, seeds: int,
                laws: tuple = use_limit.BOTH_GAUSSIAN) -> dict[str, Estimate]:
    """Monte Carlo of the executed first step on rows' and columns' variances ``rows``, ``cols`` (eps = 0, t = 1,
    `finite_step`), the signals' and the inputs' entries drawn from ``laws`` (`ENTRIES`):
    gain <G, U>, ||U||_F^2 and the action ratio's numerator mean_u ||U x_u||^2 over its denominator ||U||_F^2 mean(x^2)
    (a ratio of means; delta-method standard error)."""
    torch.set_num_threads(2)
    signals, inputs, batch = USES[uses]
    samples = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        delta = draw(signals, batch, len(rows), rng, np.array(rows), laws[0])
        x = draw(inputs, batch, len(cols), rng, np.array(cols), laws[1])
        g = delta @ x.T
        u = finite_step(TRANSFORMS[transform], g,
                        TRANSFORMS[transform].execute(torch.from_numpy(g), {}, 1, BETAS, 0.0).numpy())
        samples.append((np.sum(g * u), np.sum(u * u), np.mean(np.sum((u @ x) ** 2, axis=0)),
                        np.sum(u * u) * np.mean(x * x)))
    a = np.array(samples)
    mean, cov = a.mean(axis=0), np.cov(a.T) / seeds
    ratio = mean[2] / mean[3]
    grad = np.array([1 / mean[3], -ratio / mean[3]])
    return {"gain": Estimate(mean[0], math.sqrt(cov[0, 0])), "size2": Estimate(mean[1], math.sqrt(cov[1, 1])),
            "action": Estimate(ratio, math.sqrt(max(grad @ cov[2:, 2:] @ grad, 0.0)))}     # max: rounding


def ones(m, n):
    return np.ones(m), np.ones(n)


def within(estimate: Estimate, value: float, slack: float = 0.0) -> bool:
    """``value`` within the Monte Carlo band plus ``slack`` (relative to ``value``)."""
    return estimate.gap(value) <= BAND * estimate.se + slack * abs(value) + 1e-12 * abs(value)


def closer(estimate: Estimate, reading: float, rival: float) -> bool:
    return estimate.gap(reading) < estimate.gap(rival)


# ----- exact at every size ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("shaped", [False, True])
@pytest.mark.parametrize("block", ["rows", "columns", "entry"])
def test_normalised_step_is_exact(block, shaped):
    """A row (column) normalised G or sign(G): gain and size exact; the rows and entry action ratios exact."""
    m, n = 24, 40
    mc = executed(block, m, n, "correlated", 800, shaped)
    rows, cols = profile(m, shaped), profile(n, shaped)
    gain, size = use_limit.normalised_step(spaces("correlated"), rows, cols, block)
    assert within(mc["gain"], gain)
    assert within(mc["size2"], size ** 2)
    planted, _ = use_limit.normalised_step(spaces("correlated", identity_inputs=True), rows, cols, block)
    assert not within(mc["gain"], planted)
    if block != "columns":
        action = use_limit.normalised_action(spaces("correlated"), rows, cols, block)
        assert within(mc["action"], action)
        assert not within(mc["action"], use_limit.normalised_action(spaces("correlated", True), rows, cols, block))


def test_rows_action_needs_its_coherent_term():
    """Planted: the rows step's action read as the entry (sign) step's, which weighs the coherent term by 2/pi."""
    mc = executed("rows", 24, 40, "correlated", 800)
    assert not within(mc["action"], use_limit.normalised_action(spaces("correlated"), *ones(24, 40), "entry"))


# ----- width limits ----------------------------------------------------------------------------------------------------

def _series(transform, formula, quantities, uses, sizes, seeds):
    """Per quantity, the formula's values and the draws' (mean, standard error) at each size, in the form of
    `convergence_excess`."""
    series = {q: ([], []) for q in quantities}
    for m, n in sizes:
        mc = executed(transform, m, n, uses, seeds)
        values = formula(m, n)
        for q in quantities:
            series[q][0].append(values[q])
            series[q][1].append((mc[q].mean, mc[q].se))
    return series


def _converges(laws, estimates) -> bool:
    """The limit's gap is resolved at the smallest size and falls at least like 1 / size to the largest (4x)."""
    return resolved(laws, estimates) and convergence_excess(laws, estimates) <= 0.0


def _shrinks(gaps):
    """The relative gap at the last size below the first's by more than the band of their difference."""
    (first, se_first), (last, se_last) = gaps[0], gaps[-1]
    assert abs(first) - abs(last) > BAND * math.hypot(se_first, se_last), gaps


def _factored(m, n, uses="correlated", identity=False):
    gain, size = use_limit.factored_step(spaces(uses, identity), *ones(m, n))
    return {"gain": gain, "size2": size ** 2,
            "action": use_limit.factored_action(spaces(uses, identity), *ones(m, n))}


DOUBLINGS = ((16, 16), (32, 32), (64, 64))


def test_factored_limit():
    """Adafactor's first step: gain, size and action converge as O(1/m + 1/n); planted C_x = I."""
    series = _series("factored", _factored, ("gain", "size2", "action"), "correlated", DOUBLINGS, 4000)
    planted = _series("factored", lambda m, n: _factored(m, n, identity=True), ("gain", "action"), "correlated",
                      DOUBLINGS, 4000)
    for quantity, (laws, estimates) in series.items():
        assert _converges(laws, estimates), quantity
    for quantity, (laws, estimates) in planted.items():
        assert not _converges(laws, estimates), quantity


def test_columns_action_limit():
    """The columns step's action reads two columns' cosine at its limit, O(1/m); planted: the rows step's action."""
    def formula(m, n, block="columns"):
        return {"action": use_limit.normalised_action(spaces("flat"), *ones(m, n), block)}
    laws, estimates = _series("columns", formula, ("action",), "flat", DOUBLINGS, 6000)["action"]
    assert _converges(laws, estimates)
    wrong, _ = _series("columns", lambda m, n: formula(m, n, "rows"), ("action",), "flat", DOUBLINGS, 6000)["action"]
    assert not _converges(wrong, estimates)


def test_balanced_limit():
    """The Sinkhorn balance: size exact (no row dropped), gain converging as O(1/m + 1/n); planted C_x = I."""
    def formula(m, n, identity=False):
        gain, size = use_limit.balanced_step(spaces("correlated", identity), *ones(m, n), 11, Balanced().tau)
        return {"gain": gain, "size2": size ** 2}
    series = _series("balanced", formula, ("gain", "size2"), "correlated", DOUBLINGS, 2000)
    assert _converges(*series["gain"])
    assert all(within(Estimate(*estimate), law) for law, estimate in zip(*series["size2"]))
    planted, _ = _series("balanced", lambda m, n: formula(m, n, True), ("gain",), "correlated", DOUBLINGS,
                         2000)["gain"]
    assert not _converges(planted, series["gain"][1])


MAPPED_SIZES = ((32, 32), (64, 64), (128, 128))


def _post_moment(inner, block, mapped=True):
    """The formulas of an orthogonaliser's step over its block's first second moment, as functions of (m, n)."""
    scale = 1 / math.sqrt(1 - POST_BETA)
    chosen = INNERS[inner].orthogonaliser.rules.singular_value_map if mapped else None

    def formula(m, n):
        gain, size = use_limit.normalised_step(spaces("correlated"), *ones(m, n), block, chosen)
        return {"gain": scale * gain, "size2": (scale * size) ** 2,
                "action": use_limit.normalised_action(spaces("correlated"), *ones(m, n), block, chosen)}
    return formula


@pytest.mark.parametrize("block", ["entry", "rows", "columns"])
def test_post_moment_limit_over_the_polar_factor(block):
    """The polar factor's step over its block's first second moment, Psi deterministic at fixed K = 8 uses: size
    exact, gain and action converging as O(K / min(m, n)) (K / min = 1/4 at the smallest size). Planted: the map
    dropped (Q read as G)."""
    series = _series(f"polar_{block}", _post_moment("polar", block), ("gain", "size2", "action"), "correlated",
                     MAPPED_SIZES, 3000)
    assert all(within(Estimate(*estimate), law) for law, estimate in zip(*series["size2"]))
    for quantity in ("gain", "action"):
        assert _converges(*series[quantity]), quantity
    planted, _ = _series(f"polar_{block}", _post_moment("polar", block, mapped=False), ("gain",), "correlated",
                         MAPPED_SIZES, 3000)["gain"]
    assert not _converges(planted, series["gain"][1])


@pytest.mark.parametrize("block", ["entry", "rows", "columns"])
def test_post_moment_limit_over_the_quintic(block):
    """Muon's quintic over the same step. Size exact; the gain and action readings are limits whose gap is not
    asserted to converge: the quintic oscillates on the singular values' finite-size spread, so its relative gain gap
    falls 4.4% -> 2.1% -> 1.9% over (32, 64, 128) and stays 1.7% at (256, 256) (measured: 8 uses, 1500 draws), a gap
    that does not halve from 64 to 256. Asserted only: at (128, 128) the reading is closer to the draws than the map
    dropped (Q read as G). Planted: the check with the two readings swapped."""
    m = n = 128
    mc = executed(f"newton_schulz_{block}", m, n, "correlated", 3000)
    mapped, dropped = _post_moment("newton_schulz", block)(m, n), _post_moment("newton_schulz", block, False)(m, n)
    assert within(mc["size2"], mapped["size2"])
    for quantity in ("gain", "action"):
        assert closer(mc[quantity], mapped[quantity], dropped[quantity]), quantity
        assert not closer(mc[quantity], dropped[quantity], mapped[quantity]), quantity


# ----- what each formula takes of a side's use vectors ------------------------------------------------------------------

CONSTANT_SIGNALS = (use_limit.CONSTANT, use_limit.GAUSSIAN)
CONSTANT_INPUTS = (use_limit.GAUSSIAN, use_limit.CONSTANT)
BOTH_CONSTANT = (use_limit.CONSTANT, use_limit.CONSTANT)


@pytest.mark.parametrize("block, laws", [("rows", CONSTANT_SIGNALS), ("columns", CONSTANT_INPUTS),
                                         ("entry", CONSTANT_SIGNALS), ("entry", CONSTANT_INPUTS)])
def test_a_constant_magnitude_side_is_read_exactly_where_the_other_is_gaussian(block, laws):
    """Rademacher signals with Gaussian inputs on 8 independent uses: a gradient row is exactly Gaussian given its
    signals, of variance 8 per entry, so the row step is E chi_n sqrt(8) per row (columns transposed; an entry step
    either way), against the executed step; also on uses of unequal strengths with shaped rows and columns. Planted:
    the Gaussian reading of that side, E chi_8 / sqrt(8) lower on the flat uses."""
    mc = executed(block, 16, 16, "flat", 4000, laws=laws)
    gain, size = use_limit.normalised_step(spaces("flat"), *ones(16, 16), block, laws=laws)
    assert within(mc["gain"], gain) and within(mc["size2"], size ** 2)
    assert not within(mc["gain"], use_limit.normalised_step(spaces("flat"), *ones(16, 16), block)[0])
    shaped = executed(block, 24, 40, "unequal", 2000, True, laws)
    gain, size = use_limit.normalised_step(spaces("unequal"), profile(24, True), profile(40, True), block, laws=laws)
    assert within(shaped["gain"], gain) and within(shaped["size2"], size ** 2)


@pytest.mark.parametrize("laws", [CONSTANT_SIGNALS, CONSTANT_INPUTS, BOTH_CONSTANT])
def test_factored_and_balanced_limits_read_a_constant_magnitude_side(laws):
    """Adafactor's gain and the Sinkhorn's (tau = 0) converge as O(1/m + 1/n) at a side's fixed form; planted: the
    Gaussian reading of it."""
    flat, iterations = spaces("flat"), Balanced().iterations
    formulas = {"factored": lambda m, n, laws: use_limit.factored_step(flat, *ones(m, n), laws=laws)[0],
                "balanced_untruncated": lambda m, n, laws: use_limit.balanced_step(flat, *ones(m, n), iterations, 0.0,
                                                                                    laws=laws)[0]}
    for transform, formula in formulas.items():
        estimates = [executed(transform, m, n, "flat", 2000, laws=laws)["gain"] for m, n in DOUBLINGS]
        estimates = [(e.mean, e.se) for e in estimates]
        assert _converges([formula(m, n, laws) for m, n in DOUBLINGS], estimates), transform
        assert not _converges([formula(m, n, use_limit.BOTH_GAUSSIAN) for m, n in DOUBLINGS], estimates), transform


@pytest.mark.parametrize("block, laws", [("rows", CONSTANT_SIGNALS), ("columns", CONSTANT_INPUTS),
                                         ("entry", CONSTANT_SIGNALS), ("entry", CONSTANT_INPUTS)])
def test_post_moment_limit_over_the_polar_factor_reads_a_constant_magnitude_side(block, laws):
    """The polar factor's step over its block's moment on 8 flat uses with one side Rademacher: the gain converges
    as O(K / min(m, n)) at that side's fixed form; planted: the Gaussian reading of it."""
    polar, scale = INNERS["polar"].orthogonaliser.rules.singular_value_map, 1 / math.sqrt(1 - POST_BETA)
    estimates = [executed(f"polar_{block}", m, n, "flat", 1500, laws=laws)["gain"] for m, n in MAPPED_SIZES]
    estimates = [(e.mean, e.se) for e in estimates]
    for read, converges in ((laws, True), (use_limit.BOTH_GAUSSIAN, False)):
        gains = [scale * use_limit.normalised_step(spaces("flat"), *ones(m, n), block, polar, laws=read)[0]
                 for m, n in MAPPED_SIZES]
        assert _converges(gains, estimates) == converges, read


@pytest.mark.parametrize("block", ["rows", "entry"])
def test_row_and_entry_actions_read_the_signals_form_at_its_law(block):
    """Rademacher signals with Gaussian inputs on uses of unequal strengths, shaped rows and columns: the action
    ratio's exact formula at the signals' fixed form against the executed step; planted: their Gaussian reading."""
    mc = executed(block, 24, 40, "unequal", 2000, True, CONSTANT_SIGNALS)["action"]
    rows, cols = profile(24, True), profile(40, True)
    read = functools.partial(use_limit.normalised_action, spaces("unequal"), rows, cols, block)
    assert within(mc, read(laws=CONSTANT_SIGNALS)) and not within(mc, read())


def _action_series(transform, formula, uses, laws, read):
    """`_converges`'s arguments for ``formula(m, n, read)`` against the executed action on entries drawn from
    ``laws``."""
    estimates = [executed(transform, m, n, uses, 2000, laws=laws)["action"] for m, n in DOUBLINGS]
    return [formula(m, n, read) for m, n in DOUBLINGS], [(e.mean, e.se) for e in estimates]


@pytest.mark.parametrize("transform, laws", [("columns", CONSTANT_INPUTS), ("factored", CONSTANT_INPUTS),
                                             ("factored", BOTH_CONSTANT)])
def test_action_limits_read_a_constant_magnitude_side(transform, laws):
    """The columns step's action (the inputs' forms) and Adafactor's (each side's) converge as O(1/m + 1/n) at a
    constant side's fixed forms; planted: the Gaussian reading."""
    def formula(m, n, read):
        if transform == "factored":
            return use_limit.factored_action(spaces("flat"), *ones(m, n), laws=read)
        return use_limit.normalised_action(spaces("flat"), *ones(m, n), "columns", laws=read)
    assert _converges(*_action_series(transform, formula, "flat", laws, laws))
    assert not _converges(*_action_series(transform, formula, "flat", laws, use_limit.BOTH_GAUSSIAN))


def test_factored_action_reads_the_signals_form_at_its_law():
    """Adafactor's action moves by about 1% between Rademacher and Gaussian signals (Gaussian inputs, uses of unequal
    strengths): from sizes whose finite-size gap is below that, the executed action converges to the reading at the
    signals' fixed form; planted: their Gaussian reading."""
    sizes = ((256, 256), (512, 512), (1024, 1024))
    estimates = [executed("factored", m, n, "unequal", 400, laws=CONSTANT_SIGNALS)["action"] for m, n in sizes]
    estimates = [(e.mean, e.se) for e in estimates]
    for read, converges in ((CONSTANT_SIGNALS, True), (use_limit.BOTH_GAUSSIAN, False)):
        actions = [use_limit.factored_action(spaces("unequal"), *ones(m, n), laws=read) for m, n in sizes]
        assert _converges(actions, estimates) == converges, read


class Unread:
    """Laws whose ``refused`` sides refuse when a formula reads them, as `step_constants.UseLaws` on a contradicted
    side; the others are Gaussian."""

    def __init__(self, *refused: int):
        self.refused = refused

    def __getitem__(self, side: int) -> str:
        if side in self.refused:
            raise FirstStepRefused(f"side {side} read")
        return use_limit.GAUSSIAN


def test_action_formulas_read_only_the_laws_they_declare():
    """Rows and entry actions need Gaussian inputs and read the signals' form; the columns action reads the inputs
    alone; Adafactor's both; one live column, or a row step on one use, none (the ratio is n)."""
    flat, one_use, (p, s) = spaces("flat"), [(1, np.ones((1, 1)), np.ones((1, 1)))], ones(16, 16)
    for block in ("rows", "entry"):
        with pytest.raises(FirstStepRefused, match="only for Gaussian inputs"):
            use_limit.normalised_action(flat, p, s, block, laws=CONSTANT_INPUTS)
        for side in (0, 1):
            with pytest.raises(FirstStepRefused, match=f"side {side} read"):
                use_limit.normalised_action(flat, p, s, block, laws=Unread(side))
    use_limit.normalised_action(flat, p, s, "columns", laws=Unread(0))
    with pytest.raises(FirstStepRefused, match="side 1 read"):
        use_limit.normalised_action(flat, p, s, "columns", laws=Unread(1))
    for side in (0, 1):
        with pytest.raises(FirstStepRefused, match=f"side {side} read"):
            use_limit.factored_action(flat, p, s, laws=Unread(side))
    one_column = np.eye(16)[0]
    for block in use_limit.BLOCKS:
        assert use_limit.normalised_action(flat, p, one_column, block, laws=Unread(0, 1)) == 16
    assert use_limit.normalised_action(one_use, p, s, "rows", laws=Unread(0, 1)) == 16
    for uses in (2, 3, 5):          # inputs identical across uses: rank one, to the eigensolver's rounding
        shared = [(1, np.diag(np.arange(1.0, uses + 1)), np.ones((uses, uses)))]
        assert use_limit.normalised_action(shared, p, s, "rows", laws=Unread(0, 1)) == 16
    with pytest.raises(FirstStepRefused, match="side 1 read"):
        use_limit.normalised_action(one_use, p, s, "columns", laws=Unread(0, 1))


def test_the_columns_action_does_not_read_the_signals_law():
    """Signals of the kurtosis-3 atom law (`ATOM`) with Gaussian inputs on uses of unequal strengths: the executed
    columns action still converges to the formula, which leaves the signals unjudged, while the executed rows
    action leaves its exact Gaussian formula (it reads the signals' form, and refuses them once declared)."""
    def formula(m, n, block):
        return use_limit.normalised_action(spaces("unequal"), *ones(m, n), block)
    laws = (ATOM, use_limit.GAUSSIAN)
    assert _converges(*_action_series("columns", formula, "unequal", laws, "columns"))
    assert within(executed("rows", 64, 64, "unequal", 3000)["action"], formula(64, 64, "rows"))
    assert not within(executed("rows", 64, 64, "unequal", 3000, laws=laws)["action"], formula(64, 64, "rows"))


LARGE = ((64, 64), (128, 128), (256, 256))


@pytest.mark.parametrize("laws, sizes, seeds", [(CONSTANT_SIGNALS, LARGE, 400), (CONSTANT_INPUTS, LARGE, 400),
                                                (BOTH_CONSTANT, DOUBLINGS, 2000)])
def test_factored_size_reads_each_sides_law_on_unequal_uses(laws, sizes, seeds):
    """Adafactor's ||U||_F^2 / (m n) -> tr Sum sigma^2 e f, e over the signals' law and f over the inputs': 1 where a
    side has constant magnitude, 1.0095 for two Gaussian sides on these uses. The executed size converges to the
    reading at the sides' laws; planted: the Gaussian reading, from sizes whose gap is below the two limits'
    difference (one constant side: 64 on; two, whose gap falls faster: 16 on)."""
    estimates = [executed("factored", m, n, "unequal", seeds, laws=laws)["size2"] for m, n in sizes]
    estimates = [(e.mean, e.se) for e in estimates]
    for read, converges in ((laws, True), (use_limit.BOTH_GAUSSIAN, False)):
        sizes2 = [use_limit.factored_step(spaces("unequal"), *ones(m, n), laws=read)[1] ** 2 for m, n in sizes]
        assert _converges(sizes2, estimates) == converges, read


def test_a_form_is_over_a_law_its_formula_read():
    """A side a formula does not read has no law (`_premise` gives None): a form over it is an error, never a
    constant-magnitude reading, a zero form's included; and `_premise` takes no None for a side it reads."""
    form, counts = np.array([1.0, 2.0]), np.ones(2)
    for law in (None, "gamma"):
        for weighed in (form, np.zeros(2)):
            with pytest.raises(ValueError, match="a side the formula reads"):
                use_limit._weights(weighed, counts, use_limit.inverse_weights, law)
        with pytest.raises(ValueError, match="a side the formula reads"):
            use_limit._root_mean(form, counts, law)
    assert use_limit._root_mean(form, counts, use_limit.CONSTANT) == pytest.approx(math.sqrt(3.0))
    flat, unread = ((4, ((1.0,),), ((1.0,),)),), (use_limit.GAUSSIAN, None)
    with pytest.raises(ValueError, match="each side read"):
        use_limit._premise(flat, unread, "a row step")
    assert use_limit._premise(flat, unread, "a column step's action", sides=(0,)) == unread


def test_formulas_refuse_the_laws_they_do_not_cover():
    """A row step needs Gaussian inputs (its rows are Gaussian given the signals only then), a column step Gaussian
    signals, an entry step one of them; a Sinkhorn's dropped rows (tau > 0) Gaussian inputs; a constant side
    independent uses. Each is refused by name, and the covered laws read."""
    flat = spaces("flat")
    for block, laws in (("rows", CONSTANT_INPUTS), ("columns", CONSTANT_SIGNALS), ("entry", BOTH_CONSTANT)):
        with pytest.raises(FirstStepRefused, match="only for Gaussian"):
            use_limit.normalised_step(flat, *ones(16, 16), block, laws=laws)
    with pytest.raises(FirstStepRefused, match="only for Gaussian inputs"):
        use_limit.balanced_step(flat, *ones(64, 64), 11, Balanced().tau, laws=CONSTANT_INPUTS)
    use_limit.balanced_step(flat, *ones(64, 64), 11, Balanced().tau, laws=CONSTANT_SIGNALS)
    for read in (lambda s, laws: use_limit.normalised_step(s, *ones(16, 16), "rows", laws=laws),
                 lambda s, laws: use_limit.factored_step(s, *ones(16, 16), laws=laws)):
        for uses in ("correlated", "shared"):
            with pytest.raises(FirstStepRefused, match="on correlated uses"):
                read(spaces(uses), CONSTANT_SIGNALS)
            read(spaces(uses), use_limit.BOTH_GAUSSIAN)
        read(flat, CONSTANT_SIGNALS)
        read(spaces("unequal"), CONSTANT_SIGNALS)


def test_a_constant_side_on_uses_sharing_a_part_is_not_its_constant_form():
    """Why `use_limit._independent` reads both sides' whole use covariances: Rademacher signals with Gaussian inputs
    whose 8 uses (one position each) share a part across sequences. Every invariant subspace is 1 x 1, yet a row's
    d^T C_x d = (8 + (Sum d)^2) / 2 is not fixed: the executed row step lies below the fixed-form reading (the same
    trace on independent uses) and the reading is refused."""
    mc = executed("rows", 64, 64, "shared", 2000, laws=CONSTANT_SIGNALS)
    fixed, _ = use_limit.normalised_step(spaces("flat"), *ones(64, 64), "rows", laws=CONSTANT_SIGNALS)
    assert not within(mc["gain"], fixed) and mc["gain"].mean < fixed
    with pytest.raises(FirstStepRefused, match="on correlated uses"):
        use_limit.normalised_step(spaces("shared"), *ones(64, 64), "rows", laws=CONSTANT_SIGNALS)


def test_an_input_with_a_gaussians_kurtosis_can_break_the_premise():
    """Negative control of `step_constants.GAUSSIAN_USES`: inputs 0 w.p. 2/3 and +-sqrt(3) w.p. 1/6 each have unit
    variance and kurtosis 3, yet on 8 uses a column of G is identically zero w.p. (2/3)^8, so the executed column step's
    ||U||_F^2 is m n (1 - (2/3)^8), not the Gaussian reading's m n, and the executed sign step's action is not the
    Gaussian reading's (E[sign(d . x) x | d] is another vector): the kurtosis cannot establish the premise."""
    m, n = 16, 16
    sample = ENTRIES[ATOM](np.random.default_rng(0), 400_000)
    fourth = np.mean(sample ** 4) / np.mean(sample ** 2) ** 2
    assert abs(fourth - 3.0) <= BAND * np.std(sample ** 4) / math.sqrt(sample.size)
    mc = executed("columns", m, n, "flat", 4000, laws=(use_limit.GAUSSIAN, ATOM))
    _, size = use_limit.normalised_step(spaces("flat"), *ones(m, n), "columns")
    assert within(mc["size2"], m * n * (1 - (2 / 3) ** 8))
    assert not within(mc["size2"], size ** 2)
    entry = use_limit.normalised_action(spaces("flat"), *ones(m, n), "entry")
    assert within(executed("entry", m, n, "flat", 4000)["action"], entry)
    assert not within(executed("entry", m, n, "flat", 4000, laws=(use_limit.GAUSSIAN, ATOM))["action"], entry)


# ----- one live row or column, and unconcentrated rows or columns -------------------------------------------------------

def _one_live(n: int) -> tuple[float, ...]:
    v = np.zeros(n)
    v[3] = 2.0
    return tuple(v)


def test_one_live_row_is_the_sign_step():
    """The reviewer's counterexample: 8 flat uses, one live row, flat columns. Adafactor's U_1j = g_1j sqrt(R_1) /
    sqrt(R_1 g_1j^2) = sign(g_1j), and a Sinkhorn of three or more normalisations balances one live row (or column)
    to sign(G) (n / n')^(1/2) (here at the default tau, which keeps a lone row, and at tau = 0 with three); a spectral
    map of a rank-one G is a multiple of it, so a post-step moment's block step is G's: exact, so gain, size and
    Adafactor's action sit within the draws' band (a post-step moment's gain only: at eps = 0 it normalises the
    rounding residue the executed polar factor leaves in G's zero rows to unit rows, which carry no gain). Planted: the width limit as if every row were live, E chi_8 /
    (sqrt(8) sqrt(2/pi)) = 1.21 times the sign step's gain."""
    m, n, flat = 16, 24, spaces("flat")
    one_row, one_col, all_rows, all_cols = _one_live(m), _one_live(n), tuple(np.ones(m)), tuple(np.ones(n))
    limit = math.sqrt(2.0) * n * chi_mean(8) ** 2 / math.sqrt(8)
    cases = {"factored": (one_row, all_cols, use_limit.factored_step(flat, one_row, all_cols)),
             "balanced": (one_row, all_cols, use_limit.balanced_step(flat, one_row, all_cols, 11, Balanced().tau)),
             "balanced_3": (all_rows, one_col, use_limit.balanced_step(flat, all_rows, one_col, 3, 0.0))}
    post = 1 / math.sqrt(1 - POST_BETA)
    for name, block in (("polar_rows", "rows"), ("newton_schulz_columns", "columns"), ("newton_schulz_entry", "entry")):
        singular_map = INNERS[name.rsplit("_", 1)[0]].orthogonaliser.rules.singular_value_map
        gain, size = use_limit.normalised_step(flat, one_row, all_cols, block, singular_map)
        cases[name] = (one_row, all_cols, (post * gain, None))
    for transform, (rows, cols, (gain, size)) in cases.items():
        mc = executed_on(transform, rows, cols, "flat", 3000)
        assert within(mc["gain"], gain), transform
        assert size is None or within(mc["size2"], size ** 2), transform
    mc = executed_on("factored", one_row, all_cols, "flat", 3000)
    assert within(mc["action"], use_limit.factored_action(flat, one_row, all_cols))
    assert not within(mc["gain"], limit)
    assert limit / use_limit.factored_step(flat, one_row, all_cols)[0] == pytest.approx(
        chi_mean(8) / (math.sqrt(8) * math.sqrt(2 / math.pi)))


def test_unconcentrated_limits_are_refused():
    """A second moment summed over rows, which a width limit reads as deterministic, has relative variance 2 / m_eff
    given the other side (m_eff = (Sum p)^2 / Sum p^2): every limit over the rows is refused at m_eff <= 2, as on two
    equal live rows (the spectral steps refuse those by rank first) or one dominant row among sixteen (m_eff 1.32),
    and reads on sixteen equal rows. The columns alike for the limits over them (the columns step's action and a
    lookup's spectral rows read the rows' only)."""
    flat, two, dominant = spaces("flat"), np.r_[1.0, 1.0, np.zeros(14)], np.r_[100.0, np.ones(15)]
    spectral = (lambda p, s: use_limit.normalised_step(flat, p, s, "rows", NEWTON_SCHULZ),
                lambda p, s: use_limit.normalised_action(flat, p, s, "entry", NEWTON_SCHULZ))
    over_both = (lambda p, s: use_limit.factored_step(flat, p, s),
                 lambda p, s: use_limit.factored_action(flat, p, s),
                 lambda p, s: use_limit.balanced_step(flat, p, s, 11, 0.0)) + spectral
    lookup = (lambda p, s: use_limit.normalised_step(None, p, s, "rows", NEWTON_SCHULZ),)
    over_rows = (lambda p, s: use_limit.normalised_action(flat, p, s, "columns"),) + lookup
    for reads, transposes in ((over_both, (False, True)), (over_rows, (False,))):
        for read in reads:
            for transpose in transposes:
                def call(p, read=read, transpose=transpose):
                    return read(np.ones(16), p) if transpose else read(p, np.ones(16))
                effective = "n_eff" if transpose else "m_eff"
                with pytest.raises(FirstStepRefused, match=f"{effective} = 1.32 <= 2"):
                    call(dominant)
                with pytest.raises(FirstStepRefused, match="exceeds min" if read in spectral + lookup else
                                   f"{effective} = 2 <= 2"):
                    call(two)
                call(np.ones(16))


# ----- closed forms ----------------------------------------------------------------------------------------------------

def _one_use_law(m, n):
    x = Stat(1.0)
    return GradientLaw(m, dense_columns(n, 1, x), 1.0, Stat(1.0), 1.0, True, x)


def test_one_use_matches_the_rank_one_closed_forms():
    """K = 1: the rows and columns steps are `block_rank_one_step`; factored, balanced and sign(G) are the sign step;
    a post-moment's entry block is `PostSecondMoment.first_step`'s, its row block that rank-one form with the row's
    root mean square sqrt(n) (a Jensen upper bound) replaced by E chi_n."""
    m, n, one = 16, 24, [(1, [[1.0]], [[1.0]])]
    law = _one_use_law(m, n)
    for block, rows in (("rows", True), ("columns", False)):
        expected = block_rank_one_step(law, rows)
        assert use_limit.normalised_step(one, *ones(m, n), block) == pytest.approx((expected.gain, expected.fro))
    sign = (law.grad_l1(), math.sqrt(m * n))
    assert use_limit.normalised_step(one, *ones(m, n), "entry") == pytest.approx(sign)
    assert use_limit.factored_step(one, *ones(m, n)) == pytest.approx(sign)
    assert use_limit.balanced_step(one, *ones(m, n), 11, 0.0) == pytest.approx(sign)
    assert use_limit.factored_action(one, *ones(m, n)) == pytest.approx(1 + (n - 1) * 2 / math.pi)
    scale = 1 / math.sqrt(1 - POST_BETA)
    for block, ratio in (("entry", 1.0), ("rows", chi_mean(n) / math.sqrt(n))):
        expected = PostSecondMoment(Orthogonal(), SecondMoment(block), beta=POST_BETA).first_step(law, BETAS)
        gain, size = use_limit.normalised_step(one, *ones(m, n), block, NEWTON_SCHULZ)
        assert (scale * gain, scale * size) == pytest.approx((ratio * expected.gain, expected.fro))


@pytest.mark.parametrize("k", [2, 64, 4096])
def test_uncorrelated_uses_closed_forms(k):
    """K uncorrelated uses: rows gain m sqrt(n) E chi_n E chi_K with action 1 + (n - 1) / K; factored and balanced
    gains m n (E chi_K)^2 / sqrt(K) (-> m n sqrt(K), G / sqrt(K)); a spectral map's sign step is sign(G)."""
    m, n, uses = 32, 48, [(k, [[1.0]], [[1.0]])]
    assert use_limit.normalised_step(uses, *ones(m, n), "rows")[0] == pytest.approx(m * math.sqrt(n) * chi_mean(n)
                                                                                     * chi_mean(k))
    assert use_limit.normalised_action(uses, *ones(m, n), "rows") == pytest.approx(1 + (n - 1) / k)
    closed = m * n * chi_mean(k) ** 2 / math.sqrt(k)
    assert use_limit.factored_step(uses, *ones(m, n)) == pytest.approx((closed, math.sqrt(m * n)))
    assert use_limit.balanced_step(uses, *ones(m, n), 11, 0.0)[0] == pytest.approx(closed)
    if k <= min(m, n):
        assert (use_limit.normalised_step(uses, *ones(m, n), "entry", NEWTON_SCHULZ)
                == pytest.approx(use_limit.normalised_step(uses, *ones(m, n), "entry")))


def test_independent_entries():
    """Independent entries G_ij = (p_i s_j)^(1/2) z_ij (a lookup's columns), profiled with a zero row and column, at
    sizes s, 2s, 4s: the rows step exact; factored and balanced converging as O(1/m + 1/n). Planted: the flat profile."""
    torch.set_num_threads(2)
    seeds, sizes = 3000, ((16, 24), (32, 48), (64, 96))
    formulas = {"rows": lambda p, s: use_limit.normalised_step(None, p, s, "rows")[0],
                "factored": lambda p, s: use_limit.factored_step(None, p, s)[0],
                "balanced": lambda p, s: use_limit.balanced_step(None, p, s, 11, Balanced().tau)[0]}
    laws = {name: [] for name in formulas}
    flat_laws = {name: [] for name in formulas}
    draws = {name: [] for name in formulas}
    for m, n in sizes:
        rows, cols = profile(m, True), profile(n, True)
        gains = {name: [] for name in formulas}
        for seed in range(seeds):
            g = np.sqrt(np.outer(rows, cols)) * np.random.default_rng(seed).standard_normal((m, n))
            for name, values in gains.items():
                u = TRANSFORMS[name].execute(torch.from_numpy(g), {}, 1, BETAS, 0.0).numpy()
                values.append(np.sum(g * finite_step(TRANSFORMS[name], g, u)))
        for name, formula in formulas.items():
            laws[name].append(formula(rows, cols))
            flat_laws[name].append(formula(np.ones(m), np.ones(n)))
            draws[name].append((float(np.mean(gains[name])), float(np.std(gains[name], ddof=1) / math.sqrt(seeds))))
    assert all(within(Estimate(*estimate), law) for law, estimate in zip(laws["rows"], draws["rows"]))
    assert not any(within(Estimate(*estimate), law) for law, estimate in zip(flat_laws["rows"], draws["rows"]))
    for name in ("factored", "balanced"):
        assert _converges(laws[name], draws[name]), name
        assert not _converges(flat_laws[name], draws[name]), name


def test_a_spectral_map_acts_on_the_live_singular_values():
    """The map reads only the nonzero singular values (a direction G lacks stays zero, as a negative power leaves it),
    and a block normalisation is free of the map's scale: a power map times 3 is the power map, Shampoo's power 0 and
    SOAP's U V^T are the polar factor, and a negative power on uses with a zero direction is finite."""
    from tensor_engine.calculus import Kronecker, Rotated
    degenerate = [(2, np.diag([1.0, 1.0]), np.diag([2.0, 0.0])), (3, [[1.0]], [[1.0]])]
    shampoo = Kronecker("1/8", "1/4", memory_class="fixed").singular_map()            # t -> t^(1/4)
    inverse = Kronecker("1/2", "1/8", memory_class="fixed").singular_map()            # t -> t^(-1/4)
    polar = INNERS["polar"].orthogonaliser.rules.singular_value_map
    for block in ("entry", "rows", "columns"):
        def step(singular_map, block=block):
            return use_limit.normalised_step(degenerate, *ones(32, 48), block, singular_map)
        assert step(lambda t: 3 * shampoo(t)) == pytest.approx(step(shampoo), rel=1e-12)
        for unit in (Kronecker("1/4", "1/4", memory_class="fixed").singular_map(), Rotated().singular_map()):
            assert step(unit) == pytest.approx(step(polar), rel=1e-12)
        assert np.all(np.isfinite(step(inverse))) and step(inverse) != pytest.approx(step(shampoo))


def test_independent_entries_under_a_spectral_map():
    """A lookup's independent columns, 6 live of 32 with unequal variances: under a spectral map Y -> G diag(w) as the
    rows grow, so the column and entry steps are G's and the rows step reads w (`use_limit._mapped_row_mean`), whose
    gap to the executed post-step moment over either inner shrinks beyond its band as the rows grow eightfold; planted:
    the map dropped."""
    torch.set_num_threads(2)
    cols = np.zeros(32)
    cols[:6] = [3.0, 1.0, 1.0, 2.0, 1.0, 5.0]
    scale = 1 / math.sqrt(1 - POST_BETA)
    for inner in INNERS.values():
        singular_map = inner.orthogonaliser.rules.singular_value_map
        for block in ("entry", "columns"):
            assert (use_limit.normalised_step(None, np.ones(32), cols, block, singular_map)
                    == pytest.approx(use_limit.normalised_step(None, np.ones(32), cols, block), rel=1e-12))
        transform = PostSecondMoment(inner, SecondMoment("rows"), beta=POST_BETA)
        gaps = []
        for m in (32, 256):
            gains = []
            for seed in range(400):
                g = np.sqrt(cols) * np.random.default_rng(seed).standard_normal((m, 32))
                u = transform.execute(torch.from_numpy(g), {}, 1, BETAS, 0.0).numpy()
                gains.append(np.sum(g * finite_step(transform, g, u)))
            mc = Estimate(float(np.mean(gains)), float(np.std(gains, ddof=1) / math.sqrt(len(gains))))
            value = scale * use_limit.normalised_step(None, np.ones(m), cols, "rows", singular_map)[0]
            gaps.append(((mc.mean - value) / value, mc.se / value))
            planted = scale * use_limit.normalised_step(None, np.ones(m), cols, "rows")[0]
            assert not within(mc, planted, abs(gaps[-1][0]))
        _shrinks(gaps)


# ----- refusals --------------------------------------------------------------------------------------------------------

def test_refusals():
    with pytest.raises(FirstStepRefused, match="exceeds min"):
        use_limit.normalised_step([(64, [[1.0]], [[1.0]])], *ones(32, 48), "rows", NEWTON_SCHULZ)
    with pytest.raises(FirstStepRefused, match="exceeds min"):
        use_limit.normalised_step(None, *ones(4, 8), "rows", NEWTON_SCHULZ)     # 8 live columns on 4 rows
    with pytest.raises(FirstStepRefused, match="no per-use inputs"):
        use_limit.factored_action(None, *ones(8, 8))
    with pytest.raises(ValueError, match="block"):
        use_limit.normalised_step(None, *ones(8, 8), "diagonal")


def test_balance_refuses_dropped_rows():
    """Fully coherent uses (rank one): a row falls under tau with probability ~ tau, within 1 / 64 but not 1 / 4096."""
    coherent = [(1, [[1.0]], [[1.0]])]
    use_limit.balanced_step(coherent, *ones(64, 64), 11, 1e-3)
    with pytest.raises(FirstStepRefused, match="zeroes up to"):
        use_limit.balanced_step(coherent, *ones(4096, 4096), 11, 1e-3)
    use_limit.balanced_step(spaces("correlated"), *ones(4096, 4096), 11, 1e-3)
