"""`use_limit` against Monte Carlo of the shipped transforms executed on `step_constants.gradient_ensemble`'s Gaussian
ensemble (G = Delta X^T, the uses coloured by their covariance, `use_kernels.dense`), its closed forms and its refusals. Exact formulas must sit
within a t-quantile band of the Monte Carlo standard error; limits within their stated order times a constant (twice
the largest gap measured over the validated shapes) plus that band, and their gap must shrink when the sizes double.
Each formula also has a planted fault (a wrong covariance or a wrong map) shown to fail its check."""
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
from tensor_engine.use_kernels import Uses, dense, equicorrelated

BETAS = (0.9, 0.999)
POST_BETA = 0.95
SINGLE = Uses(np.ones((1, 1)), 0.0)
# batch 2 of 4 positions: within / across correlations 0.3 / 0.1 for the signals, 0.4 / 0.2 for the inputs
USES = {"correlated": (Uses(equicorrelated(4, 0.3), 0.1), Uses(equicorrelated(4, 0.4), 0.2), 2),
        "flat": (SINGLE, SINGLE, 8)}
INNERS = {"polar": Orthogonal(orthogonaliser="exact_polar"), "newton_schulz": Orthogonal()}
NEWTON_SCHULZ = INNERS["newton_schulz"].orthogonaliser.rules.singular_value_map
TRANSFORMS = {"rows": Elementwise(moment="rows"), "columns": Elementwise(moment="columns"), "entry": Elementwise(),
              "factored": Elementwise(power=2, moment="factored"), "balanced": Balanced(),
              **{f"{name}_{b}": PostSecondMoment(inner, SecondMoment(b), beta=POST_BETA)
                 for name, inner in INNERS.items() for b in ("entry", "rows", "columns")}}
BAND = stats.norm.ppf(1 - 1e-4 / 2)        # two-sided 1e-4 per check
# a limit's gap over its order: twice the largest measured over the validated shapes (scratch Monte Carlo, >= 300
# seeds, (m, n, K) from (16, 16, 8) to (512, 512, 8), K up to 256, flat and correlated uses)
FACTORED_CONSTANT = {"gain": 0.5, "size2": 0.7, "action": 2.0}     # measured 0.22, 0.35, 0.96 x (1/m + 1/n)
BALANCED_CONSTANT = 0.6                                             # measured 0.28 x (1/m + 1/n)
COLUMNS_ACTION_CONSTANT = 1.0                                       # measured 0.52 / m
# measured on the polar factor: 0.27, exact, 0.88 x K / min(m, n). Muon's quintic sits inside it at this test's shapes
# (32, 64; measured 0.19 gain, 0.58 action), but oscillates on its singular values' finite-size spread, so its gap
# stays ~0.018 (gain) and ~0.037 (action) at (256, 256, 8), past this order (`use_limit.normalised_step`)
MOMENT_CONSTANT = {"gain": 0.55, "size2": 0.0, "action": 1.8}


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


def draw(uses: Uses, batch: int, rows: int, rng, variances) -> np.ndarray:
    """A (rows x K) Gaussian matrix whose K uses have the covariance `use_kernels.dense` (sequence-major), row i scaled
    by variances_i^(1/2)."""
    w, v = np.linalg.eigh(dense(uses, batch))
    colour = v * np.sqrt(np.clip(w, 0.0, None))
    return np.sqrt(variances)[:, None] * (rng.standard_normal((rows, colour.shape[0])) @ colour.T)


@functools.cache
def executed(transform: str, m: int, n: int, uses: str, seeds: int, shaped: bool = False) -> dict[str, Estimate]:
    """Monte Carlo of the executed first step (eps = 0, t = 1; a 0 / 0 entry in a zero row or column read as its eps > 0
    limit, 0): gain <G, U>,
    ||U||_F^2 and the action ratio's numerator mean_u ||U x_u||^2 over its denominator ||U||_F^2 mean(x^2) (a ratio of
    means; delta-method standard error)."""
    torch.set_num_threads(2)
    signals, inputs, batch = USES[uses]
    rows, cols = profile(m, shaped), profile(n, shaped)
    samples = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        delta, x = draw(signals, batch, m, rng, rows), draw(inputs, batch, n, rng, cols)
        g = delta @ x.T
        u = TRANSFORMS[transform].execute(torch.from_numpy(g), {}, 1, BETAS, 0.0).numpy()
        u = np.where(np.isfinite(u), u, 0.0)        # 0 / 0 in a zero row or column: its eps > 0 limit
        samples.append((np.sum(g * u), np.sum(u * u), np.mean(np.sum((u @ x) ** 2, axis=0)),
                        np.sum(u * u) * np.mean(x * x)))
    a = np.array(samples)
    mean, cov = a.mean(axis=0), np.cov(a.T) / seeds
    ratio = mean[2] / mean[3]
    grad = np.array([1 / mean[3], -ratio / mean[3]])
    return {"gain": Estimate(mean[0], math.sqrt(cov[0, 0])), "size2": Estimate(mean[1], math.sqrt(cov[1, 1])),
            "action": Estimate(ratio, math.sqrt(grad @ cov[2:, 2:] @ grad))}


def ones(m, n):
    return np.ones(m), np.ones(n)


def within(estimate: Estimate, value: float, slack: float = 0.0) -> bool:
    """``value`` within the Monte Carlo band plus ``slack`` (relative to ``value``)."""
    return estimate.gap(value) <= BAND * estimate.se + slack * abs(value) + 1e-12 * abs(value)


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

def _limit(transform, formula, quantities, uses, sizes, seeds, order, constant):
    """Each quantity's gap within ``constant`` x ``order(m, n)`` plus the band at every size; returns the relative gaps
    and their standard errors per quantity (`_shrinks`)."""
    gaps = {q: [] for q in quantities}
    for m, n in sizes:
        mc = executed(transform, m, n, uses, seeds)
        values = formula(m, n)
        for q in quantities:
            assert within(mc[q], values[q], constant[q] * order(m, n)), (q, m, n, values[q], mc[q])
            gaps[q].append(((mc[q].mean - values[q]) / values[q], mc[q].se / abs(values[q])))
    return gaps


def _shrinks(gaps):
    """The relative gap at the last size below the first's by more than the band of their difference."""
    (first, se_first), (last, se_last) = gaps[0], gaps[-1]
    assert abs(first) - abs(last) > BAND * math.hypot(se_first, se_last), gaps


def _factored(m, n, uses="correlated", identity=False):
    gain, size = use_limit.factored_step(spaces(uses, identity), *ones(m, n))
    return {"gain": gain, "size2": size ** 2,
            "action": use_limit.factored_action(spaces(uses, identity), np.ones(n))}


def test_factored_limit():
    """Adafactor's first step: within O(1/m + 1/n), its size and action gaps shrinking with the sizes."""
    gaps = _limit("factored", _factored, ("gain", "size2", "action"), "correlated", ((16, 16), (64, 64)), 1000,
                  lambda m, n: 1 / m + 1 / n, FACTORED_CONSTANT)
    _shrinks(gaps["size2"])
    _shrinks(gaps["action"])
    mc = executed("factored", 64, 64, "correlated", 1000)
    planted = _factored(64, 64, identity=True)
    assert not within(mc["gain"], planted["gain"], FACTORED_CONSTANT["gain"] / 32)
    assert not within(mc["action"], planted["action"], FACTORED_CONSTANT["action"] / 32)


def test_columns_action_limit():
    """The columns step's action reads two columns' cosine at its limit: O(1/m), shrinking with m."""
    def formula(m, n):
        return {"action": use_limit.normalised_action(spaces("flat"), *ones(m, n), "columns")}
    gaps = _limit("columns", formula, ("action",), "flat", ((16, 64), (64, 64)), 1500, lambda m, n: 1 / m,
                  {"action": COLUMNS_ACTION_CONSTANT})
    _shrinks(gaps["action"])
    planted = use_limit.normalised_action(spaces("flat"), *ones(64, 64), "rows")
    assert not within(executed("columns", 64, 64, "flat", 1500)["action"], planted, COLUMNS_ACTION_CONSTANT / 64)


def test_balanced_limit():
    """The Sinkhorn balance: size exact (no row dropped), gain within O(1/m + 1/n)."""
    def formula(m, n, identity=False):
        gain, size = use_limit.balanced_step(spaces("correlated", identity), *ones(m, n), 11, Balanced().tau)
        return {"gain": gain, "size2": size ** 2}
    _limit("balanced", formula, ("gain", "size2"), "correlated", ((32, 32), (64, 64)), 400,
           lambda m, n: 1 / m + 1 / n, {"gain": BALANCED_CONSTANT, "size2": 0.0})
    mc = executed("balanced", 64, 64, "correlated", 400)
    assert not within(mc["gain"], formula(64, 64, True)["gain"], BALANCED_CONSTANT / 32)


@pytest.mark.parametrize("block", ["entry", "rows", "columns"])
@pytest.mark.parametrize("inner", ["polar", "newton_schulz"])
def test_post_moment_limit(inner, block):
    """An orthogonaliser's step over its block's first second moment, Psi deterministic at fixed K: within O(K / min(m,
    n)) at these shapes, the polar factor's gap shrinking as the sizes double (the quintic's need not, past them:
    `MOMENT_CONSTANT`). Planted: the inner's map dropped (Q read as G)."""
    k = 4 * USES["correlated"][2]
    scale = 1 / math.sqrt(1 - POST_BETA)
    singular_map = INNERS[inner].orthogonaliser.rules.singular_value_map

    def formula(m, n, mapped=True):
        chosen = singular_map if mapped else None
        gain, size = use_limit.normalised_step(spaces("correlated"), *ones(m, n), block, chosen)
        return {"gain": scale * gain, "size2": (scale * size) ** 2,
                "action": use_limit.normalised_action(spaces("correlated"), *ones(m, n), block, chosen)}
    def order(m, n):
        return k / min(m, n)
    gaps = _limit(f"{inner}_{block}", formula, ("gain", "size2", "action"), "correlated", ((32, 32), (64, 64)), 400,
                  order, MOMENT_CONSTANT)
    if inner == "polar":
        _shrinks(gaps["gain"])
    mc = executed(f"{inner}_{block}", 64, 64, "correlated", 400)
    assert not within(mc["gain"], formula(64, 64, mapped=False)["gain"], MOMENT_CONSTANT["gain"] * order(64, 64))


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
    assert use_limit.factored_action(one, np.ones(n)) == pytest.approx(1 + (n - 1) * 2 / math.pi)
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
    """Independent entries G_ij = (p_i s_j)^(1/2) z_ij (a lookup's columns), profiled with a zero row and column: the
    rows step exact; factored and balanced within their limits' O(1/m + 1/n)."""
    torch.set_num_threads(2)
    m, n, seeds = 32, 48, 600
    rows, cols = profile(m, True), profile(n, True)
    gains = {name: [] for name in ("rows", "factored", "balanced")}
    for seed in range(seeds):
        g = np.sqrt(np.outer(rows, cols)) * np.random.default_rng(seed).standard_normal((m, n))
        for name, values in gains.items():
            u = TRANSFORMS[name].execute(torch.from_numpy(g), {}, 1, BETAS, 0.0).numpy()
            values.append(np.sum(g * np.where(np.isfinite(u), u, 0.0)))
    mc = {name: Estimate(float(np.mean(v)), float(np.std(v, ddof=1) / math.sqrt(seeds))) for name, v in gains.items()}
    order = 1 / m + 1 / n
    assert within(mc["rows"], use_limit.normalised_step(None, rows, cols, "rows")[0])
    assert within(mc["factored"], use_limit.factored_step(None, rows, cols)[0], FACTORED_CONSTANT["gain"] * order)
    assert within(mc["balanced"], use_limit.balanced_step(None, rows, cols, 11, Balanced().tau)[0],
                  BALANCED_CONSTANT * order)
    assert not within(mc["rows"], use_limit.normalised_step(None, np.ones(m), np.ones(n), "rows")[0])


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
                gains.append(np.sum(g * np.where(np.isfinite(u), u, 0.0)))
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
        use_limit.factored_action(None, np.ones(8))
    with pytest.raises(ValueError, match="block"):
        use_limit.normalised_step(None, *ones(8, 8), "diagonal")


def test_balance_refuses_dropped_rows():
    """Fully coherent uses (rank one): a row falls under tau with probability ~ tau, within 1 / 64 but not 1 / 4096."""
    coherent = [(1, [[1.0]], [[1.0]])]
    use_limit.balanced_step(coherent, *ones(64, 64), 11, 1e-3)
    with pytest.raises(FirstStepRefused, match="zeroes up to"):
        use_limit.balanced_step(coherent, *ones(4096, 4096), 11, 1e-3)
    use_limit.balanced_step(spaces("correlated"), *ones(4096, 4096), 11, 1e-3)
