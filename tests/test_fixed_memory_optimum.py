"""Fixed-memory Muon through the shipped optimizer and the engine's rendered rule (experiments/fuzz harness).

Noise-dominated filter: the measured optimal lr's slope against the engine's exponent, planted faults flagged.
Mean-dominated filter (`FIXED_MEAN_DRIFT`): the loss-optimal lr of a normalised step arrives where the mean vanishes,
outside the rule's premise (findings 2026-12-01): its slope is a listed miss (tests/known_misses.py), and the rule's
own claim is tested: at the engine's lr and a base constant an octave below the base run's measured optimum, the
outcome converges along a ladder of doubling step counts, and a planted exponent's does not.
"""
import numpy as np
import pytest

from experiments.fuzz import optim, optimum, quadratic
from experiments.fuzz.quadratic import Condition, Quadratic
from tensor_engine import MUON, Chain, Mono
from tensor_engine.calculus import MemoryClass, Orthogonal
from tensor_engine.sde import FILTERED_DOMINANCE, FIXED_MEAN_DRIFT
from tests.fixed_filter import threshold
from tests.known_misses import listed

pytestmark = pytest.mark.usefixtures("one_thread")

K0 = optimum.FUZZ_STEPS
HALF = Chain(Orthogonal(momentum=0.5), "muon_half")      # its filter lifts A/sigma by |S1| / sqrt(S2) = 1.3
WEAK, DRIFT = Quadratic(ratio=0.1), Quadratic(ratio=30)  # per-step A/sigma at the base: far below / far above 1 / 1.3
LADDER = Quadratic(ratio=300)   # the drift's error O(sigma_f / A_f) grows as sqrt(K) on the family: 300 keeps it small
SMALL_OFFSET = "1/5"       # a chosen sensitivity, not a calibrated null: smallest flagged on all three seed sets (searched)
SEEDS = (pytest.param(0), pytest.param(1, marks=pytest.mark.slow), pytest.param(2, marks=pytest.mark.slow))
PATHS = ("fixed_tokens", "fixed_batch")


@pytest.fixture(scope="module")
def null():
    """Heavy ball in the fixed memory class (the null `optim.case_null` gives fixed-beta Lion): Muon's step there is
    a fixed filter followed by a readout, so the estimator's grid bias and finite run are the same."""
    return optim._class_band(MemoryClass.FIXED)


def rule(chain, quad, kind):
    base = Condition(1, K0)
    return quadratic.render(chain, quad, base, base, quad.training(quadratic.path(kind, base, (1, 2, 4)), base))


def exponent(chain, quad, kind):
    return quadratic.engine_exponent(chain, quad, kind, Condition(1, K0))[0]


@pytest.mark.parametrize("kind", PATHS)
def test_the_engine_puts_each_setup_in_its_regime_with_its_own_exponent(kind):
    weak, drift = (rule(HALF, q, kind).rule.assumes for q in (WEAK, DRIFT))
    assert FILTERED_DOMINANCE in {s.name for s in weak} and FILTERED_DOMINANCE in {s.name for s in drift}
    assert FIXED_MEAN_DRIFT in drift and FIXED_MEAN_DRIFT not in weak
    assert exponent(HALF, WEAK, kind) != exponent(HALF, DRIFT, kind)


@pytest.mark.parametrize("quad, drifts", [(Quadratic(ratio=0.03), False), (Quadratic(ratio=30), True)])
def test_the_default_preset_is_placed_in_a_regime_where_its_filter_is_clear_of_the_crossing(quad, drifts):
    assumed = rule(MUON, quad, "fixed_tokens").rule.assumes
    assert (FIXED_MEAN_DRIFT in assumed) == drifts


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("kind", [pytest.param("fixed_tokens"), pytest.param("fixed_batch", marks=pytest.mark.slow)])
def test_noise_dominated_muon_follows_the_weak_force_exponent_and_planted_faults_are_flagged(null, kind, seed):
    axis = "tokens" if kind == "fixed_batch" else "batch"
    other = exponent(HALF, DRIFT, kind) - exponent(HALF, WEAK, kind)      # the deterministic rule's difference
    assert rule(HALF, WEAK, kind).undetermined is None

    def run(offset=None):
        mutant = None if offset is None else {"lr": Mono.of(**{axis: str(offset)})}
        return optimum.compare(HALF, WEAK, kind, K0, null, mutant=mutant, seed=seed)

    assert run().verdict == "consistent"
    assert run(other).verdict == "mismatch"
    assert run(SMALL_OFFSET).verdict == "mismatch"


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("kind", PATHS)
def test_mean_dominated_muons_optimal_lr_slope_is_a_listed_miss(null, kind, seed):
    """The estimator the noise side passes, on the mean side: beyond its band on the listed paths, on the listed
    side of the engine's exponent, and failing when a listed path's miss closes."""
    assert FIXED_MEAN_DRIFT in rule(HALF, DRIFT, kind).rule.assumes
    misses = listed("fixed memory mean optimum")
    found = optimum.compare(HALF, DRIFT, kind, K0, null, seed=seed)
    assert found.verdict == ("mismatch" if kind in misses else "consistent")
    if kind in misses:
        assert np.sign(found.large.residual) == misses[kind]


RUNGS, LADDER_SEEDS, Z = (1, 2, 4, 8), 64, 5
# Z: a chosen sensitivity, not a calibrated null: standard errors every ordering must clear (two-sided p ~ 6e-7)
LADDER_PATHS = ("fixed_batch", "ray:1:1")
LADDER_OFFSET = "1/160"       # a chosen sensitivity, not a calibrated null: smallest separating on every path and seed
RERUN = 100     # added to a seed set's seed for its independent rerun


def ladder(quad, kind, multiplier, seed, mutant=None):
    """Per rung of the doubling ladder: the engine's rendered rule at the same lr multiplier, then the seed mean and
    standard error of log(final / initial loss), the seed-mean final loss ratio and the rung's rule assumptions."""
    base = Condition(1, K0)
    rungs = quadratic.path(kind, base, RUNGS)
    training = quad.training(rungs, base)
    x, se, final, assumed = [], [], [], []
    for c in rungs:
        rendered = quadratic.render(HALF, quad, c, base, training, mutant)
        loss = quadratic.losses(rendered, quad, c, base, "lr", [multiplier], LADDER_SEEDS, seed)[0]
        x.append(np.log(loss).mean())
        se.append(np.log(loss).std(ddof=1) / np.sqrt(LADDER_SEEDS))
        final.append(loss.mean())
        assumed.append(rendered.rule.assumes)
    return np.array(x), np.array(se), np.array(final), assumed


def successive(x, se):
    return np.abs(np.diff(x)), np.hypot(se[:-1], se[1:])


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("kind", LADDER_PATHS)
def test_mean_dominated_muon_converges_along_a_doubling_ladder_and_planted_faults_do_not(kind, seed):
    base = Condition(1, K0)
    rungs = quadratic.path(kind, base, RUNGS)
    rendered = quadratic.render(HALF, LADDER, base, base, LADDER.training(rungs, base))
    multiplier = optimum.base_optimum(rendered, LADDER, base, "lr", optimum.SEEDS, seed) - 1
    weak_minus_drift = exponent(HALF, WEAK, kind) - exponent(HALF, LADDER, kind)
    assert weak_minus_drift != 0
    weak, drift = (rule(HALF, q, kind).rule.lr for q in (WEAK, LADDER))
    planted = [("tokens", weak_minus_drift), ("tokens", LADDER_OFFSET)]
    if quadratic.ray(kind)[0]:      # batch moves on this path: its weak-minus-drift difference is planted too
        assert weak.get("batch") != drift.get("batch")
        planted.append(("batch", weak.get("batch") - drift.get("batch")))

    x, se, final, assumed = ladder(LADDER, kind, multiplier, seed)
    assert all(FIXED_MEAN_DRIFT in a for a in assumed)
    # the run stays mean-dominated to its end: per-step A/sigma_B at the end is ratio sqrt(B) (D / D_base)^-1/2
    # sqrt(final / initial loss) (spectrum 0), above the filter's threshold
    end = [LADDER.ratio * np.sqrt(c.batch) * (c.tokens / base.tokens) ** -0.5 * np.sqrt(f) for c, f in zip(rungs, final)]
    assert min(end) > threshold(HALF.transform)

    d, d_se = successive(x, se)
    rerun_x, rerun_se, *_ = ladder(LADDER, kind, multiplier, seed + RERUN)
    rerun_d, _ = successive(rerun_x, rerun_se)
    assert (np.abs(x - rerun_x) < Z * np.hypot(se, rerun_se)).all()          # the standard errors are honest
    noise = np.abs(d - rerun_d).max()                                        # rerun-vs-rerun difference of the d_j
    assert d[-1] > noise + Z * d_se[-1]
    assert (d[:-1] - d[1:] > Z * np.hypot(d_se[:-1], d_se[1:])).all(), d

    for axis, offset in planted:
        mutant = {"lr": Mono.of(**{axis: str(offset)})}
        mx, mse, *_ = ladder(LADDER, kind, multiplier, seed, mutant)
        md, md_se = successive(mx, mse)
        gap = md.min() - d.max()
        assert gap > noise + Z * np.hypot(md_se[md.argmin()], d_se[d.argmax()]), (axis, offset, md, d)
