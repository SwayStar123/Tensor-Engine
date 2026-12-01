"""Fixed-memory Muon's measured optimal lr along B and D against the engine's exponent (experiments/fuzz harness)."""
import pytest

from experiments.fuzz import optim, optimum, quadratic
from experiments.fuzz.quadratic import Condition, Quadratic
from tensor_engine import MUON, Chain, Mono
from tensor_engine.calculus import MemoryClass, Orthogonal
from tensor_engine.sde import FILTERED_DOMINANCE, FIXED_MEAN_DRIFT

pytestmark = pytest.mark.usefixtures("one_thread")

K0 = optimum.FUZZ_STEPS
HALF = Chain(Orthogonal(momentum=0.5), "muon_half")      # its filter lifts A/sigma by |S1| / sqrt(S2) = 1.3
WEAK, DRIFT = Quadratic(ratio=0.1), Quadratic(ratio=30)  # per-step A/sigma at the base: far below / far above 1 / 1.3
SMALL_OFFSET = "1/5"       # the smallest offset the detector flags on all three seed sets (found with the power ladder)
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
