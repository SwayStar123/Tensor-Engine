"""A depth read's pseudo-query sign step against the derivation's bracket on its P_eff, executed on a traced AttnRes
stack (`tests/depth_read_coherence.py`: the shipped `depth_read`, autograd, `Traced.param_groups` and
`EngineOptimizer` at the sign limit).

The engine derives 1 <= P_eff <= U (S - 1) for the tensor behind the read's normaliser (`finite_width.counted`), with
meeting fan-ins pi P_eff / 2 - 1 (`finite_width.report`). Measured per width N: 1/P_meas = (A^2 / own - 1) /
((2/pi)(N - 1)), the own term the same action of data-independent sign steps. Asserted: the bound at every width and
the coherent term at every width the derivation puts after the meeting, on a model holding the flat premises and on
a control breaking them; on the clean model the population count (the intercept of 1/P_meas on 1/N: the keys' own
coordinate lowers P_eff by O(1/N) relative, its coefficient not derived) is U (S - 1) within its band (about 12% of
the count: it tells U (S - 1) from U S, a third above, not from U (S - 1) +- 1), the control's is below it. Outside
the law's premise (the cotangent's direction not isotropic given the action: a masked loss, or one use hit far more
often than another at equal variances) the count exceeds the upper end, executed. The intercept's null is calibrated
on exact premises (`null_ratio`, disjoint seed blocks) and shown able to fire. Bands: Student t over seeds at LEVEL,
Bonferroni over CHECKS; nothing is fitted."""
from functools import cache

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, finite_width
from tensor_engine.primitives.depth_read import most_sources
from tests import depth_read_coherence as D

pytestmark = [pytest.mark.slow, pytest.mark.torch_threads(2)]

SEEDS = range(40)
RATIOS = (1, 2, 4, 8, 16, 32)       # to the base width
WIDTHS = tuple(D.BASE_WIDTH * r for r in RATIOS)
CHECKS = 6                          # the Bonferroni factor: the widths, the most comparisons a test makes
NULL_BLOCKS = 5                     # disjoint seed blocks the null's band is calibrated on


@cache
def _parts(flavour):
    return D.derived(flavour)


@cache
def _predicted(flavour):
    """The final read's `finite_width.Read`, its uses per step U and sources S, and the derived sides by width."""
    _, d, _ = _parts(flavour)
    counted = finite_width.counted(d)
    (read,) = [r for r in finite_width.report(d, ADAM, counted, "width", RATIOS, damping=0.0) if r.param == "query"]
    (op,) = [o for o in d.graph.ops if o.output.name == read.tensor]
    uses, sources = d.graph.base_uses[read.tensor], most_sources(op, d.graph, {})
    return read, uses, sources, {w.fan_in: w.side for w in read.widths}


def _inverse_high(flavour) -> float:
    read = _predicted(flavour)[0]
    return read.law.ends[1].positions.inverse


@cache
def _ratios(flavour):
    return {n: D.first_steps(flavour, _parts(flavour), n, (WIDTHS[0], WIDTHS[-1]), SEEDS) for n in WIDTHS}


@cache
def _null(shared_mean=False, weak=None, active=None, block=0, shape=None):
    """The null's A^2 / own per width and seed, at the clean model's uses and sources (``shape``: another's)."""
    uses, sources = shape or _predicted(D.CLEAN)[1:3]
    seeds = [block * len(SEEDS) + s for s in SEEDS]
    return {n: np.array([D.null_ratio(n, s, uses, sources, shared_mean, weak, active) for s in seeds])
            for n in WIDTHS}


def _curve(ratios) -> D.Curve:
    return D.Curve({n: D.inverse_positions(r, n) for n, r in ratios.items()})


def _after(flavour) -> list[int]:
    return [int(n) for n, side in _predicted(flavour)[3].items() if side == finite_width.AFTER]


def _minimum() -> int:
    """The intercept's fit starts at the first width the derivation puts after the clean model's meeting."""
    return min(_after(D.CLEAN))


def _count_us(flavour) -> float:
    """The known-wrong count: uses x sources."""
    _, uses, sources, _ = _predicted(flavour)
    return uses * sources


def _report(record_property, flavour, ratios):
    name = flavour.name
    read, _, _, sides = _predicted(flavour)
    low, high = (end.meeting for end in read.law.ends)
    found = D.meeting(ratios)
    record_property(f"{name} measured meeting", found)
    print(f"{name}: derived meeting {low:.4g} to {high:.4g}, measured {found}")
    for n in WIDTHS:
        m, se = _curve(ratios).mean(n)
        print(f"  N={n:4d} side={sides.get(n)} A2/own={ratios[n].mean():.3f} "
              f"1/P_meas={m:.5f} +- {se:.5f} (P_meas {1 / m:.2f})")


def test_the_derivation_brackets_p_eff_by_the_executed_uses_and_sources():
    """The derived ends are 1 and U (S - 1) at the uses and sources the executed final read mixes (its stack's)."""
    read, uses, sources, _ = _predicted(D.CLEAN)
    stack = D.Net(D.BASE_WIDTH, D.DEPTH, D.CLEAN).stack(D.draw_ids(D.CLEAN, torch.Generator().manual_seed(0)))
    assert (uses, sources) == (stack.shape[0] * stack.shape[1], stack.shape[2])
    low, high = read.law.ends
    assert (low.positions.inverse, high.positions.inverse) == (1.0, 1 / (uses * (sources - 1)))
    assert "its own row undetermined" in str(read)
    assert _after(D.CLEAN), "the derivation puts no measured width after its meeting: the coherent check is vacuous"


@pytest.mark.parametrize("flavour", [D.CLEAN, D.CONTROL], ids=lambda f: f.name)
def test_the_bound_and_the_after_verdicts_hold_executed(flavour, record_property):
    ratios = _ratios(flavour)
    _report(record_property, flavour, ratios)
    assert not D.above_upper_end(_curve(ratios), _inverse_high(flavour), CHECKS)
    assert not D.coherence_missing(ratios, _after(flavour), CHECKS)


def test_the_clean_models_population_count_is_the_bound_and_not_uses_times_sources(record_property):
    curve = _curve(_ratios(D.CLEAN))
    high = _inverse_high(D.CLEAN)
    value, se, df = D.intercept(curve, _minimum())
    record_property("clean intercept", (value, se, high, 1 / _count_us(D.CLEAN)))
    print(f"clean intercept {value:.5f} +- {se:.5f} (df {df}), band {D.two_sided(se, df, CHECKS):.5f}; "
          f"derived 1/P_hi {high:.5f}; 1/(U S) {1 / _count_us(D.CLEAN):.5f}")
    assert not D.rejects_hypothesis(curve, high, _minimum(), CHECKS)
    assert D.rejects_hypothesis(curve, 1 / _count_us(D.CLEAN), _minimum(), CHECKS)


def test_the_controls_population_count_is_below_the_bound(record_property):
    curve = _curve(_ratios(D.CONTROL))
    value, se, df = D.intercept(curve, _minimum())
    record_property("control intercept", (value, se, _inverse_high(D.CONTROL)))
    print(f"control intercept {value:.5f} +- {se:.5f} (df {df}), one-sided band {D.one_sided(se, df, CHECKS):.5f}; "
          f"derived 1/P_hi {_inverse_high(D.CONTROL):.5f}")
    assert D.population_below(curve, _inverse_high(D.CONTROL), _minimum(), CHECKS)


def test_the_estimator_passes_its_null_and_fires_off_it():
    """Exact premises, on each of NULL_BLOCKS disjoint seed blocks (two comparisons each: the Bonferroni factor): the
    intercept sits at 1/P_hi and rejects U S; a shared per-source mean pushes it above."""
    high, checks = _inverse_high(D.CLEAN), 2 * NULL_BLOCKS
    for block in range(NULL_BLOCKS):
        flat = _curve(_null(block=block))
        value, se, df = D.intercept(flat, _minimum())
        print(f"null block {block}: intercept {value:.5f} +- {se:.5f} (df {df}), band "
              f"{D.two_sided(se, df, checks):.5f}; derived 1/P_hi {high:.5f}")
        assert not D.rejects_hypothesis(flat, high, _minimum(), checks)
        assert not D.above_upper_end(flat, high, checks * len(WIDTHS))
        assert D.rejects_hypothesis(flat, 1 / _count_us(D.CLEAN), _minimum(), checks)
    shared = _curve(_null(shared_mean=True))
    assert D.rejects_hypothesis(shared, high, _minimum(), checks)
    assert D.population_below(shared, high, _minimum(), checks)


def test_a_loss_masked_to_a_near_collinear_use_exceeds_the_upper_end():
    """A negative control of `ISOTROPIC_ACTION_COTANGENTS`: every use's cotangent zero but one, whose sources are
    near-collinear. The step aligns with that use alone, the others' action stays incoherent, and the count exceeds
    U (S - 1): the bound's check fires, where on the flat null it is silent."""
    high = _inverse_high(D.CLEAN)
    masked = _curve(_null(weak=0.05, active=-1))
    for n in WIDTHS[-2:]:
        mean, se = masked.mean(n)
        print(f"masked N={n}: 1/P_meas {mean:.5f} +- {se:.5f} against 1/P_hi {high:.5f}")
    assert D.above_upper_end(masked, high, CHECKS)
    assert not D.above_upper_end(_curve(_null()), high, CHECKS)


def test_equal_cotangent_variances_do_not_bound_the_count():
    """The second negative control: two uses of two sources, the read acting weakly at one (near-collinear sources).
    A spherical cotangent falls on the weak use with chance 0.99 and on the strong one with 0.01, each rescaled to
    unit variance (the sign step ignores the scale): both uses' cotangent covariances are the identity, yet the
    cotangent's direction in the action's range is not isotropic given the action, and the count exceeds the engine's
    upper end for that shape. The expectation over which use is hit is the strata's mix, each executed."""
    from tensor_engine.effective_positions import mixture
    uses, sources, chance = 2, 2, 0.99
    high = mixture(uses, sources).bracket[0]
    on_weak, on_strong = (_curve(_null(weak=0.1, active=use, shape=(uses, sources))) for use in (-1, 0))
    mixed = D.Curve({n: chance * on_weak.values[n] + (1 - chance) * on_strong.values[n] for n in WIDTHS})
    for n in WIDTHS[-2:]:
        mean, se = mixed.mean(n)
        print(f"0.99 / 0.01 N={n}: 1/P_meas {mean:.5f} +- {se:.5f} (P_meas {1 / mean:.1f}) against 1/P_hi {high:.5f}")
    assert D.above_upper_end(mixed, high, CHECKS)
    assert not D.above_upper_end(_curve(_null(weak=0.1, shape=(uses, sources))), high, CHECKS)


def test_each_check_fires_on_its_planted_fault_and_is_silent_on_the_clean_case():
    ratios = _ratios(D.CLEAN)
    curve = _curve(ratios)
    high, uses = _inverse_high(D.CLEAN), _predicted(D.CLEAN)[1]
    # a bound that is the use count alone (P <= U < U (S - 1)) is exceeded by the measured P_meas
    assert D.above_upper_end(curve, 1 / uses, CHECKS)
    assert not D.above_upper_end(curve, high, CHECKS)
    # a model with no coherence (A^2 = own) after the meeting
    flat = {n: np.random.default_rng(n).normal(1.0, 0.1, len(SEEDS)) for n in WIDTHS}
    assert D.coherence_missing(flat, _after(D.CLEAN), CHECKS)
    assert not D.coherence_missing(ratios, _after(D.CLEAN), CHECKS)
    # the count U S is not the population count; the bound's is
    assert D.rejects_hypothesis(curve, 1 / _count_us(D.CLEAN), _minimum(), CHECKS)
    assert not D.rejects_hypothesis(curve, high, _minimum(), CHECKS)
    # a model whose count is below the bound (the control) fires; the clean one does not
    assert D.population_below(_curve(_ratios(D.CONTROL)), high, _minimum(), CHECKS)
    assert not D.population_below(curve, high, _minimum(), CHECKS)
