import json
import math
import numpy as np
import pytest
from experiments.release import coord, seeds
from tensor_engine.bounds import UPPER, Bound
from tensor_engine.validate import Check


RATIOS = (1.0, 2.0, 4.0, 8.0)    # wide ratios, so the decay shows; drop 1: RMS^2 = a + b / r, p = 2
WIDTHS = [round(100 * r) for r in RATIOS]
LAW = np.sqrt(1 + 2 / np.asarray(RATIOS))    # the RMS of RMS^2 = 1 + 2 / r
TIE = {"rate": "1", "atoms": [[], [["1/2", 4.0]], [["1", 4.0]]]}    # a tie's family: 1, √(1 + β / r), 1 + β / r


def _bound(p, trials):
    return 4 * math.sqrt(p * (1 - p) / trials)


def _fit(rms, ratios=RATIOS, drops=(1.0,), mix=None):
    """`coord.law_fit`'s fit of RMS^2 at e = 0 on the per-seed ``rms``, with its decayed fit."""
    fit, decayed = (coord.low_side(e, 2, list(drops), ratios, rms, mix) for e in (0, -coord.DECAY))
    return {**fit, "decayed": decayed}


def _seeds(rng, count, noise, mean=LAW):
    return mean * np.exp(noise * rng.standard_normal((count, len(mean))))


def _powered_rate(rng, spread, n, level, trials, **options):
    """The rate at which the check's margin at ``n`` seeds is within the allowance, for normal slopes of sd ``spread``."""
    slopes = rng.normal(0.0, spread, (trials, n))
    ses = slopes.std(axis=1, ddof=1) / math.sqrt(n)
    checks = [Check("forward", "x", 0.0, m, se, n, **options) for m, se in zip(slopes.mean(axis=1), ses)]
    return float(np.mean([c.margin(level) <= coord.TOLERANCE for c in checks]))


@pytest.mark.parametrize("spread, n, one_sided", [(0.5, 12, False), (0.4, 8, True), (1.0, 40, False)])
def test_margin_power_matches_monte_carlo_of_the_checks_margin(spread, n, one_sided):
    rng = np.random.default_rng(0)
    level, trials = 0.0125, 20000
    options = {"bound": Bound(UPPER, "a derived upper bound")} if one_sided else {}
    p = seeds.margin_power(spread, n, level, one_sided, coord.TOLERANCE)
    assert 0.1 < p < 0.9
    assert abs(_powered_rate(rng, spread, n, level, trials, **options) - p) <= _bound(p, trials)
    check = Check("forward", "x", 0.0, 0.0, spread / math.sqrt(n), n, **options)
    margin = check.margin(level)
    assert check.seeds_needed(math.nextafter(margin, -math.inf), level) == n + 1
    assert check.seeds_needed(margin, level) is None
    assert check.seeds_needed(math.nextafter(margin, math.inf), level) is None


def _selector(noise=0.05, conformance=None, **changes):
    """A selector pilot (`coord.py --selector`) of one engine row at RATIOS: its exact law's fit on the selector's
    seeds (noise ``noise``), a one-sided slope check of spread 0.1."""
    rng = np.random.default_rng(3)
    selector = coord.selector_seeds(len(WIDTHS))
    row = {"arm": "engine", "quantity": "delta", "tensor": "x", "undetermined": None, "reported": False,
           "direction": "lowers", "slope": {"se": 0.1 / math.sqrt(len(selector)), "seeds": len(selector)},
           "low_side": [_fit(_seeds(rng, len(selector), noise))],
           "decay_bounds": {side: {"mean": 1.0, "se": 0.01 / math.sqrt(len(selector)), "df": len(selector) - 1}
                            for side in coord.SIDES}}
    pilot = {"arch": "llama", "kind": "selector", "widths": WIDTHS, "seeds": list(selector), "missing": [],
             "gated": {"engine": ["x"]}, "criteria": [row], "conformance": conformance}
    return json.loads(json.dumps({**pilot, **changes}))


def test_a_planned_conformance_check_raises_the_plan():
    """A noisy module_conformance check in the selector's record lowers every P_k, so the plan needs more seeds."""
    check = Check("forward", "noisy", 0.0, 0.0, 0.3 / math.sqrt(5), 5)
    record = json.loads(json.dumps(coord.conformance_record([check], None, 0.01)))
    plain, planned = seeds.plan(_selector()), seeds.plan(_selector(conformance=record))
    assert planned["conformance"] is True and planned["cap"] > plain["cap"]
