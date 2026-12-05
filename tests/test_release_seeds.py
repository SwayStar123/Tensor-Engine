import json
import math

from mpmath import mp
import numpy as np
import pytest
from scipy import stats

from experiments.release import coord, seeds
from tensor_engine.bounds import UPPER, Bound
from tensor_engine.validate import Check

RATIOS = (1.0, 2.0, 4.0, 8.0)    # wide ratios, so the decay shows; drop 1: RMS^2 = a + b / r, p = 2
WIDTHS = [round(100 * r) for r in RATIOS]
LAW = np.sqrt(1 + 2 / np.asarray(RATIOS))    # the RMS of RMS^2 = 1 + 2 / r
GEOMETRIC = tuple(2.0 ** k for k in range(6))    # six widths: a tie's fourth order leaves one lack-of-fit df
LAW_TIE = np.sqrt(1 + 2 / np.asarray(GEOMETRIC))
TIE = {"rate": "1", "atoms": [[], [["1/2", 4.0]], [["1", 4.0]]]}    # a tie's family: 1, √(1 + β / r), 1 + β / r
FOURTH = [0.5, 1.0, 1.5, 2.0]    # RMS^2 = a + b1 / r + ... + b4 / r^4


def _bound(p, trials):
    return 4 * math.sqrt(p * (1 - p) / trials)


def _fit(rms, ratios=RATIOS, drops=(1.0,), mix=None):
    """`coord.law_fit`'s fit of RMS^2 at e = 0 on the per-seed ``rms``, with its decayed fit."""
    fit, decayed = (coord.low_side(e, 2, list(drops), ratios, rms, mix) for e in (0, -coord.DECAY))
    return {**fit, "decayed": decayed}


def _seeds(rng, count, noise, mean=LAW):
    return mean * np.exp(noise * rng.standard_normal((count, len(mean))))


@pytest.mark.parametrize("effect, n, level", [(1.2, 5, 0.05), (0.9, 8, 0.0125), (2.0, 3, 0.025)])
def test_power_matches_monte_carlo_of_the_t_test(effect, n, level):
    rng = np.random.default_rng(0)
    trials = 40000
    a = effect + rng.standard_normal((trials, n))
    t = a.mean(axis=1) / (a.std(axis=1, ddof=1) / math.sqrt(n))
    empirical = float((t >= stats.t.isf(level, n - 1)).mean())
    p = seeds.power(effect, 1.0, n, level)
    assert 0.1 < p < 0.9
    assert abs(empirical - p) <= _bound(p, trials)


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


@pytest.mark.parametrize("n", [5, 8])
def test_an_exact_laws_decay_exclusion_power_is_its_noncentral_f(n):
    """`seeds.fit_powers`' decay part at a 20000-seed pilot's estimates (the truth, to its noise) is the shipped
    `coord.decay_exclusion`'s rejection rate on fresh seeds of that truth (400 draws, four binomial se)."""
    rng = np.random.default_rng(1)
    level, noise, draws = coord.pass_level(0), 0.05, 400
    planned = seeds.fit_powers(_fit(_seeds(rng, 20000, noise)), n, level)[1]
    rate = np.mean([coord.decay_exclusion(_fit(_seeds(rng, n, noise)), level)["D2_rejects"] for _ in range(draws)])
    assert 0.05 < planned < 0.95
    assert abs(rate - planned) <= _bound(planned, draws)


def test_a_mixs_decay_noncentrality_vanishes_inside_the_decayed_family_and_not_outside():
    """A tie (`TIE`) at six doubling widths, 20000 seeds: the law 1 + 2 / r (an atom of K) times d lies in d⊙K, so
    its numerical two-cone distance per seed is the noise's, near 0; the undecayed law lies outside d⊙K."""
    rng = np.random.default_rng(2)
    decayed = LAW_TIE * np.asarray(GEOMETRIC) ** -float(coord.DECAY)
    inside, outside = (seeds.decay_noncentrality(_fit(_seeds(rng, 20000, 0.01, mean), GEOMETRIC, FOURTH, TIE))
                       for mean in (decayed, LAW_TIE))
    assert inside < 1e-3 and outside > 1


def _selector(noise=0.05, conformance=None, **changes):
    """A selector pilot (`coord.py --selector`) of one engine row at RATIOS: its exact law's fit on the selector's
    seeds (noise ``noise``), a one-sided slope check of spread 0.1."""
    rng = np.random.default_rng(3)
    selector = coord.selector_seeds(len(WIDTHS))
    row = {"arm": "engine", "design": "registered", "quantity": "delta", "tensor": "x", "undetermined": None,
           "reported": False, "direction": "lowers", "slope": {"se": 0.1 / math.sqrt(len(selector)), "seeds": len(selector)},
           "low_side": [_fit(_seeds(rng, len(selector), noise))],
           "decay_bounds": {side: {"mean": 1.0, "se": 0.01 / math.sqrt(len(selector)), "df": len(selector) - 1}
                            for side in coord.SIDES}}
    pilot = {"arch": "llama", "kind": "selector", "widths": WIDTHS, "seeds": list(selector), "missing": [],
             "gated": {"engine": ["x"]}, "criteria": [row], "conformance": conformance}
    return json.loads(json.dumps({**pilot, **changes}))


def test_the_plan_reads_n0_the_cap_and_the_expected_seeds_by_its_rule():
    """n0 the least n from the least identifiable count with P_0 ≥ ½; the looks `coord.look_schedule` to the cap, the
    look `seeds.CAP_STEPS` past the first with P_k ≥ POWER; the expected seeds Σ n_k (Q_k − Q_{k−1}) + n_K (1 − Q_K)."""
    pilot = _selector()
    rows = pilot["criteria"]
    found = seeds.plan(pilot)
    n0, looks, powers = found["n0"], found["looks"], found["powers"]
    least = len(rows[0]["low_side"][0]["centre"]) + 1
    assert seeds.look_power(rows, None, n0, 0) >= 0.5
    assert n0 == least or seeds.look_power(rows, None, n0 - 1, 0) < 0.5
    assert looks == coord.look_schedule(n0, found["cap"]) and found["cap"] == looks[-1]
    assert powers == [seeds.look_power(rows, None, n, k) for k, n in enumerate(looks)]
    first = len(looks) - 1 - seeds.CAP_STEPS
    assert powers[first] >= seeds.POWER and all(p < seeds.POWER for p in powers[:first])
    passed = np.maximum.accumulate(powers)
    stops = np.diff(passed, prepend=0.0)
    assert found["expected"] == pytest.approx(sum(n * q for n, q in zip(looks, stops)) + looks[-1] * (1 - passed[-1]))
    assert looks[0] <= found["expected"] <= looks[-1] and found["conformance"] is False


def test_a_weak_decay_bound_raises_the_plan():
    """The plan sizes the looks on every pass-class test, the row's decay bounds included: one of a small standardized
    effect (0.2 per seed, on the closed side) lowers every P_k, so the plan needs more seeds."""
    weak = _selector()
    count = len(weak["seeds"])
    weak["criteria"][0]["decay_bounds"]["closed"] = {"mean": 0.2, "se": 1.0 / math.sqrt(count), "df": count - 1}
    plain, planned = seeds.plan(_selector()), seeds.plan(weak)
    assert planned["n0"] > plain["n0"] and planned["cap"] > plain["cap"]
    assert seeds.look_power(weak["criteria"], None, planned["n0"], 0) < seeds.look_power(
        _selector()["criteria"], None, planned["n0"], 0)


def test_a_planned_conformance_check_raises_the_plan():
    """A noisy module_conformance check in the selector's record lowers every P_k, so the plan needs more seeds."""
    check = Check("forward", "noisy", 0.0, 0.0, 0.3 / math.sqrt(5), 5)
    record = json.loads(json.dumps(coord.conformance_record([check], None, 0.01)))
    plain, planned = seeds.plan(_selector()), seeds.plan(_selector(conformance=record))
    assert planned["conformance"] is True and planned["cap"] > plain["cap"]


@pytest.mark.parametrize("changes, reason", [
    ({"kind": "diagnostic"}, "not a selector pilot"), ({"seeds": [1, 2, 3, 4, 5]}, "not a selector pilot"),
    ({"missing": [["engine", "delta", "y"]]}, "gated rows missing"),
    ({"conformance": {"error": "boom", "checks": [], "tests": 0}}, "module_conformance: boom")])
def test_the_plan_refuses_a_pilot_it_cannot_plan_from(changes, reason):
    assert reason in seeds.plan(_selector(**changes))


def test_the_plan_refuses_an_undetermined_row():
    pilot = _selector()
    pilot["criteria"][0].update(undetermined="a cause", low_side=[])
    assert seeds.plan(pilot) == "undetermined rows fail the gate: engine registered delta x: a cause"


def test_main_prints_each_models_plan_and_exits_one_without_one(tmp_path, capsys, monkeypatch):
    good, bad = tmp_path / "llama.json", tmp_path / "deepseek.json"
    good.write_text(json.dumps(_selector()))
    bad.write_text(json.dumps(_selector(arch="deepseek", kind="gate")))
    monkeypatch.setattr("sys.argv", ["seeds", str(good), str(bad)])
    assert seeds.main() == 1
    out = capsys.readouterr().out
    found = seeds.plan(_selector())
    assert (f"llama: n0 {found['n0']}, cap {found['cap']}, looks {found['looks']}, expected seeds "
            f"{found['expected']:.1f} (module_conformance not planned: the pilot skipped it)") in out
    assert f"  look 0: {found['looks'][0]} seeds, planned P_k {found['powers'][0]:.3f}" in out
    assert "deepseek: no plan: not a selector pilot" in out


def test_smallest_is_the_first_n_of_a_monotone_step_and_none_past_its_cap():
    for step in (2, 3, 17, 64, 1000):
        assert seeds.smallest(lambda n: n >= step, 2) == step
    assert seeds.smallest(lambda n: n >= 17, 20) == 20
    assert seeds.smallest(lambda n: n >= 17, 2, cap=16) is None
    assert seeds.smallest(lambda n: n >= 17, 2, cap=17) == 17


def test_the_noncentral_t_beyond_scipys_range_is_an_independent_quadratures():
    """`seeds.nct_cdf` beyond scipy's range is an independent 40-digit quadrature's (Z + nc ≤ t S over Z)."""
    def reference(t, df, nc):
        with mp.workdps(40):
            t, df, nc = mp.mpf(t), mp.mpf(df), mp.mpf(nc)
            tail = mp.quad(lambda z: mp.npdf(z) * mp.gammainc(df / 2, df * ((z + nc) / t) ** 2 / 2, mp.inf,
                                                                regularized=True), [-60, -10, 0, 10, 60])
            return float(mp.ncdf(-nc) + tail)

    for t, df, nc in ((4000.0, 1, 5000.0), (5000.0, 6, 5000.0), (9800.0, 30, 10 ** 4), (2.1e4, 1000, 2 * 10 ** 4)):
        assert seeds.nct_cdf(t, df, nc) == pytest.approx(reference(t, df, nc), rel=1e-9, abs=1e-12)
