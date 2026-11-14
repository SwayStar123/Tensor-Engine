"""Gate 2.1's registered looks (`plan.LOOKS`, `plan.SPENDING`, `plan.look_levels`) and the evaluated seed designs
(`seed_design`: the looks simulated through the shipped path, the Clopper–Pearson bound, the generated block)."""
from fractions import Fraction
import json
import math
from unittest import mock

import numpy as np
import pytest

from experiments import coupled_optimum, verdicts
from experiments.demos import plan, power, predictions, seed_design

EQUAL = (Fraction(1, 4),) * 4    # equal shares over the four looks, written out (not read from seed_design)


def test_compared_seeds_are_mups_three_and_a_gated_arms_first_look_before_any_run():
    """The compared seeds follow seed 1 (the grids' seed); with no run in, a gated arm is at its first look (Pending)
    and μP at its MUP_SEEDS."""
    assert plan.COMPARED[0] == 2 and len(plan.COMPARED) == plan.LOOKS[-1] == plan.COMPARED_SEEDS
    assert plan.compared([], "gdn", "mup") == plan.COMPARED[:plan.MUP_SEEDS]
    for arm in plan.GATED:
        assert plan.look([], "gdn", arm) == plan.LOOKS[0]
        assert plan.compared([], "gdn", arm) == plan.COMPARED[:plan.LOOKS[0]]


@pytest.mark.parametrize("share", [Fraction(1), Fraction(1, 4), Fraction(1, 10)])
def test_share_levels_scale_every_share_exactly(share):
    found = plan.share_levels(share)
    assert found.keys() == verdicts.DRIFT_LEVELS.keys()
    for key, level in found.items():
        assert isinstance(level, Fraction) and level == verdicts.DRIFT_LEVELS[key] * share
    assert sum(found.values()) == share * sum(verdicts.DRIFT_LEVELS.values())


@pytest.mark.parametrize("design", seed_design.SPENDINGS)
def test_spending_is_an_exact_split_of_the_level_over_the_looks(design):
    shares = seed_design.SPENDINGS[design]
    assert len(shares) == len(plan.LOOKS) and all(isinstance(share, Fraction) for share in shares)
    assert sum(shares) == 1


def test_look_levels_are_each_looks_registered_share_and_sum_to_the_whole_level():
    """Look k's levels are DRIFT_LEVELS × SPENDING[k] exactly (seed_design's "registered" design is plan.SPENDING, its
    "equal" the equal split); the looks' levels sum to the whole level per test; a seed count that is no look has none."""
    assert seed_design.SPENDINGS == {"registered": plan.SPENDING, "equal": EQUAL}
    assert seed_design.DESIGNS == ("fixed", "registered", "equal")
    assert list(plan.LOOKS) == sorted(set(plan.LOOKS)) and list(plan.SPENDING) == sorted(plan.SPENDING)
    found = [plan.look_levels(n) for n in plan.LOOKS]
    for levels, share in zip(found, plan.SPENDING):
        assert levels == {key: level * share for key, level in verdicts.DRIFT_LEVELS.items()}
        assert all(isinstance(level, Fraction) for level in levels.values())
    assert {key: sum(levels[key] for levels in found) for key in verdicts.DRIFT_LEVELS} == verdicts.DRIFT_LEVELS
    with pytest.raises(ValueError):
        plan.look_levels(plan.LOOKS[0] + 1)


def _replayed(name, noise, slope, reps, seed, decide):
    """Per draw of `seed_design.simulate`'s job: ``decide(law, loss)``'s (passed, seeds, blocks) on the same losses,
    with the estimand's null flag."""
    found = seed_design.law(name, slope, noise)
    root = seed_design._root(name, slope, noise)
    index = {power.centre("engine") + x: j for j, x in enumerate(found.offsets)}
    out = []
    for rep in range(reps):
        losses = seed_design.draw(found, root, seed, rep)
        passed, n, blocks = decide(found, lambda k, lr, s: losses[s - 1, k, index[lr]])
        out.append((passed, n, abs(seed_design.truth(found, "engine", blocks)) >= plan.TAU - 1e-9))
    return out


def _fixed(found, loss):
    passed, blocks, _, _ = power.fixed(found, plan.LOOKS[-1], "engine", loss)
    return passed, plan.LOOKS[-1], blocks


def _sequential(spending):
    def decide(found, loss):
        with mock.patch.object(plan, "SPENDING", spending):
            return power.sequential(found, "engine", loss)
    return decide


def test_simulate_reproduces_the_fixed_gate_draw_by_draw_and_flags_the_null():
    """"fixed": `power.fixed` at the last look's seeds on each draw; at drift τ every draw's estimand is in the null
    (and fails), at drift 0 none is."""
    for slope in (plan.TAU, 0.0):
        job = ("cubic", 1.0, slope, "fixed", 2, 7)
        found, out = seed_design.simulate(job)
        assert found == job and out == _replayed("cubic", 1.0, slope, 2, 7, _fixed)
        assert {in_null for _, _, in_null in out} == {slope != 0}


def test_simulate_runs_each_sequential_design_at_its_own_spending():
    """"registered" and "equal" replay `power.sequential` under their spending, draw by draw; on these draws the two
    spendings stop at different looks, so a design run at the other's spending is caught."""
    runs = {design: seed_design.simulate(("cubic", 0.5, 0.0, design, 5, 7))[1] for design in ("registered", "equal")}
    expected = {"registered": _replayed("cubic", 0.5, 0.0, 5, 7, _sequential(plan.SPENDING)),
                "equal": _replayed("cubic", 0.5, 0.0, 5, 7, _sequential(EQUAL))}
    assert runs == expected
    assert runs["registered"] != runs["equal"]
    assert {n for _, n, _ in runs["registered"] + runs["equal"]} <= set(plan.LOOKS)


@pytest.mark.parametrize("design", seed_design.DESIGNS)
def test_a_draw_decided_without_the_test_has_no_estimand(design, monkeypatch):
    """A draw whose widest width falls monotonically in lr (seed 1 beyond its extended grid there, no block) is decided
    without the test: it fails and its null flag is None (the law's mean elsewhere, so the other widths bracket)."""
    found = seed_design.law("cubic", plan.TAU, 1.0)
    index = {power.centre("engine") + x: j for j, x in enumerate(found.offsets)}
    losses = np.broadcast_to(found.mean, (1 + plan.LOOKS[-1], *found.mean.shape)).copy()
    losses[:, -1] = 3 + found.offsets
    monkeypatch.setattr(seed_design, "draw", lambda *args: losses)
    passed, n, in_null = seed_design.simulate(("cubic", 1.0, plan.TAU, design, 1, 7))[1][0]
    assert (passed, in_null) == (False, None)
    blocks = power.fixed(found, plan.LOOKS[-1], "engine", lambda k, lr, s: losses[s - 1, k, index[lr]])[1]
    assert blocks[-1] is None and None not in blocks[:-1]


@pytest.mark.parametrize("slope", [0.0, plan.TAU, -plan.TAU])
def test_truth_on_the_registered_grid_is_the_laws_estimand(slope):
    """`seed_design.truth` on every width's registered proxy grid equals `coupled_optimum.law_theta` (its own index
    into the law's offsets), and the law puts θ at its drift."""
    found = seed_design.law("cubic", slope, 1.0)
    grid = power.DESIGN.grid
    theta = coupled_optimum.law_theta(found, grid)
    blocks = [list(power.centre("engine") + grid)] * len(plan.WIDTHS)
    assert seed_design.truth(found, "engine", blocks) == pytest.approx(theta, abs=1e-12)
    assert theta == pytest.approx(slope, abs=1e-9) and abs(theta) >= abs(slope)


def test_upper_is_the_one_sided_clopper_pearson_bound():
    """0 of n: 1 − 0.05^(1/n) exactly; 1 of 10: 0.3942 (the beta quantile); n of n: 1."""
    assert seed_design.upper(0, 300) == pytest.approx(1 - 0.05 ** (1 / 300), rel=1e-12)
    assert seed_design.upper(1, 10) == pytest.approx(0.39416, abs=1e-5)
    assert seed_design.upper(10, 10) == 1.0
    assert seed_design.upper(0, 300) < seed_design.upper(1, 300) < seed_design.upper(2, 300)


def test_summarise_reads_power_at_zero_and_the_conditional_size_at_tau():
    """Drift-0 draws give power and seeds per f; at ±τ only draws whose estimand is in the null count for the size, and
    draws decided without the test (estimand None) are counted apart."""
    draws = {(0.5, 0.0): [(True, 8, False), (False, 40, False)], (1.0, 0.0): [(True, 16, True)] * 2,
             (1.0, plan.TAU): [(True, 8, True), (False, 40, True), (True, 24, False)],
             (1.0, -plan.TAU): [(False, 40, True), (False, 8, None), (False, 8, None)]}
    found = seed_design.summarise(draws)
    assert found["f=0.5"] == {"power": 0.5, "seeds": 24.0} and found["f=1.0"] == {"power": 1.0, "seeds": 16.0}
    assert found["null"] == {"size": 1 / 3, "bound": seed_design.upper(1, 3), "draws": 3, "untested": 2,
                             "unconditional": 1 / 3, "seeds": 128 / 6}


def test_render_writes_one_row_per_design_between_its_markers():
    cell = {"f=0.5": {"power": 0.987, "seeds": 9.04}, "f=1.0": {"power": 0.5, "seeds": 30.0},
            "null": {"size": 0.0123, "bound": 0.0456, "draws": 280, "untested": 4, "unconditional": 0.0111,
                     "seeds": 39.96}}
    data = {"reps": 10, "seed": 3, "results": {design: dict.fromkeys(power.LAWS, cell) for design in ("fixed", "equal")}}
    lines = seed_design.render(data).split("\n")
    assert lines[0] == seed_design.BLOCK[0] and lines[-1] == seed_design.BLOCK[1] and lines[-2] == ""
    assert lines[2].startswith("10 draws per law and drift, seed 3.")
    assert lines[4:6] == ["| design | " + " | ".join(power.LAWS) + " |", "|---" * (len(power.LAWS) + 1) + "|"]
    expected = " | ".join(["0.99 / 9.0 ; 0.50 / 30.0 ; 0.012 [0.046] (0.011; 4) / 40.0"] * len(power.LAWS))
    assert lines[6:8] == [f"| fixed | {expected} |", f"| equal | {expected} |"]


def test_seed_designs_block_is_current():
    """PROTOCOL.md's seed-design block renders the committed seed_designs.json."""
    if not seed_design.RESULTS.exists():
        raise FileNotFoundError(f"{seed_design.RESULTS} is missing: python -m experiments.demos.seed_design run")
    data = json.loads(seed_design.RESULTS.read_text(encoding="utf-8"))
    text = predictions.PROTOCOL.read_text(encoding="utf-8")
    assert text.count(seed_design.BLOCK[0]) == 1
    assert seed_design.render(data) in text, "stale: python -m experiments.demos.seed_design run"
    assert data["results"].keys() == set(seed_design.DESIGNS) and all(
        laws.keys() == set(power.LAWS) for laws in data["results"].values())
    assert all(math.isfinite(laws[name]["null"]["bound"]) for laws in data["results"].values() for name in power.LAWS)
