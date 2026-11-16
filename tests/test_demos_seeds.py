"""Gate 2.1's registered looks (`plan.LOOKS`, `plan.SPENDING`, `plan.SCHEDULE`, `plan.futile`) and the evaluated seed
designs (`seed_design`: the looks simulated through the shipped path, the Clopper–Pearson bound, the generated block)."""
from fractions import Fraction
import hashlib
import json
import math
from unittest import mock

import numpy as np
import pytest

from experiments import coupled_optimum, sequential
from experiments.demos import plan, power, predictions, seed_design

REPS = 3    # draws of the cubic law at drift 1.5τ, f = 0.5, on which the futility stop ends some cell early


def test_compared_seeds_are_mups_three_and_a_gated_arms_first_look_before_any_run():
    """The compared seeds follow seed 1 (the grids' seed); with no run in, a gated arm is at its first look (Pending)
    and μP at its MUP_SEEDS."""
    assert plan.COMPARED[0] == 2 and len(plan.COMPARED) == plan.LOOKS[-1] == plan.COMPARED_SEEDS
    assert plan.compared([], "gdn", "mup") == plan.COMPARED[:plan.MUP_SEEDS]
    for arm in plan.GATED:
        assert plan.look([], "gdn", arm) == plan.LOOKS[0]
        assert plan.compared([], "gdn", arm) == plan.COMPARED[:plan.LOOKS[0]]


def test_schedule_spends_the_registered_cumulative_shares_at_the_looks():
    """`plan.SCHEDULE` is the looks at `plan.SPENDING`: rising exact shares of each test's level, all of it by the last
    look; seed_design compares it with and without the futility stop."""
    assert plan.SCHEDULE == sequential.Looks(plan.LOOKS, plan.SPENDING)
    assert list(plan.LOOKS) == sorted(set(plan.LOOKS)) and list(plan.SPENDING) == sorted(set(plan.SPENDING))
    assert all(isinstance(share, Fraction) for share in plan.SPENDING) and plan.SPENDING[-1] == 1
    assert seed_design.DESIGNS == ("registered", "no-futility") and seed_design.FUTILE["registered"] is plan.futile


@pytest.mark.parametrize("bounds, expected, futile", [
    ([plan.TAU, 0.3], "none", True), ([-0.3, -plan.TAU], "none", True), ([0.01, 0.3], "none", False),
    ([-0.3, -0.01], "none", False), ([0.0, 0.3], "falls", True), ([-0.01, 0.3], "falls", False),
    ([-0.3, 0.0], "rises", True), ([-0.3, 0.01], "rises", False), ("no optimum", "none", False)])
def test_futile_is_bounds_that_exclude_every_passing_drift(bounds, expected, futile):
    """"none" passes inside ±τ, "falls" below 0 and "rises" above 0 (the bounds in θ's own orientation)."""
    assert plan.futile(bounds, expected) is futile


def _replayed(job, decide):
    """``decide(law, loss)``'s (passed, seeds spent) on each of `seed_design.simulate`'s draws of ``job`` (`draw` at
    key [seed, rep, sign(slope) mod 3])."""
    name, noise, slope, _, reps, seed = job
    found = seed_design.law(name, slope, noise)
    index = {power.centre("engine") + x: j for j, x in enumerate(found.offsets)}
    out = []
    for rep in range(reps):
        losses = seed_design.draw(found, seed_design._root(name, slope, noise), [seed, rep, int(np.sign(slope)) % 3])
        out.append(decide(found, lambda k, lr, s: losses[s - 1, k, index[lr]]))
    return out


def _sequential(futile):
    def decide(found, loss):
        with mock.patch.object(plan, "futile", futile):
            return power.sequential(found, "engine", loss)[:2]
    return decide


def test_simulate_reproduces_the_shipped_looks_draw_by_draw_and_flags_the_null():
    """"registered": `power.sequential` (`plan.look`) on each draw (±τ on independent draws); every draw's estimand is
    in the null at drift ±τ and none is at drift 0 (these draws bracket the optimum at every width)."""
    for slope in (plan.TAU, -plan.TAU, 0.0):
        job = ("cubic", 1.0, slope, "registered", 2, 7)
        found, out = seed_design.simulate(job)
        assert found == job and [(passed, n) for passed, n, _ in out] == _replayed(job, _sequential(plan.futile))
        assert {in_null for _, _, in_null in out} == {slope != 0}
    draws = [_replayed(("cubic", 1.0, slope, "registered", 1, 7), lambda found, loss: loss(0, power.centre("engine"), 2))
             for slope in (plan.TAU, -plan.TAU)]
    assert draws[0] != draws[1]    # +τ and −τ do not share their noise


def test_simulate_runs_each_design_with_its_own_futility_stop():
    """"registered" and "no-futility" replay `power.sequential` with and without `plan.futile`, draw by draw; on these
    draws beyond τ the futility stop ends some cell early, so a design run with the other's stop is caught."""
    job = lambda design: ("cubic", 0.5, 1.5 * plan.TAU, design, REPS, 7)
    runs = {design: [(passed, n) for passed, n, _ in seed_design.simulate(job(design))[1]]
            for design in seed_design.DESIGNS}
    assert runs == {design: _replayed(job(design), _sequential(seed_design.FUTILE[design]))
                    for design in seed_design.DESIGNS}
    assert runs["registered"] != runs["no-futility"]
    assert {n for _, n in runs["registered"] + runs["no-futility"]} <= set(plan.LOOKS)


@pytest.mark.parametrize("kind", ["beyond", "short"])
@pytest.mark.parametrize("design", seed_design.DESIGNS)
def test_a_draw_decided_without_the_test_has_no_estimand(design, kind, monkeypatch):
    """The law's mean as every seed's losses, but at the widest width either rising in lr (seed 1 beyond its extended
    grid: no block) or seed 1 finite only at its local argmin and the point above (a 2-point block): decided
    without the test, the draw fails, its null flag is None, and a sequential design stops at its first look (more
    seeds cannot move it). The law's mean alone brackets every width, so the test would have been run."""
    found = seed_design.law("cubic", plan.TAU, 1.0)
    index = {power.centre("engine") + x: j for j, x in enumerate(found.offsets)}
    losses = np.broadcast_to(found.mean, (1 + plan.LOOKS[-1], *found.mean.shape)).copy()
    loss = lambda k, lr, s: losses[s - 1, k, index[lr]]
    monkeypatch.setattr(seed_design, "draw", lambda *args: losses)
    assert None not in power.fixed(found, plan.LOOKS[-1], "engine", loss)[1]
    if kind == "beyond":
        losses[:, -1] = 3 + found.offsets
    else:
        near = np.flatnonzero(np.abs(found.offsets) <= 1)    # the cubic falls again far out: its own minimum here
        best = int(near[np.argmin(found.mean[-1][near])])
        losses[0, -1, [j for j in range(len(found.offsets)) if j not in (best, best + 1)]] = np.inf
    passed, n, in_null = seed_design.simulate(("cubic", 1.0, plan.TAU, design, 1, 7))[1][0]
    assert (passed, n, in_null) == (False, plan.LOOKS[0], None)
    blocks = power.fixed(found, plan.LOOKS[-1], "engine", loss)[1]
    assert (blocks[-1] is None if kind == "beyond" else len(blocks[-1]) == 2) and None not in blocks[:-1]


def test_summarise_refuses_a_null_with_no_draw_in_it():
    """No ±τ draw whose estimand is in the null (all out of it or untested): no size, ValueError."""
    zero = [(True, 8, False)]
    with pytest.raises(ValueError, match="no null draw"):
        seed_design.summarise({(0.5, 0.0): zero, (1.0, 0.0): zero, (1.0, plan.TAU): [(False, 8, None)],
                               (seed_design.INSIDE[0], seed_design.INSIDE[1] * plan.TAU): zero,
                               (1.0, -plan.TAU): [(True, 8, False)]})


def test_inputs_hash_sources_with_line_endings_normalised(tmp_path, monkeypatch):
    """A source written with CRLF hashes as with LF (the SHA-256 of its LF bytes); a changed source changes it."""
    source = tmp_path / "source.py"
    monkeypatch.setattr(seed_design, "SOURCES", (str(source),))
    source.write_bytes(b"a = 1\nb = 2\n")
    lf = seed_design.inputs()
    assert lf[str(source)] == hashlib.sha256(b"a = 1\nb = 2\n").hexdigest()
    assert lf.keys() == {str(source), "experiments/demos/predictions.json"}
    source.write_bytes(b"a = 1\r\nb = 2\r\n")
    assert seed_design.inputs() == lf
    source.write_bytes(b"a = 1\nb = 3\n")
    assert seed_design.inputs()[str(source)] != lf[str(source)]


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


def test_summarise_reads_power_at_zero_and_inside_and_the_conditional_size_at_tau():
    """Drift-0 draws give power and seeds per f, INSIDE's draws the same; at ±τ only draws whose estimand is in the null
    count for the size, and draws decided without the test (estimand None) are counted apart."""
    inside = (seed_design.INSIDE[0], seed_design.INSIDE[1] * plan.TAU)
    draws = {(0.5, 0.0): [(True, 8, False), (False, 40, False)], (1.0, 0.0): [(True, 16, True)] * 2,
             inside: [(True, 24, False), (False, 40, False), (False, 40, False), (True, 16, False)],
             (1.0, plan.TAU): [(True, 8, True), (False, 40, True), (True, 24, False)],
             (1.0, -plan.TAU): [(False, 40, True), (False, 8, None), (False, 8, None)]}
    found = seed_design.summarise(draws)
    assert found["f=0.5"] == {"power": 0.5, "seeds": 24.0} and found["f=1.0"] == {"power": 1.0, "seeds": 16.0}
    assert found["inside"] == {"power": 0.5, "seeds": 30.0}
    assert found["null"] == {"size": 1 / 3, "bound": seed_design.upper(1, 3), "draws": 3, "untested": 2,
                             "unconditional": 1 / 3, "seeds": 128 / 6}


def test_render_writes_one_row_per_design_and_its_ranges_between_its_markers():
    """One table row per design, then per design the range over the laws of power and seeds at each f and inside ±τ,
    and the largest size and bound (the first law differs from the others in the "registered" design)."""
    cell = {"f=0.5": {"power": 0.987, "seeds": 9.04}, "f=1.0": {"power": 0.5, "seeds": 30.0},
            "inside": {"power": 0.7, "seeds": 33.0},
            "null": {"size": 0.0123, "bound": 0.0456, "draws": 280, "untested": 4, "unconditional": 0.0111,
                     "seeds": 39.96}}
    other = {"f=0.5": {"power": 1.0, "seeds": 8.0}, "f=1.0": {"power": 0.9, "seeds": 12.0},
             "inside": {"power": 0.6, "seeds": 36.0},
             "null": {"size": 0.03, "bound": 0.07, "draws": 290, "untested": 0, "unconditional": 0.02, "seeds": 20.0}}
    first, *rest = power.LAWS
    data = {"reps": 10, "seed": 3, "results": {"registered": {first: other, **dict.fromkeys(rest, cell)},
                                               "no-futility": dict.fromkeys(power.LAWS, cell)}}
    lines = seed_design.render(data).split("\n")
    assert lines[0] == seed_design.BLOCK[0] and lines[-1] == seed_design.BLOCK[1] and lines[-2] == ""
    assert lines[2].startswith("10 draws per law and drift, seed 3.") and "the same at drift 0.6τ (f = 0.5)" in lines[2]
    assert lines[4:6] == ["| design | " + " | ".join(power.LAWS) + " |", "|---" * (len(power.LAWS) + 1) + "|"]
    shown = "0.99 / 9.0 ; 0.50 / 30.0 ; 0.70 / 33.0 ; 0.012 [0.046] (0.011; 4) / 40.0"
    first_cell = "1.00 / 8.0 ; 0.90 / 12.0 ; 0.60 / 36.0 ; 0.030 [0.070] (0.020; 0) / 20.0"
    assert lines[6:8] == [f"| registered | {' | '.join([first_cell, *[shown] * len(rest)])} |",
                          f"| no-futility | {' | '.join([shown] * len(power.LAWS))} |"]
    assert lines[8:-2] == [
        "", "Ranges over the laws:", "",
        "- registered: power 0.50–0.90 at f = 1, 0.99–1.00 at f = 0.5; seeds 12.0–30.0 / 8.0–9.0; at 0.6τ power "
        "0.60–0.70, seeds 33.0–36.0; size ≤ 0.030 [bound ≤ 0.070]",
        "- no-futility: power 0.50–0.50 at f = 1, 0.99–0.99 at f = 0.5; seeds 30.0–30.0 / 9.0–9.0; at 0.6τ power "
        "0.70–0.70, seeds 33.0–33.0; size ≤ 0.012 [bound ≤ 0.046]"]


def test_seed_designs_block_is_current():
    """seed_designs.json was computed from the current code and predictions (`seed_design.inputs`), and PROTOCOL.md's
    seed-design block renders it."""
    if not seed_design.RESULTS.exists():
        raise FileNotFoundError(f"{seed_design.RESULTS} is missing: python -m experiments.demos.seed_design run")
    data = json.loads(seed_design.RESULTS.read_text(encoding="utf-8"))
    assert data.get("inputs") == seed_design.inputs(), "stale inputs: python -m experiments.demos.seed_design run"
    text = predictions.PROTOCOL.read_text(encoding="utf-8")
    assert text.count(seed_design.BLOCK[0]) == 1
    assert seed_design.render(data) in text, "stale: python -m experiments.demos.seed_design run"
    assert data["results"].keys() == set(seed_design.DESIGNS) and all(
        laws.keys() == set(power.LAWS) for laws in data["results"].values())
    assert all(math.isfinite(laws[name]["null"]["bound"]) for laws in data["results"].values() for name in power.LAWS)
