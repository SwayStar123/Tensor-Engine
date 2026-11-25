"""Gate 2.1's registered looks (`plan.LOOKS`, `plan.SPENDING`, `plan.look_levels`) and the evaluated seed designs
(`seed_design`: the looks simulated through the shipped path, the Clopper–Pearson bound, the generated block)."""
from fractions import Fraction
import hashlib
import json
import math
import shutil
import subprocess
import sys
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


def _fixed(found, loss):
    return power.fixed(found, plan.LOOKS[-1], "engine", loss)[0], plan.LOOKS[-1]


def _sequential(spending):
    def decide(found, loss):
        with mock.patch.object(plan, "SPENDING", spending):
            return power.sequential(found, "engine", loss)[:2]
    return decide


def test_simulate_reproduces_the_fixed_gate_draw_by_draw_and_flags_the_null():
    """"fixed": `power.fixed` at the last look's seeds on each draw (±τ on independent draws); every draw's estimand is
    in the null at drift ±τ and none is at drift 0 (these draws bracket the optimum at every width)."""
    for slope in (plan.TAU, -plan.TAU, 0.0):
        job = ("cubic", 1.0, slope, "fixed", 2, 7)
        found, out = seed_design.simulate(job)
        assert found == job and [(passed, n) for passed, n, _ in out] == _replayed(job, _fixed)
        assert {in_null for _, _, in_null in out} == {slope != 0}
    draws = [_replayed(("cubic", 1.0, slope, "fixed", 1, 7), lambda found, loss: loss(0, power.centre("engine"), 2))
             for slope in (plan.TAU, -plan.TAU)]
    assert draws[0] != draws[1]    # +τ and −τ do not share their noise


def test_simulate_runs_each_sequential_design_at_its_own_spending():
    """"registered" and "equal" replay `power.sequential` under their spending, draw by draw; on these draws the two
    spendings stop at different looks, so a design run at the other's spending is caught."""
    runs = {design: [(passed, n) for passed, n, _ in seed_design.simulate(("cubic", 0.5, 0.0, design, 5, 7))[1]]
            for design in ("registered", "equal")}
    assert runs == {design: _replayed(("cubic", 0.5, 0.0, design, 5, 7), _sequential(spending))
                    for design, spending in (("registered", plan.SPENDING), ("equal", EQUAL))}
    assert runs["registered"] != runs["equal"]
    assert {n for _, n in runs["registered"] + runs["equal"]} <= set(plan.LOOKS)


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
    assert (passed, n, in_null) == (False, plan.LOOKS[-1] if design == "fixed" else plan.LOOKS[0], None)
    blocks = power.fixed(found, plan.LOOKS[-1], "engine", loss)[1]
    assert (blocks[-1] is None if kind == "beyond" else len(blocks[-1]) == 2) and None not in blocks[:-1]


def test_summarise_refuses_a_null_with_no_draw_in_it():
    """No ±τ draw whose estimand is in the null (all out of it or untested): no size, ValueError."""
    zero = [(True, 8, False)]
    with pytest.raises(ValueError, match="no null draw"):
        seed_design.summarise({(0.5, 0.0): zero, (1.0, 0.0): zero, (1.0, plan.TAU): [(False, 8, None)],
                               (1.0, -plan.TAU): [(True, 8, False)]})


def test_fingerprint_hashes_files_with_line_endings_normalised(tmp_path):
    """A file written with CRLF hashes as with LF (the SHA-256 of its LF bytes), keyed by its path under the root; a
    changed file changes it."""
    source = tmp_path / "source.py"
    source.write_bytes(b"a = 1\nb = 2\n")
    lf = seed_design._fingerprint(tmp_path, [source])
    assert lf == {"source.py": hashlib.sha256(b"a = 1\nb = 2\n").hexdigest()}
    source.write_bytes(b"a = 1\r\nb = 2\r\n")
    assert seed_design._fingerprint(tmp_path, [source]) == lf
    source.write_bytes(b"a = 1\nb = 3\n")
    assert seed_design._fingerprint(tmp_path, [source]) != lf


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


def test_render_writes_one_row_per_design_and_its_ranges_between_its_markers():
    """One table row per design, then per design the range over the laws of power and seeds at each f and the largest
    size and bound (the first law differs from the others in the "fixed" design)."""
    cell = {"f=0.5": {"power": 0.987, "seeds": 9.04}, "f=1.0": {"power": 0.5, "seeds": 30.0},
            "null": {"size": 0.0123, "bound": 0.0456, "draws": 280, "untested": 4, "unconditional": 0.0111,
                     "seeds": 39.96}}
    other = {"f=0.5": {"power": 1.0, "seeds": 8.0}, "f=1.0": {"power": 0.9, "seeds": 12.0},
             "null": {"size": 0.03, "bound": 0.07, "draws": 290, "untested": 0, "unconditional": 0.02, "seeds": 20.0}}
    first, *rest = power.LAWS
    data = {"reps": 10, "seed": 3, "environment": {"numpy": "9.9", "blas": "openblas 1"}, "results": {"fixed": {first: other, **dict.fromkeys(rest, cell)},
                                               "equal": dict.fromkeys(power.LAWS, cell)}}
    lines = seed_design.render(data).split("\n")
    assert lines[0] == seed_design.BLOCK[0] and lines[-1] == seed_design.BLOCK[1] and lines[-2] == ""
    assert lines[2] == "Numbers generated on numpy 9.9; blas openblas 1."
    assert lines[4].startswith("10 draws per law and drift, seed 3.")
    assert lines[6:8] == ["| design | " + " | ".join(power.LAWS) + " |", "|---" * (len(power.LAWS) + 1) + "|"]
    shown = "0.99 / 9.0 ; 0.50 / 30.0 ; 0.012 [0.046] (0.011; 4) / 40.0"
    assert lines[8:10] == [f"| fixed | {' | '.join(['1.00 / 8.0 ; 0.90 / 12.0 ; 0.030 [0.070] (0.020; 0) / 20.0',
                                                   *[shown] * len(rest)])} |",
                          f"| equal | {' | '.join([shown] * len(power.LAWS))} |"]
    assert lines[10:-2] == [
        "", "Ranges over the laws:", "",
        "- fixed: power 0.50–0.90 at f = 1, 0.99–1.00 at f = 0.5; seeds 12.0–30.0 / 8.0–9.0; size ≤ 0.030 [bound ≤ 0.070]",
        "- equal: power 0.50–0.50 at f = 1, 0.99–0.99 at f = 0.5; seeds 30.0–30.0 / 9.0–9.0; size ≤ 0.012 [bound ≤ 0.046]"]


def test_seed_designs_block_is_current():
    """seed_designs.json's code key is the current one (`seed_design.inputs`: on any machine, whatever its numerics), and
    PROTOCOL.md's seed-design block renders it."""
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




PROBE = "from experiments import verdicts; print(verdicts.DRIFT_LEVELS['slope'])"


def _run(root, code):
    return subprocess.run([sys.executable, "-c", code], cwd=root, check=True, capture_output=True, text=True).stdout


def _edit(root, path, old, new):
    file = root / path
    text = file.read_text(encoding="utf-8")
    assert text.count(old) == 1, (path, old)
    file.write_text(text.replace(old, new), encoding="utf-8")


@pytest.fixture(scope="module")
def checkout(tmp_path_factory):
    """A copy of the repo's code that `seed_design.inputs` fingerprints, and its fingerprint."""
    root = tmp_path_factory.mktemp("checkout")
    for package in ("tensor_engine", "experiments"):
        shutil.copytree(seed_design.ROOT / package, root / package, ignore=shutil.ignore_patterns("__pycache__"))
    return root, seed_design.inputs(root)


@pytest.mark.parametrize("path, old, new", [
    ("tensor_engine/claims/gate_level.py", '("slope", F(3, 500))', '("slope", F(3, 1000))'),
    ("tensor_engine/claims/core.py", "return dict(self.constants)[name]", "return dict(self.constants)[name] / 2")])
def test_a_change_to_gate_2_1s_thresholds_through_the_claims_makes_the_key_stale(checkout, tmp_path, path, old, new):
    """The claims build `verdicts.DRIFT_LEVELS` at import (the level the gate cuts at); halving a share, in the claim or
    in what reads it, changes the thresholds (probed) and must change the key."""
    root, key = checkout
    mutated = tmp_path / "mutated"
    shutil.copytree(root, mutated)
    before = Fraction(_run(root, PROBE).strip())
    _edit(mutated, path, old, new)
    assert Fraction(_run(mutated, PROBE).strip()) == before / 2
    assert seed_design.inputs(mutated)[path] != key[path]
    assert seed_design.inputs(mutated) != key


def test_a_change_to_a_module_the_generator_does_not_import_leaves_the_key(checkout, tmp_path):
    root, key = checkout
    unimported = "experiments/coord_check_axes.py"
    assert unimported not in key and (root / unimported).exists()
    mutated = tmp_path / "mutated"
    shutil.copytree(root, mutated)
    _edit(mutated, unimported, "from __future__ import annotations", "from __future__ import annotations\nEDITED = 1")
    assert seed_design.inputs(mutated) == key


@pytest.fixture
def recorded(tmp_path, monkeypatch):
    """seed_design pointed at copies of its results and PROTOCOL, with the generator's file list stubbed to the
    recorded one (no subprocess), and an environment unlike this one recorded."""
    committed = json.loads(seed_design.RESULTS.read_text(encoding="utf-8"))
    data = {**committed, "environment": {"numpy": "0.0.0"}}
    results, protocol = tmp_path / "seed_designs.json", tmp_path / "PROTOCOL.md"
    results.write_text(json.dumps(data), encoding="utf-8")
    protocol.write_text(predictions.PROTOCOL.read_text(encoding="utf-8").replace(
        seed_design.render(committed), seed_design.render(data)), encoding="utf-8")
    monkeypatch.setattr(seed_design, "RESULTS", results)
    monkeypatch.setattr(predictions, "PROTOCOL", protocol)
    monkeypatch.setattr(seed_design, "loaded", lambda _: [str(seed_design.ROOT / path) for path in data["inputs"]])
    return data, results


def test_a_different_environment_does_not_fail_the_freshness_check(recorded):
    """The recorded environment names where the numbers were generated; the check is on the code key only."""
    assert seed_design.environment() != recorded[0]["environment"]
    assert seed_design.main(["check"]) == 0


def test_generate_refuses_numbers_from_another_environment_unless_it_is_the_reference(recorded, monkeypatch):
    data, results = recorded
    monkeypatch.setattr(seed_design, "run", lambda *_: {**data, "environment": seed_design.environment()})
    with pytest.raises(SystemExit, match="refusing to write numbers"):
        seed_design.main(["generate"])
    assert json.loads(results.read_text(encoding="utf-8")) == data
    assert seed_design.main(["generate", "--reference"]) == 0
    assert json.loads(results.read_text(encoding="utf-8"))["environment"] == seed_design.environment()


def test_generate_on_the_recorded_environment_writes(recorded, monkeypatch):
    data, results = recorded
    monkeypatch.setattr(seed_design, "environment", lambda: data["environment"])
    monkeypatch.setattr(seed_design, "run", lambda *_: {**data, "seed": 99})
    assert seed_design.main(["generate"]) == 0
    assert json.loads(results.read_text(encoding="utf-8"))["seed"] == 99


def test_rekey_rewrites_the_code_key_only(recorded):
    data, results = recorded
    results.write_text(json.dumps({**data, "inputs": {"stale.py": "0"}}), encoding="utf-8")
    assert seed_design.main(["check"]) == 1
    assert seed_design.main(["rekey"]) == 0
    assert json.loads(results.read_text(encoding="utf-8")) == data
    assert seed_design.main(["check"]) == 0
