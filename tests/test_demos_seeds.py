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
from experiments.demos import plan, power, predictions, provenance, seed_design

EQUAL = (Fraction(1, 4),) * 4    # equal shares over the four looks, written out (not read from seed_design)


def test_compared_seeds_are_mups_three_and_a_gated_arms_first_look_before_any_run():
    """The compared seeds follow seed 1 (the grids' seed); with no run in, a gated arm is at its first look (Pending)
    and μP at its MUP_SEEDS."""
    assert plan.COMPARED[0] == 2 and len(plan.COMPARED) == plan.LOOKS[-1] == plan.COMPARED_SEEDS
    assert plan.compared([], "dense", "mup") == plan.COMPARED[:plan.MUP_SEEDS]
    for arm in plan.GATED:
        assert plan.look([], "dense", arm) == plan.LOOKS[0]
        assert plan.compared([], "dense", arm) == plan.COMPARED[:plan.LOOKS[0]]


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
    """A file written with CRLF hashes as with LF (the SHA-256 of its LF bytes), keyed by its path under the root and
    sorted; a changed file changes it and a missing one is marked."""
    source = tmp_path / "source.py"
    source.write_bytes(b"a = 1\nb = 2\n")
    lf = provenance.fingerprint(tmp_path, ["source.py"])
    assert lf == {"source.py": hashlib.sha256(b"a = 1\nb = 2\n").hexdigest()}
    source.write_bytes(b"a = 1\r\nb = 2\r\n")
    assert provenance.fingerprint(tmp_path, ["source.py"]) == lf
    source.write_bytes(b"a = 1\nb = 3\n")
    assert provenance.fingerprint(tmp_path, ["source.py"]) != lf
    assert list(provenance.fingerprint(tmp_path, ["source.py", "gone.py"])) == ["gone.py", "source.py"]
    assert provenance.fingerprint(tmp_path, ["gone.py"]) == {"gone.py": "missing"}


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
    data = {"reps": 10, "seed": 3, "environment": {"numpy": {"version": "9.9", "blas": "openblas 1"}},
            "generated": {"revision": "ab" * 20}, "results": {"fixed": {first: other, **dict.fromkeys(rest, cell)},
                                               "equal": dict.fromkeys(power.LAWS, cell)}}
    lines = seed_design.render(data).split("\n")
    assert lines[0] == seed_design.BLOCK[0] and lines[-1] == seed_design.BLOCK[1] and lines[-2] == ""
    assert lines[2] == f"Numbers generated on numpy version 9.9, blas openblas 1 from revision {'ab' * 20}."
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
    """seed_designs.json's code key is the current one (on any machine, whatever its numerics), its manifest is sorted
    and its generation is recorded against a revision, and PROTOCOL.md's seed-design block renders it."""
    if not seed_design.RESULTS.exists():
        raise FileNotFoundError(f"{seed_design.RESULTS} is missing: python -m experiments.demos.seed_design generate")
    data = json.loads(seed_design.RESULTS.read_text(encoding="utf-8"))
    assert data["inputs"] == seed_design.key(seed_design.ROOT, data["inputs"]), (
        "stale code key: python -m experiments.demos.seed_design rekey (neutral change) or generate (reference machine)")
    assert list(data["inputs"]) == sorted(data["inputs"]) and list(data["generated"]["inputs"]) == sorted(
        data["generated"]["inputs"])
    assert len(data["generated"]["revision"]) == 40
    text = predictions.PROTOCOL.read_text(encoding="utf-8")
    assert text.count(seed_design.BLOCK[0]) == 1
    assert seed_design.render(data) in text, "stale block: python -m experiments.demos.seed_design generate"
    assert data["results"].keys() == set(seed_design.DESIGNS) and all(
        laws.keys() == set(power.LAWS) for laws in data["results"].values())
    assert all(math.isfinite(laws[name]["null"]["bound"]) for laws in data["results"].values() for name in power.LAWS)


PROBE = "from experiments import verdicts; print(verdicts.DRIFT_LEVELS['slope'])"
LATE = """from pathlib import Path
import fakedep
import json


def read():
    return json.loads(Path(__file__).with_name("late_data.json").read_text(encoding="utf-8")), fakedep
"""
REPS = 2    # the draws the late branch below runs on is the last one


def _edit(root, path, old, new):
    file = root / path
    text = file.read_text(encoding="utf-8")
    assert text.count(old) == 1, (path, old)
    file.write_text(text.replace(old, new), encoding="utf-8")


def _copy(root, destination):
    shutil.copytree(root, destination, ignore=shutil.ignore_patterns("__pycache__"))
    return destination


@pytest.fixture(scope="module")
def checkout(tmp_path_factory):
    """A copy of the repo's code whose `simulate` reads a module and a data file only on its last draw, in the workers,
    and the module imports an installed package from a repo-local .venv; with the generation run on it."""
    root = tmp_path_factory.mktemp("checkout")
    for package in ("tensor_engine", "experiments"):
        shutil.copytree(seed_design.ROOT / package, root / package, ignore=shutil.ignore_patterns("__pycache__"))
    (root / "experiments/demos/late_dep.py").write_text(LATE, encoding="utf-8")
    (root / "experiments/demos/late_data.json").write_text("[1]", encoding="utf-8")
    site = root / ".venv/lib/site-packages"
    site.mkdir(parents=True)
    (site / "fakedep.py").write_text("VERSION = 1\n", encoding="utf-8")
    _edit(root, "experiments/demos/seed_design.py", "    for rep in range(reps):\n",
          "    for rep in range(reps):\n        if rep == reps - 1:\n"
          "            from experiments.demos import late_dep\n            late_dep.read()\n")
    environ = pytest.MonkeyPatch()
    environ.setenv("PYTHONPATH", str(site))
    traced = seed_design.execute(root, REPS, 0, 2)
    yield root, traced
    environ.undo()


def test_the_dependency_set_is_the_whole_generation_and_only_the_projects_files(checkout):
    """What a worker reads on its last draw (a module, a data file) is in the set, whatever the draws sampled before;
    an installed package, in a repo-local .venv or not, is not."""
    root, traced = checkout
    files = traced["files"]
    assert {"experiments/demos/late_dep.py", "experiments/demos/late_data.json", "experiments/demos/predictions.json",
            "experiments/demos/seed_design.py", "tensor_engine/claims/gate_level.py"} <= set(files)
    assert all(path.startswith(("tensor_engine/", "experiments/")) for path in files)
    assert not [path for path in files if "fakedep" in path or "site-packages" in path]


@pytest.mark.parametrize("path, old, new", [
    ("experiments/demos/late_dep.py", "def read():", "def read(unused=None):"),
    ("experiments/demos/late_data.json", "[1]", "[2]")])
def test_a_change_to_what_only_a_worker_reads_late_makes_the_key_stale(checkout, tmp_path, path, old, new):
    root, traced = checkout
    mutated = _copy(root, tmp_path / "mutated")
    _edit(mutated, path, old, new)
    assert seed_design.key(mutated, traced["files"]) != seed_design.key(root, traced["files"])


def test_the_key_is_the_same_wherever_the_checkout_and_its_environment_are(checkout, tmp_path):
    root, traced = checkout
    moved = _copy(root, tmp_path / "elsewhere")
    _edit(moved, ".venv/lib/site-packages/fakedep.py", "VERSION = 1", "VERSION = 2")
    assert seed_design.key(moved, traced["files"]) == seed_design.key(root, traced["files"])


def test_a_change_to_a_module_the_generator_does_not_import_leaves_the_key(checkout, tmp_path):
    root, traced = checkout
    unimported = "experiments/coord_check_axes.py"
    assert unimported not in traced["files"] and (root / unimported).exists()
    mutated = _copy(root, tmp_path / "mutated")
    _edit(mutated, unimported, "from __future__ import annotations", "from __future__ import annotations\nEDITED = 1")
    assert seed_design.key(mutated, traced["files"]) == seed_design.key(root, traced["files"])


@pytest.mark.parametrize("path, old, new", [
    ("tensor_engine/claims/gate_level.py", '("slope", F(3, 500))', '("slope", F(3, 1000))'),
    ("tensor_engine/claims/core.py", "return dict(self.constants)[name]", "return dict(self.constants)[name] / 2")])
def test_a_change_to_gate_2_1s_thresholds_through_the_claims_makes_the_key_stale(checkout, tmp_path, path, old, new):
    """The claims build `verdicts.DRIFT_LEVELS` at import (the level the gate cuts at); halving a share, in the claim or
    in what reads it, changes the thresholds (probed) and must change the key."""
    root, traced = checkout
    mutated = _copy(root, tmp_path / "mutated")
    before = Fraction(subprocess.run([sys.executable, "-c", PROBE], cwd=root, check=True, capture_output=True,
                                     text=True).stdout)
    _edit(mutated, path, old, new)
    halved = subprocess.run([sys.executable, "-c", PROBE], cwd=mutated, check=True, capture_output=True, text=True)
    assert Fraction(halved.stdout) == before / 2
    stamped = seed_design.key(mutated, traced["files"])
    assert stamped[path] != seed_design.key(root, traced["files"])[path]


@pytest.fixture
def stamped(checkout, tmp_path, monkeypatch):
    """`rekey` on a recorded file (REPS draws) whose generating revision is `checkout` and whose current code is a copy
    of it: (the copy, the file, a `rekey` caller returning the exit or the refusal)."""
    root, traced = checkout
    current = _copy(root, tmp_path / "current")
    first = seed_design.key(root, traced["files"])
    data = {"reps": REPS, "seed": 0, "generated": {"revision": "0" * 40, "inputs": first}, "inputs": first,
            "environment": "unrecorded", "results": {}}
    results = tmp_path / "seed_designs.json"
    results.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(seed_design, "ROOT", current)
    monkeypatch.setattr(seed_design, "RESULTS", results)
    monkeypatch.setattr(provenance, "head", lambda *_: "1" * 40)
    monkeypatch.setattr(provenance, "checkout", lambda _, revision, destination: shutil.copytree(
        root if revision == "0" * 40 else current, destination, dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("__pycache__")))
    real = seed_design.execute

    def memoised(where, *args):
        """`execute`, once per code key: the same code gives the same results."""
        found = (tuple(seed_design.key(where, traced["files"]).items()), args)
        if found not in _EXECUTED:
            _EXECUTED[found] = real(where, *args)
        return _EXECUTED[found]

    _EXECUTED.setdefault((tuple(first.items()), (REPS, 0, 2)), traced)
    monkeypatch.setattr(seed_design, "execute", memoised)
    return current, results, data


_EXECUTED = {}


def test_rekey_stamps_a_change_that_leaves_the_results_bitwise_unchanged(stamped):
    current, results, data = stamped
    _edit(current, "experiments/verdicts.py", "from __future__ import annotations", "from __future__ import annotations\n# neutral")
    assert data["inputs"] != seed_design.key(current, data["inputs"])
    assert seed_design.main(["rekey", "--workers", "2"]) == 0
    found = json.loads(results.read_text(encoding="utf-8"))
    assert found["inputs"] == seed_design.key(current, found["inputs"]) != data["inputs"]
    assert found["generated"] == data["generated"] and found["results"] == data["results"]


def test_rekey_stamps_a_dependency_set_that_shrank(stamped):
    """A file the stamp recorded and the code no longer has (a removed module) is no change: the key is re-stamped
    without it."""
    current, results, data = stamped
    gone = {**data, "inputs": {**data["inputs"], "experiments/demos/removed.py": "0" * 64}}
    results.write_text(json.dumps(gone), encoding="utf-8")
    assert seed_design.main(["rekey", "--workers", "2"]) == 0
    found = json.loads(results.read_text(encoding="utf-8"))
    assert "experiments/demos/removed.py" not in found["inputs"] and found["inputs"] == data["inputs"]


def test_rekey_refuses_a_gate_change_and_the_results_stay_stale(stamped):
    """Halving the gate's shares (the claim's constants, as probed above) changes what the draws decide: the key is not
    re-stamped."""
    current, results, data = stamped
    _edit(current, "tensor_engine/claims/gate_level.py", '("slope", F(3, 500))', '("slope", F(3, 1000))')
    with pytest.raises(SystemExit, match="results changed with the code"):
        seed_design.main(["rekey", "--workers", "2"])
    assert json.loads(results.read_text(encoding="utf-8")) == data
    assert data["inputs"] != seed_design.key(current, data["inputs"])


@pytest.fixture
def mini(tmp_path, monkeypatch):
    """A one-module project and a recorded file for it, `seed_design` pointed at them, the generation stubbed to read
    that module: (root, recorded data, generation calls)."""
    root = tmp_path / "project"
    (root / "experiments/demos").mkdir(parents=True)
    (root / "experiments/demos/predictions.json").write_text("{}", encoding="utf-8")
    (root / "experiments/a.py").write_text("A = 1\n", encoding="utf-8")
    first = seed_design.key(root, ["experiments/a.py"])
    committed = json.loads(seed_design.RESULTS.read_text(encoding="utf-8"))
    data = {**committed, "environment": {"numpy": {"version": "0.0.0"}}, "inputs": first,
            "generated": {"revision": "0" * 40, "inputs": first}}
    results, protocol = tmp_path / "seed_designs.json", tmp_path / "PROTOCOL.md"
    results.write_text(json.dumps(data), encoding="utf-8")
    protocol.write_text(seed_design.render(data) + "\n", encoding="utf-8")
    calls = []

    def execute(where, *args):
        calls.append(where)
        return {"results": data["results"], "files": ["experiments/a.py"]}

    monkeypatch.setattr(seed_design, "ROOT", root)
    monkeypatch.setattr(seed_design, "RESULTS", results)
    monkeypatch.setattr(predictions, "PROTOCOL", protocol)
    monkeypatch.setattr(seed_design, "execute", execute)
    monkeypatch.setattr(provenance, "head", lambda *_: "1" * 40)
    monkeypatch.setattr(provenance, "checkout", lambda _, revision, destination: shutil.copytree(
        root, destination, dirs_exist_ok=True))
    return root, data, calls


def test_rekey_runs_the_generating_side_once_per_revision_and_environment(stamped, monkeypatch):
    current, results, data = stamped
    ran = []

    def execute(where, *args):
        ran.append(where)
        return {"results": {"cell": 1}, "files": list(data["inputs"])}

    monkeypatch.setattr(seed_design, "execute", execute)
    for _ in range(2):
        assert seed_design.main(["rekey", "--workers", "2"]) == 0
    assert len(ran) == 3       # the generating side once, ours twice
    monkeypatch.setattr(provenance, "environment", lambda: {"numpy": {"version": "0.0.0"}})
    assert seed_design.main(["rekey", "--workers", "2"]) == 0 and len(ran) == 5
    stored = json.loads(results.read_text(encoding="utf-8"))
    stored["generated"]["revision"] = "1" * 40
    results.write_text(json.dumps(stored), encoding="utf-8")
    assert seed_design.main(["rekey", "--workers", "2"]) == 0 and len(ran) == 7


def test_a_different_environment_does_not_fail_the_freshness_check(mini):
    """The recorded environment names where the numbers were generated; the check is on the code key only."""
    assert provenance.environment() != mini[1]["environment"]
    assert seed_design.main(["check"]) == 0


def test_generate_refuses_numbers_from_another_environment_unless_it_is_the_reference(mini):
    root, data, calls = mini
    with pytest.raises(SystemExit, match="refusing to write numbers"):
        seed_design.main(["generate"])
    assert not calls and json.loads(seed_design.RESULTS.read_text(encoding="utf-8")) == data
    assert seed_design.main(["generate", "--reference"]) == 0
    found = json.loads(seed_design.RESULTS.read_text(encoding="utf-8"))
    assert found["environment"] == provenance.environment() and found["generated"]["revision"] == "1" * 40
    assert found["inputs"] == found["generated"]["inputs"] == seed_design.key(root, ["experiments/a.py"])
    assert seed_design.main(["check"]) == 0


def test_generate_on_the_recorded_environment_writes(mini, monkeypatch):
    root, data, calls = mini
    monkeypatch.setattr(provenance, "environment", lambda: data["environment"])
    assert seed_design.main(["generate"]) == 0 and len(calls) == 1 and calls[0] != root    # on its snapshot


@pytest.mark.parametrize("command", [["generate", "--reference"], ["rekey", "--workers", "2"]])
@pytest.mark.parametrize("edit", ["vanishes and comes back", "changes"])
def test_generation_reads_a_snapshot_of_the_commit_not_the_working_tree(mini, monkeypatch, tmp_path, edit, command):
    """A file a worker reads vanishes from the working tree before the trace is collected and comes back before the
    clean-tree check, or changes meanwhile: the run read the commit's snapshot, so the stamped key records the file at
    its committed content (reading the working tree would omit it or record the edit)."""
    root, data, calls = mini
    path = root / "experiments/a.py"
    text = path.read_text(encoding="utf-8")
    committed = seed_design.key(root, ["experiments/a.py"])
    commit = shutil.copytree(root, tmp_path / "commit")
    monkeypatch.setattr(provenance, "checkout", lambda _, revision, destination: shutil.copytree(
        commit, destination, dirs_exist_ok=True))
    captured, edited = [], []

    def head(*_):
        assert path.read_text(encoding="utf-8") == text      # the tree is clean when the revision is captured
        captured.append("1" * 40)
        return captured[-1]

    def edits(where, *args):
        """Read-only before the revision is captured (`rekey`'s generating side); the edit hits the current run."""
        if not captured:
            return {"results": data["results"], "files": ["experiments/a.py"]}
        edited.append(where)
        if edit == "changes":
            path.write_text("A = 2\n", encoding="utf-8")
            files = ["experiments/a.py"]
        else:
            path.unlink()
            files = [f for f in ["experiments/a.py"] if (where / f).is_file()]     # as `provenance.owned` collects
            path.write_text(text, encoding="utf-8")
        return {"results": data["results"], "files": files}

    monkeypatch.setattr(provenance, "head", head)
    monkeypatch.setattr(seed_design, "execute", edits)
    assert seed_design.main(command) == 0
    assert len(edited) == 1     # the current run saw the edit
    assert (seed_design.key(root, ["experiments/a.py"]) != committed) == (edit == "changes")
    found = json.loads(seed_design.RESULTS.read_text(encoding="utf-8"))
    assert found["inputs"] == found["generated"]["inputs"] == committed


def test_rekey_needs_a_clean_tree(stamped, monkeypatch):
    current, results, data = stamped

    def dirty(*_):
        raise SystemExit("tracked files are modified")

    monkeypatch.setattr(provenance, "head", dirty)
    with pytest.raises(SystemExit, match="tracked files are modified"):
        seed_design.main(["rekey", "--workers", "2"])
    assert json.loads(results.read_text(encoding="utf-8")) == data


def test_rekey_leaves_protocol_alone(stamped, tmp_path, monkeypatch):
    protocol = tmp_path / "PROTOCOL.md"
    protocol.write_text("untouched", encoding="utf-8")
    monkeypatch.setattr(predictions, "PROTOCOL", protocol)
    assert seed_design.main(["rekey", "--workers", "2"]) == 0
    assert protocol.read_text(encoding="utf-8") == "untouched"
