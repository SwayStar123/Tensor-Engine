"""Gate 2.1's power tooling at the demos' design (`experiments.demos.power`): the design is the demos', its runs and
decisions go through `plan` (`plan.width_gate`, `plan.look`), and the command prints its table."""
import random
from types import SimpleNamespace

import numpy as np
import pytest

from experiments import coupled_optimum, verdicts
from experiments.demos import plan, power
from experiments.release import sweep

LAW = SimpleNamespace(widths=plan.WIDTHS, offsets=power.DESIGN.offsets)


def _quadratic(drift=0.0, noise=0.0, at=None):
    """loss(k, lr, seed): 1 + 2(lr − optimum_k)², optimum_k the Engine's centre (or ``at``) + ``drift`` k, plus
    reproducible per-run noise of sd ``noise``."""
    centre = power.centre("engine") if at is None else at

    def loss(k, lr, seed):
        return 1 + 2 * (lr - centre - drift * k) ** 2 + random.Random(f"{k} {lr} {seed}").gauss(0, noise)
    return loss


def test_design_is_the_demos_tau_widths_and_proxy_grid():
    design = power.DESIGN
    assert design.tau == plan.TAU == verdicts.drift_tolerance(3) and design.widths == plan.WIDTHS
    for arm in ("engine", "sp"):
        assert design.centre(arm) == sweep.PROTOCOL["centres"]["llama"][arm]
    assert list(design.grid) == sweep.half_grid(0.0, plan.POINTS["proxy"])
    edge = 2 * plan.EXTENSION_ROUNDS    # every extension round's two points past an edge, at the proxy and at a width
    reach = 0.5 * (plan.POINTS["proxy"] // 2 + edge + plan.POINTS["width"] // 2 + edge)
    assert design.offsets[0] == -reach and design.offsets[-1] == reach
    assert design.looks() == plan.LOOKS and design.decide is power.decide


def test_decision_centres_the_width_grids_on_the_proxy_optimum():
    """Optimum 2.5 octaves above the Engine's release centre at every width, compared seeds' curves a constant apart:
    seed 1's proxy grid is the 9 points around the centre, its best the edge, so the extension runs and the proxy
    optimum is 2.5; the wider widths' 7-point grids centre there (not on the release centre), the compared seeds run
    seed 1's blocks, and the gate shows the optimum fixed."""
    centre, n, asked = power.centre("engine"), 3, []

    def loss(k, lr, seed):
        asked.append((plan.WIDTHS[k], lr, seed))
        return 1 + 2 * (lr - centre - 2.5) ** 2 + 1e-3 * seed

    passed, blocks, look = power.DESIGN.decide(LAW, (n,), "engine", loss)
    first = {width: sorted(lr for w, lr, seed in asked if (w, seed) == (width, 1)) for width in plan.WIDTHS}
    assert first[plan.PROXY] == sweep.half_grid(centre, plan.POINTS["proxy"]) + [centre + 2.5, centre + 3]
    for width in plan.WIDTHS[1:]:
        assert first[width] == sweep.half_grid(centre + 2.5, plan.POINTS["width"])
    for width, block in zip(plan.WIDTHS, blocks):
        assert block == first[width] and centre + 2.5 in block    # seed 1's finite curve: its whole grid
        for seed in range(2, n + 2):
            assert sorted(lr for w, lr, s in asked if (w, s) == (width, seed)) == block
    assert {seed for _, _, seed in asked} == set(range(1, n + 2))
    assert passed and look == 0


def test_decide_passes_a_fixed_optimum_and_fails_one_drifting_three_tau():
    """The Engine's gate ("none": TOST within ±τ) at 8 compared seeds and the whole level, noise sd 1e-3: a fixed
    optimum passes; one moving 3τ per doubling fails (by the test: its curves bracket an optimum at every width)."""
    passed, blocks, look = power.decide(LAW, (8,), "engine", _quadratic(noise=1e-3))
    assert passed and look == 0 and len(blocks) == len(plan.WIDTHS)
    passed, blocks, look = power.decide(LAW, (8,), "engine", _quadratic(drift=3 * plan.TAU, noise=1e-3))
    assert not passed and look == 0 and all(blocks)


def test_decide_at_the_registered_looks_is_the_sequential_gate_and_no_other_schedule_is_decided():
    """At `plan.LOOKS` the verdict and the stopping look are `sequential`'s; the demos have no levels for any other
    schedule of more than one look."""
    for loss in (_quadratic(), _quadratic(drift=plan.TAU, noise=0.02)):
        passed, blocks, look = power.decide(LAW, plan.LOOKS, "engine", loss)
        expected, n, _ = power.sequential(LAW, "engine", loss)
        assert passed == expected and plan.LOOKS[look] == n and len(blocks) == len(plan.WIDTHS)
    with pytest.raises(ValueError, match=r"\(8, 40\)"):
        power.decide(LAW, (8, 40), "engine", _quadratic())


def test_sequential_stops_at_the_first_look_on_a_clean_fixed_optimum_and_runs_to_the_last_at_tau():
    """A noiseless fixed optimum passes at look 8's share; an optimum drifting ±τ per doubling (the null's edge) with
    noise sd 0.02 passes no look's share and spends every compared seed."""
    assert power.sequential(LAW, "engine", _quadratic())[:2] == (True, plan.LOOKS[0])
    for drift in (plan.TAU, -plan.TAU):
        passed, n, blocks = power.sequential(LAW, "engine", _quadratic(drift=drift, noise=0.02))
        assert (passed, n) == (False, plan.LOOKS[-1]) and None not in blocks


def test_runs_leaves_no_block_where_seed_one_is_beyond_its_grid():
    """Width 1024's seed 1 falls through every extension (`plan.BeyondGrid`): its block is None and no compared seed
    runs there; the other widths keep seed 1's finite grid and their compared seeds. `power.fixed` and
    `power.sequential` keep the None (decided without the test); `power.decide` reads the law's offsets there."""
    quadratic = _quadratic()
    beyond = plan.WIDTHS.index(1024)
    loss = lambda k, lr, seed: 1 + lr if k == beyond else quadratic(k, lr, seed)
    rows, blocks = power.runs(LAW, 2, "engine", loss)
    assert blocks[beyond] is None and all(block for k, block in enumerate(blocks) if k != beyond)
    seeds = {width: {row["seed"] for row in rows if row["width"] == width} for width in plan.WIDTHS}
    assert seeds[1024] == {1} and all(seeds[width] == {1, 2, 3} for width in plan.WIDTHS if width != 1024)
    first = sorted(row["log2_lr"] for row in rows if row["width"] == 1024)
    assert len(first) == plan.POINTS["width"] + 2 * plan.EXTENSION_ROUNDS
    passed, fixed_blocks, fixed_rows, tested = power.fixed(LAW, 2, "engine", loss)
    assert (passed, tested) == (False, False) and fixed_blocks == blocks and fixed_rows == rows    # decided untested
    passed, truth_blocks, look = power.decide(LAW, (2,), "engine", loss)
    assert not passed and look == 0    # the gate's "none" (`power.GATE`): an optimum beyond the grid is a FAIL
    assert truth_blocks[beyond] == list(power.centre("engine") + LAW.offsets)
    assert [b for k, b in enumerate(truth_blocks) if k != beyond] == [b for k, b in enumerate(blocks) if k != beyond]
    assert power.sequential(LAW, "engine", loss)[2][beyond] is None


def test_command_prints_a_quiet_laws_known_counts(monkeypatch, capsys):
    """A cubic law at noise sd 1e-6 under the demos' design: 0.95 power from 2 compared seeds, every drift-0 draw
    passes (the first column after the law's name is the seeds for 0.95 power; `CALIBRATION_HEADER`'s follow)."""
    monkeypatch.setitem(coupled_optimum.CALIBRATION_LAWS, "cubic", dict(shape=lambda k, x: 1 + 2 * x**2, sd=1e-6,
                                                                        tilt=0.0))
    assert power.main(["--reps", "80", "--null-reps", "20", "--laws", "cubic"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith(f"τ = {plan.TAU:.4g}, curves at log₂ [8.0, 9.0, 10.0, 11.0], 80 draws (20 per size cell)")
    assert f"looks at compared seeds {' / '.join(map(str, plan.LOOKS))}" in lines[0]
    header, rule, row = lines[-4:-1]
    names = [cell.strip() for cell in coupled_optimum.CALIBRATION_HEADER.split("|")[1:-1]]
    assert header.startswith("| law | seeds for 0.95 power [band] | fixed at +τ")
    assert header.count("|") == rule.count("|") == row.count("|")
    cells = [cell.strip() for cell in row.split("|")[1:-1]]
    assert len(cells) == len(names) + 1
    assert cells[:2] == ["cubic", "2 [2, 2]"] and cells[1 + names.index("drift-0 pass")].startswith("1.000")


def test_an_optimum_beyond_the_extended_grid_decides_as_the_analysis_does(monkeypatch):
    """Loss monotone in lr above the proxy: seed 1's best stays an edge through every extension round
    (`plan.BeyondGrid`). Below the grid passes a gate on a predicted fall (`plan.CONSISTENT`, SP's) and nothing else
    does; "none" (the Engine's centre) fails either way. Monotone at the proxy too: no optimum to transfer, so no gate
    passes. The truth is then read on the law's whole offsets. The gate is `power.GATE`, not the registered one."""
    monkeypatch.setattr(plan, "expected_drift", lambda variant, arm: pytest.fail("read the registered prediction"))
    cases = [(arm, gate, sign, proxy, gate == "falls" and sign == 1 and not proxy)
             for arm, gate in (("sp", "falls"), ("engine", "none")) for sign in (1, -1) for proxy in (False, True)]
    for arm, gate, sign, proxy, expected in cases:
        monkeypatch.setattr(power, "GATE", gate)
        asked = []

        def loss(k, lr, seed):
            asked.append((k, lr, seed))
            return 1 + sign * lr if k or proxy else 1 + 2 * (lr - power.centre(arm)) ** 2

        passed, blocks, look = power.DESIGN.decide(LAW, (2,), arm, loss)
        assert passed == expected and look == 0, (arm, sign, proxy)
        whole = list(power.centre(arm) + LAW.offsets)
        assert blocks[1:] == [whole] * (len(plan.WIDTHS) - 1) and (blocks[0] == whole) == proxy
        k, points = (0, plan.POINTS["proxy"]) if proxy else (len(plan.WIDTHS) - 1, plan.POINTS["width"])
        first = sorted(lr for width, lr, seed in asked if (width, seed) == (k, 1))
        assert len(first) == points + 2 * plan.EXTENSION_ROUNDS    # seed 1's grid and every extension round
        assert (not proxy) == any(width for width, _, _ in asked)    # no proxy optimum: no wider width runs


def test_calibration_laws_diverge_from_the_designs_top_grid_point():
    """The divergent laws diverge from the registered grid's top point on: the proxy grid's (2 octaves) under the
    demos' design, W's (1.5) under the release's."""
    for found, top_point in ((power.DESIGN, 2.0), (coupled_optimum.RELEASE, 1.5)):
        assert found.grid[-1] == top_point
        top = found.offsets >= top_point
        diverge = coupled_optimum.calibration_law("diverge", 0.0, design=found)
        assert (diverge.diverge[:, top] == 0.15).all() and (diverge.diverge[:, ~top] == 0).all()
        mnar = coupled_optimum.calibration_law("mnar", 0.0, design=found)
        assert np.isfinite(mnar.ceiling[:, top]).all() and np.isinf(mnar.ceiling[:, ~top]).all()
