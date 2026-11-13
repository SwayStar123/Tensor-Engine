"""Gate 2.1's power tooling at the demos' design (`experiments.demos.power`): the design is the demos' and the command
prints its table."""
from types import SimpleNamespace

import numpy as np

from experiments import coupled_optimum, verdicts
from experiments.demos import plan, power
from experiments.release import sweep


def test_design_is_the_demos_tau_widths_and_proxy_grid():
    design = power.DESIGNS["width"]
    assert design.tau == plan.TAU == verdicts.drift_tolerance(3) and design.widths == plan.WIDTHS
    for arm in ("engine", "sp"):
        assert design.centre(arm) == sweep.PROTOCOL["centres"]["llama"][arm]
    assert list(design.grid) == sweep.half_grid(0.0, plan.POINTS["proxy"])
    edge = 2 * plan.EXTENSION_ROUNDS    # every extension round's two points past an edge, at the proxy and at a width
    reach = 0.5 * (plan.POINTS["proxy"] // 2 + edge + plan.POINTS["width"] // 2 + edge)
    assert design.offsets[0] == -reach and design.offsets[-1] == reach


def test_decision_centres_the_width_grids_on_the_proxy_optimum():
    """Optimum 2.5 octaves above the Engine's release centre at every width, compared seeds' curves a constant apart:
    seed 1's proxy grid is the 9 points around the centre, its best the edge, so the extension runs and the proxy
    optimum is 2.5; the wider widths' 7-point grids centre there (not on the release centre), the compared seeds run
    seed 1's blocks, and the gate shows the optimum fixed."""
    centre, n, asked = power.centre("engine"), 3, []

    def loss(k, lr, seed):
        asked.append((plan.WIDTHS[k], lr, seed))
        return 1 + 2 * (lr - centre - 2.5) ** 2 + 1e-3 * seed

    passed, blocks, curves = power.DESIGNS["width"].decide(SimpleNamespace(widths=plan.WIDTHS), n, "engine", loss)
    first = {width: sorted(lr for w, lr, seed in asked if (w, seed) == (width, 1)) for width in plan.WIDTHS}
    assert first[plan.PROXY] == sweep.half_grid(centre, plan.POINTS["proxy"]) + [centre + 2.5, centre + 3]
    for width in plan.WIDTHS[1:]:
        assert first[width] == sweep.half_grid(centre + 2.5, plan.POINTS["width"])
    for width, block in zip(plan.WIDTHS, blocks):
        assert block == first[width] and centre + 2.5 in block    # seed 1's finite curve: its whole grid
        for seed in range(2, n + 2):
            assert sorted(lr for w, lr, s in asked if (w, s) == (width, seed)) == block
    assert {seed for _, _, seed in asked} == set(range(1, n + 2))
    assert passed and [grid for grid, _ in curves] == blocks


def test_command_prints_a_quiet_laws_known_counts(monkeypatch, capsys):
    """A cubic law at noise sd 1e-6 under the demos' design: 0.95 power from 2 compared seeds, every drift-0 draw
    passes."""
    monkeypatch.setitem(coupled_optimum.CALIBRATION_LAWS, "cubic", dict(shape=lambda k, x: 1 + 2 * x**2, sd=1e-6,
                                                                        tilt=0.0))
    assert power.main(["--designs", "width", "--reps", "80", "--counts", "2", "--laws", "cubic"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith(f"width: τ = {plan.TAU:.4g}, curves at log₂ [8.0, 9.0, 10.0, 11.0], 80 draws")
    header, rule, row = lines[-4:-1]
    assert header.startswith("| law | seeds for 0.95 power [band] | fixed at +τ")
    assert header.count("|") == rule.count("|") == row.count("|")
    cells = [cell.strip() for cell in row.split("|")[1:-1]]
    assert cells[:2] == ["cubic", "2 [2, 2]"] and cells[5] == "1.00"


def test_pair_design_is_the_granularity_pairs_two_proxy_curves():
    """The pair's curves are A's and B's proxy curves (`plan.PAIRS["granularity"]`) on log₂ granularity, two octaves
    apart, τ = h/4; with optima 2.5 octaves above the centre both run the proxy grid plus its extension, the compared
    seeds that block, and the optimum is shown fixed across the pair."""
    design = power.DESIGNS["pair"]
    assert power.PAIR == ("moe1", "moe4") and design.widths == (1, 4) and design.tau == verdicts.STEP / 4
    centre, asked = power.centre("engine"), []

    def loss(k, lr, seed):
        asked.append((k, lr, seed))
        return 1 + 2 * (lr - centre - 2.5) ** 2 + 1e-3 * seed

    passed, blocks, _ = design.decide(SimpleNamespace(widths=design.widths), 3, "engine", loss)
    extended = sweep.half_grid(centre, plan.POINTS["proxy"]) + [centre + 2.5, centre + 3]
    for k in (0, 1):
        assert sorted(lr for j, lr, seed in asked if (j, seed) == (k, 1)) == extended == blocks[k]
        for seed in (2, 3, 4):
            assert sorted(lr for j, lr, s in asked if (j, s) == (k, seed)) == extended
    assert passed


def test_an_optimum_beyond_the_extended_grid_decides_as_the_analysis_does():
    """Loss monotone in lr: seed 1's best stays an edge through every extension round (`plan.BeyondGrid`). Below the
    grid passes SP's falls test (`analyze.CONSISTENT`) on the width design and nowhere else; the Engine's fixed test
    fails either way; the pair reads it undetermined. The truth is then read on the law's whole offsets."""
    for name, arm, sign, expected in (("width", "sp", 1, True), ("width", "sp", -1, False),
                                      ("width", "engine", 1, False), ("pair", "sp", 1, False)):
        design = power.DESIGNS[name]
        law = SimpleNamespace(widths=design.widths, offsets=design.offsets)
        asked = []

        def loss(k, lr, seed):
            asked.append((k, lr, seed))
            return 1 + sign * lr

        passed, blocks, curves = design.decide(law, 2, arm, loss)
        assert passed == expected and curves is None
        assert blocks == [list(power.centre(arm) + design.offsets)] * len(design.widths)
        proxy = sorted(lr for k, lr, seed in asked if (k, seed) == (0, 1))
        grid = sweep.half_grid(power.centre(arm), plan.POINTS["proxy"])
        assert len(proxy) == len(grid) + 2 * plan.EXTENSION_ROUNDS and set(grid) < set(proxy)


def test_calibration_laws_diverge_from_the_designs_top_grid_point():
    """The divergent laws diverge from the registered grid's top point on: the proxy grid's (2 octaves) under the
    demos' designs, W's (1.5) under the release's."""
    for found, top_point in ((power.DESIGNS["width"], 2.0), (power.DESIGNS["pair"], 2.0), (coupled_optimum.RELEASE, 1.5)):
        assert found.grid[-1] == top_point
        top = found.offsets >= top_point
        diverge = coupled_optimum.calibration_law("diverge", 0.0, design=found)
        assert (diverge.diverge[:, top] == 0.15).all() and (diverge.diverge[:, ~top] == 0).all()
        mnar = coupled_optimum.calibration_law("mnar", 0.0, design=found)
        assert np.isfinite(mnar.ceiling[:, top]).all() and np.isinf(mnar.ceiling[:, ~top]).all()
