import numpy as np
import pytest

from experiments.release import coord
from tensor_engine import crossover, solve
from tests.release_coord import _coord_args, _judged, _seeds


@pytest.mark.slow
@pytest.mark.parametrize("arch", ["llama", "deepseek"])
def test_coord_config_reads_every_gated_change_one_sided(arch):
    """At the registered config no crossover along width moves the engine and mu-P arms' gated init scales (two-sided)
    and every gated change is lowered by some, all from identity claims of known base (one-sided; PROTOCOL 1a.1).
    DeepSeek's streams' hyper-connection mixer crossovers sit on a gain-1 cycle (`crossover.CYCLE_RATE`), so those two
    rows mix paths (`crossover.PATH_MIX`) and read their law to the order the widths identify (`coord.law_drops`).
    Read: the crossovers applying at the registered steps, which the law fits (step one's gate the design)."""
    for arm in ("engine", "mup"):
        args = _coord_args(log2_lr=-8 if arm == "engine" else -10)
        cfg = coord._config(args, arch, arm, coord.WIDTHS[arch][0], 1, list(coord.WIDTHS[arch]))
        traced, derivation = coord.reading(cfg)     # as the gate reads it: selections held
        reach = {key: kept for key, found in derivation.crossover_reach("width").items()     # what its law fits
                 if (kept := [r for r in found if r.crossover.applies(coord.STEPS)])}
        on_cycle = set()
        for name in coord.gated_positions(cfg, traced):
            assert ("forward", name) not in reach, (arm, name)
            direction, _, gaps, why, mixed = coord.row_law(reach[("delta", name)])
            assert why is None and direction == crossover.LOWERS, (arm, name, why)
            assert coord.law_drops(gaps, mixed, len(coord.WIDTHS[arch]))[2] is None, (arm, name, gaps)
            if any(r.cycle for r in reach[("delta", name)]):
                on_cycle.add(name)
                assert mixed, (arm, name)
            for r in reach[("delta", name)]:
                assert r.direction == crossover.LOWERS and r.coefficient is not None, (arm, name, str(r.crossover))
                assert r.crossover.kind == "identity" and r.crossover.crossover is not None, (arm, name, str(r))
        assert on_cycle == ({"enc.stream", "dec.stream"} if arch == "deepseek" else set()), (arm, on_cycle)


def test_coord_reads_every_row_of_an_arm_whose_evaluation_does_not_settle_as_undetermined():
    """DeepSeek's SP arm: each sweep multiplies its streams' changes by a width factor (a growth proved constant,
    `solve._jump`), so the evaluation has no fixed point and is refused (`solve.Unsettled`). Every row is undetermined
    with the refusal's own reasons and fails (not a violated requirement: not reported); its slope is still measured."""
    widths = [128, 256]
    cfg = coord._config(_coord_args(arch="deepseek", log2_lr=-10), "deepseek", "sp", widths[0], 1, widths)
    traced, refusal = coord.reading(cfg)
    assert isinstance(refusal, solve.Unsettled)
    assert any(why.startswith("residual stream changes diverge") for why in refusal.unsettled)
    keys = [(quantity, name) for quantity in coord.QUANTITIES for name in coord.gated_positions(cfg, traced)]
    rng = np.random.default_rng(0)
    rms = {width: {key: _seeds(float(width), rng) for key in keys} for width in widths}
    rows = _judged("sp", refusal, widths, rms)
    assert list(rows) == keys
    ratios = np.log([width / widths[0] for width in widths])
    for key, row in rows.items():
        assert row["undetermined"].startswith("an evaluation did not settle; no reading is taken off it: ")
        assert row["undetermined"].endswith("; ".join(refusal.unsettled))
        assert row["predicted"] is None and row["passed"] is False and row["reported"] is False
        # the planted RMS's own log-log slope (the undetermined row's estimator), exactly
        assert row["measured"] == float(np.polyfit(ratios, np.log([np.mean(rms[w][key]) for w in widths]), 1)[0])
