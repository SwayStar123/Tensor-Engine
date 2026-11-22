from dataclasses import asdict
import json

import pytest

from experiments.release import arms, coord, seeds
from tests.release_coord import LLAMA_WIDTHS, _run_coord, _sample_cache


VANISHING_WIDTHS = LLAMA_WIDTHS[:-1]    # Llama's widths short of 4096, whose CPU measurement takes about a minute


def _vanishing(power):
    """`arms.build` with the lr shrinking like width^-power (Adam's update with it)."""
    build = arms.build

    def vanishing(cfg, **options):
        model, groups, info = build(cfg, **options)
        for group in groups:
            group["lr"] *= (cfg.mup_base_width / cfg.width) ** power
        return model, groups, info
    return vanishing


def _vanishing_run(tmp_path, power, seeds):
    """The engine arm at VANISHING_WIDTHS, its lr shrinking like width^-power, at ``seeds`` seeds, rows only (a
    diagnostic without module_conformance): its rows, every change row's slope check holding and its law fitted."""
    _, result = _run_coord(tmp_path, ",".join(map(str, VANISHING_WIDTHS)), 2, seeds, ARMS=("engine",),
                           build=_vanishing(power), skip_conformance=True)
    changes = _changes(result["criteria"])
    assert changes and all(row["slope_failure"] is None and row["low_side"] for row in changes)
    return result["criteria"]


def _changes(rows):
    return [row for row in rows if row["quantity"] == "delta"]


def test_coord_low_side_fails_an_engine_arm_whose_update_vanishes_fast(tmp_path):
    """The low side fires on a measured run: the engine arm with lr ~ width^-1 keeps every change row under the upper
    check and fails the low side's t-test on each at 3 seeds."""
    rows = _vanishing_run(tmp_path, 1.0, 3)
    assert all(fit["t"] < fit["threshold"] and not fit["passed"] for row in _changes(rows) for fit in row["low_side"])
    assert not any(row["passed"] for row in _changes(rows))


VANISHING_LOOKS = {"llama": (8, 16)}    # `coord.LOOKS` patched: looks of 8, 12 and 16 seeds


@pytest.fixture(scope="module")
def decay_samples():
    """Share measurements when the two mutant gates request the same power and sample."""
    samples = {}

    def key(args, cfg, traced, positions):
        return (args.device, args.steps, json.dumps(asdict(cfg), sort_keys=True),
                tuple(traced.stacks.items()), tuple(positions.items()))

    def at_power(power):
        if power not in samples:
            samples[power] = _sample_cache(key)
        return samples[power]

    return at_power


def _vanishing_gate(tmp_path, power, **patches):
    """The sequential gate (`--gate`, a check: rows only) on the engine arm at VANISHING_WIDTHS, its lr shrinking
    like width^-power, at VANISHING_LOOKS; (exit code, JSON)."""
    return _run_coord(tmp_path, ",".join(map(str, VANISHING_WIDTHS)), 2, gate=True, ARMS=("engine",),
                      build=_vanishing(power), skip_conformance=True, LOOKS=VANISHING_LOOKS, **patches)


@pytest.mark.slow
def test_the_gate_fails_an_update_vanishing_like_the_decay_and_excludes_the_decay_of_the_unscaled_one(
    tmp_path, decay_samples
):
    """The negative and positive controls through the sequential procedure (a check, rows only, at the registered
    design and VANISHING_WIDTHS, where the design certifies too; the refusal is patched only because the widths are not
    the registered ones). The engine arm with lr ~ width^-0.3 (its change rows RMS ~ their law times n^-0.3) passes no
    look and fails: the residual stream's change, its crossovers below the window (d⊙K ∩ K = ∅ certified), fails by
    its lack of fit, a fail-class test. The unscaled arm fails no test and passes. On the logits' change the decay
    exclusion separates the arms at every look: it rejects for the unscaled arm (certified) and not for the mutant."""
    code, mutant = _vanishing_gate(tmp_path / "mutant", 0.3, run_sample=decay_samples(0.3))
    _, unscaled = _vanishing_gate(tmp_path / "unscaled", 0.0)
    assert mutant["kind"] == "check" and mutant["verdict"] == "FAIL" and code == 1
    assert "PASS" not in [look["verdict"] for look in mutant["looks"]]
    assert any(reason.startswith("engine delta blocks.stream: lack of fit rejects")
               for reason in mutant["looks"][-1]["reasons"])
    assert unscaled["verdict"] == "PASS" and unscaled["looks"][-1]["verdict"] == "PASS"
    for result, excluded in ((mutant, False), (unscaled, True)):
        for look in result["looks"]:
            rows = {row["tensor"]: row for row in _changes(look["criteria"])}
            (fit,) = rows["out.weight"]["low_side"]
            assert fit["decay"]["D2_rejects"] is excluded and fit["passed"]
            assert all(row["slope_failure"] is None for row in rows.values())
            assert not any(row["low_side"][0]["D2_rejects"] for name, row in rows.items()
                           if result is unscaled or name != "blocks.stream")


@pytest.mark.slow
@pytest.mark.parametrize("power", [0.6, 0.9])
def test_the_gate_passes_no_look_of_an_update_vanishing_faster_than_the_decay(tmp_path, power):
    """The negative control beyond H_dec: the engine arm with lr ~ width^-power, power above DECAY, at
    VANISHING_LOOKS. Its change rows lie outside K and outside d⊙K but inside the decay bound's null
    (`coord.decay_contrast`): no look passes and the check fails."""
    code, mutant = _vanishing_gate(tmp_path, power)
    assert [look["verdict"] for look in mutant["looks"]].count("PASS") == 0
    assert mutant["verdict"] == "FAIL" and code == 1


@pytest.mark.slow
def test_the_unscaled_engine_arm_passes_at_the_looks_its_selector_pilot_plans(tmp_path, decay_samples):
    """The positive control (rows only, VANISHING_WIDTHS, the registered design): the unscaled engine arm's selector
    pilot (`coord.py --selector`, its own seeds) plans n0 and the cap by the registered rule (`seeds.plan`); at those
    looks the unscaled arm passes, and the arm with lr ~ width^-DECAY passes no look and fails."""
    widths = ",".join(map(str, VANISHING_WIDTHS))
    engine = dict(ARMS=("engine",), skip_conformance=True)
    _, pilot = _run_coord(tmp_path / "selector", widths, 2, selector=True, **engine)
    plan = seeds.plan(pilot)
    assert not isinstance(plan, str), plan
    looks = {"llama": (plan["n0"], plan["cap"])}
    _, unscaled = _run_coord(tmp_path / "unscaled", widths, 2, gate=True, LOOKS=looks, **engine)
    power = float(coord.DECAY)
    code, mutant = _run_coord(tmp_path / "mutant", widths, 2, gate=True, LOOKS=looks,
                              build=_vanishing(power), run_sample=decay_samples(power), **engine)
    assert unscaled["schedule"] == plan["looks"] and unscaled["verdict"] == "PASS", unscaled["looks"][-1]["reasons"]
    assert [look["verdict"] for look in mutant["looks"]].count("PASS") == 0
    assert mutant["verdict"] == "FAIL" and code == 1
