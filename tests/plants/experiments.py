"""Plants of the experiments' gates and verdicts: the fuzzer's gate, under-statement judge, mutants and controls, the
clocks' calibration gates, the paired verdicts and release gate 1a.1."""
from __future__ import annotations

import dataclasses
import random
from fractions import Fraction

import numpy as np

from experiments import verdicts
from experiments.fuzz import clocks, controls, gate, mutants, run, understate
from experiments.fuzz.graphs import OPTIMIZERS, random_recipe
from experiments.release import collect, coord
from tests.plants import Plant
from tests.release_coord import NOISE, _mix_reaches, _ratios
from tests.test_fuzz_clocks import _rate
from tests.test_fuzz_gate import slope, synthetic
from tests.test_fuzz_understate import entry_of, reproducer_of, verdict
from tests.test_release_paired import AXIS, ENDS, TAU

ADAM = OPTIMIZERS["adam"]
CONTROL = next(c for c in controls.CONTROLS if c.name == "first_matching_axis")   # a fast witness silent on master
OTHER = next(c for c in controls.CONTROLS if c.name == "copy_axis_clt")            # a recipe its plant leaves alone


def _stat(offset: float, sd: float, seed: int = 2) -> gate.SlopeStat:
    """A width quantity whose engine exponent is 0 and whose executed slope is ``offset``."""
    return synthetic(np.random.default_rng(seed), slope(offset), sd)


def _quantities(offset: float) -> list[gate.SlopeStat]:
    """An agreeing quantity and one whose executed slope is ``offset`` (sd 0.1)."""
    return [_stat(0.0, 0.1, 3), _stat(offset, 0.1)]


def _fires(found: list) -> bool:
    return any(v.verdict in gate.FIRES for v in found)


def _flags(findings: list) -> bool:
    return any(f.verdict in understate.FLAGS for f in findings)


def _screened(plant: str | None) -> list:
    with understate.planted(plant):
        return understate.screen(CONTROL.witness, ADAM, CONTROL.axis)


def _entry(offset: float) -> dict:
    """A stored confirmation of a candidate screened ``under`` whose fresh seeds show ``offset``."""
    return entry_of(_stat(offset, 0.02), "under")


_UNDER, _AGREE = verdict(_stat(0.5, 0.02)), verdict(_stat(0.0, 0.02))


def _recover(offset: Fraction) -> mutants.Recovery:
    return mutants.recover(mutants.Mutant("act", "forward", offset), mutants.config("mlp", "adam"), gate.CALIBRATED,
                           frozenset())


def _calibration(lion_ratio: float) -> dict:
    """A base whose null passed and whose heavy-ball null case is ``force/fixed_batch``, Lion's spread ratio given."""
    spread = {f"{f}/{k}": {"ratio": lion_ratio} for f, k in clocks.distinct_cases()}
    entry = {"gate": None, "null_cases": ["force/fixed_batch"], "lion_spread": spread}
    return {"inflation": 1.55, "bases": {"B=1,K=1024": entry}}


def _power(weak: bool) -> dict:
    """A base's power at every planted offset: 20 of 20 runs fired, the first offset's 10 of 20 if ``weak``."""
    return {"power": [{"offset": o, **_rate(10 if weak and i == 0 else 20, 20)} for i, o in enumerate(clocks.OFFSETS)]}


def _paired(gaps: list[float]) -> tuple[dict, dict]:
    reference = {seed: 1.0 + 0.01 * seed for seed in range(len(gaps))}
    return {seed: loss + gap for (seed, loss), gap in zip(reference.items(), gaps)}, reference


def _drift(rate: float) -> dict:
    """`verdicts.drift_tost` on 5 seeds of vertices drifting ``rate`` octaves per doubling (noise 0.01)."""
    rng = np.random.default_rng(4)
    vertices = rate * (np.asarray(AXIS) - 9.5) + 0.01 * rng.standard_normal((5, len(AXIS)))
    return verdicts.drift_tost(AXIS, vertices, ENDS, TAU)


LLAMA = _ratios("llama")


def _power_law(shift: float, seed: int = 9) -> np.ndarray:
    """10 seeds of RMS ~ n^shift at Llama's widths (`NOISE`)."""
    return np.asarray(LLAMA) ** shift * (1 + NOISE * np.random.default_rng(seed).standard_normal((10, len(LLAMA))))


def _law_fit(holds: bool) -> dict:
    """The low-side fit of RMS² = a + b/n (`tests/test_release_stage1_hotelling.py`) on data that follows it, or on
    RMS ~ n^-0.3."""
    noise = _power_law(0.0)
    rms = np.sqrt(0.1 + 0.1 / np.asarray(LLAMA)) * noise if holds else np.asarray(LLAMA) ** -0.3 * noise
    return coord.low_side(0.0, 2, [0.5], LLAMA, rms)


def _decay_bound(shift: float) -> bool:
    """The open-side decay bound of a row no crossover reaches (e = 1/2) at the first look's pass level, its RMS moved
    by n^shift; the registered decay is n^-DECAY."""
    rms = _power_law(0.5 + shift, seed=5)[:8]
    bound = coord.decay_contrast(None, None, Fraction(1, 2), LLAMA, rms, "open", None)
    return coord.decay_bound_rejects(bound, coord.pass_level(0))


def _coord_result(drop: bool) -> dict:
    """A passing coord JSON: a passing row per arm, quantity and gated tensor; ``drop``: its last row missing."""
    rows = [{"arm": arm, "quantity": q, "tensor": "t", "passed": True} for arm in coord.ARMS for q in coord.QUANTITIES]
    return {"passed": True, "conformance_failures": [], "conformance_underpowered": [],
            "gated": {arm: ["t"] for arm in coord.ARMS}, "criteria": rows[:-1] if drop else rows}


PLANTS = {
    "experiments.fuzz.gate:Gate.judge": Plant(lambda: gate.CALIBRATED.judge(_quantities(0.5)),
                                              lambda: gate.CALIBRATED.judge(_quantities(0.0)), fired=_fires),
    "experiments.fuzz.gate:fires": Plant(lambda: gate.fires(gate.CALIBRATED, _quantities(0.5)),
                                         lambda: gate.fires(gate.CALIBRATED, _quantities(0.0))),
    "experiments.fuzz.mutants:recover": Plant(lambda: _recover(mutants.HALF), lambda: _recover(Fraction(0)),
                                               slow=True),
    "experiments.fuzz.controls:changed": Plant(
        lambda: controls.changed(CONTROL.name, CONTROL.witness, ADAM),
        lambda: controls.changed(CONTROL.name, OTHER.witness, ADAM)),
    "experiments.fuzz.understate:screen": Plant(lambda: _screened(CONTROL.name), lambda: _screened(None),
                                                fired=_flags, slow=True),
    "experiments.fuzz.understate:judge_entry": Plant(
        lambda: understate.judge_entry(_entry(0.5), 1), lambda: understate.judge_entry(_entry(0.0), 1),
        fired=lambda found: found is not None and found.verdict in understate.FLAGS),
    "experiments.fuzz.understate:confirmation_kind": Plant(lambda: understate.confirmation_kind(_UNDER, _UNDER),
                                                           lambda: understate.confirmation_kind(_UNDER, _AGREE)),
    "experiments.fuzz.understate:confirms": Plant(lambda: understate.confirms(_UNDER, _UNDER),
                                                  lambda: understate.confirms(_UNDER, _AGREE)),
    "experiments.fuzz.understate:candidates": Plant(
        lambda: understate.candidates({"findings": [dataclasses.asdict(_UNDER)]}),
        lambda: understate.candidates({"findings": [dataclasses.asdict(_AGREE)]}), fired=bool),
    "experiments.fuzz.understate:reproduced": Plant(
        lambda: understate.reproduced(reproducer_of(_entry(0.5)), 1),
        lambda: understate.reproduced(reproducer_of(_entry(0.0)), 1), fired=bool),
    "experiments.fuzz.understate:check_budget": Plant(
        lambda: understate.check_budget(random_recipe(random.Random(13)), "width", 1024),
        lambda: understate.check_budget(random_recipe(random.Random(13)), "width", run.RATIOS[-1]),
        raises=understate.BudgetError),
    "experiments.fuzz.clocks:gate": Plant(lambda: clocks.gate(_rate(30, 40), _rate(30, 40)),
                                          lambda: clocks.gate(_rate(0, 60), _rate(60, 60))),
    "experiments.fuzz.clocks:power_gate": Plant(lambda: clocks.power_gate(_power(weak=True)),
                                                lambda: clocks.power_gate(_power(weak=False))),
    "experiments.fuzz.clocks:row_gate": Plant(
        lambda: clocks.row_gate(_calibration(2.0), None, "force", "fixed_batch", "B=1,K=1024"),
        lambda: clocks.row_gate(_calibration(1.0), None, "force", "fixed_batch", "B=1,K=1024")),
    "experiments.verdicts:non_inferior": Plant(
        lambda: verdicts.non_inferior(*_paired([float("nan"), -0.002, -0.001, -0.0015]), 0.01),
        lambda: verdicts.non_inferior(*_paired([-0.002, -0.001, 0.0, -0.0015]), 0.01)),
    "experiments.verdicts:equivalent": Plant(
        lambda: verdicts.equivalent(*_paired([0.05, 0.06, 0.055, 0.052]), 0.01),
        lambda: verdicts.equivalent(*_paired([-0.002, 0.001, 0.0, -0.0015]), 0.01)),
    "experiments.verdicts:within": Plant(lambda: _drift(4 * TAU)["fixed"], lambda: _drift(0.0)["fixed"]),
    "experiments.release.coord:check_family": Plant(
        lambda: coord.check_family({"ratios": LLAMA, "mix": {"atoms": [[("1", 2.0)] * 12] * 400}}),
        lambda: coord.check_family({"ratios": LLAMA, "mix": coord.mix_atoms(_mix_reaches(2))}), raises=ValueError),
    "experiments.release.coord:decay_bound_rejects": Plant(lambda: _decay_bound(-2 * float(coord.DECAY)),
                                                           lambda: _decay_bound(0.0)),
    "experiments.release.coord:lack_of_fit_fails": Plant(
        lambda: coord.lack_of_fit_fails(coord.lack_of_fit(_law_fit(False), 0.05)),
        lambda: coord.lack_of_fit_fails(coord.lack_of_fit(_law_fit(True), 0.05))),
    "experiments.release.coord:fit_passes": Plant(lambda: coord.fit_passes(_law_fit(False), 0.05, 0.05),
                                                  lambda: coord.fit_passes(_law_fit(True), 0.05, 0.05)),
    "experiments.release.collect:coord_passed": Plant(lambda: collect.coord_passed(_coord_result(drop=True)),
                                                      lambda: collect.coord_passed(_coord_result(drop=False))),
}
