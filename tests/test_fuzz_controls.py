"""The under-statement fuzzer's negative controls (experiments/fuzz/controls.py): each plant re-introduces its bug on
its witness, a live bug fires on master, each witness has its bug's structure, and a planted hunt's detections are the
flags its plant adds. Judged by the hunt's own path (`understate.screen`)."""
import dataclasses

import numpy as np
import pytest

from experiments.fuzz import controls, understate
from experiments.fuzz.graphs import OPTIMIZERS, Recipe, build
from tensor_engine import lineage, provenance
from tensor_engine.primitives import bias, norm
from tests.test_fuzz_understate import SEEDS, planted_stat, verdict

pytestmark = pytest.mark.usefixtures("one_thread")

CONTROLS = {c.name: c for c in controls.CONTROLS}
PLANTED = sorted(name for name, c in CONTROLS.items() if c.plant is not None)
LIVE = sorted(name for name, c in CONTROLS.items() if c.plant is None)
SLOW = {"broadcast_bias", "fixed_norm_of_copies", "contract_of_copies"}       # 5-7 s each
OWNERS = (provenance, lineage, bias.Bias, norm.Norm)     # where the plants patch


def _marked(names):
    return [pytest.param(n, marks=pytest.mark.slow) if n in SLOW else n for n in names]


def shows(name: str, plant: bool) -> understate.Finding:
    """The witness's ``shows`` row at step 1, screened with or without the control's plant."""
    c = CONTROLS[name]
    with understate.planted(c.name if plant else None):
        found = understate.screen(c.witness, OPTIMIZERS[c.optimizer], c.axis)
    (row,) = [f for f in found if (f.quantity, f.name) == c.shows and f.step == 1]
    return row


@pytest.mark.parametrize("name", _marked(PLANTED))
def test_a_plant_makes_its_witness_under_state_where_the_engine_does_not(name):
    assert shows(name, plant=False).verdict not in understate.FLAGS
    assert shows(name, plant=True).verdict == "under"


@pytest.mark.parametrize("name", LIVE)
def test_a_live_bug_under_states_its_witness_on_master(name):
    assert shows(name, plant=False).verdict == "under"


def _snapshot():
    return [dict(vars(owner)) for owner in OWNERS]


@pytest.mark.parametrize("name", PLANTED)
def test_a_plant_patches_while_entered_and_restores_on_exit_and_on_an_exception(name):
    before = _snapshot()
    with CONTROLS[name].plant():
        assert _snapshot() != before
    assert _snapshot() == before
    with pytest.raises(RuntimeError), CONTROLS[name].plant():
        raise RuntimeError
    assert _snapshot() == before


@pytest.mark.parametrize("name", sorted(CONTROLS))
def test_a_witness_has_its_bug_s_structure(name):
    assert CONTROLS[name].pattern(build(CONTROLS[name].witness))


def test_detection_is_a_confirmed_group_the_plant_adds_on_a_seed_screened_unplanted(tmp_path, monkeypatch):
    """`understate.hunt` with stubbed measurements: every recipe's first op's forward fires under in both hunts, its
    gradient only inside the probe's plant; the planted hunt also screens a seed the unplanted one did not."""
    active = []

    class Probe:
        def __enter__(self):
            active.append(1)

        def __exit__(self, *exc):
            active.pop()

    monkeypatch.setattr(controls, "CONTROLS", (*controls.CONTROLS, dataclasses.replace(
        controls.CONTROLS[0], name="probe", plant=Probe)))
    rng = np.random.default_rng(3)

    def stats(recipe):
        forward = planted_stat(recipe, rng)
        return [forward] + [dataclasses.replace(forward, quantity="grad")] * bool(active)

    monkeypatch.setattr(understate, "screen", lambda recipe, optimizer, axis, judge=understate.CONFIRMATION:
                        [verdict(s, judge) for s in stats(recipe)])
    monkeypatch.setattr(understate, "confirm_stats", lambda recipe, optimizer, axis, seed_offset,
                        judge=understate.CONFIRMATION: stats(recipe))
    hunts = {}
    for plant, seeds in (("probe", SEEDS), (None, SEEDS[:1])):
        out = tmp_path / str(plant)
        understate.hunt(seeds, out, generators=("arch",), optimizers=(OPTIMIZERS["adam"],), budget=2, plant=plant)
        hunts[plant] = [understate.read_lines(out / f) for f in (understate.SEEDS_FILE, understate.CONFIRMS_FILE)]
    records = {r["seed"]: r for r in hunts["probe"][0]}
    first = {seed: build(Recipe.from_json(r["recipe"])).ops[0].output.name for seed, r in records.items()}
    assert {(seed, q) for seed, q, *_ in understate.confirmed(*hunts["probe"])} == {
        (seed, q) for seed in SEEDS for q in ("forward", "grad")}
    assert controls.detected(hunts["probe"], hunts[None]) == {
        (SEEDS[0], "grad", records[SEEDS[0]]["op_kinds"][first[SEEDS[0]]], 1, "adam", "width")}
    assert controls.detected(hunts[None], hunts[None]) == set()
