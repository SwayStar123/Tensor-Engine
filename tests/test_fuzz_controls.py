"""The under-statement fuzzer's negative controls (experiments/fuzz/controls.py): each plant re-introduces its bug on
its witness, a live bug fires on master, each witness has its bug's structure, and a planted hunt's detections are the
flags its plant adds. Judged by the hunt's own path (`understate.screen`)."""
import dataclasses
import random

import numpy as np
import pytest

from experiments.fuzz import controls, understate
from experiments.fuzz.graphs import OPTIMIZERS, Recipe, Writer, build
from tensor_engine import lineage, provenance
from tensor_engine.primitives import bias, feature_reduce, norm
from tests.test_fuzz_understate import SEEDS, planted_stat, verdict

pytestmark = pytest.mark.usefixtures("one_thread")

CONTROLS = {c.name: c for c in controls.CONTROLS}
PLANTED = sorted(name for name, c in CONTROLS.items() if c.plant is not None)
LIVE = sorted(name for name, c in CONTROLS.items() if c.plant is None)
SLOW = {"broadcast_bias", "fixed_norm_of_copies", "contract_of_copies"}       # 5-7 s each
OWNERS = (provenance, lineage, bias.Bias, norm.Norm, feature_reduce)     # where the plants patch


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
def test_a_witness_shows_its_bug_where_its_pattern_places_it(name):
    assert CONTROLS[name].shows[1] in CONTROLS[name].pattern(build(CONTROLS[name].witness))


def _copies_of_a_repeated_dim(new: int) -> Recipe:
    """An embedding along d expanded into (d, d) with the copy at position ``new``, then a weight over the last d."""
    w = Writer(random.Random(0))
    vocab, d = w.dim("vocab", 16), w.dim("d", 8, width=1)
    x = w("expand", w("linear", w("input", "tokens", (vocab,), "one_hot"), d, "embed"), (d, d), "u", new=(new,))
    w("loss", w("linear", w("linear", x, d, "W", over=(d,)), vocab, "head"))
    return Recipe(tuple(w.dims), tuple(w.steps), batch=4, seq_len=2)


def test_a_copy_axis_is_told_from_a_fan_in_holding_the_same_dim_by_its_position():
    along, over = (build(_copies_of_a_repeated_dim(new)) for new in (0, 1))
    assert controls.copy_axes(along)["u"] == {0} and controls.copy_axes(over)["u"] == {1}
    assert "W" in controls.weight_along_copies(along) and "W" not in controls.weight_along_copies(over)
    assert "W" in controls.weight_over_copies(over) and "W" not in controls.weight_over_copies(along)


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
    first = {r["seed"]: build(Recipe.from_json(r["recipe"])).ops[0].output.name for r in hunts["probe"][0]}
    assert understate.confirmed(*hunts["probe"]) == {
        (seed, q, first[seed], 1, "adam", "width") for seed in SEEDS for q in ("forward", "grad")}
    assert controls.detected(hunts["probe"], hunts[None]) == {(SEEDS[0], "grad", first[SEEDS[0]], 1, "adam", "width")}
    assert controls.detected(hunts[None], hunts[None]) == set()
