"""The under-statement fuzzer's negative controls (experiments/fuzz/controls.py): each plant re-introduces its bug on
its witness and nothing else, a live bug fires on master, and a planted hunt's detections are the flags its plant adds.
Judged by the hunt's own path (`understate.screen`)."""
import pytest

from experiments.fuzz import controls, understate
from experiments.fuzz.graphs import OPTIMIZERS
from tensor_engine import lineage, provenance
from tensor_engine.primitives import bias, norm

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
    assert shows(name, plant=False).verdict == "agree"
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


def _hunt(seeds, confirmed_flags):
    """(seed records, confirmation records) of a hunt over ``seeds``; ``confirmed_flags``: {seed: [(quantity, tensor,
    confirmed)]}, every tensor produced by a linear."""
    records = [{"seed": s, "op_kinds": {"W": "linear", "summed": "feature_reduce"}} for s in seeds]
    confirmations = [{"seed": s, "optimizer": "adam", "axis": "width", "confirmations": [
        {"screened": {"quantity": q, "name": t, "step": 1}, "confirmed": ok} for q, t, ok in flags]}
        for s, flags in confirmed_flags.items()]
    return records, confirmations


def test_detection_is_a_confirmed_group_the_plant_adds_on_a_seed_screened_unplanted():
    planted = _hunt([0, 1, 2], {0: [("param", "W", True), ("forward", "summed", True)],
                                1: [("forward", "summed", False)], 2: [("forward", "summed", True)]})
    unplanted = _hunt([0, 1], {0: [("param", "W", True)]})
    assert controls.detected(planted, unplanted) == {(0, "forward", "feature_reduce", 1, "adam", "width")}
    assert controls.detected(unplanted, unplanted) == set()
