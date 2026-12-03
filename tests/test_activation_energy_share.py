from tensor_engine.assumptions import (ACT_ENERGY_BEYOND_SAMPLE, ATTAINED_ACT_FORWARD, ATTAINED_ACT_VJP, Rung)
from tensor_engine.validate import activation_energy_share
from tests.test_gradient_checks import MLP, SEEDS, _dense_mlp, _erase_relu, _shipped


def _share(edit=lambda model: None):
    return activation_energy_share(_shipped(_dense_mlp(act="relu", bias=True), MLP, edit=edit), seeds=SEEDS)


def test_both_are_checked_and_their_remainder_is_stated_beside_them():
    for checked in (ATTAINED_ACT_FORWARD, ATTAINED_ACT_VJP):
        assert checked.rung is Rung.CHECKABLE and checked.remainder is ACT_ENERGY_BEYOND_SAMPLE
    assert ACT_ENERGY_BEYOND_SAMPLE.rung is Rung.STATED


def test_a_surviving_share_confirms_and_total_erasure_is_refuted_exactly_there():
    clean, erased = _share(), _share(_erase_relu)
    assert clean.confirmed and clean.margins.keys() == {"h forward", "h VJP"}
    assert all(len(margins) == SEEDS and min(margins) > 1e6 for margins in clean.margins.values())
    assert erased.refuted == ("h forward", "h VJP") and all(max(m) == 0 for m in erased.margins.values())
