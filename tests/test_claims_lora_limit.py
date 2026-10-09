"""The formal fixed-rank claim is tied to the engine's structural onset for an adapter."""
from tensor_engine.claims import FIXED_RANK_ZERO_INIT
from tensor_engine.provenance import first_steps

from .tp_models import lora_block


def test_zero_init_adapter_onset_matches_fixed_rank_claim():
    onset = first_steps(lora_block())
    assert onset["update"]["B"] == 1
    assert onset["update"]["A"] == 2
    assert onset["delta"]["A"] == 2
    assert "provenance.first_steps" in FIXED_RANK_ZERO_INIT.used_by
