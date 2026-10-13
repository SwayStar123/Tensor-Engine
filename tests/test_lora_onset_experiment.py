from experiments.lora_onset import INIT_NULL_ANALYSES, predictions
from tensor_engine import ADAM


def test_lora_onset_uses_preregistered_and_corrected_nulls():
    preregistered = INIT_NULL_ANALYSES["preregistered"]
    corrected = INIT_NULL_ANALYSES["post_hoc_corrected"]
    assert preregistered == {
        "W_up_A": -0.5, "W_down_A": -0.5, "W_up": 0.0, "W_down": 0.0, "unembed": 0.0,
    }
    assert corrected == {**preregistered, "unembed": -0.5}


def test_lora_onset_prediction_table_uses_step_specific_orders():
    predicted, steady = predictions(ADAM, 2)
    assert predicted[("delta", "unembed", 1)] == -0.5
    assert predicted[("delta", "unembed", 2)] == steady[("delta", "unembed")] == 0.0
    assert predicted[("update", "W_up_A", 1)] is None
    assert predicted[("update", "W_up_A", 2)] == steady[("update", "W_up_A")] == -1.0
