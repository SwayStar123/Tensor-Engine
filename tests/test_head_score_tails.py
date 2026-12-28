"""`assumptions.HEAD_AVERAGED_SCORES`: a heads-growing block states that scores and shares are read as head averages,
and the scores' forward scale does not grow with heads."""
from tensor_engine import ADAM, derive_for
from tensor_engine.assumptions import HEAD_AVERAGED_SCORES
from tensor_engine.model_zoo.models import attention_block


def test_growing_heads_state_the_head_average_reading():
    d = derive_for(attention_block(grow="heads"), ADAM)
    assert HEAD_AVERAGED_SCORES in d.stated
    assert d.forward["scores"].powers == ()
