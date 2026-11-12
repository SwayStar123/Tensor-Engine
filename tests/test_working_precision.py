"""`working_precision.working_dtype`: what each `grades.Formed` names for every float state dtype."""
import pytest
import torch

from tensor_engine.grades import Formed
from tensor_engine.working_precision import working_dtype

STATES = (torch.float8_e4m3fn, torch.float8_e5m2, torch.float16, torch.bfloat16, torch.float32, torch.float64)


@pytest.mark.parametrize("state", STATES, ids=str)
def test_each_formed_names_its_dtype(state):
    """The state's own; at least float32 promotes every narrower float, fp8 included (type promotion refuses it)."""
    assert working_dtype(Formed.STATE, state) is state
    assert working_dtype(Formed.FLOAT32, state) is (state if state in (torch.float32, torch.float64) else torch.float32)
    assert torch.ones(2, dtype=state).to(working_dtype(Formed.FLOAT32, state)).dtype == working_dtype(Formed.FLOAT32,
                                                                                                    state)


def test_an_undeclared_working_precision_is_refused():
    with pytest.raises(ValueError, match="no working dtype"):
        working_dtype(None, torch.float16)
