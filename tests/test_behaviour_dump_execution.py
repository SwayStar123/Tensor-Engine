"""Execution behaviour dump, kept separate so loadfile distribution can run it concurrently."""
from tests.test_behaviour_dump import assert_matches_golden
from tools import behaviour_dump
import pytest

pytestmark = pytest.mark.on_change("tools/behaviour_dump.py", "tensor_engine/torch_ops.py",
                                   "tensor_engine/torch_model.py", "tensor_engine/torch_optim.py",
                                   "tensor_engine/model_zoo/", "tests/golden/")


def test_execution_behaviour_matches_golden():
    [(path, dump)] = behaviour_dump.golden_files("execution").items()
    assert_matches_golden(path, dump)
