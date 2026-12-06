from tests.primcheck_audit import coverage_build, replay_group, replay_test
import pytest

pytestmark = pytest.mark.on_change("formal/TensorEngine/Ops/", "formal/PrimCheck/", "formal/PrimCheck.lean",
                                   "tensor_engine/torch_ops.py", "tests/primcheck_audit.py",
                                   "tests/primcheck_replay.py")


test_checked_replays = replay_test(2)
