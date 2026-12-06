from tests.lean_runner import requires_lean
from tests.primcheck_audit import GROUPS, coverage_build, coverage_failure, replay_group
import pytest

pytestmark = pytest.mark.on_change("formal/TensorEngine/Ops/", "formal/PrimCheck/", "formal/PrimCheck.lean",
                                   "tensor_engine/torch_ops.py", "tests/primcheck_audit.py",
                                   "tests/primcheck_replay.py")


@requires_lean
def test_every_executable_op_has_primcheck_coverage(replay_group):
    # Replay this file's group first while the other files work, then load their evidence.
    dumps = [dump for group in reversed(range(GROUPS)) for dump in replay_group(group)]
    assert (failure := coverage_failure(dumps)) is None, failure
