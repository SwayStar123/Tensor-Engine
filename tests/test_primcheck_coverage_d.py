from tests.lean_runner import requires_lean
from tests.primcheck_audit import GROUPS, coverage_build, coverage_failure, replay_group



@requires_lean
def test_every_executable_op_has_primcheck_coverage(replay_group):
    # every group's evidence: test_primcheck_coverage_{a,b,c,e,f,g} replay one group each (read here once built)
    dumps = [dump for group in range(GROUPS) for dump in replay_group(group)]
    assert (failure := coverage_failure(dumps)) is None, failure
