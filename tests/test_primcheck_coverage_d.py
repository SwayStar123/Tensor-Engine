from tests.lean_runner import requires_lean
from tests.primcheck_audit import GROUPS, _certificate_refusal, _coverage, coverage_build, replay_group


@requires_lean
def test_every_executable_op_has_primcheck_coverage(replay_group):
    # Replay this file's group first while the other files work, then load their evidence.
    dumps = [dump for group in reversed(range(GROUPS)) for dump in replay_group(group)]
    ops, covered = _coverage(dumps)
    missing = sorted(ops - covered)
    refusals = []
    for dump in dumps:
        declarations = {d["name"]: d for d in dump["declarations"]}
        for declaration in declarations.values():
            statement = declaration.get("statement")
            equation = statement and statement["equation"]
            if equation and equation["lhs"] in missing:
                reason = _certificate_refusal(declaration, covered)
                refusals.append(f"{declaration['name']}: {reason}")
    runtime_refusals = [str(refusal) for dump in dumps for refusal in dump["observations"]["refusals"]
                       if refusal["op"] in missing]
    assert not missing, ("Executable ops without an observable primcheck witness or parametric composition:\n"
                         + "\n".join(missing) + "\nReplay refusals:\n" + "\n".join(runtime_refusals)
                         + "\nCertificate refusals:\n" + "\n".join(sorted(set(refusals))))
