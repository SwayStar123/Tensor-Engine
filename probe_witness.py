"""Probe: which solve's rows `nondegeneracy.witnesses` cannot find among the logged builds, and where it was solved."""
import traceback
from tensor_engine import ADAM, derive_for, solve
from tensor_engine import nondegeneracy as nd
from tensor_engine.model_zoo.models import dropout_attention, transformer
from tests.test_claims_positivity import GRAPHS

stacks = {}
original = solve.AxisSolve


def recording(*args, **kwargs):
    stacks[id(args[0])] = "".join(traceback.format_stack(limit=14)[:-1])
    return original(*args, **kwargs)


solve.AxisSolve = recording
for make in GRAPHS + [dropout_attention, transformer]:
    result = {}
    calls, builds = nd._capture(lambda: result.setdefault("d", derive_for(make(), ADAM)))
    missing = [c for c in calls if id(c.rows) not in builds]
    print(getattr(make, "__name__", make), "calls", len(calls), "builds", len(builds), "missing", len(missing), flush=True)
    for c in missing[:2]:
        equal = [k for k, b in builds.items() if b[0] == c.rows]
        print("  axis", c.axis, "rows", len(c.rows), "equal to logged builds:", len(equal), flush=True)
        print(stacks.get(id(c.rows), "  no stack"), flush=True)
