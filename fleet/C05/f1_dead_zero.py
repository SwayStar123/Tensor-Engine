"""F1: zero sets that leave every gradient exactly zero at every step (a dead network) still get Adam rules.

x -> W_in -> act -> W_h -> act -> W_out -> MSE. With a zero-init weight on both sides of a parameter (its input is
exactly 0 and the backward signal through the next zero weight is exactly 0), g = 0, so m = v = 0 and Adam's step
0 / (0 + eps) = 0: nothing ever grows. Expected: a refusal (the core's `DegenerateInit`). Got on the core-less path,
forced below: lr / eps / wd for every parameter, issues == []. Pass `core` to keep the core (it refuses)."""
import sys
import warnings

import tensor_engine.core as core
if "core" not in sys.argv[1:]:
    core._LIB = None        # the engine's path when `tools/build_core.py` was not run

from tensor_engine import ADAM, MSE, Graph, derive_for, parameterize  # noqa: E402

warnings.simplefilter("ignore")


def mlp(act):
    g = Graph()
    d_in, width, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), width, "W_in"), act)
    h = g.act(g.linear(h, width, "W_h"), act)
    g.loss(g.linear(h, d_out, "W_out"), MSE)
    return g


CASES = [("alive (control)", ("W_out",)), ("dead", ("W_h", "W_out")), ("dead", ("W_in", "W_h")),
         ("dead", ("W_in", "W_out")), ("dead", ("W_in", "W_h", "W_out"))]
for act in ("relu", "tanh"):
    for kind, zero in CASES:
        try:
            d = derive_for(mlp(act), ADAM, init=dict.fromkeys(zero, "zero"))
            rules = parameterize(d, ADAM)
            lrs = {name: str(d.params[name].mu) for name in d.params}
            got = f"rules for {len(rules)} parameters, lr exponents {lrs}, issues={d.issues}, settled={d.settled}"
        except Exception as error:
            got = f"refused ({type(error).__name__}: {str(error)[:90]})"
        expected = "rules" if kind.startswith("alive") else "a refusal"
        print(f"{act} zero={zero} [{kind}]\n  got: {got}\n  expected: {expected}")
