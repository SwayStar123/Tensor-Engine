"""F3 (W): `_joins_unequal_parts` (solve.py:4011) answers "no unequal column blocks" at any op linking the read axis
to two inputs. W_mix reads concat([h, u]) (h Theta(1), u n^-1/2): its u columns' per-entry Adam eps is damped and
`eps-damped onset` is stated; add a vanishing side term to the concat and the statement silently disappears."""
import warnings
from tensor_engine import ADAM, Graph, derive_for
from tensor_engine.assumptions import EPS_DAMPED_ONSET
from tensor_engine.exponents import Mono
from tensor_engine.objectives import CROSS_ENTROPY

warnings.simplefilter("ignore")


def bottleneck(side: bool) -> Graph:      # tests/test_eps_sizes_breakit.py's model, plus the side term
    g = Graph()
    d_in, n, r, out = g.dim("in"), g.dim("hidden", width=1), g.dim("rank"), g.dim("out")
    x = g.input("x", d_in, encoding="dense")
    h = g.act(g.linear(x, n, "W_in"), "relu", "h")
    u = g.linear(g.linear(h, r, "W_r"), n, "W_e")
    cat = g.dim("cat", width=1)
    y = g.concat([h, u], (cat,), "cat")
    if side:        # n^-1 per coordinate: far below both blocks, so the blocks stay unequal
        y = g.add(y, g.scale(g.linear(x, cat, "W_side"), Mono.from_dict({"hidden": -1}), "tiny"), "between")
    g.loss(g.linear(g.act(g.linear(y, n, "W_mix"), "relu", "y"), out, "W_out"), CROSS_ENTROPY)
    return g


for side in (False, True):
    d = derive_for(bottleneck(side), ADAM)
    r = d.params["W_mix"]
    print(f"side term={side}: eps-damped onset stated on W_mix: {EPS_DAMPED_ONSET in d.param_stated['W_mix']}",
          f"| eps sized at {r.eps_gradient} | forward h, u:", d.forward["h"], d.forward[d.graph.ops[3].output.name],
          "| unsettled:", bool(d.unsettled))
print("expected: stated in both (the u column block's gradient is n^-1/2 below every reading in both)")
