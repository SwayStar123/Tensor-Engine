"""(3) An erasing delta-rule scan whose key is k + k of an L2-normalised k, with no write strength (beta = 1):
beta ||k||^2 = 4 > 2 at every step, decided by the graph, yet "erasure within its contraction" is stated, not failed.
The graph is `tests/test_recurrence.py::_premise_graph(key_map=add(k, k))` (PREMISE_CASES "key + key")."""
import torch
from tensor_engine import ADAM, Graph, Mono
from tensor_engine.primitives import of
from tensor_engine.torch_ops import delta_rule, norm
from common import report

PREMISE = "erasure within its contraction"


def build(key_map):
    g = Graph(seq=Mono())
    heads, dk, dv = g.dim("heads"), g.dim("dk", width=1), g.dim("dv", width=1)
    h = g.norm(g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("d", width=1), "W_x"), "h")
    k = key_map(g, g.norm(g.linear(h, (heads, dk), "W_k"), "k", gain=False, over=(dk,), kind="l2"))
    q = g.norm(g.linear(h, (heads, dk), "W_q"), "q", gain=False, over=(dk,), kind="l2")
    o = g.delta_rule(q, k, g.linear(h, (heads, dv), "W_v"), None, None, "o")
    g.loss(g.linear(g.reshape(o, (g.dim("hv", width=1),), "merge"), g.dim("out"), "W_out"))
    return g, o.producer


# the shipped ops: a unit key doubled, value 1, no write strength: the state along k is multiplied by 1 - 4 = -3
T, dk = 40, 4
raw = torch.randn(1, 1, 1, dk, dtype=torch.float64).expand(1, T, 1, dk)
unit = norm(raw, (-1,), kind="l2")
v = torch.ones(1, T, 1, 1, dtype=torch.float64)
for label, k in (("k", unit), ("k + k", unit + unit)):
    read = delta_rule(k, k, v)[0, :, 0, 0].abs()
    print(f"executed scan, key {label}: |read| at t = 1, 2, 5, 10, 40:",
          [float(read[t - 1]) for t in (1, 2, 5, 10, 40)])

for label, key_map in (("k", lambda g, k: k), ("k + k", lambda g, k: g.add(k, k, "kk")),
                       ("2 k", lambda g, k: g.scale(k, Mono(), "k2", base_factor=2.0))):
    print(f"=== key {label}")
    g, op = build(key_map)
    primitive = of(op)
    print("primitive.stated has the premise:", PREMISE in [s.name for s in primitive.stated(op)])
    print("primitive.decided:", [(d.name, str(d.outcome)) for d in primitive.decided(op)])
    key = op.inputs[1].producer
    print("key producer:", key.kind, "value_bounds:", of(key).value_bounds(key))
    d, rules = report(g, ADAM, names=["W_k", "W_q", "W_v"], show=(PREMISE,))
    print("premise decided anywhere:", [(x.name, str(x.outcome)) for x in d.decided if x.name == PREMISE])
