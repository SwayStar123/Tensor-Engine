"""F2 (P): `_state_consumer_sums` reads the zero set from `Param.zero_init` only (solve.py:4990), not derive's
``init={"W": "zero"}``: the same model states `consumer-sum noncancellation` with the flag and loses it with init."""
import warnings
from tensor_engine import ADAM, Graph, derive_for
from tensor_engine.exponents import Mono
from tensor_engine.objectives import CROSS_ENTROPY

warnings.simplefilter("ignore")


def build(flag):
    g = Graph()
    n, v = g.dim("width", width=1), g.dim("vocab")
    h = g.linear(g.input("x", n, encoding="dense"), n, "W1")
    a = g.scale(g.linear(h, n, "Wa"), Mono.from_dict({"width": -1}), "a_small")     # Wa's path below Wb's
    b = g.linear(h, n, "Wb", zero_init=flag)
    g.loss(g.linear(g.add(a, b, "sum"), v, "Wo"), CROSS_ENTROPY)
    return g



for label, flag, init in (("Param.zero_init=True", True, None),
                          ("init={'Wb': 'zero'} ", False, {"Wb": "zero"})):
    d = derive_for(build(flag), ADAM, init=init)
    print(label, "-> W1 rests on:", sorted(s.name for s in d.param_stated["W1"] if "consumer" in s.name),
          "| lr[W1] grad:", d.params["W1"].grad, "| unsettled:", bool(d.unsettled))
print("expected: identical premises for the two spellings of the same zero init")
