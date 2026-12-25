"""M2: the joint (width, experts) table read at width fixed is not the experts-only table.
grad(embed) joint = min(experts^1/2 n^-1, n^-1/2): exponent 0 along experts alone, and `Derivation.exponent_at` says 0
with no refusal; the experts-only derivation gives experts^1/2 (eps follows: n^-1 -> 0 against experts^1/2).
The joint reading is right on every interior ray tried (experts^100 width^1 included): the jump is at the face."""
import warnings
from fractions import Fraction as F

warnings.simplefilter("ignore")
from tensor_engine import ADAM, Graph, derive_for, parameterize
from tensor_engine.objectives import CROSS_ENTROPY

g = Graph()
vocab, d_model = g.dim("vocab"), g.dim("d_model", width=1)
experts, ff, topk = g.dim("experts", base_size=1, experts=1), g.dim("ff", width=1), g.dim("topk", base_size=1)
h = g.linear(g.input("tokens", vocab), d_model, "embed")
x = g.norm(h, "ln")
scores = g.act(g.linear(x, experts, "gate"), "sigmoid", "scores")
values = g.grouped(g.act(g.grouped(x, experts, ff, "expert_up"), "relu", "expert_hidden"), experts, d_model, "expert_down")
h = g.add(h, g.route(scores, values, experts, topk, "routed", normalize=False), "res")
g.loss(g.linear(g.norm(h, "ln_f"), vocab, "head"), CROSS_ENTROPY)

ray = {"experts": F(1)}
d = derive_for(g, ADAM)
single = derive_for(g.along(ray, "experts"), ADAM)
assert d.ray_refusal(ray) is None and not d.issues
print("grad(embed): joint", d.params["embed"].grad, "-> exponent_at", d.exponent_at("grad", "embed", ray),
      "| experts-only", single.params["embed"].grad)
for name in ("embed", "ln"):
    a, b = parameterize(d, ADAM)[name].eps, parameterize(single, ADAM)[name].eps
    print(f"{name}.eps: joint {a} -> {a.at(ray)} along experts; experts-only {b}")
    assert a.at(ray) != b.at(ray)       # the mismatch (fails once fixed)
