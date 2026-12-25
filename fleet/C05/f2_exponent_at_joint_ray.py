"""F2: readings on a ray with one shrinking axis are extrapolated from the nonnegative orthant, with no refusal.

in -> a -> b -> a -> out with a = width, b = width * heads. Along width^1 heads^(-1/2) every size still grows
(b = t^(1/2)), so it is a physical sweep (wider, fewer heads). `Derivation.exponent_at` / `rules_along` answer there
from the per-axis rules; the derivation of `graph.along(ray)` is the engine's own answer for that ray."""
import warnings
from fractions import Fraction

from tensor_engine import ADAM, CROSS_ENTROPY, Graph, derive_for, parameterize
from tensor_engine.sde import Undetermined

warnings.simplefilter("ignore")
g = Graph()
a, b = g.dim("a", width=1), g.dim("b", width=1, heads=1)
h = g.act(g.linear(g.input("x", g.dim("in")), a, "W_in"), "relu")
h = g.act(g.linear(g.act(g.linear(h, b, "W_ab"), "relu"), a, "W_ba"), "relu")
g.loss(g.linear(h, g.dim("out"), "W_out"), CROSS_ENTROPY)

d = derive_for(g, ADAM)
ray = {"width": Fraction(1), "heads": Fraction(-1, 2)}
joint = derive_for(g.along(ray), ADAM)
print("refusal on the ray:", d.ray_refusal(ray), "| rules_along refused:", isinstance(d.rules_along(ray), Undetermined))
for quantity in ("sigma", "mu", "forward"):
    for name in (d.params if quantity != "forward" else d.forward):
        got = d.exponent_at(quantity, name, ray)
        source = getattr(joint.params[name], quantity) if quantity != "forward" else joint.forward[name]
        expected = None if source is None else source.at({"t": Fraction(1)})
        if got != expected:
            print(f"{quantity}[{name}] = {getattr(d.params[name], quantity) if quantity != 'forward' else d.forward[name]}"
                  f"  got {got}  expected {expected}")
rule = parameterize(d, ADAM)["W_ba"]
sizes = {"width": 256, "heads": Fraction(1, 16)}      # width x256, heads /16: on the ray
print(f"Rule init_std[W_ba] = {rule.init_std}: at {sizes} got {rule.init_std.value(sizes):.4g}, "
      f"expected {256 ** -0.25:.4g} (fan_in^(-1/2), fan_in = b grew x16)")
