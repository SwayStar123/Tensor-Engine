"""M3: the joint (width, depth, positions) table reads a ray its own derivation refuses.
deep_transformer(modern, kv_groups, positions): `ray_refusal` is None on positions = width (depth held) and the joint
rules have exponents there, but the derivation on that ray does not settle (the residual stream's gradients diverge)."""
import warnings
from fractions import Fraction as F

warnings.simplefilter("ignore")
from tensor_engine import ADAM, Mono, derive_for, parameterize
from tensor_engine.model_zoo.models import deep_transformer

g = deep_transformer(modern=True, kv_groups=True, positions=Mono.of(positions=1))
ray = {"positions": F(1), "width": F(1)}
d = derive_for(g, ADAM)
rules = parameterize(d, ADAM)
print("joint: issues", d.issues, "unsettled", d.unsettled, "ray_refusal", d.ray_refusal(ray))
print("joint W_q lr on the ray:", rules["W_q"].lr.at(ray))
on_ray = derive_for(g.along(ray), ADAM)
print("ray: unsettled", [u[:160] for u in on_ray.unsettled])
assert d.ray_refusal(ray) is None and not d.unsettled and on_ray.unsettled      # the mismatch (fails once fixed)
