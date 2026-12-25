"""M1: the joint (width, positions) table is not the table derived on a diagonal ray.
Joint W_out init = n^-1 (no positions branch) while its lr / mu carry min(P^1/2 n^-1, n^-1/2);
on the ray P = n the ray's own derivation gives init t^-1/2, and eps(W_in, W_h) t^-1/2 against the joint's t^-1."""
import warnings
from fractions import Fraction as F

warnings.simplefilter("ignore")
from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.model_zoo.models import mlp_with_positions

g = mlp_with_positions()
ray = {"positions": F(1), "width": F(1)}
d = derive_for(g, ADAM)
joint, on_ray = parameterize(d, ADAM), parameterize(derive_for(g.along(ray), ADAM), ADAM)
assert d.ray_refusal(ray) is None and not d.issues
for name, field in (("W_out", "init_std"), ("W_in", "eps"), ("W_h", "eps")):
    a, b = getattr(joint[name], field), getattr(on_ray[name], field)
    print(f"{name}.{field}: joint {a} -> {a.at(ray)} on the ray; derived on the ray {b}")
    assert a.at(ray) != b.at({"t": F(1)})       # the mismatch (fails once fixed)
