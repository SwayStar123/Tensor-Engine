"""Shared by the frozen-filter discharge tests: the uses just outside their guards."""
from tensor_engine import Assumptions, Mono, derive_for
from tensor_engine.calculus import SGD, Assignment, Identity, Manifold, SpectralBall, Stiefel, is_matrix
from tensor_engine.model_zoo import models as M
from tensor_engine.update_norms import Clipped, UnitRMS


def outside_the_guard():
    """Linear SGD uses just outside the frozen readout's hypotheses: no torch execution, a gradient-coupled L2, a
    manifold or constraint retraction after the step, a clip of the step (`Clipped` is not linear)."""
    d = derive_for(M.mlp(2), SGD, Assumptions())
    r = d.params["W_h1"]
    uses = {"not executable": (UnitRMS(Identity()), {}), "clipped": (Clipped(inner=Identity()), {}),
            "coupled L2": (Identity(), {"parameter_scale": Mono()})}
    for name, constraint in (("sphere", Manifold(step="raw")),
                             ("stiefel", Stiefel(step="raw")), ("spectral ball", SpectralBall())):
        optimizer = Assignment([(is_matrix, SGD, constraint), (lambda *_: True, SGD, None)], name)
        uses[name] = (optimizer.rule_data_for(r.param, r.geometry), {})
    return uses
