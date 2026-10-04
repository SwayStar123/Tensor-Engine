"""`step_constants.step_constants`: the first-step coefficients composed through a graph, against the shipped execution.

The prediction is made from the primitives' and transforms' rules alone; the measurement (`validate.measure_first_step`) runs
the shipped path (`GraphModel`, `EngineOptimizer`) in float64 at the same shape and counts <G, -dW> / eta exactly. Tolerances are
the documented accuracy of the model (module docstring of `step_constants`): the gains are accurate to a few percent for
dense matrices, the expectation over a finite number of seeds adds its standard error.
"""
import math

import numpy as np
import pytest

from tensor_engine import ADAM, MUON, SGD, derive_for, parameterize
from tensor_engine.geometry import HYPERP
from tensor_engine.primitives import PRIMITIVES
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.validate import _ratios_of, measure_first_step
from tests.models import gpt, mlp

# primitives whose first-step rule is not written yet: the rule raises NotImplementedError (never a silent default); a
# primitive leaves this list when its rule is written (and then gets the measured comparison below if a model has it)
NOT_COVERED = {"concat", "delta_rule", "depth_push", "depth_read", "depth_stack", "dropout", "expand", "hyper_residual",
               "keymask", "lerp", "mix", "offset", "pool", "route", "shortconv", "sink_softmax", "sinkhorn"}


def predict(graph, optimizer, base, ratios, batch, seq, token_probs=None):
    d = derive_for(graph, optimizer, init_independent_of=("depth",))
    rules = parameterize(d, optimizer)
    model = GraphModel(graph, d, rules, Shape(base, _ratios_of(ratios), {}))
    return step_constants(model, optimizer, batch=batch, seq_len=seq, token_probs=token_probs)


def measure(graph, optimizer, base, ratios, batch, seq, seeds, **kw):
    return [measure_first_step(graph, optimizer, base, ratios, batch=batch, seq=seq, seed=s, **kw) for s in range(seeds)]


def ratios_of_gain(sc, ms):
    out = {}
    for key, p in sc.params.items():
        values = np.array([m.gain[key] for m in ms])
        out[key] = (p.gain / values.mean(), values.std() / math.sqrt(len(values)) / values.mean())
    return out


def check(sc, ms, names, tol):
    for key, (ratio, se) in ratios_of_gain(sc, ms).items():
        if key[0] in names:
            assert abs(ratio - 1) < tol + 3 * se, (key, ratio, se)


# ----- the coverage gate ------------------------------------------------------------------------------------------------

def test_every_primitive_has_a_first_step_rule_or_is_listed():
    from tensor_engine.primitives.base import Primitive
    missing = {kind for kind, p in PRIMITIVES.items() if type(p).first_step is Primitive.first_step}
    assert missing == NOT_COVERED, (sorted(missing - NOT_COVERED), sorted(NOT_COVERED - missing))


def test_an_uncovered_primitive_raises_instead_of_defaulting():
    from tensor_engine.primitives.base import Primitive
    with pytest.raises(NotImplementedError):
        Primitive.first_step(PRIMITIVES["dropout"], None, [], None, None)


def test_transforms_without_a_rule_say_so():
    from tensor_engine.calculus import Kronecker, Rotated
    from tensor_engine.step_constants import GradientLaw, Stat
    law = GradientLaw(1, (), 1.0, Stat(1.0), 1.0, True, None)
    for transform in (Kronecker(), Rotated()):
        with pytest.raises(NotImplementedError):
            transform.first_step(law)


# ----- MLP: K = 1 (Gaussian backward signal) and K = 8 (sums of eight uses) ----------------------------------------------

@pytest.mark.parametrize("optimizer,tol", [(ADAM, 0.15), (SGD, 0.30), (MUON, 0.15)])
@pytest.mark.parametrize("batch", [1, 8])
def test_mlp_gains_match_the_measured_first_step(optimizer, tol, batch):
    graph = mlp(depth=2, act="gelu", biases=True)
    base = {"in": 32, "hidden": 128, "out": 10}
    sc = predict(graph, optimizer, base, {"width": 1.0}, batch, 1)
    ms = measure(graph, optimizer, base, {"width": 1.0}, batch, 1, seeds=6)
    check(sc, ms, {"W_in", "W_h1", "W_out", "b_h1", "b_out"}, tol)


def test_gains_are_positive_and_finite_at_two_widths():
    graph = mlp(depth=2, act="gelu")
    base = {"in": 32, "hidden": 64, "out": 10}
    a = predict(graph, ADAM, base, {"width": 1.0}, 2, 1)
    b = predict(graph, ADAM, base, {"width": 2.0}, 2, 1)
    assert set(a.params) == set(b.params)
    assert all(math.isfinite(p.gain) and p.gain > 0 for p in a.params.values())


def test_group_constants_equalise_the_group_gains():
    graph = mlp(depth=2, act="gelu")
    base = {"in": 32, "hidden": 64, "out": 10}
    sc = predict(graph, ADAM, base, {"width": 1.0}, 4, 1)
    groups = {"hidden": ["W_h1"], "head": ["W_out"], "first": ["W_in"]}
    m = sc.group_constants(groups, "hidden")
    assert m["hidden"] == 1.0
    gains = {g: sc.function_space(set(names))["gain"] for g, names in groups.items()}
    for g in groups:
        assert m[g] * gains[g] == pytest.approx(gains["hidden"], rel=1e-12)
    rms = sc.group_constants(groups, "hidden", by="rms")
    assert rms["hidden"] == 1.0 and all(v > 0 for v in rms.values())
    greedy = sc.group_constants(groups, "hidden", by="greedy")
    fs = {g: sc.function_space(set(names)) for g, names in groups.items()}
    assert greedy["hidden"] == 1.0
    for g in groups:
        assert fs[g]["greedy"] == pytest.approx(fs[g]["gain"] / fs[g]["curvature"], rel=1e-12)
        assert greedy[g] == pytest.approx(fs[g]["greedy"] / fs["hidden"]["greedy"], rel=1e-12)
    with pytest.raises(ValueError):
        sc.group_constants(groups, "hidden", by="loss")


# ----- GPT-like graph ----------------------------------------------------------------------------------------------------

@pytest.mark.slow
def test_gpt_matrix_gains_match_the_measured_first_step_for_adam():
    graph, base = gpt(2), {"vocab": 64, "ctx": 16, "d_model": 64, "heads": 4, "head_dim": 16, "d_ff": 256}
    sc = predict(graph, ADAM, base, {"width": 1.0}, 8, 16)
    ms = measure(graph, ADAM, base, {"width": 1.0}, 8, 16, seeds=3)
    matrices = {"W_q0", "W_k0", "W_v0", "W_o0", "W_up0", "W_down0", "W_up1", "W_down1", "wte", "wpe", "head"}
    check(sc, ms, matrices, 0.20)


@pytest.mark.slow
def test_hyperp_head_and_embedding_gains_on_the_sphere():
    """The normalised sphere step scales the gain by ||W||_F / ||T(G)||_F (`ParamStep.step_fro`): checked on the Adam-type
    head and the embedding lookup of HyperP (Muon hidden matrices are over-predicted by up to 30% at this width; see the draft)."""
    graph, base = gpt(2), {"vocab": 64, "ctx": 16, "d_model": 64, "heads": 4, "head_dim": 16, "d_ff": 256}
    sc = predict(graph, HYPERP, base, {"width": 1.0}, 8, 16)
    ms = measure(graph, HYPERP, base, {"width": 1.0}, 8, 16, seeds=3)
    check(sc, ms, {"head", "wte"}, 0.15)
    check(sc, ms, {"W_q0", "W_o1", "W_down0"}, 0.40)


@pytest.mark.slow
def test_function_space_groups_aligned_part_matches_measurement():
    from tensor_engine.param_geometry import both_fans_grow, fixed_fan_in, fixed_fan_out, is_vector, param_geometry
    graph, base = gpt(2), {"vocab": 64, "ctx": 16, "d_model": 64, "heads": 4, "head_dim": 16, "d_ff": 256}
    classes = (("vector", is_vector), ("lookup", fixed_fan_in), ("readout", fixed_fan_out), ("hidden", both_fans_grow))
    groups = {}
    for name, geometry in param_geometry(graph).items():
        for cls, predicate in classes:
            if predicate(geometry):
                groups.setdefault(cls, []).append(name)
                break
    sc = predict(graph, ADAM, base, {"width": 1.0}, 8, 16)
    ms = measure(graph, ADAM, base, {"width": 1.0}, 8, 16, seeds=3, groups=groups)
    for cls, names in groups.items():
        f = sc.function_space(set(names))
        measured = np.mean([m.aligned[cls] for m in ms])
        assert 0.7 < f["aligned"] / measured < 1.15, (cls, f["aligned"], measured)
        # the RMS step is a lower bound (independent uses): never above the measurement by more than the noise
        assert f["rms"] <= 1.2 * np.mean([m.rms[cls] for m in ms]), cls
