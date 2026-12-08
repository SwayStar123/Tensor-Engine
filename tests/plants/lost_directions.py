"""Lost-direction moments (`tensor_engine.lost`) and the first-step rules that read or refuse them."""
from __future__ import annotations

import dataclasses
import math
from unittest import mock

import numpy as np
from scipy import integrate

from tensor_engine import ADAM, Graph, latent
from tensor_engine.along import Along, nonnegative
from tensor_engine.errors import FirstStepRefused
from tensor_engine.exponents import ONE as ONE_MONO
from tensor_engine.lost import MAX_KEYS, Lost, Projection, _check_keys, merged
from tensor_engine.primitives import PRIMITIVES
from tensor_engine.primitives import mix as mix_module
from tensor_engine.primitives.base import GatedStatistic, UnsupportedFirstStepError, random_weight_std
from tensor_engine.step_constants import (GAUSSIAN_ROWS, GradientLaw, Stat, broadcast_gain_probe, dense_columns,
                                          step_constants)
from tensor_engine.step_constants import _loss_hit_l1
from tensor_engine.torch_optim import DEFAULT_BETAS
from tests.plants import guards

ONE = np.ones((1, 1))
NORMAL = Stat(1.0, along=Along(0.0))


def _local(sizes, graph=None):
    from tests.first_step_mhc_cases import _local as local
    return local(sizes, graph=graph)


def _normalised(attenuation=0.5, rows=8, key=("norm", 0)):
    """A gradient after a normalisation removed its own row direction (`Projection.normalised`)."""
    moments = Projection(Lost(), ONE, ONE, ONE).normalised(attenuation, rows, key)
    return Stat(math.sqrt(1 - moments.removed_ms), along=Along(0.0), lost=moments)


def _part(key, s=1.0, rows=1):
    return Lost((key,), np.ones((1, rows, 1)), np.ones((1, rows, 1)), np.full((1, 1), s))


# a gradient whose lost directions carry only its own row probe, which an activation does not re-express
OWN_ONLY = dataclasses.replace(_normalised(), lost=dataclasses.replace(_normalised().lost, own_only=True))


def _back(tensor, xs, g, sc):
    op = tensor.producer
    return PRIMITIVES[op.kind].first_step(op, xs, None, sc).backward(g)


def _act(gated=False, g=None):
    graph = Graph()
    d = graph.dim("d", width=1)
    y = graph.act(graph.input("x", d, encoding="dense"), "tanh", name="a")
    x = dataclasses.replace(NORMAL, gated=gated)
    return _back(y, [x], _normalised() if g is None else g, _local({d: 8}, graph))


def _mix(case):
    """A mix of values (`Mix.first_step`'s backward), the incoming gradient's lost directions read per ``case``."""
    graph = Graph()
    n = graph.dim("n") if case == "fixed_over" else graph.dim("n", width=1)
    d = graph.dim("d") if case == "undirected" else graph.dim("d", width=1)
    w = graph.input("weights", n, encoding="dense")
    x = graph.input("values", (n, d), encoding="dense")
    if case == "fixed_over":
        x = graph.linear(graph.input("input", d, encoding="dense"), (n, d), "values_map")
    y = graph.mix(w, x, n, "mix")
    g = NORMAL if case == "clean" else _normalised()
    w_stat = Stat(1.0, along=Along()) if case == "fixed_over" else NORMAL     # no derived mean: not a stream read
    return _back(y, [w_stat, NORMAL], g, _local({n: 4, d: 8}, graph))


def _norm(case):
    """A norm's backward (`Norm.first_step`) on a gradient whose lost directions or rows ``case`` it cannot read."""
    graph = Graph()
    groups = graph.dim("groups", width=1) if case == "growing_groups" else graph.dim("groups")
    d = graph.dim("d", width=1)
    y = graph.norm(graph.input("x", (groups, d), encoding="dense"), "n", gain=False, eps=0.0, over=(d,))
    sc = _local({groups: 2, d: 8}, graph)
    x, g = NORMAL, _normalised(key=("upstream", 0))
    if case == "flat":
        g = dataclasses.replace(g, lost=dataclasses.replace(g.lost, flat=True))
    elif case == "stored":
        g = dataclasses.replace(g, lost=dataclasses.replace(g.lost, stored=True))
    elif case in ("clean", "row_scale"):
        g = NORMAL
    if case == "row_scale":      # unequal fixed groups rescale their rows; the gradient's row covariance is not derived
        x, g = Stat(1.0, along=Along(0.0, np.diag([0.5, 1.5]))), Stat(1.0, along=None)
    return _back(y, [x], g, sc)


def _lost_shares(lost):
    graph = Graph()
    op = graph.norm(graph.input("x", graph.dim("d", width=1), encoding="dense"), "n", gain=False).producer
    g = Stat(1.0, along=Along(0.0), lost=lost)
    return PRIMITIVES["norm"]._lost_shares(op, g, None, None, None)


def _weighted_scale(case):
    sc = _local({})
    core = np.zeros((2, 2)) if case == "zero_trace" else np.eye(2) + 0.5
    if case in ("clean", "zero_draws"):
        w = Stat(1.0, value=np.zeros(2) if case == "zero_draws" else np.ones(2))
    else:
        w = Stat(1.0, along=Along(0.0), row=GAUSSIAN_ROWS)
    if case == "quadrature":
        with mock.patch.object(mix_module, "quad", lambda *args, **kwargs: (math.nan, 0.0, {})):
            return mix_module._weighted_scale(sc, w, Stat(1.0), core, 1)
    return mix_module._weighted_scale(sc, w, Stat(1.0), core, 1)


def _gain_op():
    graph = Graph()
    d = graph.dim("d", width=1)
    return graph.gain(graph.input("x", d, encoding="dense"), "alpha", dims=()).producer


def _constant_lerp(law):
    graph = Graph()
    d = graph.dim("d", width=1)
    a, b = (graph.input(name, d, encoding="dense") for name in ("a", "b"))
    graph.init_laws["w"] = law
    op = graph.lerp(a, b, "interpolate", "w", dims=(d,)).producer
    return random_weight_std(op, _local({d: 8}).ctx)


def _loss_hits(mean, quadrature=None):
    x = Stat(1.0, along=Along(mean))
    law = GradientLaw(4, dense_columns(4, 8, x), 1.0, NORMAL, 8, True, x, loss_hits=(4, None))
    if quadrature is None:
        return _loss_hit_l1(law, 8.0)
    with mock.patch.object(integrate, "quad", lambda *args, **kwargs: quadrature):
        return _loss_hit_l1(law, 8.0)


def _summands(shared):
    """A sum of p = (u + v) / sqrt 2 and q = (u - v) / sqrt 2 (shared sources: summand freshness not established), or
    of u and a map of u (fresh)."""
    graph = Graph()
    d = graph.dim("d", width=1)
    u, v = (graph.input(name, d, encoding="dense") for name in ("u", "v"))
    if shared:
        p = graph.scale(graph.add(u, v, "plus"), ONE_MONO, name="p", base_factor=math.sqrt(0.5))
        q = graph.scale(graph.add(u, graph.scale(v, ONE_MONO, name="minus", base_factor=-1.0), "less"), ONE_MONO,
                        name="q", base_factor=math.sqrt(0.5))
        y = graph.add(p, q, "sum")
    else:
        y = graph.add(u, graph.bias(graph.linear(u, d, "W"), "zero_bias"), "sum")
    return _back(y, [NORMAL, NORMAL], _normalised(1.0), _local({d: 8}, graph))


def _sweep(zero):
    """A residual add of a zero-init summand (`_compose`'s sweep): a zero-valued row has no direction to keep."""
    from tests.test_attend_gate import model
    return step_constants(model("zero_sum" if zero else "drawn_sum", 1.0), ADAM, betas=DEFAULT_BETAS, seq_len=4)


def _fixed_lost(mismatched):
    """A whole-row coefficient lifted into a fixed sum's stored coordinates, refused where its deficit does not match."""
    graph = Graph()
    d = graph.dim("d", base_size=2)
    y = graph.add(*(graph.input(name, d, encoding="dense") for name in ("a", "b")), "sum")
    g = _normalised(rows=2)
    if mismatched:
        g = dataclasses.replace(g, lost=dataclasses.replace(g.lost, deficit=2 * g.lost.deficit))
    return latent.fixed_lost(y.producer, g, np.array([1.0, 2.0]), _local({d: 2}, graph))


def _cotangent(along):
    graph = Graph()
    op = graph.act(graph.input("x", graph.dim("d", base_size=2), encoding="dense"), "sigmoid", name="a").producer
    return latent._cotangent(op, Stat(1.0, along=along), 2)


PLANTS = {
    "tensor_engine.along:nonnegative": guards(nonnegative, (np.array([1.0, -1e-18]), np.ones(2), 1, "m"), [
        (np.array([-1.0]), np.ones(1), 1, "m")], raises=FirstStepRefused),
    "tensor_engine.lost:_check_keys": guards(_check_keys, ((("k", 0, 0),),), [
        (tuple(("k", i, 0) for i in range(MAX_KEYS + 1)),)], raises=FirstStepRefused),
    "tensor_engine.lost:merged": guards(merged, ([_part(("a", 0, 0)), _part(("b", 0, 0))], None, 1.0), [
        ([_part(("a", 0, 0)), _part(("b", 0, 0), rows=2)], None, 1.0),
        ([_part(("a", 0, 0)), _part(("a", 0, 0), s=2.0)], ONE, 1.0)], raises=FirstStepRefused),
    "tensor_engine.latent:_cotangent": guards(_cotangent, (Along(0.0),), [(None,), (Along(1.0),)],
                                              raises=UnsupportedFirstStepError),
    "tensor_engine.latent:fixed_lost": guards(_fixed_lost, (False,), [(True,)], raises=UnsupportedFirstStepError),
    "tensor_engine.primitives.base:random_weight_std": guards(_constant_lerp, ("normal",), [("const",)],
                                                               raises=UnsupportedFirstStepError),
    "tensor_engine.primitives.act:Act.first_step.<locals>.backward": guards(_act, (False, NORMAL), [(True, OWN_ONLY)],
                                                                             raises=UnsupportedFirstStepError),
    "tensor_engine.primitives.mix:Mix.first_step.<locals>.backward": guards(_mix, ("clean",), {
        ("unconditioned",): UnsupportedFirstStepError, ("fixed_over",): GatedStatistic,
        ("undirected",): UnsupportedFirstStepError}),
    "tensor_engine.primitives.mix:_weighted_scale": guards(_weighted_scale, ("clean",), [
        ("zero_draws",), ("zero_trace",), ("quadrature",)], raises=FirstStepRefused),
    "tensor_engine.primitives.norm:Norm._lost_shares": guards(_lost_shares, (Lost(),), [(None,)],
                                                               raises=UnsupportedFirstStepError),
    "tensor_engine.primitives.norm:Norm.first_step.<locals>.backward": guards(_norm, ("clean",), [
        ("flat",), ("growing_groups",), ("stored",), ("row_scale",)], raises=UnsupportedFirstStepError),
    "tensor_engine.step_constants:_loss_hit_l1": guards(_loss_hits, (0.5,), [
        (2.0,), (0.5, (math.nan, 0.0, {}))], raises=FirstStepRefused),
    "tensor_engine.step_constants:broadcast_gain_probe": guards(
        lambda lost: broadcast_gain_probe(_gain_op(), Stat(1.0, lost=lost)), (Lost(),), [(None,)],
        raises=UnsupportedFirstStepError),
    "tensor_engine.step_constants:summand_gradients": guards(_summands, (False,), [(True,)],
                                                              raises=UnsupportedFirstStepError),
    "tensor_engine.step_constants:_compose.<locals>.sweep": guards(_sweep, (False,), [(True,)],
                                                                    raises=UnsupportedFirstStepError),
}
