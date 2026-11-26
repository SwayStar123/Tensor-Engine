"""Plants of the floored divisors' checks: their statements, the init certificate, the run's epsilon, the branch guards
and the row checks, on the models their own tests (`tests.test_norm_eps_dominance`) refute."""
from __future__ import annotations

from functools import cache

import torch

from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.assumptions import floor_attained
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import ONE, Mono
from tensor_engine.graph import Graph
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.parameterization import STEP_FIELDS, require_branch, require_factor_branch
from tensor_engine.primitives.base import floor_certificate, other_eps
from tensor_engine.validate import ShippedModel, floor_branch, upstream_floor_rows
from tests import test_norm_eps_dominance as eps
from tests.plants import Plant, guards

LEVEL = "a row-floor level (every row, a share of rows, or none derived), a label; `primitives.base:floor_certificate` "\
        "decides from it"
NOT_CHECKS = {
    "tensor_engine.measurable:weakest": LEVEL,
    "tensor_engine.measurable:jointly": LEVEL,
    "tensor_engine.measurable:Rows.of": LEVEL,
    "tensor_engine.measurable:Rows.kept": LEVEL,
    "tensor_engine.measurable:Rows.fresh": LEVEL,
    "tensor_engine.measurable:Rows.summed": LEVEL,
    "tensor_engine.primitives.base:InitRows.init_rows": "unplantable: the default refuses unconditionally (a primitive "
                                                        "without a row rule, NotImplementedError), so no clean case "
                                                        "returns",
}


def _op(d, name: str):
    return next(op for op in d.graph.ops if op.output.name == name)


@cache
def _certified():
    """A norm of a fresh linear output: every output row is certified at init."""
    d = derive_for(eps._scaled_mlp(ONE, 1.0), ADAM)
    return _op(d, "norm"), d


@cache
def _machine():
    """h at float64's default eps."""
    d = derive_for(eps._machine_premised(torch.float64), ADAM)
    return _op(d, "h"), d


@cache
def _ended():
    """B's W_out: its eps-free branch ends at 100x the base width."""
    return parameterize(derive_for(eps._scaled_mlp(Mono.of(width=-1), 1e-1), ADAM), ADAM)["W_out"]


@cache
def _free():
    """A free factor after a norm whose branch ends at ~3.16x the base width."""
    g = Graph()
    d_in, n, d_out = g.dim("in", base_size=16), g.dim("hidden", base_size=32, width=1), g.dim("out", base_size=8)
    h = g.scale(g.linear(g.input("x", d_in), n, "W_in"), Mono.of(width=-1), "scaled")
    g.loss(g.linear(g.scale(g.norm(h, "norm", eps=1e-1), None, "free"), d_out, "W_out"), CROSS_ENTROPY)
    return derive_for(g, ADAM)


@cache
def _floor_bound() -> ShippedModel:
    """B: floor-bound as built (confirmed), above its floor with its rows scaled by 1e3."""
    d = derive_for(eps._scaled_mlp(Mono.of(width=-1), 1e-4), ADAM)
    return ShippedModel(d, ADAM, eps._base_sizes(d, 1), batch=4, seq=4)


def _upstream(input_factor: float):
    d = derive_for(eps._premised(input_factor), ADAM)
    return upstream_floor_rows(ShippedModel(d, ADAM, eps._base_sizes(d, 1), batch=4, seq=4, inputs_are_data=True),
                               seeds=eps.SEEDS)


def _unexecuted():
    """B's model whose executions return nothing."""
    return floor_branch(eps.Replayed(_floor_bound().derivation, lambda ops, seed: {}), seeds=1)


def _branch(factor: float = 1.0):
    shipped = _floor_bound()
    return floor_branch(shipped if factor == 1.0 else eps._at_scale(shipped, factor), seeds=eps.SEEDS)


PLANTS = {
    "tensor_engine.assumptions:floor_attained": guards(floor_attained, ("output", "n"), [("bogus", "n")]),
    "tensor_engine.primitives.base:floor_certificate": Plant(
        lambda: floor_certificate(*_certified(), "gradient"), lambda: floor_certificate(*_certified(), "output"),
        fired=lambda why: why is None, silent=lambda why: why is not None),
    "tensor_engine.primitives.base:other_eps": Plant(lambda: other_eps(*_machine(), torch.float32),
                                                     lambda: other_eps(*_machine(), torch.float64)),
    "tensor_engine.parameterization:require_branch": guards(
        lambda width: require_branch(_ended(), {"width": width}, STEP_FIELDS), (64,), [(128,)], raises=DerivationError),
    "tensor_engine.parameterization:require_factor_branch": guards(
        lambda width: require_factor_branch(_free(), ["free"], {"width": width}), (2,), [(100,)],
        raises=DerivationError),
    "tensor_engine.validate:floor_branch": Plant(lambda: _branch(1e3), _branch),
    "tensor_engine.validate:upstream_floor_rows": Plant(lambda: _upstream(1e-5), lambda: _upstream(1.0)),
    "tensor_engine.validate:_row_margins": (Plant(lambda: _branch(1e3), _branch),
                                            Plant(_unexecuted, _branch, raises=ValueError)),
}
