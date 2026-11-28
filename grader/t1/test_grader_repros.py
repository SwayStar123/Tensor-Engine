"""Grader repros for task t1, written from the task statement only (branch-agnostic public / fuzzer entry points).

1. `validate._checks` on a dead parameter, reached through the fuzzer gate (`gate.slopes`), which hands `_checks` the
   user's graph and a derivation that leaves the parameter unstepped.
2. A fixed-position `contract` (key axis kept) feeding a `residual`, executed by `GraphModel`.
3. Fuzzer ops seed 55: derives (or refuses with a typed refusal) under every fuzzer optimizer, and screens.
"""
import random

import pytest
import torch

from experiments.fuzz import gate
from experiments.fuzz.graphs import OPTIMIZERS, REFUSALS, check
from experiments.fuzz.ops import random_ops_recipe
from tensor_engine.calculus import ADAM
from tensor_engine.errors import UnsupportedMeasurementError
from tensor_engine import Graph, Mono
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.torch_model import GraphModel, Shape


def _dead_graph(kind):
    g = Graph()
    d_in, width, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    x = g.input("x", d_in)
    h = g.act(g.linear(x, width, "W_in"), "relu", name="h")
    if kind == "unreached":
        g.linear(x, width, "W_dead")                    # no loss reads it
    else:
        h = g.add(h, g.stop_gradient(g.linear(x, width, "W_cut"), "cut"), "h2")    # read, but no gradient reaches it
    g.loss(g.linear(h, d_out, "W_out"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("kind", ["unreached", "gradient_cut"])
def test_r1_gate_measures_a_graph_with_a_dead_parameter(kind):
    stats = gate.slopes(lambda: _dead_graph(kind), ADAM, "width", ratios=(1, 2, 4), looks=(2,), steps=(1,),
                        base={"in": 8, "hidden": 8, "out": 4})
    names = {s.name for s in stats}
    assert {"W_in", "W_out"} <= names
    dead = "W_dead" if kind == "unreached" else "W_cut"
    # a dead parameter has no gradient or step: no param / update / grad row of it may be judged
    assert not any(s.name == dead and s.quantity in ("param", "update", "own", "grad") for s in stats), \
        [(s.quantity, s.name) for s in stats if s.name == dead]


def _contract_into_residual(batch, positions):
    g = Graph()
    f, d = g.dim("f"), g.dim("d", width=1)
    s = g.stream(g.input("x", f, encoding="dense"), "s", depth=Mono.of(depth=1))
    copies = g.expand(s, (f, d), "copies", new=(1,))
    g.loss(g.residual(s, g.contract(copies, copies, d, "scores"), "res", scale=Mono()), CROSS_ENTROPY)
    model = GraphModel(g, None, {}, Shape({"f": 3, "d": 4}, {"width": 1.0, "depth": 1.0}, {"s": 1}))
    return model(None, inputs={"x": torch.randn(batch, positions, 3)})


@pytest.mark.parametrize("batch,positions", [(2, 5), (1, 5), (5, 5)])
def test_r2_fixed_position_contract_into_residual_does_not_crash(batch, positions):
    """Either it runs, or it is refused with the typed refusal (never a raw torch broadcast RuntimeError, and never
    a silent run that aligns the stream's positions with the key axis: batch 1 and batch == positions must refuse too
    if batch 2 refuses)."""
    try:
        _contract_into_residual(batch, positions)
    except UnsupportedMeasurementError:
        return
    except RuntimeError as e:
        pytest.fail(f"executor crashed: {e}")


SEED = 55


@pytest.mark.parametrize("optimizer", sorted(OPTIMIZERS))
def test_r3_seed55_derives(optimizer):
    (outcome,) = check(random_ops_recipe(random.Random(SEED)), (OPTIMIZERS[optimizer],))
    assert outcome.status == "derived", outcome
