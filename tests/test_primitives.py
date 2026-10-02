"""The primitive registry (`tensor_engine.primitives`): one class per op kind holds all of that kind's knowledge."""
import pytest

from tensor_engine import activations, primitives
from tensor_engine.primitives.base import Primitive

from . import models as M

REQUIRED = ("forward", "delta", "backward", "carried", "forward_zero", "backward_zero", "changes", "init_parity")


@pytest.mark.parametrize("kind", sorted(primitives.PRIMITIVES))
def test_every_primitive_defines_the_required_rules(kind):
    primitive = primitives.PRIMITIVES[kind]
    assert primitive.kind == kind
    for name in REQUIRED:
        assert getattr(type(primitive), name) is not getattr(Primitive, name), f"{kind} does not define {name}"
    if primitive.executed:
        assert type(primitive).predict is not Primitive.predict, f"{kind} runs but predicts no init RMS"
    assert primitive.stream_role in (None, "start", "update")


def test_the_test_models_use_only_registered_kinds():
    graphs = [M.mlp(2), M.transformer(scale_heads=True, qk_norm=True, glu=True), M.hdit_graph(),
              M.deep_transformer(modern=True, tied=True), M.deep_transformer(stream="normalized", biases=True,
                                                                             pos_embed=True)]
    used = {op.kind for g in graphs for op in g.ops}
    assert used <= primitives.KINDS
    with pytest.raises(NotImplementedError):
        primitives.of(type("Op", (), {"kind": "unknown"})())


@pytest.mark.parametrize("fn", sorted(activations.ACTIVATIONS))
def test_declared_oddness_matches_the_executed_function(fn):
    import torch
    x = torch.randn(64, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    f = activations.resolve(activations.ACTIVATIONS[fn].torch)
    assert torch.allclose(f(-x), -f(x)) == activations.ACTIVATIONS[fn].odd


@pytest.mark.parametrize("kind", sorted(primitives.PRIMITIVES))
def test_declared_claims_are_the_ones_the_module_reads(kind):
    """A primitive's ``claims`` are exactly the claims its module imports (and so reads through its globals, where a
    test can patch them)."""
    import sys

    from tensor_engine.claims.core import Claim
    primitive = primitives.PRIMITIVES[kind]
    module = sys.modules[type(primitive).__module__]
    held = {name for name, value in vars(module).items() if isinstance(value, Claim)}
    assert set(primitive.claims) == held


def test_rules_read_exactly_the_claims_they_import():
    import re
    from pathlib import Path

    from tensor_engine import rules
    source = (Path(rules.__file__)).read_text(encoding="utf-8")
    imported = set(re.search(r"from \.claims import \(([^)]*)\)", source).group(1).replace("\n", " ")
                   .replace(" ", "").split(",")) - {""}
    assert set(rules.CLAIMS_USED) == imported
    assert rules.KINDS == primitives.KINDS


def test_a_derivation_reports_its_primitives_stated_assumptions():
    from tensor_engine import ADAM, derive_for
    from tensor_engine.primitives.softmax import SPREAD_ATTENTION
    stated = derive_for(M.deep_transformer(), ADAM, init_independent_of=("depth",)).stated
    assert SPREAD_ATTENTION in stated and len(stated) == len(set(stated))
    assert derive_for(M.mlp(2), ADAM).stated == ()


def test_graph_builders_are_the_primitives():
    from tensor_engine.graph import Graph
    for primitive in primitives.PRIMITIVES.values():
        for name in primitive.builders:
            assert getattr(Graph, name) is getattr(type(primitive), name)


def test_per_op_keys_positions_and_dilution_override_the_graph_defaults():
    from tensor_engine import Graph, Mono
    g = Graph(seq=Mono.of(seq=1), positions=Mono.of(positions=1), depth_dilution=Mono.of(dilution=1))
    d = g.dim("d", width=1)
    x = g.stream(g.linear(g.input("x", g.dim("in")), d, "embed"), "s", depth=Mono.of(depth=1))
    q = g.linear(x, d, "W_q", positions=Mono.of(batch=1))
    g.softmax(g.contract(q, q, over=d, name="scores", keys=Mono.of(window=1)), "probs")
    g.residual(x, g.linear(x, d, "W_v"), "res", dilution=Mono())
    ops = {op.output.name: op for op in g.ops}
    assert ops["W_q"].attrs["positions"] == Mono.of(batch=1) and ops["W_v"].attrs["positions"] == g.positions
    assert ops["scores"].attrs["keys"] == Mono.of(window=1) and ops["probs"].attrs["keys"] == g.seq
    assert ops["res"].attrs["dilution"] == Mono() and ops["embed"].attrs["positions"] == g.positions


def test_conformance_measures_a_graph_without_token_inputs():
    """validate.measure builds every input from its encoding and the targets from the loss input: no tokens needed."""
    from tensor_engine import ADAM, Graph
    from tensor_engine.validate import measure
    g = Graph()
    h = g.act(g.linear(g.input("x", g.dim("feats"), encoding="dense"), g.dim("hidden", width=1), "W_in"), "relu")
    g.loss(g.linear(h, g.dim("classes"), "W_out"))
    _, _, data = measure(g, ADAM, "width", (1, 2), {"feats": 8, "hidden": 16, "classes": 5}, {}, seq=2, batch=2,
                         seeds=1)
    assert {("forward", "W_out"), ("delta", "W_in"), ("param", "W_in")} <= set(data[2])
