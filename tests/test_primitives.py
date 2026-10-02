"""The primitive registry (`tensor_engine.primitives`): one class per op kind holds all of that kind's knowledge."""
import pytest

from tensor_engine import activations, primitives
from tensor_engine.primitives.base import Primitive

from . import models as M

REQUIRED = ("carried", "forward_zero", "backward_zero", "changes", "init_parity")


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
