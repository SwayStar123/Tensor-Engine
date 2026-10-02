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
