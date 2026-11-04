"""The fuzzer's Tensor Programs check: applicability, agreement with `tp.compare`, and a planted fault it must catch."""
from dataclasses import replace

import pytest

from experiments.fuzz import tp_check
from experiments.fuzz.tp_check import UNSUPPORTED, kind_of, limit_rows, supported_kinds
from experiments.tp_engine_check import GRAPHS, TRANSFORMER_BASE, data as driver_data
from tensor_engine import ADAM, LION, SGD, Mono, derive_for, parameterize
from tensor_engine.model_zoo.models import mlp, transformer
from tensor_engine.tp import BASE_EPS
from tensor_engine.tp.compare import compare
from fractions import Fraction


def reference_real(graph, base, optimizer, base_depth=None, **kwargs):
    """The real disagreements of `compare` called as `tp_engine_check` does, on the driver's own data."""
    d = derive_for(graph, optimizer, init_independent_of=("depth",))
    tokens, targets = driver_data(graph, base)
    rows = compare(graph, d, parameterize(d, optimizer), optimizer, base, tokens, targets, base_depth=base_depth,
                   base_lr=0.5 if optimizer is SGD else 0.02, base_eps=BASE_EPS, **kwargs)
    return {(r.quantity, r.name, r.step) for r in rows if kind_of(r) == "real"}


def fuzzer_real(result):
    return {(d.quantity, d.name, d.step) for d in result.real}


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=lambda o: o.name)
def test_mlp_agrees_with_compare(optimizer):
    build, base, base_depth = GRAPHS["mlp"]
    result = limit_rows(build(), optimizer, base, base_depth=base_depth)
    expected = reference_real(build(), base, optimizer, base_depth, steps=3, robust=2, virtual=128, sample=512)
    assert result.applicable
    assert fuzzer_real(result) == expected == set()


@pytest.mark.slow
@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=lambda o: o.name)
def test_transformer_matches_compare(optimizer):
    """One step on one layer (more steps cost minutes in the limit); the first-step rows it leaves are `compare`'s."""
    kwargs = {"steps": 1, "robust": 0, "virtual": 32, "sample": 128}
    result = limit_rows(transformer(n_layers=1), optimizer, TRANSFORMER_BASE, **kwargs)
    expected = reference_real(transformer(n_layers=1), TRANSFORMER_BASE, optimizer, **kwargs)
    assert result.applicable
    assert fuzzer_real(result) == expected


def test_unsupported_primitive_or_optimizer_is_not_applicable():
    graph = mlp(depth=1)
    by_optimizer = limit_rows(graph, LION, GRAPHS["mlp"][1])
    assert not by_optimizer.applicable and by_optimizer.reason and by_optimizer.triage == UNSUPPORTED
    assert by_optimizer.error_type == "NotImplementedError"
    missing = supported_kinds()["missing_kinds"]
    assert missing and "lion" in supported_kinds()["unsupported_optimizers"]


def test_planted_init_fault_is_a_tp_larger_row():
    build, base, base_depth = GRAPHS["mlp"]
    graph = build()
    d = derive_for(graph, SGD, init_independent_of=("depth",))
    rules = parameterize(d, SGD)
    planted = dict(rules)
    planted["W_h1"] = replace(rules["W_h1"], init_std=rules["W_h1"].init_std + Mono.of(width=Fraction(1, 2)))
    assert limit_rows(graph, SGD, base, base_depth=base_depth, rules=rules, steps=1).real == []
    caught = limit_rows(graph, SGD, base, base_depth=base_depth, rules=planted, steps=1)
    layer_output = next(op.output.name for op in graph.ops if op.param is not None and op.param.name == "W_h1")
    assert any(d.verdict.startswith("TP LARGER") and d.name == layer_output for d in caught.real)


def test_planted_fault_that_grows_logits_is_a_real_disagreement():
    build, base, base_depth = GRAPHS["mlp"]
    graph = build()
    d = derive_for(graph, SGD, init_independent_of=("depth",))
    rules = parameterize(d, SGD)
    planted = {**rules, "W_h1": replace(rules["W_h1"], init_std=rules["W_h1"].init_std + Mono.of(width=Fraction(1, 2)))}
    caught = limit_rows(graph, SGD, base, base_depth=base_depth, rules=planted, steps=2)
    assert [d.verdict.split(":")[0] for d in caught.real] == ["LIMIT DIVERGES"]
