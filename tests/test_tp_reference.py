"""`limit_reference`: the caller's derivation against the Tensor Programs limit, its rows those of `tp.compare`, what is
out of its reach, and a planted fault it must catch."""
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace

import pytest

from experiments.tp_engine_check import GRAPHS, TRANSFORMER_BASE, base_lr
from tensor_engine import (ADAM, LION, MUON, SGD, Graph, Mono, derive, derive_for, derive_in_limit_regime,
                           limit_reference, parameterize)
from tensor_engine.model_zoo.models import copy_sum, mlp, transformer
from tensor_engine.primitives import PRIMITIVES, Primitive, conformance_cases, of
from tensor_engine.tp import BASE_EPS
from tensor_engine.tp.compare import ParticleNoise, Row, _first_steps, compare, rank_regime_mismatches, verdicts
from tensor_engine.tp.reference import DERIVABLE, UNSUPPORTED, UNSUPPORTED_OR_ERROR, has_limit_rule, limit_data

CHEAP = {"steps": 1, "robust": 0, "virtual": 32, "sample": 128}


def reference_rows(d, base, base_depth=None, rules=None, **kwargs):
    """`compare` called directly on the reference's inputs."""
    optimizer = d.row_steps[0]
    tokens, targets, inputs = limit_data(d.graph, base)
    rules = parameterize(d, optimizer) if rules is None else rules
    return compare(d.graph, d, rules, optimizer, base, tokens, targets, base_depth=base_depth, inputs=inputs,
                   base_lr=base_lr(d.graph, optimizer), base_eps=BASE_EPS, **kwargs)


def run(d, base, **kwargs):
    return limit_reference(d, base, lr=base_lr(d.graph, d.row_steps[0]), **kwargs)


def assert_rows_are_compares(result, expected_rows):
    """The reference ran, saw the rows (not none) `compare` gives on the same inputs, and reads their kinds."""
    assert result.applicable, result.out_of_reach
    assert expected_rows
    assert [(str(r), r.kind) for r in result.rows] == [(str(r), r.kind) for r in expected_rows]
    assert result.agreement == {(r.quantity, r.name): {s.step: s.kind for s in expected_rows
                                                      if (s.quantity, s.name) == (r.quantity, r.name)}
                                for r in expected_rows}
    assert [str(r) for r in result.real] == [str(r) for r in expected_rows if r.kind == "real"]


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=lambda o: o.name)
def test_mlp_rows_are_compares_at_a_small_limit(optimizer):
    """Plumbing at one step and 32 virtual particles; no claim about the rows."""
    build, base, base_depth = GRAPHS["mlp"]
    d = derive_for(build(), optimizer)
    assert_rows_are_compares(run(d, base, base_depth=base_depth, **CHEAP), reference_rows(d, base, base_depth, **CHEAP))


@pytest.mark.slow
@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=lambda o: o.name)
def test_mlp_rows_are_compares(optimizer):
    build, base, base_depth = GRAPHS["mlp"]
    d = derive_for(build(), optimizer, init_independent_of=("depth",))
    result = run(d, base, base_depth=base_depth)
    assert_rows_are_compares(result, reference_rows(d, base, base_depth, steps=3, robust=2, virtual=128, sample=512))
    assert result.real == []


@pytest.mark.slow
@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=lambda o: o.name)
def test_transformer_rows_are_compares(optimizer):
    """One step on one layer (more steps cost minutes in the limit)."""
    d = derive_for(transformer(n_layers=1), optimizer)
    assert_rows_are_compares(run(d, TRANSFORMER_BASE, **CHEAP), reference_rows(d, TRANSFORMER_BASE, **CHEAP))


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=lambda o: o.name)
def test_the_callers_derivation_is_the_one_compared(optimizer):
    """A given init for W_h1 moves the engine's order of its output, and the limit, run under that derivation's rules,
    agrees with the moved order."""
    build, base, base_depth = GRAPHS["mlp"]
    graph, key = build(), ("forward", "W_h1")
    default = derive_for(graph, optimizer)
    given = derive_for(graph, optimizer, init={"W_h1": Mono.of(width=Fraction(-1))})
    assert default.forward["W_h1"] != given.forward["W_h1"]
    rows = []
    for d in (default, given):
        result = run(d, base, base_depth=base_depth, **CHEAP)
        assert_rows_are_compares(result, reference_rows(d, base, base_depth, **CHEAP))
        (row,) = [r for r in result.rows if (r.quantity, r.name) == key]
        assert row.engine == d.forward["W_h1"].get("width") and result.agreement[key] == {0: "agree"}
        rows.append(row)
    assert rows[0].tp != rows[1].tp


def test_a_derivation_without_an_optimizer_is_refused():
    build, base, _ = GRAPHS["mlp"]
    with pytest.raises(ValueError, match="without an optimizer"):
        limit_reference(derive(build()), base, lr=0.02)


def test_a_full_rank_derivation_is_out_of_reach_and_the_limit_regime_one_runs():
    """Muon derived at rank "full" reads a counted rank growing with width the fixed-batch limit does not realise: every
    such parameter (`rank_regime_mismatches`) is out of reach, naming the helper; the limit-regime derivation runs."""
    build, base, base_depth = GRAPHS["mlp"]
    full = derive_for(build(), MUON)
    mismatched = rank_regime_mismatches(full)
    assert mismatched
    result = run(full, base, base_depth=base_depth, **CHEAP)
    assert [(g.name, g.category, g.triage) for g in result.out_of_reach] == [
        (name, "rank regime", DERIVABLE) for name in mismatched]
    assert all("derive_in_limit_regime" in g.reason for g in result.out_of_reach) and result.rows == []
    d = derive_in_limit_regime(build(), MUON, base, base_depth)
    assert rank_regime_mismatches(d) == {}
    result = run(d, base, base_depth=base_depth, **CHEAP)
    assert result.applicable and result.rows


def test_optimizer_without_a_limit_rule_lists_every_parameter():
    graph = mlp(depth=1)
    result = run(derive_for(graph, LION), GRAPHS["mlp"][1])
    assert not result.applicable and result.rows == []
    assert [(g.name, g.category) for g in result.out_of_reach] == [
        (n, "transform") for n, p in graph.params.items() if p.trainable]
    assert all(g.reason and g.triage == UNSUPPORTED for g in result.out_of_reach)


def test_every_op_and_parameter_out_of_reach_is_listed(monkeypatch):
    """The score_bias case under Lion, with a planted second kind without a limit rule (softmax): every op of both
    kinds and every trained parameter is listed."""
    case = conformance_cases()["score_bias"]
    d = derive_for(case.graph(), LION)
    monkeypatch.setattr(type(PRIMITIVES["softmax"]), "limit", Primitive.limit)
    missing = [op for op in d.graph.ops if not has_limit_rule(op.kind)]
    assert {"score_bias", "softmax"} <= {op.kind for op in missing}
    gaps = run(d, dict(case.kwargs)["base"]).out_of_reach
    assert [(g.name, g.category, g.kind) for g in gaps[:len(missing)]] == [
        (op.output.name, "op", op.kind) for op in missing]
    assert [(g.name, g.category) for g in gaps[len(missing):]] == [
        (n, "transform") for n, p in d.graph.params.items() if p.trainable]
    assert all(g.triage == UNSUPPORTED for g in gaps)


def test_verdicts_set_each_rows_kind():
    """`verdicts` and `_first_steps` set the kind with the verdict: one row of each of their branches."""
    engine = {("update", name): Fraction(claim) if claim is not None else None
              for name, claim in (("larger", 0), ("none", None), ("agree", 0), ("smaller", 0), ("zero", 0))}
    tp = {"larger": 1, "none": 1, "agree": 0, "smaller": -1, "zero": None}
    raw = [("update", name, 1, None if e is None else Fraction(e), 1.0) for name, e in tp.items()]
    assert {r.name: r.kind for r in verdicts(raw, engine)} == {
        "larger": "real", "none": "real", "agree": "agree", "smaller": "real", "zero": "real"}
    # flagged: particle noise; seen at a larger order by a replica: real above the engine's order, else unresolved
    noisy = ParticleNoise(seeds=2, family=1, flagged={("update", "larger", 1)},
                          larger={("update", "smaller", 1): -1, ("update", "none", 1): 2})
    assert {r.name: r.kind for r in verdicts(raw, engine, noisy)} == {
        "larger": "noise", "none": "real", "agree": "agree", "smaller": "unresolved", "zero": "real"}

    def first_steps(predicted, first):
        ahead = SimpleNamespace(at=lambda *_: predicted, first=lambda *_: first, stated=())
        (row,) = _first_steps([Row("update", "x", 1, Fraction(0), Fraction(-1), 1.0, "TP smaller", kind="real")],
                              ahead)
        return row.kind
    assert first_steps(Mono.of(width=Fraction(-1, 2)), 2) == "real"     # the engine predicts another order here
    assert first_steps(Mono.of(width=-1), None) == "onset"             # its order at no fixed step
    assert first_steps(Mono.of(width=-1), 3) == "onset"                # its order from step 3


def test_saturation_is_a_real_row(monkeypatch):
    """The "LIMIT SATURATES" row, made by `compare` from a trace whose run it marks saturated."""
    import tensor_engine.tp.compare as module
    real = module.limit_rows

    def saturating(*args, **kwargs):
        model, trace, rows = real(*args, **kwargs)
        trace.saturated = 1
        trace.issues.append("planted growth")
        return model, trace, rows
    monkeypatch.setattr(module, "limit_rows", saturating)
    build, base, base_depth = GRAPHS["mlp"]
    rows = reference_rows(derive_for(build(), SGD), base, base_depth, **CHEAP)
    assert [(r.name, r.kind) for r in rows if r.quantity == "limit" and r.kind != "agree"] == [("saturation", "real")]


@pytest.mark.parametrize("error, triage", [(NotImplementedError("declared gap"), UNSUPPORTED),
                                           (ValueError("bad"), UNSUPPORTED_OR_ERROR)])
def test_refusals_are_out_of_reach_with_their_triage(monkeypatch, error, triage):
    monkeypatch.setattr("tensor_engine.tp.reference.compare", lambda *_, **__: (_ for _ in ()).throw(error))
    build, base, base_depth = GRAPHS["mlp"]
    result = run(derive_for(build(), SGD), base, base_depth=base_depth)
    (gap,) = result.out_of_reach
    assert not result.applicable and result.rows == []
    assert (gap.name, gap.category, gap.kind, gap.reason, gap.triage) == (
        "run", "run refusal", type(error).__name__, str(error), triage)
    assert gap.where.startswith("test_tp_reference.py:")


def test_other_runtime_errors_propagate(monkeypatch):
    def fail(*_, **__):
        raise RuntimeError("other")
    monkeypatch.setattr("tensor_engine.tp.reference.compare", fail)
    build, base, base_depth = GRAPHS["mlp"]
    with pytest.raises(RuntimeError, match="other"):
        run(derive_for(build(), SGD), base, base_depth=base_depth)


def _planted(graph):
    """SGD's derivation and rules, and the rules with W_h1's init raised by r^1/2."""
    d = derive_for(graph, SGD, init_independent_of=("depth",))
    rules = parameterize(d, SGD)
    return d, rules, {**rules, "W_h1": replace(rules["W_h1"], init_std=rules["W_h1"].init_std + Mono.of(
        width=Fraction(1, 2)))}


def test_planted_init_fault_is_a_tp_larger_row():
    build, base, base_depth = GRAPHS["mlp"]
    graph = build()
    d, rules, planted = _planted(graph)
    assert run(d, base, base_depth=base_depth, rules=rules, steps=1).real == []
    caught = run(d, base, base_depth=base_depth, rules=planted, steps=1)
    layer_output = next(op.output.name for op in graph.ops if op.param is not None and op.param.name == "W_h1")
    assert any(r.verdict.startswith("TP LARGER") and r.name == layer_output for r in caught.real)
    assert caught.agreement[("forward", layer_output)] == {0: "real"}


def test_planted_fault_that_grows_logits_is_a_real_disagreement():
    build, base, base_depth = GRAPHS["mlp"]
    d, _, planted = _planted(build())
    caught = run(d, base, base_depth=base_depth, rules=planted, steps=2)
    assert [r.verdict.split(":")[0] for r in caught.real] == ["LIMIT DIVERGES"]


def _tied_norm(eps: float):
    """Gemma's shape: a tied embedding with a sqrt(d) input factor into a fixed-eps RMSNorm, at the tied readout's init
    n^-1, so the norm reads an n^-1/2 input; ADAM's derivation."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    h = g.linear(g.input("tokens", vocab), d, "embed", scale=Mono.of(width=Fraction(1, 2)))
    y = g.act(g.linear(g.norm(h, "ln", gain=False, eps=eps), d, "W"), "relu", name="y")
    g.loss(g.linear(g.norm(y, "ln_f", gain=False, eps=eps), vocab, "head", shared="embed", scale=None,
                    free_axes=("width",)))
    return derive_for(g, ADAM, init={"embed": Mono.of(width=-1)})


@pytest.mark.parametrize("eps", [1e-6, 1e-12])
def test_a_norm_eps_crossover_is_carried_per_row_and_the_limit_reads_past_it(eps):
    """The norm's eps outgrows its input's moment along width: its forward row and the rows reading it hold only below
    the crossover where the moment (read at 1 at the base build) falls to eps. The limit reads past it where it treats
    eps as non-negligible (1e-6) and agrees otherwise (1e-12): no row is a real disagreement."""
    d = _tied_norm(eps)
    op = d.graph.tensors["ln"].producer
    moment, ratio = of(op).eps_moment(op, [d.forward["embed"]])
    (own,) = [c for c in d.crossovers[("forward", "ln")] if c.holds == "below"]
    assert own.crossover == pytest.approx(ratio ** (1 / float(moment.get("width"))))
    assert all(own in d.crossovers[key] for key in (("forward", "ln_f"), ("forward", "head"), ("delta", "y")))
    result = run(d, {"vocab": 16, "d": 16}, **CHEAP)
    assert result.real == []
    past = {(r.quantity, r.name) for r in result.rows if r.kind == "crossover"}
    assert (("forward", "ln") in past) == (eps == 1e-6)


def test_a_planted_fault_off_the_crossovers_rows_stays_real():
    """The embedding's init raised by r^1/2: its own forward row rests on no crossover, so it is still caught."""
    d = _tied_norm(1e-6)
    rules = parameterize(d, ADAM)
    planted = {**rules, "embed": replace(rules["embed"], init_std=rules["embed"].init_std + Mono.of(
        width=Fraction(1, 2)))}
    caught = run(d, {"vocab": 16, "d": 16}, rules=planted, **CHEAP)
    assert caught.agreement[("forward", "embed")] == {0: "real"}


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=lambda o: o.name)
def test_a_change_built_through_a_fixed_size_tensor_is_independent_of_the_weight(optimizer):
    """copy_sum with its copies' map and readout frozen: the change the readout W_out reads is W_c applied to V's update,
    built from finitely many sums over growing coordinates (V's output is fixed-size), so in the limit it does not
    depend on W_out (no built share) and the limit agrees on every row; trained copies build it through W_c's update."""
    d = derive_for(copy_sum(trainable=False), optimizer)
    assert d.assumptions.propagation.share("W_out") is None
    assert derive_for(copy_sum(), optimizer).assumptions.propagation.share("W_out") is not None
    assert run(d, {dim: 16 for dim in d.graph.dims}, **{**CHEAP, "steps": 2}).real == []
