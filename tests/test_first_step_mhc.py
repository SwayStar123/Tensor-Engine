"""First-step rules on mHC graphs (sinkhorn, hyper_residual, mixes of copied streams) against the shipped execution.

Predictions come from the rules (`step_constants`); measurements from `validate.measure_first_step` (float64, the shipped
`GraphModel` and `EngineOptimizer`) at hashed seeds. Budget per parameter: the model error the gain tests of
`tests/step_constants_cases.py` allow (Adam 15%, SGD 30%) plus three measured standard errors; a parameter whose
gradient the structure annihilates (a normalised read of exact copies, the Sinkhorn logits of copied streams) must be
zero in both, below `ZERO` of the total measured gain.
"""
import dataclasses
import functools
import importlib
from fractions import Fraction

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, MUON, SGD, Graph, derive_for, parameterize
from tensor_engine.along import INDEPENDENT, Along
from tensor_engine.model_zoo.models import multi_stream, parallel_block
from tensor_engine.primitives import PRIMITIVES
from tensor_engine.primitives.base import UnsupportedFirstStepError
from tensor_engine.primitives.hyper_residual import conformance_graph
from tensor_engine.primitives.sinkhorn import SAMPLES, ExecutedLaw
from tensor_engine.step_constants import Stat, step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_ops import sinkhorn
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import _ratios_of, measure_first_step
from tests.step_constants_cases import hashed_seeds

BASE = {"vocab": 64, "d": 32, "n": 4, "d_ff": 64, "half": 16, "joined": 64}
BATCH, SEQ, SEEDS, SEED_BLOCK = 2, 4, 24, 5
BUDGET = {"adam": 0.15, "sgd": 0.30, "muon": 0.15}
OPTIMIZERS = {"adam": ADAM, "sgd": SGD, "muon": MUON}
ZERO = 1e-9
step_constants_module = importlib.import_module("tensor_engine.step_constants")


def _bias_before_norm():
    """A read of copies, then a bias of nonzero init, then a norm: the read's gradient is not orthogonal to it."""
    g = Graph()
    vocab, d, n, x = _copies(g)
    gate = g.act(g.linear(g.norm(x, "xh", gain=False), (n,), "W_pre"), "sigmoid", name="A")
    read = g.bias(g.mix(gate, x, n, "read"), "rb", zero_init=False)
    g.loss(g.linear(g.norm(read, "ln", gain=False), vocab, "head"))
    return g


def _heads_from_fixed_kv(heads_grow):
    """Key-value heads (a fixed axis) repeated onto the query heads, an activation, an output map: grouped-query
    attention's value path."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    heads = g.dim("heads", width=1) if heads_grow else g.dim("heads")
    kv, head_dim = g.dim("kv"), g.dim("hd") if heads_grow else g.dim("hd", width=1)
    v = g.expand(g.linear(g.linear(g.input("tokens", vocab), d, "embed"), (kv, head_dim), "W_v"), (heads, head_dim),
                 "v_rep", new=())
    o = g.linear(g.act(v, "relu", name="a"), d, "W_o")
    g.loss(g.linear(g.norm(o, "lnf", gain=False), vocab, "head"))
    return g


def _offset_act():
    """A shifted pre-activation: an activation's input with a derived nonzero mean."""
    g = Graph()
    i, h, o = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    z = g.offset(g.linear(g.input("x", i, encoding="dense"), h, "W1"), "sh", value=1.0)
    g.loss(g.linear(g.act(z, "tanh", name="a"), o, "W2"))
    return g


GQA_BASE = {"vocab": 32, "d": 32, "heads": 4, "kv": 2, "hd": 8}
CASES = {
    "multi_stream": (lambda: multi_stream(blocks=2), BASE, {}),
    "hyper": (conformance_graph, BASE, {"stream": 2}),
    "bias_before_norm": (lambda: _bias_before_norm(), BASE, {}),
    "gqa_growing": (lambda: _heads_from_fixed_kv(True), {**GQA_BASE, "kv": 1}, {}),
    "gqa_fixed": (lambda: _heads_from_fixed_kv(False), GQA_BASE, {}),
    "offset_act": (_offset_act, {"in": 16, "hidden": 32, "out": 8}, {}),
    "parallel_block": (parallel_block, {"vocab": 64, "d_model": 32, "d_ff": 64, "heads": 4, "kv_heads": 1,
                                        "head_dim": 8}, {}),
}


def _model(case, optimizer):
    build, base, depth = CASES[case]
    graph = build()
    derivation = derive_for(graph, optimizer, init_independent_of=("depth",))
    return GraphModel(graph, derivation, parameterize(derivation, optimizer),
                      Shape(base, _ratios_of({"width": 1}), depth)), derivation


def _predict(case, name):
    model, _ = _model(case, OPTIMIZERS[name])
    return step_constants(model, OPTIMIZERS[name], batch=BATCH, seq_len=SEQ, betas=DEFAULT_BETAS)


@functools.lru_cache(maxsize=None)
def _measured(case, name):
    optimizer = OPTIMIZERS[name]
    model, derivation = _model(case, optimizer)
    _, base, depth = CASES[case]
    runs = [measure_first_step(model.graph, optimizer, base, {"width": 1}, batch=BATCH, seq=SEQ, seed=seed,
                               derivation=derivation, base_depth=depth)
            for seed in hashed_seeds(SEEDS, SEED_BLOCK)]
    return {key: np.array([run.gain[key] for run in runs]) for key in runs[0].gain}


def _misses(case, name, predicted):
    """The parameters whose predicted gain falls outside the budget of the measured one."""
    measured = _measured(case, name)
    total = sum(gains.mean() for gains in measured.values())
    misses = []
    for key, gains in measured.items():
        mean, se = gains.mean(), gains.std(ddof=1) / np.sqrt(len(gains))
        step = predicted.params.get(key)
        pred = 0.0 if step is None else step.gain
        if pred <= ZERO * total:
            if abs(mean) > ZERO * total:
                misses.append((key, pred, mean))
        elif abs(pred / mean - 1.0) > BUDGET[name] + 3.0 * se / mean:
            misses.append((key, pred, mean))
    return misses


@pytest.mark.parametrize(("case", "name"), [("multi_stream", "adam"), ("multi_stream", "sgd"), ("hyper", "adam")])
def test_mhc_first_step_gains_match_the_executed_step(case, name):
    predicted = _predict(case, name)
    assert _misses(case, name, predicted) == []
    names = {s.name for s in predicted.stated}
    assert {"sinkhorn first-step quadrature", "stream second moments"} <= names


def test_a_normalised_read_of_copies_and_the_copies_sinkhorn_logits_have_no_gradient():
    """Block 0 reads exact copies: the read gate's gradient is orthogonal to its output's normalisation, the Sinkhorn
    logits' cotangent is constant along the sources (eps = 1e-6: zero up to its defect)."""
    predicted = _predict("multi_stream", "adam")
    measured = _measured("multi_stream", "adam")
    total = sum(gains.mean() for gains in measured.values())
    for key in (("W_pre0", 0), ("S_pre0", 0), ("W_res0", 0), ("S_res0", 0)):
        step = predicted.params.get(key)
        assert (0.0 if step is None else step.gain) <= ZERO * total
        assert abs(measured[key].mean()) <= ZERO * total


def _without_orthogonality(monkeypatch):
    norm = PRIMITIVES["norm"]
    rule = type(norm).first_step

    def first_step(self, op, xs, y, sc):
        out = rule(self, op, xs, y, sc)
        return dataclasses.replace(out, backward=lambda g: tuple(dataclasses.replace(r, radial=1.0)
                                                                for r in out.backward(g)))
    monkeypatch.setattr(type(norm), "first_step", first_step)


def _independent_cotangent(monkeypatch):
    backward = ExecutedLaw.backward
    monkeypatch.setattr(ExecutedLaw, "backward", lambda self, cotangent: backward(self, np.eye(len(cotangent))))


@pytest.mark.parametrize("mutant", [_without_orthogonality, _independent_cotangent])
def test_the_comparison_catches_a_mutant_rule(monkeypatch, mutant):
    """A norm whose input gradient is not orthogonal to its input, and a Sinkhorn backward that reads its cotangent
    as independent entries (no annihilation of copied streams), each move a prediction outside its budget."""
    mutant(monkeypatch)
    assert _misses("multi_stream", "adam", _predict("multi_stream", "adam"))


def test_an_unbounded_mixing_of_streams_is_refused():
    graph = multi_stream(blocks=2, mixing="sigmoid")
    derivation = derive_for(graph, ADAM, init_independent_of=("depth",))
    model = GraphModel(graph, derivation, parameterize(derivation, ADAM), Shape(BASE, _ratios_of({"width": 1}), {}))
    with pytest.raises(UnsupportedFirstStepError, match="mix.*sums over the sources are not bounded"):
        step_constants(model, ADAM, batch=BATCH, seq_len=SEQ, betas=DEFAULT_BETAS)


def test_a_step_that_is_not_entrywise_refuses_copied_inputs():
    model, _ = _model("multi_stream", MUON)
    with pytest.raises(UnsupportedFirstStepError, match="correlated along fixed axes.*not entrywise"):
        step_constants(model, MUON, batch=BATCH, seq_len=SEQ, betas=DEFAULT_BETAS)


def test_executed_law_reads_the_executed_sinkhorn():
    """Its Jacobian is autograd's of `torch_ops.sinkhorn` per draw; the shift-averaged moments have one mean square per
    entry; a cotangent constant along the rows has (at eps = 0) the projection the rule applies."""
    law = ExecutedLaw(4, 20, 1e-6, 0.9)
    z = law._z[:3].clone()
    jacobian = torch.autograd.functional.jacobian(lambda v: sinkhorn(v, 20, 1e-6).reshape(3, -1), z)
    per_draw = torch.stack([jacobian.reshape(3, 16, 3, 16)[i, :, i] for i in range(3)]).numpy()
    np.testing.assert_allclose(law._jacobian[:3], per_draw, rtol=0, atol=1e-14)
    np.testing.assert_allclose(np.diag(law.second), law.ms, rtol=1e-12)
    covariance, _, _ = law.backward(np.eye(16))
    np.testing.assert_allclose(np.diag(covariance), np.mean(np.diag(covariance)), rtol=1e-12)
    assert law.output_correlation(1.0) == pytest.approx(1.0, rel=1e-12)
    exact = ExecutedLaw(4, 20, 0.0, 0.9)
    rows = np.kron(np.ones((4, 4)), np.eye(4))     # constant along the rows (sources), any along the columns
    assert np.abs(exact.backward(rows)[0]).max() < 1e-12 * np.abs(exact.backward(np.eye(16))[0]).max()
    assert SAMPLES == law._out.shape[0]


def _copies(g, width=1):
    vocab, d, n = g.dim("vocab"), g.dim("d", width=width), g.dim("n")
    x = g.expand(g.linear(g.input("tokens", vocab), d, "embed"), (n, d), "copies", new=(0,))
    return vocab, d, n, x


def _gated_read(offset=0.5):
    """Copies read by a gate (sigmoid(.) + offset) times a learned gain: the read's mean square is the gate's second
    moment along the streams, n ms + n (n - 1) mean^2, so it reads the mean the offset and the gain carry."""
    g = Graph()
    vocab, d, n, x = _copies(g)
    z = g.bias(g.linear(g.norm(x, "xh", gain=False), (n,), "W_pre"), "S_pre")
    gate = g.gain(g.offset(g.act(z, "sigmoid", name="sig"), "shift", value=offset), "alpha", (n,))
    g.loss(g.linear(g.norm(g.mix(gate, x, n, "read"), "ln", gain=False), vocab, "head"))
    return g


def _gated_model(graph):
    derivation = derive_for(graph, ADAM, init_independent_of=("depth",))
    return GraphModel(graph, derivation, parameterize(derivation, ADAM), Shape(BASE, _ratios_of({"width": 4}), {}))


def _read_rms(graph, seeds=8):
    rms = []
    for seed in hashed_seeds(seeds, SEED_BLOCK):
        torch.manual_seed(seed)
        _, recorded = _gated_model(graph).double()(torch.randint(0, BASE["vocab"], (BATCH, SEQ)), record=True)
        rms.append(float(recorded["read"][0].pow(2).mean().sqrt()))
    return float(np.mean(rms))


def _predicted_read(graph):
    return step_constants(_gated_model(graph), ADAM, batch=BATCH, seq_len=SEQ,
                          betas=DEFAULT_BETAS).forward["read"][0].rms


def test_offset_and_gain_carry_the_gate_mean_into_a_read_of_copies(monkeypatch):
    """Predicted against executed read RMS (width 4x, 8 seeds; budget 5%: the gate's Gaussian pre-activation at
    finite width). Mutants: an offset whose output reads as zero-mean misses; a gain that derives no along is
    refused."""
    graph = _gated_read()
    measured = _read_rms(graph)
    assert _predicted_read(graph) == pytest.approx(measured, rel=0.05)
    offset = type(PRIMITIVES["offset"])
    rule = offset.first_step
    monkeypatch.setattr(offset, "first_step", lambda self, op, xs, y, sc: dataclasses.replace(
        rule(self, op, xs, y, sc), along=INDEPENDENT))
    assert _predicted_read(graph) != pytest.approx(measured, rel=0.05)
    monkeypatch.undo()
    gain = type(PRIMITIVES["gain"])
    gain_rule = gain.first_step
    monkeypatch.setattr(gain, "first_step", lambda self, op, xs, y, sc: dataclasses.replace(
        gain_rule(self, op, xs, y, sc), structured=False))
    with pytest.raises(NotImplementedError, match="read.*correlated operands"):
        _predicted_read(graph)


def test_a_profiled_gradient_reaching_a_read_of_copies_is_refused():
    """A feature slice after the read pads its gradient (`Stat.profile`): the mix declares no map of it."""
    g = Graph()
    vocab, d, n, x = _copies(g)
    gate = g.act(g.linear(g.norm(x, "xh", gain=False), (n,), "W_pre"), "sigmoid", name="A")
    read = g.mix(gate, x, n, "read")
    kept = g.slice(read, (g.dim("half", width=1),), "kept", select={0: (Fraction(0), Fraction(1, 2))})
    g.loss(g.linear(g.norm(kept, "ln", gain=False), vocab, "head"))
    derivation = derive_for(g, ADAM, init_independent_of=("depth",))
    model = GraphModel(g, derivation, parameterize(derivation, ADAM), Shape(BASE, _ratios_of({"width": 1}), {}))
    with pytest.raises(UnsupportedFirstStepError, match="mix.*declares no map of a gradient's per-coordinate scale"):
        step_constants(model, ADAM, batch=BATCH, seq_len=SEQ, betas=DEFAULT_BETAS)


def _undeclared_copies(g, through):
    """Copies through a feature slice or concat, which derive no along."""
    vocab, d, n, x = _copies(g)
    if through == "slice":
        return vocab, d, n, g.slice(x, (n, g.dim("half", width=1)), "kept", select={1: (Fraction(0), Fraction(1, 2))})
    other = g.expand(g.linear(g.tensors["tokens"], d, "embed2"), (n, d), "copies2", new=(0,))
    return vocab, d, n, g.concat([x, other], (n, g.dim("joined", width=1)), "kept")


@pytest.mark.parametrize("through", ["slice", "concat"])
def test_copies_through_an_undeclared_op_are_refused_at_a_read_of_the_streams(through):
    g = Graph()
    vocab, d, n, kept = _undeclared_copies(g, through)
    gate = g.act(g.linear(g.norm(kept, "xh", gain=False), (n,), "W_pre"), "sigmoid", name="A")
    g.loss(g.linear(g.norm(g.mix(gate, kept, n, "read"), "ln", gain=False), vocab, "head"))
    with pytest.raises(NotImplementedError, match="reads the entries of kept along n.*correlated operands"):
        _step(g, ADAM)


def test_copies_through_a_concat_are_refused_under_a_step_that_is_not_entrywise():
    """Its output's along is not derived after a correlated input: Muon on a weight reading it refuses."""
    g = Graph()
    vocab, d, n, kept = _undeclared_copies(g, "concat")
    g.loss(g.linear(g.norm(g.linear(g.norm(kept, "xh", gain=False), d, "W_read"), "ln", gain=False), vocab, "head"))
    with pytest.raises(UnsupportedFirstStepError, match="input entries may be correlated along fixed axes.*not entrywise"):
        _step(g, MUON)


def _step(graph, optimizer, base=BASE):
    derivation = derive_for(graph, optimizer, init_independent_of=("depth",))
    model = GraphModel(graph, derivation, parameterize(derivation, optimizer),
                       Shape(base, _ratios_of({"width": 1}), {}))
    return step_constants(model, optimizer, batch=BATCH, seq_len=SEQ, betas=DEFAULT_BETAS)


@pytest.mark.parametrize(("case", "name"), [("bias_before_norm", "sgd"), ("bias_before_norm", "adam"),
                                            ("offset_act", "muon")])
def test_rules_near_the_streams_match_the_executed_step(case, name):
    """A bias of nonzero init passes a normalisation's orthogonality to its input as one summand's share (the read's
    gate is not annihilated); a shifted activation input keeps independent entries, so Muon is not refused."""
    assert _misses(case, name, _predict(case, name)) == []


@pytest.mark.parametrize("case", ["gqa_growing", "offset_act", "parallel_block"])
def test_graphs_without_correlated_streams_keep_their_muon_constants(monkeypatch, case):
    """Without copies along a fixed axis the along changes nothing for Muon: the constants equal those with the law
    guard switched off, and nothing is refused."""
    predicted = {key: step.gain for key, step in _predict(case, "muon").params.items()}
    monkeypatch.setattr(step_constants_module, "_law_entries", lambda op, law, entrywise: None)
    assert predicted == {key: step.gain for key, step in _predict(case, "muon").params.items()}


def test_heads_repeated_along_a_fixed_axis_refuse_a_step_that_is_not_entrywise():
    """Copies along fixed heads are correlated entries, on which Muon's step is not read (a deliberate tightening: the
    independent reading measured W_o 1.03, W_v 0.83)."""
    with pytest.raises(UnsupportedFirstStepError, match="may be correlated along fixed axes.*not entrywise"):
        _predict("gqa_fixed", "muon")


def _shifted_logits():
    """Sinkhorn logits with a mean every entry shares: a shifted linear regrouped into the matrix."""
    g = Graph()
    vocab, d, n, x = _copies(g)
    flat = g.offset(g.linear(g.norm(x, "xh", gain=False), (g.dim("nn"),), "W_res"), "shift", value=3.0)
    mixing = g.sinkhorn(g.reshape(flat, (n, n), "square"), n, n, "B")
    g.loss(g.linear(g.norm(g.mix(mixing, x, n, "mixed"), "ln", gain=False), vocab, "head"))
    return g


def test_sinkhorn_reads_its_logits_fluctuation_about_their_mean():
    """The shared mean cancels in the row normalisation: the quadrature reads the fluctuation RMS (predicted against
    executed B RMS, 8 seeds, budget 2%); a mean not derived is refused, not read as zero."""
    graph, base = _shifted_logits(), {**BASE, "nn": 16}
    derivation = derive_for(graph, ADAM, init_independent_of=("depth",))
    measured = []
    for seed in hashed_seeds(8, SEED_BLOCK):
        torch.manual_seed(seed)
        model = GraphModel(graph, derivation, parameterize(derivation, ADAM), Shape(base, _ratios_of({"width": 1}), {}))
        _, recorded = model.double()(torch.randint(0, BASE["vocab"], (BATCH, SEQ)), record=True)
        measured.append(float(recorded["B"][0].pow(2).mean()))
    assert _step(graph, ADAM, base).forward["B"][0].rms == pytest.approx(np.sqrt(np.mean(measured)), rel=0.02)
    op = graph.tensors["B"].producer
    with pytest.raises(UnsupportedFirstStepError, match="sinkhorn.*mean not derived"):
        PRIMITIVES["sinkhorn"].first_step(op, [Stat(1.0, along=Along())], None, None)
