"""Accumulation precision (`precision.accumulation`, `Primitive.accumulations`): every declared sum is executed through
the shipped op, its terms summed with every partial sum rounded to fp16 / bf16 (`tests/precision_emulation.py`).

Tolerances: a log-log slope over 5 sizes (a factor 16) of an rms over 512 rows has standard deviation ~0.02 (three seeds
of `experiments/precision_accumulation.py`), so slopes are checked to 0.08 (4 sigma). Bounds are checked as upper bounds
(the rms constants measured are 0.3-0.5 of them). The null: fp32 accumulation of the same terms stays under 1% of the
fp16 error, so the reference sum and the emulation are not what is measured.
"""
from __future__ import annotations

from fractions import Fraction

import pytest
import torch

from tensor_engine import ADAM, Graph, Mono, derive, parameterize
from tensor_engine.formats import BF16, FP16, FP32
from tensor_engine.primitives import PRIMITIVES, of
from tensor_engine.primitives.base import Accumulation, Primitive
from tensor_engine.precision.accumulation import accumulation_errors
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tests.precision_emulation import recursive_sum, relative_rms_error, slope

SLOPE_TOL = 0.08
ROWS = 512
RUNS = 4
BASE = {"vocab": 64, "d_model": 32, "heads": 1, "head_dim": 32}     # head_dim >= 8: K >= 8 in every case
# d_model 8 .. 128: the aligned sums (a norm's squares) stay at u |sum| / |term| <= 0.04 in fp16, inside round to
# nearest's model; `test_nearest_departs_early_for_terms_near_zero` shows it failing beyond
WIDTHS = (0.25, 0.5, 1, 2, 4)
SEQS = (16, 32, 64, 128, 256)
BATCHES = (4, 8, 16, 32, 64)


def block() -> Graph:
    """A pre-norm attention block on a dense input; weight gradients sum over batch x positions (P_eff = seq)."""
    g = Graph(seq=Mono.of(seq=1), positions=Mono.of(seq=1))
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim = g.dim("heads"), g.dim("head_dim", width=1)
    h = g.input("x", d, encoding="dense")
    a = g.norm(h, "ln")
    q, k, v = (g.linear(a, (heads, head_dim), f"W_{c}") for c in "qkv")
    scores = g.contract(q, k, over=head_dim, name="scores", scale=None, free_axes=("width",))
    o = g.reshape(g.attend(g.softmax(scores, "probs"), v, "attn"), (d,), "merge")
    o = g.gain(g.bias(g.linear(o, d, "W_o"), "b_o"), "gate", (d,))
    h = g.add(h, o, "res")
    g.loss(g.linear(g.norm(h, "ln_f", kind="layer"), vocab, "unembed"))
    return g


GRAPH = block()
D = derive(GRAPH)


def model_at(width: float, seed: int = 0) -> GraphModel:
    torch.manual_seed(seed)
    return GraphModel(GRAPH, D, parameterize(D, ADAM), Shape(BASE, {"width": width, "seq": 1.0}, {})).double()


def run(width: float, seq: int, batch: int, seed: int = 0):
    """The model's recorded tensors (with gradients) at init, float64."""
    model = model_at(width, seed)
    x = torch.randn(batch, seq, round(BASE["d_model"] * width), dtype=torch.float64)
    (logits,), recorded = model(None, record=True, retain_grad=True, inputs={"x": x})
    (logits * torch.randn_like(logits)).sum().backward()
    return model, {"x": x, **{name: values[0] for name, values in recorded.items()}}


def weight(model, name):
    op = GRAPH.tensors[name].producer
    stored = model.params[model._key(op, 0)]
    return op, stored, stored * model.use_multiplier(op), model.factor(op) if op.has_factor else 1.0


def rows(terms, seed: int = 1):
    """terms flattened to (rows, K) and subsampled to ``ROWS`` rows."""
    flat = terms.detach().reshape(-1, terms.shape[-1])
    return flat[torch.randperm(flat.shape[0], generator=torch.Generator().manual_seed(seed))[:ROWS]]


# (kind, what) -> (op name, axis, terms(model, rec) -> (terms (..., K), computed from the terms, as shipped))
def _forward(model, rec):
    _, _, w, f = weight(model, "W_o")
    terms = rec["merge"][..., None, :] * w
    return terms, f * terms.sum(-1), rec["W_o"]


def _input_gradient(model, rec):
    _, _, w, f = weight(model, "W_o")
    terms = (rec["W_o"].grad[..., :, None] * w).transpose(-1, -2)
    return terms, f * terms.sum(-1), rec["merge"].grad


def _parameter_gradient(name, per_position):
    """A weight gradient: per-position terms (positions first) summed over the batch x positions."""
    def terms(model, rec):
        op, stored, w, f = weight(model, name)
        t = per_position(rec, w).flatten(0, 1)
        t = t.permute(*range(1, t.dim()), 0)
        return t, f * model.use_multiplier(op) * t.sum(-1), stored.grad
    return terms


def _mean_square(name):
    def terms(model, rec):
        op, _, gain, _ = weight(model, name)
        x = rec[op.inputs[0].name]
        centred = x - x.mean(-1, keepdim=True) if op.attrs.get("norm_kind") == "layer" else x
        squares = centred ** 2
        return squares, centred * torch.rsqrt(squares.mean(-1, keepdim=True) + op.attrs["eps"]) * gain, rec[name]
    return terms


def _mean(model, rec):
    op, _, gain, _ = weight(model, "ln_f")
    x = rec[op.inputs[0].name]
    centred = x - x.sum(-1, keepdim=True) / x.shape[-1]
    return x, centred * torch.rsqrt(centred.pow(2).mean(-1, keepdim=True) + op.attrs["eps"]) * gain, rec["ln_f"]


def _contraction(model, rec):
    f = model.factor(GRAPH.tensors["scores"].producer)
    terms = rec["W_q"][:, :, None] * rec["W_k"][:, None]                   # (B, Tq, Tk, H, d)
    return terms, f * terms.sum(-1), rec["scores"]


def _last_query(probs):
    return probs[:, -1].transpose(1, 2)                                     # (B, H, Tk): the query seeing every key


def _denominator(model, rec):
    scores = _last_query(rec["scores"])
    terms = torch.exp(scores - scores.amax(-1, keepdim=True))
    return terms, terms / terms.sum(-1, keepdim=True), _last_query(rec["probs"])


def _values(model, rec):
    p = _last_query(rec["probs"])                                           # (B, H, Tk)
    terms = p[..., None, :] * rec["W_v"].permute(0, 2, 3, 1)               # (B, H, d, Tk)
    return terms, terms.sum(-1), rec["attn"][:, -1]


def _value_gradient(model, rec):
    p = rec["probs"][:, :, 0]                                               # (B, Tq, H): every query sees key 0
    terms = (p[..., None] * rec["attn"].grad).permute(0, 2, 3, 1)          # (B, H, d, Tq)
    return terms, terms.sum(-1), rec["W_v"].grad[:, 0]


def _probability_gradient(model, rec):
    terms = rec["attn"].grad[:, :, None] * rec["W_v"][:, None]             # (B, Tq, Tk, H, d)
    return terms, terms.sum(-1), rec["probs"].grad


CASES = {
    ("linear", "forward"): ("W_o", "width", _forward),
    ("linear", "input gradient"): ("W_o", "width", _input_gradient),
    ("linear", "weight gradient"): ("W_o", "batch", _parameter_gradient(
        "W_o", lambda rec, w: rec["W_o"].grad[..., :, None] * rec["merge"][..., None, :])),
    ("bias", "weight gradient"): ("b_o", "batch", _parameter_gradient("b_o", lambda rec, w: rec["b_o"].grad)),
    ("gain", "weight gradient"): ("gate", "batch", _parameter_gradient(
        "gate", lambda rec, w: rec["gate"].grad * rec["b_o"])),
    ("norm", "weight gradient"): ("ln", "batch", _parameter_gradient(
        "ln", lambda rec, w: rec["ln"].grad * rec["ln"] / w)),
    ("norm", "mean square"): ("ln", "width", _mean_square("ln")),
    ("norm", "mean"): ("ln_f", "width", _mean),
    ("contract", "contraction"): ("scores", "width", _contraction),
    ("softmax", "denominator"): ("probs", "seq", _denominator),
    ("attend", "values"): ("attn", "seq", _values),
    ("attend", "value gradient"): ("attn", "seq", _value_gradient),
    ("attend", "value gradient"): ("attn", "seq", _value_gradient),
    ("attend", "weight gradient"): ("attn", "width", _probability_gradient),
}
# Sums whose growth is checked only against the bound: a causal key's value gradient weights its queries by ~1/query,
# so its late terms are tiny next to the partial sum and the measured slope is noisy (0.37-0.70 per octave of seq).
BOUND_ONLY = {("attend", "value gradient")}
# Declared gains that are trained readings (`Derivation.trained`, training gradients), which init cannot show; the
# linear forward's is measured after training in `test_trained_readout_forward_gain`.
TRAINED_GAINS = {("contract", "contraction"), ("attend", "values"), ("attend", "value gradient"),
                 ("attend", "weight gradient")}
SIZES = {"width": [(w, 8, 64) for w in WIDTHS], "seq": [(1.0, t, 64) for t in SEQS],
         "batch": [(1.0, 16, b) for b in BATCHES]}


def declared(name: str, what: str) -> Accumulation:
    op = GRAPH.tensors[name].producer
    return next(s for s in of(op).accumulations(op, D) if s.what == what)


def test_every_primitive_states_its_sums():
    """Each primitive overrides `accumulations`: () when it sums nothing, `undeclared` (raises) when its sums are not
    declared yet, else a declaration that reads the op (and has a conformance case)."""
    sum_free, undeclared, declaring = set(), set(), set()
    for kind, p in PRIMITIVES.items():
        assert "accumulations" in type(p).__dict__, kind
        try:
            assert p.accumulations(None, None) == (), kind
            sum_free.add(kind)
        except NotImplementedError:
            undeclared.add(kind)
        except (AttributeError, TypeError):
            declaring.add(kind)
    assert declaring == {kind for kind, _ in CASES}
    assert {(op.kind, s.what) for op in GRAPH.ops for s in of(op).accumulations(op, D)} == set(CASES)
    assert {"grouped", "residual", "expand", "position_reduce", "sink_softmax"} <= undeclared
    with pytest.raises(NotImplementedError):
        Primitive().accumulations(None, None)


def _lookup():
    g = Graph()
    g.loss(g.linear(g.input("tokens", g.dim("vocab")), g.dim("d", width=1), "embed"))
    return g


def _grouped():
    g = Graph()
    g.loss(g.grouped(g.input("x", g.dim("in", width=1)), g.dim("members"), g.dim("out"), "W"))
    return g


@pytest.mark.parametrize("graph", [_lookup, _grouped], ids=["lookup", "grouped"])
def test_undeclared_sums_raise(graph):
    with pytest.raises(NotImplementedError, match="not declared"):
        accumulation_errors(derive(graph()), BF16, "nearest")


def _measure(extract, width, seq, batch):
    """(K, ``ROWS`` rows of terms) from at least ``RUNS`` independently initialised models (the rows of one model share
    its weights); each run's terms must sum to the shipped value."""
    samples, length, seed = [], None, 0
    while seed < RUNS or sum(len(s) for s in samples) < ROWS:
        model, rec = run(width, seq, batch, seed)
        terms, computed, shipped = extract(model, rec)
        assert torch.allclose(computed, shipped, rtol=1e-9, atol=1e-12)    # the terms are the shipped op's sum
        length = terms.shape[-1]
        samples.append(rows(terms, seed)[:ROWS // RUNS])
        seed += 1
    return length, torch.cat(samples)[:ROWS]


@pytest.mark.parametrize("case", sorted(CASES), ids=lambda c: f"{c[0]}-{c[1]}")
def test_conformance(case):
    name, axis, extract = CASES[case]
    s = declared(name, case[1])
    keys = (("fp16", False), ("fp16", True), ("fp32", False))
    lengths, gains, errors = [], [], {key: [] for key in keys}
    for width, seq, batch in SIZES[axis]:
        k, sample = _measure(extract, width, seq, batch)
        lengths.append(k)
        gains.append(float(sample.sum(1).pow(2).mean().sqrt() / sample.pow(2).mean().sqrt()))
        for fmt, stochastic in keys:
            error = relative_rms_error(sample, {"fp16": torch.float16, "fp32": torch.float32}[fmt], stochastic)
            assert error <= float({"fp16": FP16, "fp32": FP32}[fmt].unit_roundoff) * k ** 0.5
            errors[(fmt, stochastic)].append(error)
    ratios = [size[{"width": 0, "seq": 1, "batch": 2}[axis]] for size in SIZES[axis]]
    others = dict.fromkeys(s.length.axes, 1.0)
    assert [n / lengths[0] for n in lengths] == pytest.approx([s.length.value({**others, axis: r / ratios[0]})
                                                               for r in ratios])
    if case not in BOUND_ONLY:
        for key in keys[:2]:
            assert slope(ratios, errors[key]) == pytest.approx(float(s.length.get(axis)) / 2, abs=SLOPE_TOL), key
    assert max(errors[("fp32", False)]) < 1e-2 * min(errors[("fp16", False)])
    if case not in TRAINED_GAINS:
        assert slope(ratios, gains) == pytest.approx(float(s.gain.get(axis)), abs=SLOPE_TOL)


def test_trained_readout_forward_gain():
    """The readout's forward gain is a trained reading (fan-in: its grown part, aligned with the inputs it was trained
    on, dominates its entries); measured after Adam steps on a fixed batch, against the init reading fan-in / 2."""
    declared_gain = float(declared("unembed", "forward").gain.get("width"))
    widths, gains = (0.5, 1, 2, 4), {}
    for steps in (0, 50):
        gains[steps] = []
        for width in widths:
            model = model_at(width)
            x = torch.randn(16, 8, round(BASE["d_model"] * width), dtype=torch.float64)
            target = torch.randn(16, 8, BASE["vocab"], dtype=torch.float64)
            optimizer = torch.optim.Adam(param_groups(model, 1e-2))
            for _ in range(steps):
                optimizer.zero_grad()
                (logits,), _ = model(None, inputs={"x": x})
                ((logits - target) ** 2).mean().backward()
                optimizer.step()
            with torch.no_grad():
                _, rec = model(None, record=True, inputs={"x": x})
                _, _, w, _ = weight(model, "unembed")
                terms = rows(rec["ln_f"][0][..., None, :] * w)
            gains[steps].append(float(terms.sum(1).pow(2).mean().sqrt() / terms.pow(2).mean().sqrt()))
    assert declared_gain == 1
    assert slope(widths, gains[0]) == pytest.approx(0.5, abs=SLOPE_TOL)
    assert slope(widths, gains[50]) == pytest.approx(declared_gain, abs=SLOPE_TOL)


@pytest.mark.parametrize("stochastic, exponent", [(False, 1), (True, Fraction(1, 2))])
def test_adversarial_same_sign_terms(stochastic, exponent):
    """Repeated positive terms (Higham-Mary's constant vectors): round to nearest attains the worst exponent K,
    stochastic rounding keeps K/2; both stay under the worst-case bound u_r K (u_r = 2u for stochastic rounding)."""
    lengths, errors = [32, 64, 128, 256, 512], []
    for k in lengths:
        terms = (0.5 + 0.5 * torch.rand(ROWS, 1, dtype=torch.float64, generator=torch.Generator().manual_seed(k)))
        terms = terms.expand(ROWS, k)
        exact = terms.sum(1)
        error = (recursive_sum(terms, torch.float16, stochastic) - exact).abs().mean() / exact.pow(2).mean().sqrt()
        assert float(error) <= (2 if stochastic else 1) * float(FP16.unit_roundoff) * k
        errors.append(float(error))
    assert slope(lengths, errors) == pytest.approx(float(exponent), abs=SLOPE_TOL)


def test_records_exponents_assumptions_and_crossings():
    base = {("ln", "mean square"): 32, ("W_o", "forward"): 32, ("W_o", "weight gradient"): 512}
    nearest = {(e.op, e.sum.what): e for e in accumulation_errors(D, BF16, "nearest", base)}
    stochastic = {(e.op, e.sum.what): e for e in accumulation_errors(D, BF16, "stochastic", base)}
    square, forward = nearest[("ln", "mean square")], nearest[("W_o", "forward")]
    width = Mono.of(width=1)
    assert (square.error.exponent, square.worst.exponent, square.swamping.exponent) == (width / 2, width, width)
    assert forward.swamping.exponent == width / 2
    assert {s.name for s in square.stated} == {"bounded partial sums", "mean-independent rounding"}
    assert {s.name for s in stochastic[("ln", "mean square")].stated} == {"bounded partial sums"}
    assert stochastic[("ln", "mean square")].swamping is None
    assert stochastic[("ln", "mean square")].worst.base == 2 * square.worst.base == 2 * 2 ** -8 * 32
    # bf16 u = 2^-8, K = 32 r at width ratio r: the aligned mean square stagnates at u K = 1 (r = 8), the independent
    # forward sum at u sqrt(K) = 1 (r = 2048); the forward error bound u sqrt(K) reaches 0.1 first, at
    # r = (0.1 / u)^2 / 32
    assert square.breaks(1.0, "width", 1.0) == pytest.approx(8.0)
    assert forward.swamping.crossing(1.0, "width", 1.0) == pytest.approx(2048.0)
    assert forward.breaks(0.1, "width", 1.0) == pytest.approx((0.1 / 2 ** -8) ** 2 / 32)
    # the weight gradient sums over batch x positions: its gain B^(1/2) seq^(1/2) is a power of K, so the swamping
    # value at the base is u K0^(1/2)
    gradient = nearest[("W_o", "weight gradient")]
    assert gradient.sum.length == Mono.of(batch=1, seq=1)
    assert gradient.swamping.base == pytest.approx(2 ** -8 * 512 ** 0.5) and gradient.undetermined is None
    assert nearest[("W_o", "input gradient")].error.base is None           # no base length: nothing evaluated
    assert nearest[("W_o", "input gradient")].breaks(0.1, "width", 1.0) is None


def test_unevaluated_swamping_says_why():
    fixed = {e.sum.what: e for e in accumulation_errors(D, BF16, "nearest", {("unembed", "input gradient"): 64})
             if e.op == "unembed"}["input gradient"]
    assert fixed.swamping.base is None and "fixed-size" in fixed.undetermined


def test_stagnation_where_predicted():
    """Round to nearest leaves the sqrt(K) law at the predicted swamping size for an aligned sum (positive squares) and
    not for an independent one (random signs) of the same length; stochastic rounding does not stagnate."""
    generator = torch.Generator().manual_seed(0)
    before, after = 32, 1024                       # 1/8 and 4x the aligned sum's crossing u K = 1 in bf16 (K = 256)
    ratio = {}
    for k in (before, after):
        normal = torch.randn(ROWS, k, dtype=torch.float64, generator=generator)
        for label, terms in (("aligned", normal ** 2), ("independent", normal)):
            ratio[(label, k)] = (relative_rms_error(terms, torch.bfloat16, False)
                                 / relative_rms_error(terms, torch.bfloat16, True))
    assert ratio[("aligned", before)] < 2 and ratio[("independent", before)] < 2
    assert ratio[("aligned", after)] > 5
    assert ratio[("independent", after)] < 2


def test_nearest_departs_early_for_terms_near_zero():
    """Squares of Gaussians (a norm's statistic) put mass near zero: round to nearest absorbs the small ones well before
    a typical term reaches u |sum| (`swamping` < 1), so its error outgrows sqrt(K) from u |sum| / rms(term) ~ 0.07 in
    fp16, while still under the rms bound; stochastic rounding keeps sqrt(K). The engine's swamping size is an upper
    bound on where the model holds, not where it starts to fail."""
    lengths = [128, 256, 512, 1024]
    errors = {False: [], True: []}
    for k in lengths:
        terms = torch.randn(ROWS, k, dtype=torch.float64, generator=torch.Generator().manual_seed(k)) ** 2
        for stochastic in errors:
            errors[stochastic].append(relative_rms_error(terms, torch.float16, stochastic))
        assert errors[False][-1] <= float(FP16.unit_roundoff) * k ** 0.5
    assert slope(lengths, errors[False]) > 0.5 + 2 * SLOPE_TOL
    assert slope(lengths, errors[True]) == pytest.approx(0.5, abs=SLOPE_TOL)


def test_cancellation_beyond_independent_is_rejected(monkeypatch):
    width = Mono.of(width=1)
    op = GRAPH.tensors["ln"].producer
    monkeypatch.setattr(type(of(op)), "accumulations",
                        lambda self, op, d: (Accumulation("mean square", width, width / 4),))
    with pytest.raises(ValueError, match="outside"):
        accumulation_errors(D, BF16, "nearest")
