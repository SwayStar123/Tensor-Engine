"""Accumulation precision (`precision.accumulation`, `Primitive.accumulations`): every declared sum is executed through
the shipped op, its terms summed with every partial sum rounded to fp16 / bf16 (`tests/precision_emulation.py`).

Tolerances: a log-log slope over 5 sizes (a factor 16) of an rms over 512 rows has standard deviation ~0.02 (three seeds
of `experiments/precision_accumulation.py`), so slopes are checked to 0.08 (4 sigma). Bounds are checked as upper bounds
(the rms constants measured are 0.3-0.5 of them). The null: fp32 accumulation of the same terms stays under its own
bound, so the reference sum and emulation are not what is measured.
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
from tensor_engine.torch_model import GraphModel, Shape
from tests.precision_emulation import recursive_sum, relative_rms_error, slope

SLOPE_TOL = 0.08
ROWS = 512
BASE = {"vocab": 64, "d_model": 32, "heads": 4, "head_dim": 8}
# d_model 8 .. 128: the aligned sums (a norm's squares) stay at u |sum| / |term| <= 0.04 in fp16, inside round to
# nearest's model; `test_nearest_departs_early_for_terms_near_zero` shows it failing beyond
WIDTHS = (0.25, 0.5, 1, 2, 4)
SEQS = (16, 32, 64, 128, 256)


def block() -> Graph:
    """A pre-norm attention block whose weight gradients sum over the positions (uses = P_eff = seq)."""
    g = Graph(seq=Mono.of(seq=1), uses=Mono.of(seq=1), positions=Mono.of(seq=1))
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim = g.dim("heads"), g.dim("head_dim", width=1)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    a = g.norm(h, "ln")
    q, k, v = (g.linear(a, (heads, head_dim), f"W_{c}") for c in "qkv")
    scores = g.contract(q, k, over=head_dim, name="scores", scale=None, free_axes=("width",))
    o = g.reshape(g.attend(g.softmax(scores, "probs"), v, "attn"), (d,), "merge")
    h = g.add(h, g.linear(o, d, "W_o"), "res")
    g.loss(g.linear(g.norm(h, "ln_f", kind="layer"), vocab, "unembed"))
    return g


GRAPH = block()
D = derive(GRAPH)


def run(width: float, seq: int, batch: int, seed: int = 0):
    """The model's recorded tensors (with gradients) at init, float64."""
    torch.manual_seed(seed)
    model = GraphModel(GRAPH, D, parameterize(D, ADAM), Shape(BASE, {"width": width, "seq": 1.0}, {})).double()
    tokens = torch.randint(0, BASE["vocab"], (batch, seq))
    (logits,), recorded = model(tokens, record=True, retain_grad=True)
    (logits * torch.randn_like(logits)).sum().backward()
    return model, {name: values[0] for name, values in recorded.items()}


def weight(model, name):
    op = GRAPH.tensors[name].producer
    stored = model.params[model._key(op, 0)]
    return op, stored, stored * model.use_multiplier(op), model.factor(op) if op.has_factor else 1.0


def rows(terms):
    """terms flattened to (rows, K) and subsampled to ``ROWS`` rows."""
    flat = terms.detach().reshape(-1, terms.shape[-1])
    pick = torch.randperm(flat.shape[0], generator=torch.Generator().manual_seed(1))[:ROWS]
    return flat[pick]


# (kind, what) -> (op name, axis, terms(model, rec) -> (terms (..., K), computed from the terms, as shipped))
def _forward(model, rec):
    _, _, w, f = weight(model, "W_o")
    terms = rec["merge"][..., None, :] * w
    return terms, f * terms.sum(-1), rec["W_o"]


def _input_gradient(model, rec):
    _, _, w, f = weight(model, "W_o")
    terms = (rec["W_o"].grad[..., :, None] * w).transpose(-1, -2)
    return terms, f * terms.sum(-1), rec["merge"].grad


def _weight_gradient(model, rec):
    op, stored, _, f = weight(model, "W_o")
    g, x = rec["W_o"].grad.flatten(0, 1), rec["merge"].flatten(0, 1)        # (positions, out), (positions, in)
    terms = (g[:, :, None] * x[:, None, :]).permute(1, 2, 0)               # (out, in, positions)
    return terms, f * model.use_multiplier(op) * terms.sum(-1), stored.grad


def _normalised(op, x, mean, gain):
    centred = x - mean if op.attrs.get("norm_kind") == "layer" else x
    return centred * torch.rsqrt(centred.pow(2).mean(-1, keepdim=True) + op.attrs["eps"]) * gain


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
    return x, _normalised(op, x, x.sum(-1, keepdim=True) / x.shape[-1], gain), rec["ln_f"]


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


CASES = {
    ("linear", "forward"): ("W_o", "width", _forward),
    ("linear", "input gradient"): ("W_o", "width", _input_gradient),
    ("linear", "weight gradient"): ("W_o", "seq", _weight_gradient),
    ("norm", "mean square"): ("ln", "width", _mean_square("ln")),
    ("norm", "mean"): ("ln_f", "width", _mean),
    ("contract", "contraction"): ("scores", "width", _contraction),
    ("softmax", "denominator"): ("probs", "seq", _denominator),
    ("attend", "values"): ("attn", "seq", _values),
}
# The declared gains of these are the trained readings (`Derivation.trained`), which init cannot show.
TRAINED_GAINS = {("contract", "contraction"), ("attend", "values")}


def declared(name: str, what: str) -> Accumulation:
    op = GRAPH.tensors[name].producer
    return next(s for s in of(op).accumulations(op, D) if s.what == what)


def test_every_declared_sum_has_a_case():
    kinds = {(op.kind, s.what) for op in GRAPH.ops for s in of(op).accumulations(op, D)}
    declaring = {kind for kind, p in PRIMITIVES.items() if type(p).accumulations is not Primitive.accumulations}
    assert kinds == set(CASES)
    assert declaring == {kind for kind, _ in CASES} | {"grouped"}


def test_undeclared_grouped_sums_raise():
    g = Graph()
    x = g.input("x", g.dim("in", width=1))
    g.loss(g.grouped(x, g.dim("members"), g.dim("out"), "W"))
    with pytest.raises(NotImplementedError, match="not declared"):
        accumulation_errors(derive(g), BF16, "nearest")


def _sizes(axis):
    return [(w, 8, 64) for w in WIDTHS] if axis == "width" else [(1.0, t, 64) for t in SEQS]


@pytest.mark.parametrize("case", sorted(CASES), ids=lambda c: f"{c[0]}-{c[1]}")
def test_conformance(case):
    name, axis, extract = CASES[case]
    s = declared(name, case[1])
    lengths, gains, errors = [], [], {}
    for width, seq, batch in _sizes(axis):
        model, rec = run(width, seq, batch)
        terms, computed, shipped = extract(model, rec)
        assert torch.allclose(computed, shipped, rtol=1e-9, atol=1e-12)    # the terms are the shipped op's sum
        lengths.append(terms.shape[-1])
        sample = rows(terms)
        gains.append(float(sample.sum(1).pow(2).mean().sqrt() / sample.pow(2).mean().sqrt()))
        for fmt, stochastic in ((FP16, False), (FP16, True), (FP32, False)):
            errors.setdefault((fmt.name, stochastic), []).append(
                relative_rms_error(sample, {"fp16": torch.float16, "fp32": torch.float32}[fmt.name], stochastic))
        k = lengths[-1]
        for fmt, stochastic in ((FP16, False), (FP16, True), (FP32, False)):
            bound = float(fmt.unit_roundoff) * ((k + 1) / 2) ** 0.5
            assert errors[(fmt.name, stochastic)][-1] <= bound
    ratios = [size[0] if axis == "width" else size[1] / SEQS[0] for size in _sizes(axis)]
    assert [n / lengths[0] for n in lengths] == pytest.approx([s.length.value({axis: r / ratios[0]}) for r in ratios])
    power = float(s.length.get(axis))
    for key in (("fp16", False), ("fp16", True)):
        assert slope(ratios, errors[key]) == pytest.approx(power / 2, abs=SLOPE_TOL), key
    assert max(errors[("fp32", False)]) < 1e-2 * min(errors[("fp16", False)])
    if case not in TRAINED_GAINS:
        assert slope(ratios, gains) == pytest.approx(float(s.gain.get(axis)), abs=SLOPE_TOL)


@pytest.mark.parametrize("stochastic, exponent", [(False, 1), (True, Fraction(1, 2))])
def test_adversarial_same_sign_terms(stochastic, exponent):
    """Repeated positive terms (Higham-Mary's constant vectors): round to nearest attains the worst exponent K,
    stochastic rounding keeps K/2; both stay under the worst-case bound u_r K."""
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
    base = {("ln", "mean square"): 32, ("W_o", "forward"): 32}
    nearest = {(e.op, e.sum.what): e for e in accumulation_errors(D, BF16, "nearest", base)}
    stochastic = {(e.op, e.sum.what): e for e in accumulation_errors(D, BF16, "stochastic", base)}
    square, forward = nearest[("ln", "mean square")], nearest[("W_o", "forward")]
    width = Mono.of(width=1)
    assert (square.error.exponent, square.worst.exponent, square.swamping.exponent) == (width / 2, width, width)
    assert forward.swamping.exponent == width / 2
    assert {s.name for s in square.stated} == {"equicorrelated partial sums", "mean-independent rounding"}
    assert {s.name for s in stochastic[("ln", "mean square")].stated} == {"equicorrelated partial sums"}
    assert stochastic[("ln", "mean square")].swamping is None
    assert stochastic[("ln", "mean square")].worst.base == 2 * square.worst.base == 2 * 2 ** -8 * 32
    # bf16 u = 2^-8: the aligned mean square stagnates at u K = 1 (width 8x base), the independent forward sum at
    # u sqrt(K) = 1 (2048x); its error u sqrt((K+1)/2) reaches 0.1 first
    assert square.breaks(1.0, "width", 1.0) == pytest.approx(8.0)
    assert forward.swamping.crossing(1.0, "width", 1.0) == pytest.approx(2048.0)
    assert forward.breaks(0.1, "width", 1.0) == pytest.approx(2 * (0.1 / 2 ** -8) ** 2 / 33)
    assert nearest[("W_o", "input gradient")].error.base is None           # no base length: nothing evaluated
    assert nearest[("W_o", "input gradient")].breaks(0.1, "width", 1.0) is None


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
    """Squares of Gaussians (a norm's statistic) put mass near zero: round to nearest absorbs the small ones well before a
    typical term reaches u |sum| (`swamping` < 1), so its error outgrows sqrt(K) from u |sum| / rms(term) ~ 0.07 in
    fp16, while still under the rms bound; stochastic rounding keeps sqrt(K). The engine's swamping size is where a
    typical term is absorbed, an upper bound on where the model holds, not where it starts to fail."""
    lengths = [128, 256, 512, 1024]
    errors = {False: [], True: []}
    for k in lengths:
        terms = torch.randn(ROWS, k, dtype=torch.float64, generator=torch.Generator().manual_seed(k)) ** 2
        for stochastic in errors:
            errors[stochastic].append(relative_rms_error(terms, torch.float16, stochastic))
        assert errors[False][-1] <= float(FP16.unit_roundoff) * ((k + 1) / 2) ** 0.5
    assert slope(lengths, errors[False]) > 0.5 + 2 * SLOPE_TOL
    assert slope(lengths, errors[True]) == pytest.approx(0.5, abs=SLOPE_TOL)


def test_cancellation_beyond_independent_is_rejected(monkeypatch):
    op = GRAPH.tensors["ln"].producer
    monkeypatch.setattr(type(of(op)), "accumulations",
                        lambda self, op, d: (Accumulation("mean square", Mono.of(width=1), Mono.of(width=Fraction(1, 4))),))
    with pytest.raises(ValueError, match="outside"):
        accumulation_errors(D, BF16, "nearest")
