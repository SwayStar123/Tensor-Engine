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
from tensor_engine.frontend import trace
from tensor_engine.model_zoo.torch_models import MLP
from tensor_engine.primitives import PRIMITIVES, of
from tensor_engine.primitives.base import Accumulation, Primitive
from tensor_engine.precision.accumulation import accumulation_errors
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tests.precision_emulation import recursive_sum, relative_rms_error, slope

SLOPE_TOL = 0.08
ROWS = 512
RUNS = 4
SR_DRAWS = 3
BASE = {"vocab": 64, "d_model": 32, "heads": 1, "head_dim": 32}     # head_dim >= 8: K >= 8 in every case
# d_model 8 .. 128: the aligned sums (a norm's squares) stay at u |sum| / |term| <= 0.04 in fp16, inside round to
# nearest's model; `test_nearest_departs_early_for_terms_near_zero` shows it failing beyond
WIDTHS = (0.25, 0.5, 1, 2, 4)
SEQS = (16, 32, 64, 128, 256)
BATCHES = (4, 8, 16, 32, 64)


def block() -> Graph:
    """A pre-norm attention block on a dense input; weight gradients sum over batch x positions (uses = P_eff = seq)."""
    g = Graph(seq=Mono.of(seq=1), positions=Mono.of(seq=1), uses=Mono.of(seq=1))
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim = g.dim("heads"), g.dim("head_dim", width=1)
    h = g.input("x", d, encoding="dense")
    a = g.norm(h, "ln")
    q, k, v = (g.linear(a, (heads, head_dim), f"W_{c}") for c in "qkv")
    scores = g.contract(q, k, over=head_dim, name="scores", scale=None, free_axes=("width",))
    o = g.reshape(g.attend(g.softmax(scores, "probs"), v, "attn"), (d,), "merge")
    o = g.gain(g.bias(g.linear(o, d, "W_o"), "b_o"), "gate", (d,))
    h = g.lerp(h, g.add(h, o, "res"), "mix", "mix_w", (d,))
    g.loss(g.linear(g.norm(h, "ln_f", kind="layer"), vocab, "unembed"))
    return g


def stack() -> Graph:
    """A pre-norm residual MLP stack over depth (``depth`` blocks)."""
    g = Graph()
    d = g.dim("d_model", width=1)
    h = g.stream(g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_e"), "stream", depth=Mono.of(depth=1))
    branch = g.linear(g.act(g.linear(g.norm(h, "ln"), d, "W_a"), "relu", name="act"), d, "W_b")
    g.loss(g.linear(g.residual(h, branch, "res"), g.dim("out"), "W_out"))
    return g


def copies() -> Graph:
    """A feature vector repeated into a growing number of copies, each read by its own weights."""
    g = Graph()
    d = g.dim("d")
    e = g.expand(g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in"), (g.dim("copies", width=1), d),
                 "copied")
    g.loss(g.linear(e, g.dim("out"), "W_out"))
    return g


GRAPH = block()
D = derive(GRAPH)
SETUPS = {"block": (GRAPH, D, BASE, {}, "d_model"), "stack": (stack(), None, {"in": 16, "d_model": 32, "out": 8},
                                                              {"stream": 4}, "in"),
          "copies": (copies(), None, {"in": 16, "d": 16, "copies": 32, "out": 8}, {}, "in")}
SETUPS = {key: (g, d if d is not None else derive(g), base, depth, input_dim)
          for key, (g, d, base, depth, input_dim) in SETUPS.items()}


def model_at(width: float, seed: int = 0, setup: str = "block", depth: float = 1.0) -> GraphModel:
    graph, d, base, base_depth, _ = SETUPS[setup]
    torch.manual_seed(seed)
    shape = Shape(base, {"width": width, "seq": 1.0, "depth": depth}, base_depth)
    return GraphModel(graph, d, parameterize(d, ADAM), shape).double()


def run(width: float, seq: int, batch: int, seed: int = 0, setup: str = "block", depth: float = 1.0):
    """The model's recorded tensors (with gradients) at init, float64: each tensor at its first layer, and every
    layer's under ``"@layers"``."""
    model = model_at(width, seed, setup, depth)
    graph, _, base, _, input_dim = SETUPS[setup]
    x = torch.randn(batch, seq, model.shape.size(graph, input_dim), dtype=torch.float64)
    (logits,), recorded = model(None, record=True, retain_grad=True, inputs={"x": x})
    (logits * torch.randn_like(logits)).sum().backward()
    return model, {"x": x, "@layers": recorded, **{name: values[0] for name, values in recorded.items()}}


def weight(model, name):
    op = model.graph.tensors[name].producer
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
    """One value coordinate per (example, head): the coordinates of one row share its weights, so more would be
    correlated rows."""
    p = _last_query(rec["probs"])                                           # (B, H, Tk)
    terms = p * rec["W_v"][..., 0].transpose(1, 2)                         # (B, H, Tk)
    return terms, terms.sum(-1), rec["attn"][:, -1, :, 0]


def _value_gradient(model, rec):
    p = rec["probs"][:, :, 0]                                               # (B, Tq, H): every query sees key 0
    terms = (p[..., None] * rec["attn"].grad).permute(0, 2, 3, 1)          # (B, H, d, Tq)
    return terms, terms.sum(-1), rec["W_v"].grad[:, 0]


def _depth(model, rec):
    """The stream's start then one branch write per block (the recursive sum the residual executes); K counts the
    blocks."""
    f = model.factor(model.graph.tensors["res"].producer)
    layers = rec["@layers"]
    writes = torch.stack([rec["stream"]] + [f * b for b in layers["W_b"]], -1)
    return writes[..., 1:], writes.sum(-1), layers["res"][-1]


def _copies_gradient(model, rec):
    terms = rec["copied"].grad.movedim(-2, -1)                             # (B, T, d, copies)
    return terms, terms.sum(-1), rec["W_in"].grad


def _probability_gradient(model, rec):
    terms = rec["attn"].grad[:, :, None] * rec["W_v"][:, None]             # (B, Tq, Tk, H, d)
    return terms, terms.sum(-1), rec["probs"].grad


CASES = {
    ("linear", "forward"): ("block", "W_o", "width", _forward),
    ("linear", "input gradient"): ("block", "W_o", "width", _input_gradient),
    ("linear", "weight gradient"): ("block", "W_o", "batch", _parameter_gradient(
        "W_o", lambda rec, w: rec["W_o"].grad[..., :, None] * rec["merge"][..., None, :])),
    ("bias", "weight gradient"): ("block", "b_o", "batch", _parameter_gradient("b_o", lambda rec, w: rec["b_o"].grad)),
    ("gain", "weight gradient"): ("block", "gate", "batch", _parameter_gradient(
        "gate", lambda rec, w: rec["gate"].grad * rec["b_o"])),
    ("lerp", "weight gradient"): ("block", "mix", "batch", _parameter_gradient(
        "mix", lambda rec, w: rec["mix"].grad * (rec["res"] - rec["x"]))),
    ("norm", "weight gradient"): ("block", "ln", "batch", _parameter_gradient(
        "ln", lambda rec, w: rec["ln"].grad * rec["ln"] / w)),
    ("norm", "mean square"): ("block", "ln", "width", _mean_square("ln")),
    ("norm", "mean"): ("block", "ln_f", "width", _mean),
    ("contract", "contraction"): ("block", "scores", "width", _contraction),
    ("softmax", "denominator"): ("block", "probs", "seq", _denominator),
    ("attend", "values"): ("block", "attn", "seq", _values),
    ("attend", "value gradient"): ("block", "attn", "seq", _value_gradient),
    ("attend", "weight gradient"): ("block", "attn", "width", _probability_gradient),
    ("residual", "depth"): ("stack", "res", "depth", _depth),
    ("expand", "copies gradient"): ("copies", "copied", "width", _copies_gradient),
}
# Sums whose growth is checked only against the bound: a causal key's value gradient weights its queries by ~1/query,
# so its late terms are tiny next to the partial sum and the measured slope is noisy (0.37-0.70 per octave of seq).
BOUND_ONLY = {("attend", "value gradient")}
# Declared gains that are trained readings (`Derivation.trained`, training gradients, a stream's own changes adding
# coherently over depth), which init cannot show; the linear forward's is measured after training in
# `test_trained_readout_forward_gain`.
TRAINED_GAINS = {("contract", "contraction"), ("attend", "values"), ("attend", "value gradient"),
                 ("attend", "weight gradient"), ("residual", "depth"), ("expand", "copies gradient")}
SIZES = {"width": [(w, 8, 64, 1.0) for w in WIDTHS], "seq": [(1.0, t, 64, 1.0) for t in SEQS],
         "batch": [(1.0, 16, b, 1.0) for b in BATCHES], "depth": [(1.0, 8, 16, r) for r in (1, 2, 4, 8, 16)]}


def declared(setup: str, name: str, what: str) -> Accumulation:
    graph, d, *_ = SETUPS[setup]
    op = graph.tensors[name].producer
    return next(s for s in of(op).accumulations(op, d) if s.what == what)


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
    assert {(op.kind, s.what) for graph, d, *_ in SETUPS.values() for op in graph.ops
            for s in of(op).accumulations(op, d)} == set(CASES)
    assert {"grouped", "hyper_residual", "mix", "position_reduce", "sink_softmax"} <= undeclared
    with pytest.raises(NotImplementedError):
        Primitive().accumulations(None, None)


class _Positions(torch.nn.Module):
    """The model zoo's MLP, traced at two sequence lengths too, so its uses count each position."""

    def __init__(self, width, seq):
        super().__init__()
        self.mlp, self.seq = MLP(int(width)), int(seq)

    def forward(self, x):
        return self.mlp(x)


def test_traced_weight_gradient_counts_each_position_once():
    """On a traced model a use's ``uses`` is the measured batch x positions count (`frontend.parameter_uses`), and P_eff
    (``positions``) is not counted again: every weight gradient sums over B x seq terms, for a hand graph too."""
    traced = trace(_Positions, lambda m: (torch.randn(2, m.seq, 32),), None, {"x": "BTF"},
                   axes={"width": (32, 64), "seq": (8, 16)})
    d = derive(traced.graph)
    gradients = {op.output.name: s for op in traced.graph.ops for s in of(op).accumulations(op, d)
                 if s.what == "weight gradient"}
    assert len(gradients) == 6                       # three linear weights, three biases
    assert {s.length for s in gradients.values()} == {Mono.of(batch=1, seq=1)}
    errors = accumulation_errors(d, BF16, "nearest")
    assert {e.sum.length for e in errors if e.sum.what == "weight gradient"} == {Mono.of(batch=1, seq=1)}
    assert declared("block", "W_o", "weight gradient").length == Mono.of(batch=1, seq=1)


def test_inconsistent_positions_raise():
    g = Graph(positions=Mono.of(seq=1))             # P_eff grows, the hard per-step count is fixed
    g.loss(g.linear(g.input("x", g.dim("in", width=1), encoding="dense"), g.dim("out"), "W"))
    with pytest.raises(ValueError, match="exceeds the hard use count"):
        accumulation_errors(derive(g), BF16, "nearest")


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


def _measure(extract, setup, width, seq, batch, depth):
    """(K, ``ROWS`` rows of terms) from at least ``RUNS`` independently initialised models (the rows of one model share
    its weights); each run's terms must sum to the shipped value."""
    samples, length, seed = [], None, 0
    while seed < RUNS or sum(len(s) for s in samples) < ROWS:
        model, rec = run(width, seq, batch, seed, setup, depth)
        terms, computed, shipped = extract(model, rec)
        assert torch.allclose(computed, shipped, rtol=1e-9, atol=1e-12)    # the terms are the shipped op's sum
        length = terms.shape[-1]
        samples.append(rows(terms, seed)[:ROWS // RUNS])
        seed += 1
    return length, torch.cat(samples)[:ROWS]


@pytest.mark.parametrize("case", sorted(CASES), ids=lambda c: f"{c[0]}-{c[1]}")
def test_conformance(case):
    setup, name, axis, extract = CASES[case]
    s = declared(setup, name, case[1])
    keys = (("fp16", False), ("fp16", True), ("fp32", False))
    lengths, gains, errors = [], [], {key: [] for key in keys}
    for width, seq, batch, depth in SIZES[axis]:
        k, sample = _measure(extract, setup, width, seq, batch, depth)
        lengths.append(k)
        gains.append(float(sample.sum(1).pow(2).mean().sqrt() / sample.pow(2).mean().sqrt()))
        for fmt, stochastic in keys:
            dtype = {"fp16": torch.float16, "fp32": torch.float32}[fmt]
            # stochastic rounding: rms over SR_DRAWS independent roundings of the same terms (its own sampling noise)
            error = (sum(relative_rms_error(sample, dtype, stochastic, seed) ** 2
                         for seed in range(SR_DRAWS if stochastic else 1)) / (SR_DRAWS if stochastic else 1)) ** 0.5
            assert error <= float({"fp16": FP16, "fp32": FP32}[fmt].unit_roundoff) * k ** 0.5
            errors[(fmt, stochastic)].append(error)
    ratios = [size[{"width": 0, "seq": 1, "batch": 2, "depth": 3}[axis]] for size in SIZES[axis]]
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
    declared_gain = float(declared("block", "unembed", "forward").gain.get("width"))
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
