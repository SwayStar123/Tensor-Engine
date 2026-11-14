"""Conformance: the engine's exponents against measured scaling of the real computation (`validate.py`).

Every tensor's forward / loss-gradient / parameter-gradient / per-step-change slope is measured in
torch at several sizes and compared with the engine (`validate.off`: a stated finite-size allowance plus k standard
errors). Exponents the derivation marks as bounds are checked one-sided (`bounds`); known deviations it does not mark
are listed one-sided with the reason (`validate.Deviation`) and must be seen; anything else fails, so a wrong rule, a
missing sum, or drift between the rules and the executor shows up here.
"""
import dataclasses
import math
import re
from contextlib import contextmanager
from dataclasses import replace
from fractions import Fraction
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy import stats
from torch import nn

from tensor_engine import ADAMUON, DUAL, NORMUON, Graph, Mono, derive, parameterize
from tensor_engine.exponents import ONE, mono_max
from tensor_engine import solve, validate
from tensor_engine.calculus import (ADAM, MUON, SGD, Assignment, Chain, Manifold, Orthogonal, Stiefel,
                                    executed_transforms)
from tensor_engine.param_geometry import is_matrix, is_vector
from tensor_engine.bounds import LOWER, UPPER, Bound
from tensor_engine import primitives, torch_ops
from tensor_engine.primitives.norm import Norm
from tensor_engine.step_constants import GAUSSIAN_ROWS, Stat
from tensor_engine.primitives import PRIMITIVES, forward_homogeneity_certificates, of
from tensor_engine.primitives.act import range_claims
from tensor_engine.primitives.depth_read import HEAD_CHANGE
from tensor_engine.validate import (Check, Deviation, conformance, expect, expected_quantities, gate, measured, off,
                                    powered_seeds, stale)
from tensor_engine.frontend import trace
from tensor_engine.errors import DerivationError
from tensor_engine.graph import Count
from tensor_engine.assumptions import (UNIFORM_IDS, GradientScale, bounded_input_range, positive_input_floor,
                                       subgaussian_input)
from tensor_engine.solve import evaluate, evaluate_resolved

from tensor_engine.model_zoo.models import attention_block, deep_transformer, mlp
from tensor_engine.rules import Assumptions
from tensor_engine.solve import derive_for
from tests.cached import cache, copied
from tests.conftest import is_slow
from tests.step_constants_cases import sampling_sds
from tests.slope_null import LEVEL, POWER, SETS, Mean, expected_miss, log_slope, misses, planned

TRANSFORMER = {"vocab": 512, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 86}
# finite-size allowances (`validate.off`): how far a slope at these sizes may sit from its asymptotic exponent
MLP_SIZES = 0.15            # hidden widths 64-1024, fixed in / out: a one-hidden map's subleading 1/sqrt(n) terms
TRANSFORMER_SIZES = 0.3     # d_model 32-256, two heads: a pre-norm block's subleading terms (norms, softmax rows)
DEPTH_SIZES = 0.25          # 2-16 blocks: a residual stream's slopes over few blocks
CONVOLUTION_SIZES = 0.3     # 8-32 channels through 3-tap kernels: the taps' constant fan factor still bends the fit
L2_SIZES = 0.15             # 4-16 entries normalised: the norm's 1/count correction
BRACKET_SIZES = 0.1         # 16-256 positions at d_model 64: the q, k, v gradients against the CLT / coherent bracket
ATTENTION_SIZES = 0.2       # the same: the scores' and weights' forward scales, through the softmax's 1/T corrections
POSITION_TABLE_SIZES = 0.1  # 8-128 positions at d 32: a position row's B-term sum has no position-count correction
GRAPH_SIZES = 0.15          # widths 32-128, 6 nodes, MLP_SIZES' value; calibrated max |slope - exponent| (seeds 0-63,
                            # GAT 0-612 / held-out 1000+): GCN 0.06 / 0.08, GAT 0.15 / 0.11 (findings 2026-11-07).
# GAT's max, delta gelu, is -0.154 / -0.111 / -0.135 se 0.02 on seeds 0 / 1000 / 2000 (+612): pooled 0.133 se 0.011,
# below the allowance (seeds 0's 0.154 is noise about it); `Check.failure` passes up to the allowance plus k se (0.06)
# seeds giving every check of a run k se within its allowance (`validate.off`'s power rule)
MLP_SEEDS, TRANSFORMER_SEEDS, DEPTH_SEEDS, CONVOLUTION_SEEDS, L2_SEEDS, ATTENTION_SEEDS = 14, 16, 12, 16, 3, 8
GRAPH_SEEDS = powered_seeds(50)     # 47 needed at 24 seeds (the weakest node-map check), rounded up to 50
GATE_SEEDS, GRAPH_ATTENTION_SEEDS = 24, validate.powered_seeds(490)     # 487 needed at 163 (GAT's `att`), rounded up
HEAD = (Deviation("delta", "unembed", UPPER, HEAD_CHANGE),)


class _FixedFactor:
    def factor(self, op):
        return op.factor


RATIOS = {"seq": 1.0}


def _base_ctx():
    """The execution context at the base shape: a fused factor at ratio 1."""
    return SimpleNamespace(ratios=RATIOS, factor=lambda op: op.factor.value(RATIOS))


def _reduction(operation):
    from tensor_engine.primitives import of

    positions = Mono.of(seq=1)
    graph = Graph(seq=positions, positions=positions)
    x = graph.input("x", graph.dim("feature"), encoding="dense")
    op = graph.position_reduce(x, "pooled", keepdim=True, operation=operation).producer
    return graph, op, of(op)


def _slope(measure, counts=(8, 32, 128), seed_set=0):
    """One seed set's log-log slope of ``measure(count, seed)``."""
    return log_slope(counts, [measure(count, 1000 * seed_set + count) for count in counts])


def _slope_mean(measure) -> Mean:
    """The slope over `slope_null.SETS` independent seed sets, as a calibrated mean (`slope_null.Mean`)."""
    return Mean.of([_slope(measure, seed_set=k) for k in range(SETS)])


def _seq_exponent(terms) -> float:
    (term,) = terms
    return float(term.get("seq"))


@pytest.mark.parametrize("operation", ["mean", "sum"])
def test_growing_position_reduction_forward_conformance(operation):
    """The registered forward rule (and, where the solver is feasible, the derivation) against the executed reduction
    of positions that are independent at initialization: the slope is inside the null band of the rule's exponent and
    outside that of the other reduction's (power POWER)."""
    from tensor_engine import rules

    graph, op, primitive = _reduction(operation)
    other = _reduction("sum" if operation == "mean" else "mean")[1]
    forward = _seq_exponent(rules.forward(op, [Mono()], None, _FixedFactor()))
    competing = _seq_exponent(rules.forward(other, [Mono()], None, _FixedFactor()))

    def measure(count, seed):
        torch.manual_seed(seed)
        inputs = torch.randn(4096, count, 4)
        return primitive.run(op, [inputs], None, _base_ctx()).square().mean().sqrt().item()

    slope = _slope_mean(measure)
    assert not slope.rejects(forward, at=competing)
    assert slope.rejects(competing, at=forward)
    if operation == "mean":     # the sum has no stable parameterization to derive without a free scale
        graph.loss(graph.norm(op.output, "normalized", gain=False))
        assert derive(graph).forward[op.output.name] == Mono.of(seq=forward)


@pytest.mark.parametrize("operation", ["mean", "sum"])
def test_growing_position_reduction_coherent_change_conformance(operation):
    """The registered trained-change rule against a perturbation that is the same at every position (the stated
    coherent alignment): the sum's change grows like the count (LLN) and the mean's is order one, while a perturbation
    independent across positions follows the CLT slopes (the forward rule's) instead."""
    from tensor_engine import rules

    _, op, primitive = _reduction(operation)
    coherent = _seq_exponent(rules.delta(op, [Mono()], [Mono()], None, _FixedFactor()))
    clt = _seq_exponent(rules.forward(op, [Mono()], None, _FixedFactor()))

    def change(count, seed, coherent_step):
        torch.manual_seed(seed)
        base = torch.randn(256, count, 4)
        step = torch.randn(256, 1, 4) if coherent_step else torch.randn(256, count, 4)
        step = step.expand(-1, count, -1) * 1e-3
        moved = primitive.run(op, [base + step], None, _base_ctx()) - primitive.run(op, [base], None, _base_ctx())
        return moved.square().mean().sqrt().item()

    aligned = _slope_mean(lambda count, seed: change(count, seed, True))
    independent = _slope_mean(lambda count, seed: change(count, seed, False))
    assert not aligned.rejects(coherent, at=clt) and aligned.rejects(clt, at=coherent)
    assert not independent.rejects(clt, at=coherent) and independent.rejects(coherent, at=clt)


@pytest.mark.parametrize(("operation", "factor"), [("mean", lambda count: 1 / count), ("sum", lambda count: 1)])
def test_growing_position_reduction_input_backward_factor(operation, factor):
    from tensor_engine.primitives import of

    positions = Mono.of(seq=1)
    graph = Graph(seq=positions, positions=positions)
    x = graph.input("x", graph.dim("feature"), encoding="dense")
    reduced = graph.position_reduce(x, operation, keepdim=True, operation=operation)
    op = reduced.producer
    inputs = torch.randn(2, 6, 3, requires_grad=True)

    output = of(op).run(op, [inputs], None, _base_ctx())
    gradient = torch.autograd.grad(output.sum(), inputs)[0]

    torch.testing.assert_close(gradient, torch.full_like(inputs, factor(inputs.shape[1])))
    expected = Mono.of(seq=-1) if operation == "mean" else Mono()
    assert of(op).backward(op, [Mono()], Mono(), None, op.attrs["factor"], None) == [expected]


def _reading(opt):
    """``opt`` with every rank-reading transform at rank "auto": read at the measurement's counts
    (`validate.at_measurement`), not the default full rank a training run's batch x positions above the widths has."""
    return opt.with_settings(rank="auto")


MLP_KWARGS = dict(ratios=(2, 8, 32), base={"in": 32, "hidden": 32, "out": 32}, batch=1, seq=1, seeds=MLP_SEEDS)


def _lifts(graph, opt) -> bool:
    """Whether a trained parameter's rule states a rank-one first-step lift (`Stated.rank_one_lift`), derived at
    `MLP_KWARGS`' counts (`validate.at_measurement`)."""
    measured_graph = validate.at_measurement(graph, MLP_KWARGS["base"], {}, batch=MLP_KWARGS["batch"],
                                             seq=MLP_KWARGS["seq"])
    d = derive_for(measured_graph, opt, init_independent_of=("depth",))
    return any(s.rank_one_lift for stated in d.param_stated.values() for s in stated)


def _seen_above(checks, allowance) -> set[tuple[str, str]]:
    """The checks a two-sided gate would fail above their exponent (`Check.failure` without their bound)."""
    level = validate.ERROR_RATE / len(checks)
    return {(c.quantity, c.name) for c in checks if c.error > 0 and replace(c, bound=None).failure(allowance, level)}


@pytest.mark.parametrize("opt, init_law", [(_reading(Chain(t)), "gaussian") for t in executed_transforms()]
                         + [(_reading(DUAL), "gaussian"), (ADAM, "orthogonal"), (_reading(MUON), "orthogonal"),
                            (_reading(Chain(Orthogonal(orthogonaliser="exact_polar"), "muon_exact_polar")),
                             "gaussian"),
                            (ADAM, "uniform"), (SGD, "uniform")],
                         ids=lambda v: getattr(v, "name", v))
def test_mlp_width(opt, init_law):
    """Every executed transform (`calculus.executed_transforms`) as a chain: a new optimizer is checked automatically;
    DUAL's step is resolved per parameter (no bare executed instance).
    The gradient is rank one (batch 1 x 1 position); SOAP's rank-one rule holds only with a damping above float32's
    noise in the rotated gradient (`validate.BASE_EPS`, findings 2026-10-02). No init law changes an exponent
    (`init_law`). A weight-relative step has no rule from a zero init (`calculus._weight_scale`; tests/test_relative.py
    checks it is undetermined), so its biases start at unit scale."""
    graph = mlp(zero_bias=not opt.transform.weight_relative)
    checks = conformance(graph, opt, "width", **MLP_KWARGS, init_law=init_law)
    assert measured(checks) == expected_quantities(graph)
    assert off(checks, MLP_SIZES) == []
    # one use, no history: a rule with a rank-one lift (AdaMuon's: Sign(M) is exactly rank one, above the flat rule,
    # `update_norms.SIGN_FULL_RANK`) bounds the changes it reaches from below where the lift grows; exactly those are
    # seen
    lifted = {(c.quantity, c.name) for c in checks if c.bound is not None}
    assert all(c.bound.side == LOWER for c in checks if c.bound is not None)
    assert bool(lifted) == _lifts(graph, opt)
    assert _seen_above(checks, MLP_SIZES) == lifted


def test_a_one_use_weight_holds_its_init_clt_reading_without_vanishing_z_dot():
    """Every weight of the mlp is used once and nothing upstream reads it (`linear.input_may_depend_on_weight`), so the
    derivation does not state vanishing Z-dot; the CLT reading of W x at init it rests on instead holds as measured on
    GraphModel across widths."""
    from tensor_engine.assumptions import VANISHING_Z_DOT
    graph = mlp()
    assert VANISHING_Z_DOT not in derive_for(graph, SGD).stated
    checks = [c for c in conformance(graph, SGD, "width", **MLP_KWARGS) if c.quantity == "forward"
              and graph.tensors[c.name].producer is not None and graph.tensors[c.name].producer.kind == "linear"]
    assert checks and off(checks, MLP_SIZES) == []


def _gain_slope(tied: bool) -> float:
    """The measured width slope of Wf's init RMS over its input's in `models.tied_roundtrip`: 0 where W is independent of
    its input (the CLT reading at W's fan-in scale), positive where the input is built from W's own entries."""
    from tensor_engine.model_zoo.models import tied_roundtrip
    checks = {c.name: c for c in conformance(tied_roundtrip(tied), ADAM, "width", ratios=(2, 8, 32),
                                             base={"in": 8, "hidden": 32, "code": 8}, batch=1, seq=1, seeds=4)
              if c.quantity == "forward"}
    return checks["Wf"].measured - checks["a_detached"].measured


def test_a_weight_reading_its_own_transpose_is_stated_and_breaks_the_clt_reading():
    """Negative control for `linear.input_may_depend_on_weight`: Wf reads W^T c (another use of W upstream), so its
    Z-dot coefficient is nonzero; measured on GraphModel, W amplifies that input by about n^1/2 more than an independent
    input of the same shape (the untied control, whose W is the same draw), and the derivation states vanishing Z-dot."""
    from tensor_engine.assumptions import VANISHING_Z_DOT
    from tensor_engine.model_zoo.models import tied_roundtrip
    assert VANISHING_Z_DOT in derive_for(tied_roundtrip(True), ADAM).stated
    assert VANISHING_Z_DOT not in derive_for(tied_roundtrip(False), ADAM).stated
    tied, untied = _gain_slope(True), _gain_slope(False)
    assert abs(untied) < MLP_SIZES and tied - untied > 0.5 - MLP_SIZES, (tied, untied)


def _stream_read(read: str, crossed: bool) -> Graph:
    """A block writing W Q(..) into a stream; B = W^T (shared W) reads that stream's start ``read="start"`` (the stream
    after its blocks), its last update ("update") or, the control, the input it starts from ("input": no write of W in
    it). ``crossed``: two streams started before one block that writes W Q(s1) into s2 and V(s2) into s1; B reads s2."""
    g = Graph()
    vocab, n, code = g.dim("vocab"), g.dim("d_model", width=1), g.dim("code")
    h = g.linear(g.input("tokens", vocab), n, "embed")
    s = g.stream(h, "s", depth=Mono.of(depth=1))
    first = g.stream(g.linear(g.input("tokens1", vocab), n, "embed1"), "s1", depth=Mono.of(depth=1)) if crossed else s
    r = g.residual(s, g.linear(g.linear(g.norm(first, "ln", gain=False), code, "Q"), n, "W"), "res")
    out = g.residual(first, g.linear(g.norm(r, "ln1", gain=False), n, "V"), "res1") if crossed else r
    b = g.linear({"start": s, "update": r, "input": h}[read], code, "B", shared="W")
    g.loss(g.add(g.linear(g.norm(out, "ln_f", gain=False), vocab, "unembed"), g.linear(b, vocab, "U2"), "logits"))
    return g


@pytest.mark.parametrize("crossed", [False, True], ids=["one_stream", "crossed_streams"])
def test_a_stream_start_carries_its_blocks_writes_of_the_weight(crossed):
    """Negative control for `linear.input_may_depend_on_weight` through streams (`roles.refresh_weight_reads`): B reads
    the stream start after its blocks wrote W Q(..) into it, so W is not independent of B's input; it states vanishing
    Z-dot exactly as where B reads the stream's last update (with one stream GraphModel executes the two identically),
    and the measured slopes stay within the engine's. Reading the stream's input instead, W is independent of it and
    the derived CLT reading holds as measured. Crossed: the write goes into another stream than the one the block's
    input reads."""
    from tensor_engine.assumptions import VANISHING_Z_DOT

    def b_forward(read):
        graph = _stream_read(read, crossed)
        d = derive_for(graph, ADAM)
        b = next(op for op in d.graph.ops if op.output.name == "B")
        (check,) = (c for c in conformance(graph, ADAM, "width", ratios=(1, 2, 4, 8),
                                           base={"vocab": 16, "d_model": 64, "code": 8},
                                           base_depth={"s": 4, "s1": 4}, batch=2, seq=4, seeds=3)
                    if (c.quantity, c.name) == ("forward", "B"))
        return VANISHING_Z_DOT in of(b).stated(b) and VANISHING_Z_DOT in d.stated, bool(of(b).decided(b)), check
    start, update, control = b_forward("start"), b_forward("update"), b_forward("input")
    assert start[:2] == update[:2] == (True, False) and control[:2] == (False, True)
    assert start[2].engine == update[2].engine and all(c.measured < c.engine + MLP_SIZES for c in (start[2], update[2]))
    assert crossed or start[2].measured == update[2].measured
    assert abs(control[2].measured - control[2].engine) < MLP_SIZES, control[2]


class _ConstantMiddle(nn.Module):
    """in -> width -> width -> out; the middle matrix (growing fan-in) initialised to one constant."""

    def __init__(self, width):
        super().__init__()
        width = int(width)
        self.a, self.b, self.c = (nn.Linear(8, width, bias=False), nn.Linear(width, width, bias=False),
                                  nn.Linear(width, 8, bias=False))
        nn.init.constant_(self.b.weight, 1.0 / width)

    def forward(self, x):
        return self.c(torch.relu(self.b(torch.relu(self.a(x)))))


def test_a_constant_init_weight_has_no_derived_clt_reading():
    """A traced matrix of growing fan-in initialised to a constant: W x = c sum_j x_j along the all-ones row, which grows
    like n^1/2 over the CLT reading on relu inputs (measured through the traced module), so the reading that vanishing
    Z-dot's derived record rests on (W an independent zero-mean draw) fails: it is not recorded derived, and the
    reading of an undrawn init is stated."""
    from tensor_engine.assumptions import UNDRAWN_INIT_READING, VANISHING_Z_DOT

    def example(model):
        return (torch.randn(4, 8),)

    traced = trace(_ConstantMiddle, example, (32, 64), {"x": "BF"})
    assert traced.graph.params["b.weight"].init_law == "const"
    d = derive_for(traced.graph, ADAM)
    checks = validate.module_conformance(_ConstantMiddle, example, traced, d, parameterize(d, ADAM), ADAM,
                                         ratios=(1, 4, 16), seeds=3, device="cpu")
    (check,) = (c for c in checks["width"] if (c.quantity, c.name) == ("forward", "b.weight"))
    assert check.engine == 0 and check.measured > 0.5 - MLP_SIZES, check
    derived = " ".join(o.reason for o in d.decided if o.name == VANISHING_Z_DOT.name)
    assert "b.weight:" not in derived, derived
    assert UNDRAWN_INIT_READING in d.stated and UNDRAWN_INIT_READING in d.param_stated["b.weight"]


def test_a_row_measured_past_its_rank_crossover_is_undetermined():
    """A rank "auto" is read at the measurement's own counts (`validate.at_measurement`): batch x positions above the
    hidden fan at the base reads it full, which holds only up to where the fan meets them (`Derivation.crossed_along`);
    a row measured past that has no derived exponent over the range and is reported undetermined, not compared."""
    g = Graph()
    hidden = g.dim("hidden", width=1)
    h = g.act(g.linear(g.input("x", g.dim("in"), encoding="dense"), hidden, "W_in"), "relu", "h0")
    g.loss(g.linear(g.act(g.linear(h, hidden, "W_h"), "relu", "h1"), g.dim("out"), "W_out"))
    base, ratios = {"in": 32, "hidden": 32, "out": 32}, (1, 2, 4)
    muon = _reading(MUON)
    measured_graph = validate.at_measurement(g, base, {}, batch=64, seq=1)
    crossed = derive_for(measured_graph, muon).crossed_along("width", ratios, step=1)     # conformance measures step 1
    assert crossed
    _assert_crossed_undetermined(conformance(g, muon, "width", ratios=ratios, base=base, batch=64, seq=1, seeds=1),
                                 crossed, g)


def test_a_row_measured_past_a_fixed_fan_out_crossover_is_undetermined():
    """A fixed fan-out above the growing fan-in at the base: the read rank is the fan-in exactly (the base regime)
    until it meets the fan-out at 128 / 32 = 4x, past which it is fixed ("below"); a measurement reaching past it is
    reported undetermined, not compared."""
    g = Graph()
    hidden = g.dim("hidden", width=1)
    h = g.act(g.linear(g.input("x", g.dim("in"), encoding="dense"), hidden, "W_in"), "relu", "h0")
    g.loss(g.linear(g.act(g.linear(h, hidden, "W_h"), "relu", "h1"), g.dim("out"), "W_out"))
    base, ratios = {"in": 32, "hidden": 32, "out": 128}, (1, 2, 4, 8)
    muon = _reading(MUON)
    crossed = derive_for(validate.at_measurement(g, base, {}, batch=256, seq=1), muon).crossed_along("width", ratios,
                                                                                                     step=1)
    assert any(c.holds == "below" and c.crossover < max(ratios) for found in crossed.values() for c in found)
    _assert_crossed_undetermined(conformance(g, muon, "width", ratios=ratios, base=base, batch=256, seq=1, seeds=1),
                                 crossed, g)


def test_a_later_step_is_bounded_by_the_lifted_crossover_only():
    """16 uses per step below the hidden fan (64) read R; past step one the momentum lifts it above the fan, adding an
    "above" crossover along width (`calculus.LAG_LIFT`). A measurement of step 2 is undetermined on the rows resting on
    it; the same rows at step 1 cross nothing and are compared."""
    g = Graph()
    hidden = g.dim("hidden", width=1)
    h = g.act(g.linear(g.input("x", g.dim("in"), encoding="dense"), hidden, "W_in"), "relu", "h0")
    g.loss(g.linear(g.act(g.linear(h, hidden, "W_h"), "relu", "h1"), g.dim("out"), "W_out"))
    base, ratios = {"in": 64, "hidden": 64, "out": 64}, (1, 2, 4)
    muon = _reading(MUON)
    d = derive_for(validate.at_measurement(g, base, {}, batch=16, seq=1), muon)
    later = d.crossed_along("width", ratios, step=2)
    assert later and all(c.regime == "past step one" for found in later.values() for c in found)
    assert not set(later) & set(d.crossed_along("width", ratios, step=1))
    _assert_crossed_undetermined(conformance(g, muon, "width", ratios=ratios, base=base, batch=16, seq=1, seeds=1,
                                             step=2), later, g)


def _assert_crossed_undetermined(checks, crossed, graph):
    """Each crossed row is reported undetermined with its crossovers (and never passes); every other row is still
    checked against its derived exponent."""
    assert measured(checks) == expected_quantities(graph)
    for c in checks:
        if (c.quantity, c.name) in crossed:
            assert c.undetermined is not None and math.isnan(c.engine) and math.isnan(c.error)
            assert all(str(found) in c.undetermined for found in crossed[c.quantity, c.name])
        else:
            assert c.undetermined is None and math.isfinite(c.engine)
    assert any(c.undetermined is None for c in checks)


_BATCH, _SEQ = 2, 4      # `spatial_transform.conformance_case`'s, which `_resampled` executes at


def _pairwise_mix(key_count=None):
    """A head-mixing matrix over pairwise (batch, queries, keys, heads) scores; with a ``key_count`` expression, keys
    the measurement does not count."""
    g = Graph()
    d, heads, head_dim = g.dim("d", width=1), g.dim("heads"), g.dim("head_dim", width=1)
    x = g.input("x", d, encoding="dense")
    q, k, v = (g.linear(x, (heads, head_dim), f"W_{c}") for c in "qkv")
    mixed = g.linear(g.contract(q, k, over=head_dim, name="scores", key_count=key_count), heads, "W_mix")
    probs = g.softmax(mixed, "probs", key_count=key_count)
    merged = g.reshape(g.attend(probs, v, "attn", key_count=key_count), (g.dim("merged", width=1),), "merge")
    g.loss(g.linear(merged, g.dim("out"), "W_o"))
    return g, {"d": 16, "heads": 2, "head_dim": 8, "merged": 16, "out": 8}


def _pooled(keepdim):
    """Matrices after a position mean: no position axis left, or one of extent 1."""
    g = Graph()
    d, hidden = g.dim("d", width=1), g.dim("hidden", width=1)
    a = g.act(g.linear(g.input("x", d, encoding="dense"), d, "W_in"), "relu", "a")
    pooled = g.position_reduce(a, "pooled", keepdim=keepdim)
    g.loss(g.linear(g.act(g.linear(pooled, hidden, "W_h"), "relu", "b"), g.dim("out"), "W_out"))
    return g, {"d": 16, "hidden": 16, "out": 8}


def _growing():
    """An MLP over a sequence that grows (`Graph.seq`): its inputs' position axis is that sequence."""
    g = Graph(seq=Mono.of(seq=1))
    d = g.dim("d", width=1)
    h = g.act(g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in"), "relu", "h")
    g.loss(g.linear(h, g.dim("out"), "W_out"))
    return g, {"in": 8, "d": 16, "out": 8}


def _resampled():
    """`spatial_transform.conformance_graph` with matrices on its 30 resampled tokens: their fixed position axis
    (`ONE`, also the graph's fixed sequence) is the stored extent 30, not the sequence."""
    g = Graph()
    width = g.dim("width", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), width, "W_in")
    spatial = g.reshape(h, h.dims, "spatial")
    spatial.producer.attrs.update(physical_shape=("batch", width, 2, 2), source_batch_axis=0)
    resized = g.spatial_transform(spatial, "nearest", ("interpolate", (2, 3)), input_shape=("batch", width, 2, 2),
                                  input_sizes=(2, 32, 2, 2))
    padded = g.spatial_transform(resized, "crop_pad", ("pad", (-1, 1, -1, 2), 0.25), input_shape=("batch", width, 4, 6),
                                 input_sizes=(2, 32, 4, 6))
    tokens = g.reshape(padded, padded.dims, "tokens")
    tokens.producer.attrs.update(physical_shape=("batch", 30, width), source_batch_axis=0)
    tokens.layout = ("batch", ONE, width)
    mixed = g.act(g.linear(g.act(g.linear(tokens, width, "W_tok"), "relu", "t1"), width, "W_mix"), "relu", "t2")
    g.loss(g.linear(g.position_reduce(mixed, "mean", keepdim=True), g.dim("out"), "W_out"))
    return g, {"in": 16, "width": 32, "out": 8}


def _position_changed(change):
    """A matrix on the positions of a block pool of linear maps (T // r of them), a concat along the positions of two
    (2 T), or, after the pool, a layer recording no layout (its count is not the sequence's)."""
    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", d, encoding="dense")
    if change == "concat":
        joined = g.concat([g.linear(x, d, "W_a"), g.linear(x, d, "W_b")], (d,), "joined", along="positions")
    else:
        joined = g.pool(g.linear(x, d, "W_v"), g.linear(x, d, "W_z", zero_init=True), g.dim("block"), "pooled")
        if change == "unrecorded":
            joined = g.shortconv(joined, g.dim("taps"), "conv")
    g.loss(g.linear(joined, g.dim("out"), "W_out"))
    return g, {"d": 16, "out": 8, "block": 2, "taps": 2}


@pytest.mark.parametrize("build, entries, uncounted", [
    (_pairwise_mix, {_BATCH * _SEQ, _BATCH * _SEQ ** 2}, set()),
    (lambda: _pooled(False), {_BATCH * _SEQ, _BATCH}, set()),
    (lambda: _pooled(True), {_BATCH * _SEQ, _BATCH}, set()),
    (_growing, {_BATCH * _SEQ}, set()),
    (_resampled, {_BATCH * _SEQ, _BATCH * 30, _BATCH}, set()),
    (lambda: _pairwise_mix(_SEQ), {_BATCH * _SEQ}, {"W_mix"}),
    (lambda: _position_changed("pool"), {_BATCH * _SEQ, _BATCH * _SEQ // 2}, set()),
    (lambda: _position_changed("concat"), {_BATCH * _SEQ, _BATCH * _SEQ * 2}, set()),
    (lambda: _position_changed("unrecorded"), {_BATCH * _SEQ}, {"W_out"})],
    ids=["pairwise", "pooled", "pooled_keepdim", "growing", "resampled", "keyed", "block_pool", "positions_concat",
         "after_pool_unrecorded"])
def test_measured_use_counts_are_the_executed_ones(build, entries, uncounted):
    """Each matrix use's declared terms per step (`validate.at_measurement`) are the entries its input has per feature
    slot when `GraphModel` runs the base shape, times its further uses: a pairwise input runs over batch x queries x
    keys, a pooled one over the batch alone, resampled tokens over their stored count. A use it cannot count records
    none."""
    from tensor_engine.input_set import further_uses
    from tensor_engine.primitives import of
    from tensor_engine.torch_model import AxisRatios, GraphModel, Shape
    g, base = build()
    measured_graph = validate.at_measurement(g, base, {}, batch=_BATCH, seq=_SEQ)
    d = derive_for(measured_graph, ADAM)
    shape = Shape(base, AxisRatios({}), {})
    model = GraphModel(measured_graph, d, parameterize(d, ADAM), shape)
    inputs = validate._inputs(measured_graph, shape, _BATCH, _SEQ)
    _, recorded = model(None, record=True, inputs=inputs)
    checked, missing = set(), set()
    for op in measured_graph.ops:
        if op.param is None or not of(op).applies_matrix or len(op.inputs) != 1:
            continue
        if op.output.name not in measured_graph.base_uses:
            missing.add(op.output.name)
            continue
        x = op.inputs[0]
        (value,) = recorded[x.name] if x.name in recorded else (inputs[x.name],)
        count = value.numel() // math.prod(dim.base_size for dim in x.dims)
        assert measured_graph.base_uses[op.output.name] == count * math.prod(
            dim.base_size for dim in further_uses(op)), op.output.name
        checked.add(count)
    assert checked == entries and missing == uncounted


def test_an_uncounted_use_refuses_only_a_read_rank():
    """A use whose terms per step `validate.at_measurement` cannot count records none: an optimizer that reads no rank
    still measures, and a rank "auto" refuses, naming the unknown count (`calculus.read_rank`)."""
    g, base = _pairwise_mix(_SEQ)
    _, _, out, _ = validate.measure(g, ADAM, "width", (1, 2), base, {}, batch=_BATCH, seq=_SEQ, seeds=1)
    assert set(out) == {1, 2} and all(math.isfinite(v) for row in out.values() for seeds in row.values() for v in seeds)
    with pytest.raises(ValueError, match=re.escape("W_mix: rank 'auto': unknown base uses per step")):
        validate.measure(g, _reading(MUON), "width", (1, 2), base, {}, batch=_BATCH, seq=_SEQ, seeds=1)


def test_a_dim_lead_axis_counts_its_base_size():
    """A lead axis that is a dim (a group the matrix is applied across) counts its base size."""
    g = Graph()
    group, d = g.dim("group"), g.dim("d", width=1)
    x = g.input("x", d, encoding="dense")
    x.layout = ("batch", g.seq, group, d)
    g.loss(g.linear(x, g.dim("out"), "W"))
    measured_graph = validate.at_measurement(g, {"group": 3, "d": 4, "out": 2}, {}, batch=2, seq=5)
    assert measured_graph.base_uses == {"W": 2 * 5 * 3}


def test_measurement_keeps_a_fixed_dims_exact_extent():
    """A fixed dim's declared extent is its executed size at every shape: a measurement base contradicting it raises,
    and the graph measured is a copy whose every dim use is its one re-based dim (the original's keep their base
    sizes)."""
    g = Graph()
    fixed = g.dim("fixed", base_size=8)
    g.loss(g.linear(g.input("x", fixed, encoding="dense"), g.dim("out"), "W"))
    with pytest.raises(ValueError, match="exact extent 8, not base size 16"):
        validate.at_measurement(g, {"fixed": 16, "out": 4}, {}, batch=2, seq=3)
    measured_graph = validate.at_measurement(g, {"fixed": 8, "out": 4}, {}, batch=2, seq=3)
    out = measured_graph.dims["out"]
    assert out.base_size == 4 and g.dims["out"].base_size is None
    assert measured_graph.params["W"].out_dims[0] is out and measured_graph.tensors["W"].dims[0] is out
    assert all(dim is measured_graph.dims[dim.name] for t in measured_graph.tensors.values() for dim in t.dims)


def test_measurement_rederives_the_route_exposure():
    """A route's exposure k / N is fixed at build from its dims' base sizes (`moe_block`: `MOE_BASE`'s 2 / 4); measured
    at another base the members read the measurement's k / N (`sde.parameter_exposures`, `Linear.base_counts`'s
    "top")."""
    from tensor_engine.primitives import of
    from tensor_engine.primitives.route import MOE_BASE, moe_block
    from tensor_engine.sde import parameter_exposures
    g = moe_block()
    base = {**MOE_BASE, "experts": 2 * MOE_BASE["experts"]}
    k, n = base["topk"], base["experts"]
    members = {op.param.name for op in g.ops if "support_over" in op.attrs}
    assert {"W_gate", "W_up", "W_down"} <= members
    built = parameter_exposures(g, {op.output.name for op in g.ops if op.param is not None})
    declared = Fraction(g.dims["topk"].base_size, g.dims["experts"].base_size)
    assert {built[name].constant for name in members} == {declared}
    measured_graph = validate.at_measurement(g, base, {}, batch=2, seq=16)
    assert {op.param.name for op in measured_graph.ops if "support_over" in op.attrs} == members
    exposures = parameter_exposures(
        measured_graph, {op.output.name for op in measured_graph.ops if op.param is not None})
    assert {exposures[name].constant for name in members} == {Fraction(k, n)} != {declared}
    for op in measured_graph.ops:
        if op.param is not None and op.param.name in members:
            (top,) = (c for c in of(op).base_counts(op, measured_graph) if c.input == "top")
            assert top.base == k


def _tangent(opt, manifold):
    return Assignment([(is_vector, opt, None), (is_matrix, opt, manifold)], f"{opt.name}+{manifold.description}")


@pytest.mark.parametrize("opt", [_tangent(Chain(t), Manifold(step="tangent")) for t in executed_transforms()
                                 if t.unit_ball() is not None]
                         + [_tangent(MUON, Stiefel(step="tangent")), _tangent(DUAL, Stiefel(step="tangent"))],
                         ids=lambda v: v.name)
@pytest.mark.usefixtures("one_thread")
def test_mlp_width_tangent_step(opt):
    """Every transform with a unit ball (`Transform.unit_ball`) taking the tangent step on the Frobenius sphere, and
    Muon's and DUAL's on the Stiefel manifold (the ℓ∞ ball's ADMM is too slow there at width 1024): the measured
    slopes, the per-step change included, are the engine's (`calculus.TANGENT_STEP`: the tangent step keeps the
    transform's step size)."""
    checks = conformance(mlp(), opt, "width", **{**MLP_KWARGS, "seeds": powered_seeds(9)})   # 9 needed
    assert measured(checks) == expected_quantities(mlp())
    assert off(checks, MLP_SIZES) == []


@pytest.mark.parametrize("activation", ["sin", "relu6", "hardsigmoid", "hardswish", "abs", "leaky_relu"])
def test_mlp_width_activation(activation):
    """Frontend-relevant activations (bounded-input ones, and abs, homogeneous) are numerically measured like relu."""
    checks = conformance(mlp(act=activation), ADAM, "width", **MLP_KWARGS)
    assert measured(checks) == expected_quantities(mlp(act=activation))
    assert off(checks, MLP_SIZES) == []


@pytest.mark.parametrize("slope", [0.3, 0.7])
def test_mlp_width_leaky_relu(slope):
    """leaky_relu at negative slopes s (one registry family: positively homogeneous for s >= 0) is measured like
    relu."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.input("x", d_in)
    for i in range(2):
        h = g.act(g.bias(g.linear(h, n, f"W{i}"), f"b{i}"), "leaky_relu", f"h{i}", negative_slope=slope)
    g.loss(g.bias(g.linear(h, d_out, "W_out"), "b_out"))
    checks = conformance(g, ADAM, "width", **MLP_KWARGS)
    assert measured(checks) == expected_quantities(g)
    assert off(checks, MLP_SIZES) == []


def _floored_sqrt() -> Graph:
    """An MLP whose hidden layers are sqrt(h * h + 1): sqrt's input floored at 1
    (`assumptions.positive_input_floor`)."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.input("x", d_in)
    for i in range(2):
        z = g.bias(g.linear(h, n, f"W{i}"), f"b{i}")
        h = g.act(g.offset(g.mul(z, z, f"sq{i}"), f"one{i}", value=1.0), "sqrt", f"s{i}")
    g.loss(g.bias(g.linear(h, d_out, "W_out"), "b_out"))
    return g


@pytest.mark.parametrize("opt", [ADAM, SGD], ids=lambda o: o.name)
def test_mlp_width_sqrt_on_a_floored_input(opt):
    """sqrt of an input the graph floors at a positive constant (stated at each sqrt, derived from the graph) is
    measured as derived (forward 0, change dx, gradient g); unfloored, it is refused."""
    claims = range_claims("sqrt")
    assert {s for s in derive(_floored_sqrt()).stated if s.name.startswith("positive input floor")} == {
        positive_input_floor(f"s{i}", "sqrt", claims) for i in range(2)}
    checks = conformance(_floored_sqrt(), opt, "width", **MLP_KWARGS)
    assert measured(checks) == expected_quantities(_floored_sqrt())
    assert off(checks, MLP_SIZES) == []
    with pytest.raises(ValueError, match="no positive floor for its input"):
        mlp(act="sqrt")


def _ranged_exp(depth: int = 2) -> Graph:
    """An MLP whose hidden layers are exp(tanh(.)): exp's input lies in [-1, 1] (`assumptions.bounded_input_range`)."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.input("x", d_in)
    for i in range(depth):
        h = g.bias(g.linear(h, n, f"W{i}"), f"b{i}")
        h = g.act(g.act(h, "tanh", name=f"t{i}"), "exp", name=f"e{i}")
    g.loss(g.bias(g.linear(h, d_out, "W_out"), "b_out"))
    return g


def _exp_premises(graph) -> set:
    """The input premises its exp ops state (`assumptions.bounded_input_range` or `subgaussian_input`)."""
    return {s for s in derive(graph).stated if s.name.startswith(("bounded input range", "sub-Gaussian input"))}


@pytest.mark.parametrize("opt", [ADAM, SGD], ids=lambda o: o.name)
def test_mlp_width_exp_on_a_bounded_range(opt):
    """exp on a bounded input range (stated at each exp, derived from the graph) is measured as derived (forward 0,
    change dx, gradient g)."""
    claims = range_claims("exp")
    assert _exp_premises(_ranged_exp()) == {bounded_input_range(f"e{i}", "exp", claims) for i in range(2)}
    checks = conformance(_ranged_exp(), opt, "width", **MLP_KWARGS)
    assert measured(checks) == expected_quantities(_ranged_exp())
    assert off(checks, MLP_SIZES) == []


def test_mlp_width_exp_of_a_sub_gaussian_input():
    """exp of a lookup of a one-hot input (each entry one Gaussian init weight, of variance v = 1) holds in expectation
    only (`assumptions.subgaussian_input`, stated at the exp, no data premise: the input is one-hot); at v = 1 the
    widths are past its crossover e^(2v), and it is measured as derived."""
    graph = mlp(depth=1, act="exp")
    assert _exp_premises(graph) == {subgaussian_input("h0", "exp", range_claims("exp"))}
    assert not [s for s in derive(graph).stated if s.name.startswith("bounded data")]
    checks = conformance(graph, ADAM, "width", **{**MLP_KWARGS, "seeds": powered_seeds(16)})    # 16 needed
    assert measured(checks) == expected_quantities(graph)
    assert off(checks, MLP_SIZES) == []


@pytest.mark.parametrize("factor", (1.0, 3.0))
def test_mlp_width_exp_of_a_sub_gaussian_input_at_v_9_is_detected(factor):
    """``factor`` times a lookup (entries of variance ~1) is sub-Gaussian of variance proxy v ~ factor^2
    (`assumptions.subgaussian_input`). At v ~ 9 (crossover N ~ e^(2v) ~ 10^8) exp's mean square at widths 64-1024 is set
    by its largest entries and grows with the width: the gate fires. At v ~ 1 (the null, same graph, shrink and seeds)
    it is clean. The output is shrunk by e^-9 so the readout's cross-entropy does not saturate at v ~ 9. 50 seeds: the
    smallest of 16 / 24 / 32 / 50 at which the gate fires on seeds 0-49 (none below; the null is clean from 24),
    confirmed on held-out seeds 1000-1049 (fires, null clean; at 32 it fires there but not on 0-31)."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.scale(g.linear(g.input("x", d_in), n, "W_in"), Mono(), "scaled", base_factor=factor), "exp", name="h0")
    g.loss(g.linear(g.scale(h, Mono(), "shrunk", base_factor=math.exp(-9.0)), d_out, "W_out"))
    assert _exp_premises(g) == {subgaussian_input("h0", "exp", range_claims("exp"))}
    checks = conformance(g, ADAM, "width", **{**MLP_KWARGS, "seeds": 50})
    if factor == 1.0:
        assert off(checks, MLP_SIZES) == []
    else:
        assert _fired(checks, MLP_SIZES, "forward h0")


def test_exp_of_an_exp_is_refused():
    """The second exp of an exp MLP reads W exp(W' x): given exp(W' x) a Gaussian of variance ~ |exp(W' x)|^2 / n,
    unconditionally a Gaussian mixture of lognormal variance (E e^(2y) infinite), which no rule reads."""
    with pytest.raises(ValueError, match="h1: exp is Lipschitz and bounded only on a bounded input range"):
        mlp(act="exp")


SLOW_LAWS = ["gaussian", pytest.param("uniform", marks=pytest.mark.slow),
             pytest.param("orthogonal", marks=pytest.mark.slow)]


WIDTH_OPTIMIZERS = {o.name: o for o in (ADAM, *map(_reading, (MUON, DUAL, NORMUON, ADAMUON)))}


@cache
def _transformer_width(opt, init_law):
    """One width run of the transformer (the head's deviation attached), shared by the gate and the seen tests."""
    checks = conformance(deep_transformer(modern=True), WIDTH_OPTIMIZERS[opt], "width", ratios=(1, 2, 4, 8),
                         base=TRANSFORMER, base_depth={"stream": 2}, batch=1, seq=4, seeds=TRANSFORMER_SEEDS,
                         gradient_scale="init", init_law=init_law)
    assert measured(checks) == expected_quantities(deep_transformer(modern=True))
    return tuple(expect(checks, HEAD, "width"))


@pytest.mark.parametrize("init_law", SLOW_LAWS)
@pytest.mark.parametrize("opt", list(WIDTH_OPTIMIZERS))
def test_transformer_width(opt, init_law):
    assert off(_transformer_width(opt, init_law), TRANSFORMER_SIZES) == []


def test_transformer_width_head_change_is_seen():
    """The head's change below its exponent (`HEAD`) is seen in some run under the Gaussian law."""
    assert stale([_transformer_width(opt, "gaussian") for opt in WIDTH_OPTIMIZERS], HEAD, TRANSFORMER_SIZES) == []


@pytest.mark.parametrize("batch", [4, 16])
@pytest.mark.usefixtures("one_thread")
def test_final_gain_gradient_mean_bends_its_width_slope(batch):
    """`depth_read.FINAL_GAIN_MEAN` in the plain pre-norm transformer at 16 positions, vocab 64 (the AttnRes case's): the
    final gain's measured gradient slope is its exponent plus its derived bend (`depth_read.final_gain_bend`; measured
    -1.26 / -1.50 for -1.25 / -1.49 at held-out seeds); the exponent alone is outside the margin."""
    from tensor_engine.primitives.depth_read import final_gain_bend
    graph, base, seq, ratios = deep_transformer(modern=True), {**TRANSFORMER, "vocab": 64}, 16, (1, 2, 4, 8)
    checks = conformance(graph, ADAM, "width", ratios=ratios, base=base, base_depth={"stream": 2}, batch=batch,
                         seq=seq, seeds=8, gradient_scale="init")
    (check,) = (c for c in checks if (c.quantity, c.name) == ("param", "ln_f"))
    expected = float(check.engine) + final_gain_bend(graph, ADAM, "ln_f", base, {"stream": 2}, batch, seq, ratios)
    margin = check.margin(validate.ERROR_RATE / 2)
    assert abs(check.measured - expected) < margin, (check, expected, margin)
    assert abs(check.measured - float(check.engine)) > margin, (check, margin)


@pytest.mark.parametrize("init_law", SLOW_LAWS)
def test_transformer_depth(init_law):
    checks = conformance(deep_transformer(modern=True), ADAM, "depth", ratios=(1, 2, 4, 8), base=TRANSFORMER,
                         base_depth={"stream": 2}, batch=2, seq=8, seeds=DEPTH_SEEDS, init_law=init_law)
    graph = deep_transformer(modern=True)
    assert measured(checks) == expected_quantities(graph)
    # a stream's change is its blocks' updates summed aligned over depth: an upper bound (`bounds`) the measurement
    # falls below, as the blocks' changes add incoherently at init (docs/findings.md, depth coherence)
    updates = {("delta", op.output.name) for op in graph.ops if of(op).stream_role == "update"}
    assert {(c.quantity, c.name) for c in checks if c.bound} == updates
    assert all(c.bound.side == UPPER for c in checks if c.bound)
    assert off(checks, DEPTH_SIZES) == []


@pytest.mark.parametrize("rank", [1, 2])
@pytest.mark.parametrize("padding_mode", ["reflect", "replicate", "circular"])
def test_frontend_convolution_padding_mode_conformance(padding_mode, rank):
    """Fixed padding only repeats a bounded number of input coordinates, so it changes constants but not the
    channel fan-in, fan-out, gradient or update exponents, whatever the spatial rank.  Vary both channel dimensions
    read by those rules."""
    class Convolution(nn.Module):
        def __init__(self, fan_in, fan_out):
            super().__init__()
            self.conv = (nn.Conv1d, nn.Conv2d)[rank - 1](fan_in, fan_out, 3, padding=1, padding_mode=padding_mode,
                                                         bias=False)

        def forward(self, x):
            return self.conv(x)

    def example(model):
        return (torch.randn(2, model.conv.in_channels, *[6] * rank),)

    axes = {"fan_in": (8, 16), "fan_out": (8, 16)}
    traced = trace(Convolution, example, None, {"x": ("BCT", "BCHW")[rank - 1]}, axes=axes, check=True)
    derivation = derive(traced.graph)
    checks = validate.module_conformance(
        Convolution, example, traced, derivation, parameterize(derivation, ADAM), ADAM,
        ratios=(1, 2, 4), seeds=CONVOLUTION_SEEDS, device="cpu")
    for axis in axes:
        assert expected_quantities(traced.graph) <= measured(checks[axis])
        assert off(checks[axis], CONVOLUTION_SIZES) == []


def _node_map_checks(aggregate, edit=lambda rules: rules, seeds=GRAPH_SEEDS, **options):
    """``options``: the module's (`MessagePassing`); a bias fuses the readout's weight with it (unobservable)."""
    from tests.test_frontend_gather import EXAMPLES, MessagePassing

    def build(width):
        return MessagePassing(width, aggregate, **options)

    traced = trace(build, EXAMPLES["TF"], (32, 64), {"x": "TF"})
    derivation = derive(traced.graph)
    checks = validate.module_conformance(build, EXAMPLES["TF"], traced, derivation,
                                         edit(parameterize(derivation, ADAM)), ADAM, ratios=(1, 2, 4),
                                         seeds=seeds, device="cpu", allow_unobservable=options.get("bias", False))
    return traced, checks["width"]


@pytest.mark.parametrize("aggregate", ["gather", "index_add", "scatter_add", "dense"])
def test_frontend_fixed_node_map_conformance(aggregate):
    """Message passing over a fixed graph, its nodes positions: the measured slopes across width are the derivation's,
    the gather a selection of positions and the segment sum or dense adjacency a fixed table (`PositionReduce`)."""
    traced, checks = _node_map_checks(aggregate)
    assert expected_quantities(traced.graph) <= measured(checks)
    assert off(checks, GRAPH_SIZES) == []


@pytest.mark.parametrize("aggregate", ["gather", "index_add", "scatter_add", "dense"])
def test_frontend_fixed_node_map_conformance_fires_on_a_mutated_rule(aggregate):
    """The same measurement at the same allowance flags the map after the aggregation with its lr raised by n^1/2."""
    def mutate(rules):
        rule = rules["lin2.weight"]
        rules["lin2.weight"] = replace(rule, lr=rule.lr + Mono.of(width=Fraction(1, 2)))
        return rules

    _, checks = _node_map_checks(aggregate, mutate)
    assert any(f.startswith("delta   lin2.weight ") for f in validate.fired(checks, GRAPH_SIZES))


# a biased readout's output is W h (n^-1/2) plus the bias (n^0): its slope reads the bias only once the bias leads
BIASED = {"bias": True, "outputs": 2}
BIASED_SEEDS = powered_seeds(200)   # 191 needed at 63 seeds (forward head.bias: an RMS over two bias entries)


@pytest.mark.slow           # ~20 s: 250 seeds (`powered_seeds(200)`, POWER_MARGIN 1.25)
def test_frontend_fixed_node_map_conformance_of_a_biased_readout():
    """The node map with a two-feature biased readout (the probe's GCN), its bias drawn at std 1 so that it leads W h
    (0.09 at width 32) over the widths: every check passes (head.bias forward -0.09 se 0.04, held-out +0.05)."""
    traced, checks = _node_map_checks("index_add", seeds=BIASED_SEEDS, bias_std=1.0, **BIASED)
    assert expected_quantities(traced.graph) - set(traced.unobservable) <= measured(checks)
    assert off(checks, GRAPH_SIZES) == []


BIASED_MUTANT_SEEDS = powered_seeds(192)   # 192 needed at 63 held-out seeds (187 at the default ones)


@pytest.mark.slow           # ~13 s: 240 seeds
def test_frontend_fixed_node_map_conformance_of_a_biased_readout_fires_on_a_mutated_rule():
    """The same readout flags its bias's init lowered by n^-1/2 (head.bias forward -0.60 se 0.04, held-out -0.49)."""
    def mutate(rules):
        rules["head.bias"] = replace(rules["head.bias"],
                                     init_std=rules["head.bias"].init_std + Mono.of(width=Fraction(-1, 2)))
        return rules

    _, checks = _node_map_checks("index_add", mutate, BIASED_MUTANT_SEEDS, bias_std=1.0, **BIASED)
    assert any(f.startswith("forward head.bias ") for f in validate.fired(checks, GRAPH_SIZES))


def test_frontend_biased_readout_with_torch_bias_is_its_weight_term_below_the_crossover():
    """Under torch's default bias the base std read from its two entries is 0.008 against W h's 0.09 at width 32, so
    over widths 32-128 the readout's output scales as W h, the derivation's head.weight forward (n^-1/2), not as the
    bias (n^0; the probe's -0.48 miss, findings 2026-11-07): a finite-size crossover, near width 4000."""
    traced, checks = _node_map_checks("index_add", **BIASED)
    (check,) = (c for c in checks if (c.quantity, c.name) == ("forward", "head.bias"))
    weight = validate.engine_slope(derive(traced.graph).forward["head.weight"], "width", (1, 2, 4))
    margin = check.margin(validate.ERROR_RATE / 2)
    assert abs(check.measured - weight) < margin, (check, weight, margin)
    assert abs(check.measured - check.engine) > margin, (check, margin)


def _measured_module(build, example, layout, sizes, seeds, ratios, edit=lambda rules: rules):
    """The traced module's width checks at init scale (gradients measured at init read as CLT sums) and every quantity
    the derivation predicts but no FX node observes."""
    traced = trace(build, example, sizes, layout)
    derivation = derive(traced.graph)
    checks = validate.module_conformance(build, example, traced, derivation, edit(parameterize(derivation, ADAM)),
                                         ADAM, ratios=ratios, seeds=seeds, device="cpu", gradient_scale="init",
                                         allow_unobservable=True)
    assert expected_quantities(traced.graph) - {(u.quantity, u.name) for u in checks.unobservable} \
        <= measured(checks["width"])
    return checks["width"]


class _TokenGate(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc, self.gate = nn.Linear(16, width, bias=False), nn.Linear(width, 1, bias=False)
        self.head = nn.Linear(width, 4, bias=False)

    def forward(self, x):
        h = torch.tanh(self.fc(x))
        return self.head(h * torch.sigmoid(self.gate(h)))


def _token_gate_checks(edit=lambda rules: rules):
    return _measured_module(_TokenGate, lambda m: (torch.randn(4, 6, 16),), {"x": "BTF"}, (32, 64), GATE_SEEDS,
                            (1, 4, 16), edit)


def test_frontend_token_gate_mul_conformance():
    """A per-token gate times the hidden state (a size-1 feature axis copied over the features, `expand`, then `mul`) is
    measured as derived."""
    assert off(_token_gate_checks(), MLP_SIZES) == []


def test_frontend_token_gate_mul_conformance_fires_on_a_mutated_rule():
    """The same measurement flags the gate's map with its init raised by n^1/2 (its readout scale)."""
    def mutate(rules):
        rules["gate.weight"] = replace(rules["gate.weight"],
                                       init_std=rules["gate.weight"].init_std + Mono.of(width=Fraction(1, 2)))
        return rules

    assert any(f.startswith("forward gate.weight ") for f in validate.fired(_token_gate_checks(mutate), MLP_SIZES))


def _attention_checks(edit=lambda rules: rules):
    from tests.test_frontend_gather import EXAMPLES, Attending
    return _measured_module(Attending, EXAMPLES["TF"], {"x": "TF"}, (32, 64), GRAPH_ATTENTION_SEEDS, (1, 2, 4), edit)


@pytest.mark.slow           # ~50 s: 613 seeds
def test_frontend_grouped_softmax_node_map_conformance():
    """Graph attention over a fixed graph: scores contracted with a learned vector, a softmax over each node's incoming
    edges (`feature_softmax` over fixed groups), the weighted messages summed, measured as derived."""
    assert off(_attention_checks(), GRAPH_SIZES) == []


@pytest.mark.slow           # ~50 s: 613 seeds
def test_frontend_grouped_softmax_node_map_conformance_fires_on_a_mutated_rule():
    """The same measurement flags the score vector with its init raised by n^1/2."""
    def mutate(rules):
        rules["att"] = replace(rules["att"], init_std=rules["att"].init_std + Mono.of(width=Fraction(1, 2)))
        return rules

    assert any(f.startswith("forward sum_1 ") for f in validate.fired(_attention_checks(mutate), GRAPH_SIZES))


@pytest.mark.slow           # ~50 s: 613 seeds
def test_frontend_grouped_softmax_conformance_fires_on_a_mutated_softmax_rule():
    """The same measurement flags the grouped softmax's own forward rule lowered by n^1/2, at its weights."""
    from experiments.fuzz.mutants import Mutant, planted
    from tests.test_frontend_gather import EXAMPLES, Attending
    traced = trace(Attending, EXAMPLES["TF"], (32, 64), {"x": "TF"})
    (weights,) = [op.output.name for op in traced.graph.ops if op.kind == "feature_softmax"]
    with planted(Mutant("feature_softmax", "forward", Fraction(-1, 2))):
        checks = _attention_checks()
    assert any(f.startswith(f"forward {weights} ") for f in validate.fired(checks, GRAPH_SIZES))


@pytest.mark.parametrize("rank", [1, 3])
def test_frontend_strided_convolution_conformance(rank):
    """A zero-padded strided convolution over one and three spatial axes (Whisper's front end; volumes) has the
    channel exponents of the dense map, with its kernel taps as a constant fan factor."""
    convolution, layout = {1: (nn.Conv1d, "BCT"), 3: (nn.Conv3d, "BCDHW")}[rank]

    class Strided(nn.Module):
        def __init__(self, fan_in, fan_out):
            super().__init__()
            self.conv = convolution(fan_in, fan_out, 3, stride=2, padding=1, bias=False)

        def forward(self, x):
            return self.conv(x)

    def example(model):
        return (torch.randn(2, model.conv.in_channels, *[6] * rank),)

    axes = {"fan_in": (8, 16), "fan_out": (8, 16)}
    traced = trace(Strided, example, None, {"x": layout}, axes=axes, check=True)
    derivation = derive(traced.graph)
    checks = validate.module_conformance(
        Strided, example, traced, derivation, parameterize(derivation, ADAM), ADAM,
        ratios=(1, 2, 4), seeds=CONVOLUTION_SEEDS, device="cpu")
    for axis in axes:
        assert expected_quantities(traced.graph) <= measured(checks[axis])
        assert off(checks[axis], CONVOLUTION_SIZES) == []


@pytest.mark.parametrize("power", [2, 3])
def test_frontend_integer_power_conformance(power):
    """x ** k traced as the product of k copies (`mul` of correlated operands) is measured as derived; the chain's inner
    products have no FX node of their own."""
    class Power(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.fc, self.mid = nn.Linear(16, width, bias=False), nn.Linear(width, width, bias=False)
            self.head = nn.Linear(width, 4, bias=False)

        def forward(self, x):
            return self.head(self.mid(torch.tanh(self.fc(x))) ** power)

    def example(model):
        return (torch.randn(4, 16),)

    traced = trace(Power, example, (32, 64), {"x": "BF"}, check=True)
    derivation = derive(traced.graph)
    checks = validate.module_conformance(Power, example, traced, derivation, parameterize(derivation, ADAM), ADAM,
                                         ratios=(1, 4, 16), seeds=24, allow_unobservable=True)
    assert {u.name for u in checks.unobservable} == {f"pow_1_power{i}" for i in range(2, power)}
    assert expected_quantities(traced.graph) - {(u.quantity, u.name) for u in checks.unobservable} \
        <= measured(checks["width"])
    assert off(checks["width"], MLP_SIZES) == []


def _physical_l2(dim):
    """A projection followed by ``F.normalize`` over physical axis ``dim`` (0: batch, 1: position), with the module
    class and its example inputs."""
    class PhysicalL2(nn.Module):
        def __init__(self, batch=4, position=4):
            super().__init__()
            self.batch = batch
            self.position = position
            self.projection = nn.Linear(3, 4, bias=False)

        def forward(self, x):
            return torch.nn.functional.normalize(self.projection(x), dim=dim)

    def example(model):
        count = model.batch * model.position * 3
        return (torch.linspace(-1.0, 1.0, count).reshape(model.batch, model.position, 3),)

    return PhysicalL2, example


def _l2_checks(module, example, traced, axis):
    derivation = derive(traced.graph)
    checks = validate.module_conformance(
        module, example, traced, derivation, parameterize(derivation, ADAM), ADAM,
        ratios=(1, 2, 4), seeds=L2_SEEDS, device="cpu")
    return {key: next(check for check in checks[axis] if (check.quantity, check.name) == key)
            for key in (("forward", _l2_norm(traced).output.name), ("grad", _l2_norm(traced).output.name))}


def _l2_norm(traced):
    return next(op for op in traced.graph.ops if op.kind == "norm" and op.attrs["norm_kind"] == "l2")


@pytest.mark.parametrize(("axis", "dim"), (("batch", 0), ("position", 1)))
def test_frontend_l2_reduction_uses_physical_axis_count(axis, dim):
    """A traced physical-axis L2 norm has one entry scale as the reduced count to -1/2."""
    module, example = _physical_l2(dim)
    traced = trace(module, example, None, {"x": "BTF"}, axes={axis: (4, 8)}, check=True)
    checks = _l2_checks(module, example, traced, axis)
    name = _l2_norm(traced).output.name
    assert checks["forward", name].engine == pytest.approx(-0.5)
    assert off(list(checks.values()), L2_SIZES) == []


@pytest.mark.parametrize(("axis", "dim", "wrong_count"),
                         (("batch", 0, Mono.of(position=1)),
                          ("position", 1, Mono.of(batch=1))))
def test_frontend_l2_conformance_detects_wrong_reduction_count(axis, dim, wrong_count):
    """The measured scale exposes a count taken from the other axis (swapped reduced axis), not an arbitrary one."""
    module, example = _physical_l2(dim)
    traced = trace(module, example, None, {"x": "BTF"},
                   axes={"batch": (4, 8), "position": (4, 8)}, check=True)
    normalized = _l2_norm(traced)
    correct_count = Mono.of(batch=1) if axis == "batch" else Mono.of(position=1)
    assert normalized.attrs["over"].size == correct_count
    normalized.attrs["over"] = replace(normalized.attrs["over"], extents=(Count(wrong_count),))
    failures = off([_l2_checks(module, example, traced, axis)["forward", normalized.output.name]], L2_SIZES)
    assert failures and "underpowered" not in failures[0]


L2_OP_ROWS = 400_000
# (eps, clamp): eps added to the squared length with a visible share of it (t = 0.2 at n = 4), added and negligible,
# and `F.normalize`'s clamp where it seldom binds
L2_OUTPUT_FLOOR = 1e-6      # relative: float64 rounding of a unit length and eps's Jensen share (about eps E 1 / S)
L2_CONVENTIONS = {"added": (1.0, False), "added negligible": (1e-9, False), "clamped": (1e-12, True)}


def _l2_op_and_rule(n, eps, clamp, kind="l2", rule_eps=None):
    """A norm op over n entries of unit-RMS Gaussian rows, with the rule `step_constants` reads from it; ``rule_eps``:
    the eps the op (hence the rule) is built with where it is not the executed one (a mutant)."""
    graph = Graph()
    op = graph.norm(graph.input("x", graph.dim("d", width=1)), "norm", gain=False, kind=kind,
                    eps=eps if rule_eps is None else rule_eps,
                    clamp=clamp and kind == "l2").producer
    ctx = SimpleNamespace(numel=lambda dims: n)
    sc = SimpleNamespace(ctx=ctx, state=lambda stated: None)
    return op, ctx, Norm().first_step(op, [Stat(1.0, row=GAUSSIAN_ROWS)], None, sc)


def _executed_l2(n, eps, clamp):
    """Per row of the executed norm (`torch_ops.norm`): the input gradient's mean square under an independent isotropic
    cotangent, the output's mean square and its fourth moment; each as (mean, standard error)."""
    generator = torch.Generator().manual_seed(11)
    x = torch.randn(L2_OP_ROWS, n, dtype=torch.float64, generator=generator, requires_grad=True)
    u = torch.randn(L2_OP_ROWS, n, dtype=torch.float64, generator=generator)
    y = torch_ops.norm(x, (1,), eps=eps, kind="l2", clamp=clamp)
    y.backward(u)
    rows = (x.grad.square().mean(-1), y.detach().square().mean(-1), y.detach().pow(4).mean(-1))
    return [(r.mean().item(), r.std().item() / math.sqrt(L2_OP_ROWS)) for r in rows]


def _l2_misses(n, eps, clamp, rule_eps=None):
    """The op-level identities the rule predicts that the executed L2 norm misses beyond sampling: ms(dx) per unit of
    ms(u) (every convention), the output's mean square and fourth moment (a negligible eps: the rule reads t at the
    mean)."""
    op, ctx, rule = _l2_op_and_rule(n, eps, clamp, rule_eps=rule_eps)
    backward, output, fourth = _executed_l2(n, eps, clamp)
    predicted = {"backward": (rule.backward(Stat(1.0))[0].rms ** 2, backward, 0.0)}
    if eps < 1e-2:
        rms = Norm().predict(op, [(1.0, None)], ctx)[0]
        predicted["output ms"] = (rms ** 2, output, L2_OUTPUT_FLOOR)
        predicted["output fourth moment"] = (rule.kurt * rms ** 4, fourth, L2_OUTPUT_FLOOR)
    k = sampling_sds(L2_OP_ROWS, len(predicted))
    return [name for name, (value, (mean, se), floor) in predicted.items()
            if abs(value - mean) > k * se + floor * value]


@pytest.mark.parametrize("convention", L2_CONVENTIONS)
@pytest.mark.parametrize("n", [4, 8, 32])
def test_l2_norm_first_step_rule_matches_the_executed_op(n, convention):
    """The rule is the RMS norm's of gain n^-1/2 and eps / n (the clamp: eps = 0 where it seldom binds): the executed
    backward's mean square, the output's mean square and its fourth moment (kurtosis 3 dof / (dof + 2)) per group
    size, with eps added to the squared length or clamped."""
    assert _l2_misses(n, *L2_CONVENTIONS[convention]) == []


@pytest.mark.parametrize("n", [3, 4])
def test_l2_norm_rule_holds_for_a_clamp_just_inside_the_refusal_cutoff(n):
    """eps^2 = 0.9 FIXED_EPS ||x||^2 (||x||^2 = n): the rule is read at eps = 0 while the clamp binds on the chi^2_n tail
    below eps^2 / ms, the rows' backward being x / eps there."""
    assert _l2_misses(n, math.sqrt(0.9e-3 * n), True) == []


@pytest.mark.parametrize("convention", L2_CONVENTIONS)
@pytest.mark.parametrize("n", [4, 8, 32])
def test_l2_norm_conformance_detects_the_rms_rule_unscaled(n, convention):
    """Control: the RMS rule on the same draws (gain not n^-1/2, eps not divided by n) is off in the backward by a
    factor n, so the check fires."""
    eps, clamp = L2_CONVENTIONS[convention]
    _, _, rule = _l2_op_and_rule(n, eps, clamp, kind="rms")
    mean, se = _executed_l2(n, eps, clamp)[0]
    assert abs(rule.backward(Stat(1.0))[0].rms ** 2 - mean) > sampling_sds(L2_OP_ROWS, 1) * se


@pytest.mark.parametrize("n", [4, 8, 32])
def test_l2_norm_conformance_detects_an_eps_not_divided_by_n(n):
    """Control isolating eps / n: the right gain n^-1/2 with eps unscaled (the op built with n eps) is off at a visible
    eps."""
    assert _l2_misses(n, 1.0, False, rule_eps=n * 1.0) == ["backward"]


def test_attention_sequence_gradients():
    """The audit's bug: dq_i = sum_j dS_ij k_j sums over keys (the engine said T^-1 before the fix).
    Measured at init, each q, k, v gradient slope must lie between the engine's init-scale value (the
    keys' terms independent: CLT) and its training-scale value (coherent): at init dS correlates with k
    only through the shared input, adding T_eff / d_model to dq's mean square (tests/test_rule_findings.py), so
    over T = 16..256 at d_model 64 the slope sits in between."""
    kwargs = dict(ratios=(1, 4, 16), seq=16, batch=2, seeds=ATTENTION_SEEDS, positions=Mono.of(seq=1),
                  base={"vocab": 4096, "d_model": 64, "heads": 2, "head_dim": 32})
    training = {(c.quantity, c.name): c for c in conformance(attention_block(), ADAM, "seq", **kwargs)}
    init = {(c.quantity, c.name): c
            for c in conformance(attention_block(), ADAM, "seq", gradient_scale="init", **kwargs)}
    assert set(training) == set(init) == expected_quantities(attention_block())
    coherent, independent = Bound(UPPER, "the keys' terms read coherent"), Bound(LOWER, "the keys' terms read CLT")
    bracket = [replace(c[("grad", name)], bound=bound) for name in ("W_q", "W_k", "W_v")
               for c, bound in ((training, coherent), (init, independent))]
    assert off(bracket, BRACKET_SIZES) == []
    assert off([training[("forward", "scores")], training[("forward", "probs")]], ATTENTION_SIZES) == []


def learned_positions() -> Graph:
    """Fuzzer finding A2's minimal case: a zero-init learned position table added to the token embedding, a residual
    stream, a tied unembedding; the sequence grows."""
    seq = Mono.of(seq=1)
    g = Graph(seq=seq, positions=seq, uses=seq)
    vocab, ctx, d = g.dim("vocab"), g.dim("ctx", seq=1), g.dim("d", width=1)
    table = g.linear(g.input("positions", ctx, encoding="position_index"), d, "pos_embed", zero_init=True)
    h = g.stream(g.add(g.linear(g.input("tokens", vocab), d, "embed"), table, "embed+pos"), "stream",
                 depth=Mono.of(depth=1))
    h = g.residual(h, g.linear(g.act(g.norm(h, "ln", gain=False), "tanh", name="a"), d, "W"), "res")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed", shared="embed"))
    return g


@pytest.mark.parametrize("opt", [SGD, ADAM, MUON], ids=lambda o: o.name)
def test_a_position_rows_gradient_is_its_share_of_the_mean_loss(opt):
    """Fuzzer A2: under the mean loss over the B T uses of a step, row t of a position table gets
    (1 / (B T)) sum_b g_{b,t}: only the B uses at position t read it, a share B / (B T) of one use's gradient (the
    output gradient times the one-hot entry and the factor). The engine read one use's. Adam's eps tracks that
    gradient; the token rows' share rests on `UNIFORM_IDS`."""
    g = learned_positions()
    d = derive_for(g, opt)
    batch = Mono.of(batch=1)
    share = batch - (batch + g.dims["ctx"].size)
    use = g.tensors["pos_embed"].producer
    assert d.params["pos_embed"].grad == d.grad["pos_embed"] + d.forward["positions"] + use.factor + share
    rules = parameterize(d, opt)
    if opt is ADAM:
        assert rules["pos_embed"].eps.get("seq") == share.get("seq")
    assert UNIFORM_IDS in rules["embed"].assumes and UNIFORM_IDS in d.stated


def position_mean_loss() -> Graph:
    """An external review's A2 case: position ids -> a learned table -> a linear head -> the position-mean loss."""
    seq = Mono.of(seq=1)
    g = Graph(seq=seq, positions=seq, uses=seq)
    table = g.linear(g.input("positions", g.dim("ctx", seq=1), encoding="position_index"), g.dim("d", width=1),
                     "pos_embed")
    g.loss(g.linear(table, g.dim("out"), "head"))
    return g


@pytest.mark.parametrize("scale", ["training", "init"])
def test_a_position_rows_share_holds_at_both_gradient_scales(scale):
    """The row share is the mean loss's, whichever reading sums the B uses at position t: the init-scale gradient
    (`grad_init`, the CLT reading) carries the same 1 / T, and so does its measured slope along the sequence (the review
    measured exactly -1)."""
    g = position_mean_loss()
    d = derive_for(g, SGD, Assumptions(gradient_scale=scale))
    share = -g.dims["ctx"].size
    use = g.tensors["pos_embed"].producer
    expected = d.grad["pos_embed"] + d.forward["positions"] + use.factor + share
    assert d.params["pos_embed"].grad == expected
    if scale == "training":
        assert d.params["pos_embed"].grad_init == expected
    checks = {(c.quantity, c.name): c for c in conformance(
        g, SGD, "seq", ratios=(1, 4, 16), base={"d": 32, "out": 32, "ctx": 8}, seq=8, batch=4, seeds=3,
        positions=Mono.of(seq=1), gradient_scale=scale)}
    assert off([checks["param", "pos_embed"]], POSITION_TABLE_SIZES) == []


def test_muon_rank_reading_crosses_where_the_width_meets_the_rows_read():
    """A token table read by B T = 128 uses per step at vocab 128 spans up to 128 rows: under Muon's rank reading its
    step has rank min(d, rows), so its exponent holds below the width where d (32 at the base) meets them, 4x (the
    engine read one column per step, rank one, and recorded no crossover)."""
    from tensor_engine.primitives.grouped import GROUPED_BASE, grouped_block
    g = validate.at_measurement(grouped_block(), {**GROUPED_BASE, "vocab": 128}, {}, batch=2, seq=64)
    d = derive_for(g, _reading(MUON))
    rows = [c for c in d.crossovers[("delta", "embed")] if c.tensor == "embed" and c.axis == "width"]
    assert rows and all(c.crossover == pytest.approx(128 / GROUPED_BASE["d_model"]) for c in rows)


def test_muon_moves_a_position_table_by_its_steps_rank():
    """Fuzzer A2 under Muon: a step's gradient spans the table's T rows (d x T), so polar(G) has min(d, T) unit singular
    values and entries (min(d, T) / (d T))^1/2 = max(d, T)^-1/2: its lr is the update over that, falling past T = d
    (the engine read one column, d^-1/2, at any T)."""
    g = learned_positions()
    d = derive_for(g, MUON)
    r = d.params["pos_embed"]
    half = Fraction(1, 2)
    assert parameterize(d, MUON)["pos_embed"].lr == mono_max([r.mu + g.dims["d"].size * half,
                                                              r.mu + g.dims["ctx"].size * half])


@pytest.mark.slow
def test_a_position_table_measures_its_row_share_under_sgd():
    """Fuzzer A2 measured: the table's gradient falls like its row share along the sequence, and SGD's lr, sized by it,
    keeps the table's change Theta(1)."""
    checks = {(c.quantity, c.name): c for c in conformance(
        learned_positions(), SGD, "seq", ratios=(1, 4, 16), base={"vocab": 64, "d": 32, "ctx": 8},
        base_depth={"stream": 2}, seq=8, batch=4, seeds=4, positions=Mono.of(seq=1))}
    assert off([checks["param", "pos_embed"], checks["delta", "pos_embed"]], POSITION_TABLE_SIZES) == []


def test_the_init_gradient_reading_is_taken_from_the_shipped_scales_not_a_new_solve():
    """A parameterization that is not the solver's (W_v's init halved in width): the init reading must evaluate its
    own scales; re-solving under init gives the maximal parameterization's gradients instead."""
    graph = attention_block()
    maximal = derive_for(graph, ADAM)
    scales = {n: replace(s, sigma=s.sigma + Mono.of(width=-1)) if n == "W_v" else s for n, s in maximal.scales.items()}
    shipped = evaluate(graph, scales, maximal.assumptions, maximal.evaluated_factors)
    init = replace(shipped.assumptions, gradient_scale=GradientScale.INIT)
    reading = evaluate_resolved(graph, shipped.scales, init, shipped.evaluated_factors)
    assert reading.params["W_q"].grad != derive_for(graph, ADAM, init).params["W_q"].grad
    ratios = (1, 2, 4)
    checks = conformance(graph, ADAM, "width", ratios=ratios, base={"vocab": 64, "d_model": 16, "heads": 2, "head_dim": 8},
                         batch=1, seq=4, seeds=1, derivation=shipped, gradient_scale="init")

    def slope(m):
        return float(np.polyfit(np.log(ratios), [math.log(m.value(validate._ratios("width", r))) for r in ratios], 1)[0])
    got = {(c.quantity, c.name): c.engine for c in checks}
    for name, p in reading.params.items():
        assert got["grad", name] == pytest.approx(slope(reading.grad[name]))
        assert got["param", name] == pytest.approx(slope(parameterize(shipped, ADAM)[name].multiplier + p.grad))


# ----- the measurement must not drop or hide a quantity ---------------------------------------------------------------

MLP = dict(ratios=(2, 8, 32), base={"in": 32, "hidden": 32, "out": 32}, batch=1, seq=1, seeds=2)


def poisoned(monkeypatch, value, key=("forward", "h0")):
    """`validate.measure` with ``value`` injected as ``key``'s measurement of every seed at every ratio."""
    real = validate.measure

    def measure(*args, **kwargs):
        d, rules, data, executed = real(*args, **kwargs)
        for per_ratio in data.values():
            per_ratio[key] = (value, value)
        return d, rules, data, executed
    monkeypatch.setattr(validate, "measure", measure)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1.0, 0.0])
def test_a_bad_measurement_raises_instead_of_vanishing(monkeypatch, value):
    """A NaN, infinite, negative or (unpredicted) zero RMS used to drop its check silently, and the tests'
    ``>= 25`` count let it pass."""
    poisoned(monkeypatch, value)
    with pytest.raises(ValueError, match="forward h0"):
        conformance(mlp(), ADAM, "width", **MLP)


@pytest.mark.parametrize("ratio", [2, 8, 32])
def test_a_quantity_missing_at_a_ratio_raises(monkeypatch, ratio):
    real = validate.measure

    def measure(*args, **kwargs):
        d, rules, data, executed = real(*args, **kwargs)
        del data[ratio][("forward", "h0")]
        return d, rules, data, executed
    monkeypatch.setattr(validate, "measure", measure)
    with pytest.raises(ValueError, match="not measured at every ratio"):
        conformance(mlp(), ADAM, "width", **MLP)


def test_a_structural_zero_the_engine_predicts_is_left_out():
    """A zero-initialised readout makes the hidden layer's gradient exactly zero at init (`onset`): that
    quantity is skipped, because the engine predicts it, and every other one is still measured."""
    g = Graph()
    d_in, width, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), width, "W_in"), "relu", name="h")
    g.loss(g.linear(h, d_out, "W_out", zero_init=True))
    got = measured(conformance(g, ADAM, "width", **MLP))
    zero_gradients = {("grad", "W_in"), ("grad", "h"), ("param", "W_in")}    # through the zero readout
    zero_changes = {("delta", "W_in"), ("delta", "h")}                        # W_in does not move on step one
    assert not got & (zero_gradients | zero_changes)
    assert expected_quantities(g) == got


# ----- the gate (`validate.off`): allowance + k se, one-sided for bounds and deviations, powered, seeded ------------

def _check(measured, se=0.01, side=None, expected=None, floor=None):
    bound = Bound(side, "a test bound") if side else None
    return Check("forward", "x", 0.0, measured, se, 21, bound, floor, expected)


def test_the_gate_is_the_allowance_plus_k_standard_errors():
    """k is the two-sided Student-t quantile at ERROR_RATE over the run's checks, with S - 1 degrees of freedom: a slope
    just inside allowance + k se passes, just outside fails, on either side."""
    k = stats.t.ppf(1 - validate.ERROR_RATE / 2, 20)
    for sign in (1, -1):
        assert off([_check(sign * (0.15 + k * 0.01 - 1e-3))], 0.15) == []
        assert off([_check(sign * (0.15 + k * 0.01 + 1e-3))], 0.15) != []
    assert off([_check(0.15 + k * 0.01 + 1e-3)] * 2, 0.15) == []        # two checks: a larger k each


def test_the_gates_level_counts_a_floored_check_as_two_tests():
    """A floor is a second test at the level: with one floored check ERROR_RATE splits over 3 tests, so a slope beyond
    the margin at a split over 2 but inside the one over 3 passes beside it and fails beside a plain check."""
    floored = _check(-0.5, side=UPPER, floor=-0.5)
    assert validate.n_tests([floored, _check(0.0)]) == 3
    narrow, wide = (_check(0.0).margin(validate.ERROR_RATE / tests) for tests in (2, 3))
    between = _check(0.15 + (narrow + wide) / 2)
    assert narrow < wide
    assert off([between, _check(0.0)], 0.15) != []
    assert off([between, floored], 0.15) == []


def test_a_bound_is_open_on_its_side_only():
    for side, allowed in ((UPPER, -1.0), (LOWER, 1.0)):
        assert off([_check(allowed, side=side)], 0.15) == []
        assert off([_check(-allowed, side=side)], 0.15) != []


def test_an_upper_bounds_attained_floor_is_gated_from_below():
    assert off([_check(-0.5, side=UPPER, floor=-0.5)], 0.15) == []
    assert "attained floor" in off([_check(-1.0, side=UPPER, floor=-0.5)], 0.15)[0]


def test_an_expected_deviation_is_open_on_its_side_and_must_be_seen_in_some_run():
    """A deviation's closed side is gated as a bound's in every run; across the runs it must be seen somewhere: a
    powered check whose point estimate is beyond the allowance on its side (`stale`)."""
    dev = Deviation("forward", "x", UPPER, "a test deviation")
    below, within, above = ([_check(error, expected=dev)] for error in (-0.2, -0.1, 1.0))
    assert off(below, 0.15) == off(within, 0.15) == [] and off(above, 0.15) != []
    assert stale([within, below], [dev], 0.15) == [] and stale([within], [dev], 0.15) == [dev]
    noisy = [_check(-1.0, se=0.5, expected=dev)]          # beyond, but underpowered: it sees nothing
    assert stale([noisy], [dev], 0.15) == [dev]
    with pytest.raises(ValueError, match="side"):
        Deviation("forward", "x", "both", "no side")


def test_a_bounded_deviation_is_gated_on_both_sides():
    """An offset gates two-sided around engine + offset (the lookup's -1/2, the use mean's); a cap gates the open side
    at the cap (the piecewise, dual crossovers): each fires beyond its edge plus k se, on either side."""
    k = stats.t.ppf(1 - validate.ERROR_RATE / 2, 20)
    offset = Deviation("forward", "x", UPPER, "a known offset", offset=-0.5)
    cap = Deviation("forward", "x", LOWER, "a capped rise", cap=0.55)
    for dev, (low, high) in ((offset, (-0.6, -0.4)), (cap, (-0.1, 0.55))):
        for edge, sign in ((low, -1), (high, 1)):
            assert off([_check(edge + sign * (k * 0.01 - 1e-3), expected=dev)], 0.1) == []
            assert off([_check(edge + sign * (k * 0.01 + 1e-3), expected=dev)], 0.1) != []
    assert stale([[_check(-0.5, expected=offset)]], [offset], 0.1) == []
    assert "offset -0.50" in str(_check(-0.5, expected=offset)) and "cap 0.55" in str(_check(0.5, expected=cap))
    for bad in ({"offset": 0.5}, {"offset": -0.5, "cap": 0.5}, {"cap": 0.0}):
        with pytest.raises(ValueError):
            Deviation("forward", "x", UPPER, "malformed", **bad)


@pytest.mark.parametrize("df", [1, 2, 7, 15, 39, 95, 200, 1000])
def test_slope_power_is_the_noncentral_t_tails(df):
    """`Mean.power` at the null is the band's error 1 - LEVEL, and at shifts of 1 and 3 standard errors it is the
    noncentral t's two tails (`stats.nct`, finite there), across the planner's df range."""
    assert Mean(0.0, 1.0, df).power(0.0, 0.0) == pytest.approx(1 - LEVEL, rel=1e-6)
    quantile = stats.t.ppf((1 + LEVEL) / 2, df)
    for shift in (1.0, 3.0):
        tails = stats.nct.sf(quantile, df, shift) + stats.nct.cdf(-quantile, df, shift)
        assert Mean(0.0, 1.0, df).power(0.0, shift) == pytest.approx(tails, rel=1e-6)


def test_planned_sets_reach_power_and_no_fewer_do():
    """`planned`'s count reaches POWER at the pilot's upper spread and one set fewer does not (the count is minimal),
    for a weak alternative that needs many sets."""
    pilot, at = Mean(0.0, 0.1, 7), 0.01
    sets = planned(pilot, 0.0, at)
    se = pilot.se * math.sqrt(pilot.df / stats.chi2.ppf(1 - POWER, pilot.df))
    assert Mean(0.0, se * math.sqrt(8 / sets), sets - 1).power(0.0, at) >= POWER
    assert Mean(0.0, se * math.sqrt(8 / (sets - 1)), sets - 2).power(0.0, at) < POWER


def test_a_recorded_slope_offset_is_gated_at_the_two_sample_band():
    """`slope_null.misses` gates a fresh mean around engine + a recorded offset at the band of their difference (both
    vary under the unchanged process), refuses a combined band wider than the allowance, and fails a stale offset."""
    recorded, fresh = Mean(-0.1, 0.01, 7), Mean(0.0, 0.01, 7)
    edge = (fresh - recorded).band
    assert fresh.band < edge
    for shift, missed in ((-0.1 + 0.99 * edge, False), (-0.1 + 1.01 * edge, True)):
        assert bool(misses({"x": replace(fresh, value=shift)}, {"x": 0.0}, {"x": recorded})) == missed
    stale_fresh = replace(fresh, value=-0.9 * fresh.band)        # within its own band: would conform unrecorded
    assert any("stale" in m for m in misses({"x": stale_fresh}, {"x": 0.0}, {"x": recorded}))
    with pytest.raises(AssertionError, match="underpowered"):
        misses({"x": Mean(-0.1, 0.1, 7)}, {"x": 0.0}, {"x": recorded})


def test_a_floor_is_gated_whatever_deviation_opens_the_check_and_a_cap_must_reach_the_allowance():
    """An upper bound's attained floor bounds the slope from below under a bounded deviation too (its side then reads
    two-sided); a cap inside the allowance would close the open side tighter than the closed one, so the gate refuses
    it."""
    check = _check(-0.5, side=UPPER, floor=-0.2, expected=Deviation("forward", "x", UPPER, "capped", cap=0.6))
    assert "attained floor" in off([check], 0.15)[0]
    assert off([replace(check, measured=-0.2)], 0.15) == []
    with pytest.raises(ValueError, match="below the allowance"):
        off([_check(-0.1, expected=Deviation("forward", "x", UPPER, "capped", cap=0.1))], 0.15)


def test_a_deviation_resting_on_an_assumption_applies_only_where_the_derivation_states_it():
    """A rank-reading deviation (`calculus.FLAT_SPECTRUM`) is attached to Muon's checks, not Adam's: an Adam run is gated
    two-sided on it, and a run with no stated assumptions sees nothing of it (`stale`)."""
    from tensor_engine.calculus import FLAT_SPECTRUM
    dev = Deviation("forward", "x", UPPER, "rank-reading", rests_on=FLAT_SPECTRUM)
    muon, adam = (replace(_check(-0.5), stated=s) for s in (derive_for(mlp(), o).stated for o in (MUON, ADAM)))
    assert off(expect([muon], [dev], "width"), 0.15) == []
    assert off(expect([adam], [dev], "width"), 0.15) != []
    assert stale([expect([adam], [dev], "width")], [dev], 0.15) == [dev] and stale([[]], [dev], 0.15) == [dev]


def test_a_bound_s_failure_names_the_assumption_its_open_side_rests_on():
    from tensor_engine.assumptions import GROWN_MAP_ATTAINMENT
    check = replace(_check(1.0), bound=Bound(UPPER, "a depth sum", GROWN_MAP_ATTAINMENT))
    assert f"`{GROWN_MAP_ATTAINMENT.name}`" in off([check], 0.15)[0]


def test_bounds_merge_one_side_and_refuse_two():
    from tensor_engine.bounds import _merged
    merged = _merged("k", Bound(UPPER, "a"), Bound(UPPER, "b", floor=Mono()))
    assert merged == Bound(UPPER, "a; b", floor=Mono())
    with pytest.raises(ValueError, match="both sides"):
        _merged("k", Bound(UPPER, "a"), Bound(LOWER, "b"))
    with pytest.raises(ValueError, match="floors"):
        _merged("k", Bound(UPPER, "a", floor=Mono()), Bound(UPPER, "b", floor=Mono.of(width=-1)))


def test_expect_returns_new_checks_and_refuses_a_misplaced_deviation():
    checks = [_check(1.0, side=UPPER)]
    marked = expect(checks, [Deviation("forward", "x", LOWER, "violates the bound")], "width")
    assert checks[0].expected is None and marked[0].expected is not None and off(marked, 0.15) == []
    assert expect(checks, [Deviation("forward", "x", LOWER, "along depth only", axis="depth")], "width") == checks
    with pytest.raises(ValueError, match="the derivation marks it"):
        expect([_check(-1.0, side=UPPER)], [Deviation("forward", "x", UPPER, "already a bound")], "width")
    with pytest.raises(ValueError, match="no such check"):
        expect([_check(0.0)], [Deviation("grad", "x", UPPER, "misspelt")], "width")


def test_an_underpowered_check_is_reported_apart_with_the_seeds_it_needs():
    """Whatever its slope within the gate; the seeds are the power rule's at its spread (k se within the allowance)."""
    check = _check(0.0, se=0.1)
    failing, underpowered = validate.gate([check], 0.15)
    level = validate.ERROR_RATE
    needed = check.seeds_needed(0.15, level)
    assert failing == [] and underpowered == [f"{check}: underpowered, k se {check.margin(level):.2f} > allowance "
                                             f"0.15: needs ~{needed} seeds"]
    assert check.margin(level, needed) <= 0.15 < check.margin(level, needed - 1)
    with pytest.raises(ValueError, match="no finite standard error"):
        _check(0.0, se=float("nan")).seeds_needed(0.15, level)
    for allowance in (0.0, float("nan")):
        with pytest.raises(ValueError, match="no seed count brings"):
            _check(0.0).seeds_needed(allowance, level)


def test_an_underpowered_check_beyond_its_margin_still_fails():
    """`gate` judges every check first: a deviation too large for even an underpowered margin fails, not reported as
    underpowered."""
    failing, underpowered = validate.gate([_check(10.0, se=0.1)], 0.15)
    assert len(failing) == 1 and underpowered == []


def test_a_nan_slope_fails_and_fewer_than_two_seeds_refuse():
    assert "NaN slope" in off([_check(float("nan"))], 0.15)[0]
    with pytest.raises(ValueError, match="fewer than two seeds"):
        off(conformance(mlp(), ADAM, "width", **{**MLP, "seeds": 1}), MLP_SIZES)


def test_the_slope_is_the_seeds_mean_log_slope():
    """`fit`: each seed's least-squares log-slope (paired across ratios), their mean and spread over sqrt(S); a
    parameter gradient's seeds are mean squares (power 2)."""
    x = np.log([1.0, 2.0, 4.0])
    rng = np.random.default_rng(0)
    seeds = np.exp(np.outer(x, rng.normal(1.0, 0.1, 12)) + rng.normal(0, 0.05, (3, 12)))
    slopes = np.array([np.polyfit(x, np.log(per_seed), 1)[0] for per_seed in seeds.T])
    whole = (slopes.mean(), slopes.std(ddof=1) / math.sqrt(12))
    assert validate.fit(x, seeds, 1) == pytest.approx(whole)
    assert validate.fit(x, seeds, 2) == pytest.approx(tuple(v / 2 for v in whole))


def _fires(runs, allowance, shift=0.0) -> float:
    """The fraction of ``runs`` (per-seed slopes, engine 0, fitted by `fit` over two ratios e apart) the gate at
    ERROR_RATE fails, each shifted by ``shift`` (alternating in sign if a pair)."""
    shifts = np.resize(np.atleast_1d(shift), len(runs))
    def check(slopes):
        f = validate.fit(np.array([0.0, 1.0]), np.stack([np.ones_like(slopes), np.exp(slopes)]), 1)
        return Check("delta", "x", 0.0, f.slope, f.se, len(slopes))
    return float(np.mean([check(s + d).failure(allowance, validate.ERROR_RATE) is not None
                          for s, d in zip(runs, shifts)]))


def test_the_gate_holds_its_error_rate_and_sees_half_a_unit():
    """Calibration of the gate on Gaussian per-seed slopes (sd 0.05): false alarms at ERROR_RATE (allowance 0), and
    power against a +-0.5 shift at the MoE cases' allowance, at 16 and 48 seeds (4000 runs each)."""
    rng = np.random.default_rng(1)
    for seeds in (16, 48):
        runs = rng.normal(0.0, 0.05, (4000, seeds))
        assert 0.04 < _fires(runs, 0.0) < 0.06, seeds         # ERROR_RATE +- 2.9 binomial sd at 4000 runs
        assert _fires(runs, validate.SMALL_SIZES, shift=(-0.5, 0.5)) > 0.97, seeds


def _shifted(changes, axis="width"):
    """An `edit_rules` raising each (parameter, rule field)'s exponent by its shift along ``axis``."""
    def edit(rules):
        for (name, quantity), shift in changes.items():
            rules[name] = replace(rules[name], **{quantity: getattr(rules[name], quantity) + Mono.of(**{axis: shift})})
        return rules
    return edit


def _fired(checks, allowance, prefix) -> list[str]:
    """The run's failures (`validate.fired`, at its full level) of the checks whose text starts with ``prefix``."""
    return [f for f in validate.fired(checks, allowance) if f.startswith(prefix)]


@pytest.mark.parametrize("shift", [Fraction(1, 2), Fraction(-1, 2)])
def test_a_two_sided_check_fires_on_a_mutated_init(shift):
    """A hidden weight's init off by n^+-1/2: its forward scale leaves the engine's exponent on that side."""
    checks = conformance(mlp(), ADAM, "width", **MLP_KWARGS, edit_rules=_shifted({("W_h1", "init_std"): shift}))
    assert _fired(checks, MLP_SIZES, "forward W_h1 ")


def test_a_lower_bound_fires_on_its_closed_side():
    """AdaMuon's lifted first-step changes are derived lower bounds (`test_mlp_width`), open above; lrs off by n^-1 on
    the hidden weight and the input weight before it push the hidden change below the bound, which fails."""
    opt = next(Chain(t) for t in executed_transforms() if _lifts(mlp(), Chain(t)))
    shift = {("W_in", "lr"): Fraction(-1), ("W_h1", "lr"): Fraction(-1)}
    checks = conformance(mlp(), opt, "width", **MLP_KWARGS, edit_rules=_shifted(shift))
    fired = _fired(checks, MLP_SIZES, "delta   W_h1 ")
    assert fired and "(lower bound)" in fired[0]


def test_a_depth_sum_upper_bound_fires_on_its_closed_side():
    """`test_transformer_depth`'s run with every block parameter stepping L^+1 too fast: the stream's change, a derived
    depth-sum upper bound (`bounds`), rises above its exponent, which fails."""
    from tensor_engine.roles import blocks
    graph = deep_transformer(modern=True)
    block = {op.param.name for op in blocks(graph)["stream"].ops if op.param is not None}
    checks = conformance(graph, ADAM, "depth", ratios=(1, 2, 4, 8), base=TRANSFORMER, base_depth={"stream": 2},
                         batch=2, seq=8, seeds=DEPTH_SEEDS,
                         edit_rules=_shifted({(name, "lr"): Fraction(1) for name in block}, "depth"))
    fired = _fired(checks, DEPTH_SIZES, "delta   res_mlp ")
    assert fired and "(upper bound)" in fired[0], validate.fired(checks, DEPTH_SIZES)


def test_a_bounded_deviation_fires_beyond_its_offset():
    """The pool case along compression with its values' multiplier r^+1 off: the logits' parameter gradient, a
    deviation offset by its derived +1 (`Pool.conformance_case`), rises beyond the offset's band, which fails."""
    case = _cases()["pool"]
    checks = expect(conformance(case.graph(), ADAM, "compression", **dict(case.kwargs),
                                edit_rules=_shifted({("W_v", "multiplier"): Fraction(1)}, "compression")),
                    case.deviations(), "compression")
    fired = _fired(checks, case.allowance, "param   W_z ")
    assert fired and "(lower deviation, offset +1.00)" in fired[0], validate.fired(checks, case.allowance)


def test_a_multi_stream_mixing_s_own_gradient_over_copies_is_an_upper_bound():
    """`COEFFICIENT_GRADIENT`'s unattained reading (Cauchy-Schwarz plus a measured L^-1/2) cuts the mixing's gradient
    alone where the streams start as copies (`HyperResidual.unattained_inputs`): grad B is an upper bound along every
    axis; the write's (C) and a mix weight's (A) gradients are not."""
    from tensor_engine.bounds import bounds
    from tensor_engine.primitives.hyper_residual import conformance_graph
    d = derive_for(conformance_graph(), ADAM, init_independent_of=())
    for axis in ("width", "depth"):
        found = bounds(d, d, axis, False)
        assert found[("grad", "B")].side == UPPER
        assert ("grad", "C") not in found and ("grad", "A") not in found


def test_a_multi_stream_mixing_s_own_gradient_is_attained_off_copies(monkeypatch):
    """Where the streams do not start as copies, `COEFFICIENT_GRADIENT` cuts no input of the multi-stream residual."""
    from tensor_engine import copies
    from tensor_engine.claims import COEFFICIENT_GRADIENT
    from tensor_engine.primitives.hyper_residual import conformance_graph
    g = conformance_graph()
    (op,) = (op for op in g.ops if op.kind == "hyper_residual")
    assert of(op).unattained_inputs(op, COEFFICIENT_GRADIENT, g) == frozenset({1})
    monkeypatch.setattr(copies, "exact_axes", lambda graph: {})
    assert of(op).unattained_inputs(op, COEFFICIENT_GRADIENT, g) == frozenset()


@pytest.mark.parametrize("step", [0, -1, True, 1.5])
def test_measure_rejects_invalid_selected_steps(step):
    with pytest.raises(ValueError, match="positive integer selected step"):
        validate.measure(mlp(), ADAM, "width", **MLP, base_depth={}, step=step)


def test_measure_runs_updates_through_the_selected_step(monkeypatch):
    events = []
    real_optimizer = validate.EngineOptimizer

    class RecordingOptimizer:
        def __init__(self, groups):
            self.optimizer = real_optimizer(groups)

        def zero_grad(self):
            events.append("zero_grad")
            self.optimizer.zero_grad()

        def step(self):
            events.append("step")
            self.optimizer.step()

    monkeypatch.setattr(validate, "EngineOptimizer", RecordingOptimizer)
    kwargs = dict(ratios=(2,), base=MLP["base"], batch=1, seq=1, seeds=1, base_depth={})

    validate.measure(mlp(), ADAM, "width", **kwargs, step=1)
    assert events == ["zero_grad", "step"]

    events.clear()
    validate.measure(mlp(), ADAM, "width", **kwargs, step=2)
    assert events == ["zero_grad", "step", "zero_grad", "step"]


# ----- every primitive's own case (`Primitive.conformance_case`): a new primitive is measured automatically --------

def _optimizer(name):
    from tensor_engine.calculus import SGD
    from tensor_engine.geometry import HYPERP
    return {"adam": ADAM, "muon": MUON, "sgd": SGD, "hyperp": HYPERP}[name]


def _runs(case):
    return [(axis, opt) for axis in case.axes for opt in case.optimizers]


def _case_ids():
    from tensor_engine.primitives import conformance_cases
    return [(kind, axis, opt) for kind, case in sorted(conformance_cases().items()) for axis, opt in _runs(case)]


@cache
def _cases():
    """The cases once, so that cases built from a lambda keep one builder (the key of `_case_derivation`); a case's
    deviations derive its graph through `_plain_derivation`."""
    from tensor_engine.primitives import conformance_cases
    return {kind: _sharing_deviations(case) for kind, case in conformance_cases().items()}


def _sharing_deviations(case):
    if case.deviations is tuple:
        return case

    def deviations():
        with _deriving(_plain_derivation(case), solve):
            return case.deviations()
    return replace(case, deviations=deviations)


@copied
def _plain_graph_derivation(build, optimizer, arguments, options):
    return derive_for(build(), optimizer, *arguments, **dict(options))


def _plain_derivation(case):
    """A `derive_for` of a case's graph as built, not at a measurement's base sizes (as a deviation derives it), shared
    across a case's deviations and tests."""
    def shared(graph, optimizer, *arguments, **options):
        assert _structure(graph) == _structure(case.graph()), "the cache key does not stand for the graph derived"
        return _plain_graph_derivation(case.graph, optimizer, arguments, tuple(sorted(options.items())))
    return shared


def _counts(case):
    """A case's measurement counts, hashable: its base sizes and depths, batch and positions."""
    k = dict(case.kwargs)
    return (tuple(k["base"].items()), tuple((k.get("base_depth") or {}).items()), k.get("batch", validate.BATCH),
            k.get("seq", validate.SEQ))


def _at_measurement(build, counts):
    """A case's graph at its measurement's ``counts`` (`validate.at_measurement`)."""
    base, depth, batch, seq = counts
    return validate.at_measurement(build(), dict(base), dict(depth), batch=batch, seq=seq)


@copied
def _case_derivation(build, opt, counts, arguments, options):
    """`derive_for` of a case's graph at its measurement's counts, rebuilt so that one entry serves every axis and
    every primitive sharing the builder and the counts."""
    return derive_for(_at_measurement(build, counts), _optimizer(opt), *arguments, **dict(options))


@contextmanager
def _deriving(derive, module=validate):
    """``module``'s `derive_for` routed through ``derive``; yields the list of the derivations it returns."""
    derived = []

    def record(*args, **kwargs):
        derived.append(derive(*args, **kwargs))
        return derived[-1]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, "derive_for", record)
        yield derived


def _shared_derivation(case, opt):
    """A `derive_for` for a case's graph under ``opt``, answered from `_case_derivation`."""
    def shared(graph, optimizer, *arguments, **options):
        assert optimizer is _optimizer(opt)
        assert _structure(graph) == _structure(_at_measurement(case.graph, _counts(case))), \
            "the cache key does not stand for the graph run built"
        return _case_derivation(case.graph, opt, _counts(case), arguments, tuple(sorted(options.items())))
    return shared


@cache
def _case_run(kind, axis, opt):
    """One run of a case (`ConformanceCase.measure`): its checks and its derivation, shared across the case's runs."""
    case = _cases()[kind]
    assert kind in {op.kind for op in case.graph().ops}, f"{kind}'s conformance graph does not use it"
    with _deriving(_shared_derivation(case, opt)) as derived:
        checks = tuple(case.measure(axis, _optimizer(opt)))
    (derivation,) = derived
    return checks, derivation


def _case_checks(kind, axis, opt):
    return _case_run(kind, axis, opt)[0]


@pytest.mark.parametrize("kind,axis,opt", _case_ids(), ids=lambda v: str(v))
def test_primitive_case(kind, axis, opt):
    """The run conforms: no check fails or is underpowered."""
    assert gate(_case_checks(kind, axis, opt), _cases()[kind].allowance) == ([], [])


@pytest.mark.parametrize("kind", sorted(kind for kind, case in _cases().items() if case.deviations is not tuple))
def test_primitive_case_deviations_are_seen(kind):
    """Each deviation of a case is seen, beyond the allowance on its side, in some run of the case (`stale`)."""
    case = _cases()[kind]
    assert stale([_case_checks(kind, axis, opt) for axis, opt in _runs(case)], case.deviations(), case.allowance) == []


# seeds of the fast routed run: the power rule's need on route experts / Muon
ROUTED_FAST_SEEDS = powered_seeds(16)


def test_routed_experts_run_in_the_fast_tier():
    """Route's full runs and its `stale` are slow: its experts / Muon run at ROUTED_FAST_SEEDS conforms, and the case's
    deviations resting on an assumption this run states (`Deviation.rests_on`: Muon's) are seen in it."""
    case = _cases()["route"]
    case = replace(case, kwargs=tuple((k, ROUTED_FAST_SEEDS if k == "seeds" else v) for k, v in case.kwargs))
    checks = case.measure("experts", MUON)
    own = [d for d in case.deviations() if d.rests_on in checks[0].stated and d.axis in (None, "experts")]
    assert own and gate(checks, case.allowance) == ([], [])
    assert stale([checks], own, case.allowance) == []


def test_final_gain_bend_is_the_same_under_each_case_optimizer():
    """A case's `depth_read.final_gain_mean` renders Adam's init for all its runs: the bend is the same under each
    optimizer the case runs."""
    from tensor_engine.primitives.depth_read import FINAL_GAIN_MEAN, final_gain_mean
    checked = 0
    for kind, case in sorted(_cases().items()):
        if case.deviations is tuple:
            continue
        for dev in (d for d in case.deviations() if d.why == FINAL_GAIN_MEAN):
            checked += 1
            for opt in case.optimizers:
                with _deriving(_plain_derivation(case), solve):
                    bend = final_gain_mean(case.graph(), _optimizer(opt), dict(case.kwargs)).offset
                assert bend == pytest.approx(dev.offset, abs=1e-9), (kind, opt)
    assert checked, "no case carries the final gain's mean"


def test_the_graph_measurement_holds_the_selections_of_its_measured_passes_but_not_of_earlier_steps(monkeypatch):
    case = _cases()["route"]
    draws = []
    mask = validate.HeldSelection.mask

    def spy(self, draw):
        used = mask(self, draw)
        draws.append((used, draw()))                                # (the selection used, the one drawn afresh)
        return used

    monkeypatch.setattr(validate.HeldSelection, "mask", spy)
    with _deriving(_shared_derivation(case, "adam")):
        conformance(case.graph(), ADAM, "experts", **{**dict(case.kwargs), "ratios": (1, 2, 4), "seeds": 2, "step": 2})
    assert len(draws) == 3 * 2 * 2                                  # before and after the step, per seed and ratio
    moved = False
    for before, after in (draws[i:i + 2] for i in range(0, len(draws), 2)):
        assert (after[0] == before[0]).all()
        moved |= bool((after[1] != before[0]).any())
    assert moved, "no selection moved: the test would not tell holding from redrawing"


def _structure(graph):
    return repr(vars(graph))


def test_every_case_graph_is_rebuilt_identically():
    for kind, case in _cases().items():
        assert _structure(case.graph()) == _structure(case.graph()), kind


@pytest.mark.parametrize("arguments, options", [
    ((), ()),
    ((replace(Assumptions(), gradient_scale="init"),), ()),
    ((), (("init_independent_of", ()),)),
])
def test_shared_case_derivation_equals_a_fresh_one_and_follows_every_argument(arguments, options):
    case = _cases()["pool"]

    def fresh(opt):
        return derive_for(_at_measurement(case.graph, _counts(case)), _optimizer(opt), *arguments, **dict(options))

    first = _case_derivation(case.graph, "adam", _counts(case), arguments, options)
    assert first is not _case_derivation(case.graph, "adam", _counts(case), arguments, options)
    assert _observed(first) == _observed(fresh("adam"))
    muon = _case_derivation(case.graph, "muon", _counts(case), arguments, options)
    assert _observed(muon) == _observed(fresh("muon")) != _observed(first)


def test_shared_plain_derivation_equals_a_fresh_one():
    case = _cases()["pool"]
    first = _plain_derivation(case)(case.graph(), _optimizer("adam"))
    assert _observed(first) == _observed(derive_for(case.graph(), _optimizer("adam")))
    assert first is not _plain_derivation(case)(case.graph(), _optimizer("adam"))


# Kinds without an optimizer conformance case. Position reduction instead has direct forward, coherent-change and
# input-backward checks above because growing reductions reject reachable trainable parameters pending count-lineage
# tracking.
WITHOUT_OWN_CASE = {
    "act", "add", "attend", "bias", "concat", "contract", "expand", "gain", "lerp",
    "linear", "mul", "norm", "offset", "reshape", "residual", "rope", "scale", "softmax", "stream",
    "position_reduce",
}


def test_every_new_primitive_has_a_conformance_case():
    from tensor_engine.primitives import KINDS, conformance_cases
    missing = sorted(KINDS - WITHOUT_OWN_CASE - set(conformance_cases()))
    assert not missing, f"primitives without a conformance case (`Primitive.conformance_case`): {missing}"


# ----- negative controls: a wrong rule of a primitive's own must fail its conformance run -----------------------

RULES = ("forward", "delta", "backward", "param_activation")
CERTIFIED_FORWARD = frozenset(kind for kind, _ in forward_homogeneity_certificates())


def _rules_of(kind, graph):
    """The rules of ``kind`` a run of ``graph`` evaluates: its parameter's gradient rule only with a parameter."""
    has_param = any(op.param is not None for op in graph.ops if op.kind == kind)
    return [rule for rule in RULES if rule != "param_activation" or (has_param and PRIMITIVES[kind].defines(rule))]


def _shifted_rule(patch, primitive, rule, shift):
    """Monkeypatch ``primitive`` (the registry's instance: its class keeps `Primitive.runs_rule_set`) so its ``rule``
    returns every term raised by ``shift``; terms a rule sends to another channel with ``ctx.emit`` are not shifted."""
    original = getattr(primitive, rule)

    def shifted(*args, **kwargs):
        terms = original(*args, **kwargs)
        if isinstance(terms, list):
            return [None if term is None else term + shift for term in terms]
        return terms + shift

    patch.setattr(primitive, rule, shifted)


def _observed(d):
    """What a derivation says (exponents, rules, assumptions), for comparing two derivations."""
    return repr((d.issues, d.forward, d.delta, d.grad, d.stated, d.params, d.scales, d.factors, d.assumptions))


def _recorded(measure):
    """The checks ``measure()`` returns and the derivation they ran on."""
    with _deriving(validate.derive_for) as derived:
        checks = measure()
    (derivation,) = derived
    return tuple(checks), derivation


def _zero_outputs(graph) -> set[str]:
    """The tensors of ``graph`` that are identically zero (`Primitive.forward_zero`, the inputs and parameter live)."""
    return {op.output.name for op in graph.ops
            if PRIMITIVES[op.kind].forward_zero(op, [False] * len(op.inputs), None if op.param is None else False)}


# Fields recording how the solve reached its answers (proof certificates, solver steps, pruning, finite-size
# factors), not the answers: a shifted rule that leaves every answer alone still changes them.
EVIDENCE = ("certificates", "row_steps", "pruning", "rises")


def _differences(base_d, d) -> list[tuple[str, object]]:
    """(field, key) of every difference between two derivations, over all their fields but the graphs (derived and
    `source`), `derived_with`, the orders memo, the `EVIDENCE` fields and closures: key is the entry of a dict field
    that differs, None for another field."""
    out = []
    for f in dataclasses.fields(d):
        before, after = getattr(base_d, f.name), getattr(d, f.name)
        if f.name in ("graph", "source", "derived_with", "orders_memo", *EVIDENCE) or callable(after):
            continue
        if isinstance(after, dict) and isinstance(before, dict):
            out += [(f.name, k) for k in before.keys() | after.keys() if repr(before.get(k)) != repr(after.get(k))]
        elif isinstance(after, frozenset):
            if before != after:             # a set's repr carries its iteration order, not its contents
                out.append((f.name, None))
        elif repr(before) != repr(after):
            out.append((f.name, None))
    return out


def test_derivation_differences_read_a_set_by_its_members():
    """Equal `gradient_uses` built in different orders are no difference; a member more is one."""
    class Reordered(frozenset):
        """The same members, printed in another order (as a set built another way can be)."""
        def __repr__(self):
            return f"frozenset({sorted(self, reverse=True)})"

    base = derive_for(mlp(2), ADAM)
    same = dataclasses.replace(base, gradient_uses=Reordered(base.gradient_uses))
    assert repr(same.gradient_uses) != repr(base.gradient_uses) and _differences(base, same) == []
    assert _differences(base, dataclasses.replace(base, gradient_uses=base.gradient_uses | {"x"})) == [
        ("gradient_uses", None)]


def _unexplained(label, baseline, base_d, checks, d, allowance) -> str | None:
    """Why a silent mutated run (``checks``, ``d``) is not explained, None if it is: the mutant is equivalent (no field
    of the derivation and no check's exponent, bound, floor or status differs), only forward, change or gradient
    entries of identically zero outputs differ, or every exponent it moved is a derived bound open on the side it
    moved to, in the baseline as well. A changed derivation moving no checked exponent is a coverage gap."""
    base = {(c.quantity, c.name): c for c in baseline}
    moved = {(c.quantity, c.name): c for c in checks if c.engine != base[c.quantity, c.name].engine}
    def shape(c):
        return c.engine, c.bound, c.floor, c.undetermined
    differences = _differences(base_d, d)
    if not differences:
        same = all(shape(c) == shape(base[c.quantity, c.name]) for c in checks)
        return None if same else f"{label}: derivation unchanged, yet a check's exponent or bound differs"
    zero = _zero_outputs(d.graph)
    if all(field in ("forward", "delta", "grad") and key in zero for field, key in differences):
        return None                 # only identically zero outputs differ: no measurement sees them
    if not moved:
        return f"{label}: the derivation changed (fields {sorted({f for f, _ in differences})}) but no checked " \
               "exponent moved: a coverage gap of the case"
    level = validate.ERROR_RATE / len(checks)
    for key, c in moved.items():
        side = UPPER if c.engine > base[key].engine else LOWER
        if not all(x.bound is not None and x.bound.side == side for x in (c, base[key])):
            margin = c.margin(level) if c.seeds >= 2 else math.nan
            return (f"{label}: silent on {c}, not a derived bound open on the {side} side "
                    f"(error {c.error:+.2f}, allowance {allowance}, margin {margin:.2f})")
    return None


def _unseen_reasons(kind, rule, sign, runs) -> list:
    """Why the primitive ``kind``'s ``rule`` shifted by n^``sign``/2 along a run's axis goes unseen in ``runs`` (each
    (axis, allowance, baseline, measure), ``baseline()`` the unmutated run's checks and derivation), [] when some run
    refuses it (`DerivationError`) or fails the gate, or every run's silence is explained (`_unexplained`). A
    certified forward rule (`forward_homogeneity_certificates`) is refused statically
    (`test_a_certified_forward_rule_refuses_a_shifted_term`), so its guard is bypassed here to run the detector."""
    label, silent = f"{kind} {rule} {sign:+d}/2", []
    for axis, allowance, baseline, measure in runs:
        base_checks, base_d = baseline()
        with pytest.MonkeyPatch.context() as patch:
            _shifted_rule(patch, PRIMITIVES[kind], rule, Mono.of(**{axis: Fraction(sign, 2)}))
            if rule == "forward" and kind in CERTIFIED_FORWARD:
                patch.setattr(primitives, "check_forward_homogeneity", lambda *args: None)
            try:
                checks, d = _recorded(measure)
            except DerivationError:
                return []
        assert measured(checks) == measured(base_checks)
        if validate.fired(checks, allowance):
            return []
        silent.append(_unexplained(label, base_checks, base_d, checks, d, allowance))
    return list(filter(None, silent))


def _assert_mutation_seen(kind, rule, sign, runs):
    """`_unseen_reasons` is empty, or, for a key of `UNSEEN_MUTATIONS`, a strict expected miss."""
    reasons = _unseen_reasons(kind, rule, sign, runs)
    unseen = UNSEEN_MUTATIONS.get((kind, rule, sign))
    if unseen:
        expected_miss(reasons, unseen)
    assert not reasons, "; ".join(reasons)


# Mutations left silent and unexplained, each a finding (docs/findings.md): strict, so a case that gains the power
# fails here until its entry is removed.
UNSEEN_MUTATIONS = {
    ("depth_stack", "backward", 1): "the declared deviation on the embedding's gradient, depth_stack's backward L^1/2 "
                                    "too small (findings_log 2026-11-06), absorbs the shift",
    ("depth_stack", "backward", -1): "the declared deviation on the embedding's gradient, depth_stack's backward L^1/2 "
                                     "too small (findings_log 2026-11-06), absorbs the shift",
    ("feature_reduce", "backward", -1): "the shifted gradient exponent stays within the allowance and margin: the "
                                        "case needs of the order of 400 seeds (10 now) to tell n^1/2 on it",
    ("score_bias", "delta", -1): "the derivation changes but no checked exponent moves",
    ("depth_read", "delta", -1): "the derivation changes (its own-change exponents) but no checked exponent moves",
    ("sink_softmax", "param_activation", -1): "the shifted parameter-gradient exponent stays within the allowance "
                                              "and margin: the case needs about 55 seeds (44 now) to tell n^1/2",
    ("sinkhorn", "delta", 1): "the raised change rule re-derives a self-consistent init: the case cannot tell the "
                              "shipped rule from n^1/2 larger",
}


def _mutation_id(kind, rule, sign):
    return f"{kind}-{rule}-{'up' if sign > 0 else 'down'}"


def _mutation_ids():
    """Every rule of every case's primitive, both signs, over all the case's runs (all slow)."""
    return [pytest.param(kind, rule, sign, id=_mutation_id(kind, rule, sign), marks=pytest.mark.slow)
            for kind, case in sorted(_cases().items())
            for rule in _rules_of(kind, case.graph()) for sign in (1, -1)]


def _case_runs(kind, runs):
    """The runs of `_unseen_reasons`: the baseline shares derivations, the mutated measure uses the unwrapped case
    (never `_cases()`' cached `_plain_derivation`, which a rule patch would not reach)."""
    from tensor_engine.primitives import conformance_cases
    case = conformance_cases()[kind]
    return [(axis, case.allowance, partial(_case_run, kind, axis, opt), partial(case.measure, axis, _optimizer(opt)))
            for axis, opt in runs]


@pytest.mark.parametrize("kind,rule,sign", _mutation_ids())
def test_primitive_case_fires_on_a_mutated_own_rule(kind, rule, sign):
    """Negative control of `test_primitive_case`: see `_assert_mutation_seen`."""
    _assert_mutation_seen(kind, rule, sign, _case_runs(kind, _runs(_cases()[kind])))


def _observable(kind, rule, graph) -> bool:
    """Whether a shifted ``rule`` of ``kind`` can move an exponent a run checks, from the primitive's structure: not
    for an identically zero output, a cut gradient (`backward_zero`), or the change of a stream's start (the stream's
    accumulated change is one solver variable, `Primitive.stream_role`)."""
    primitive = PRIMITIVES[kind]
    ops = [op for op in graph.ops if op.kind == kind]
    live = [([False] * len(op.inputs), None if op.param is None else False) for op in ops]
    if all(primitive.forward_zero(op, z, pz) for op, (z, pz) in zip(ops, live)):
        return False
    if rule == "backward":
        return not all(all(primitive.backward_zero(op, z, pz)[0]) for op, (z, pz) in zip(ops, live))
    return not (rule == "delta" and primitive.stream_role == "start")


def _run_is_slow(kind, run) -> bool:
    """Whether the case's unmutated run is listed slow (`tests.conftest.SLOW`): a mutated one costs at least as much."""
    return is_slow(f"tests/test_conformance.py::test_primitive_case[{kind}-{run[0]}-{run[1]}]")


def _cheapest_run(kind):
    """The case's first run whose own run is not slow, else its first."""
    runs = _runs(_cases()[kind])
    return next((run for run in runs if not _run_is_slow(kind, run)), runs[0])


def _fast_ids():
    """One mutation per case kind: its first observable rule, up, in the cheapest run (a mutant re-derives uncached, so
    some are listed slow in `tests.conftest.SLOW`)."""
    out = []
    for kind, case in sorted(_cases().items()):
        rule = next((r for r in _rules_of(kind, case.graph()) if _observable(kind, r, case.graph())), None)
        if rule is None:
            continue
        out.append(pytest.param(kind, rule, id=_mutation_id(kind, rule, 1)))
    return out


@pytest.mark.parametrize("kind,rule", _fast_ids())
def test_primitive_case_fires_on_a_mutated_own_rule_in_its_cheapest_run(kind, rule):
    """The structural subset of the negative control: see `_assert_mutation_seen`, judged in the cheapest run only."""
    _assert_mutation_seen(kind, rule, 1, _case_runs(kind, [_cheapest_run(kind)]))


@pytest.mark.parametrize("kind", sorted(CERTIFIED_FORWARD))
def test_a_certified_forward_rule_refuses_a_shifted_term(kind):
    """A forward rule with a Lean homogeneity theorem is the identity on its input's scale: a term shifted by n^1/2 is
    refused by the shape check (`primitives.check_forward_homogeneity`); the shipped rule returns its input's scale."""
    graphs = [case.graph() for case in _cases().values()] + [deep_transformer()]
    op = next(op for graph in graphs for op in graph.ops if op.kind == kind)
    from tensor_engine import rules
    scale = Mono.of(width=1)
    assert rules.forward(op, [scale], None, _FixedFactor()) == [scale]
    with pytest.raises(RuntimeError, match="inconsistent with"):
        primitives.check_forward_homogeneity(op, [scale], [scale + Mono.of(width=Fraction(1, 2))])


MLP_KINDS = sorted(WITHOUT_OWN_CASE & {op.kind for op in mlp().ops})


@cache
def _mlp_run():
    return _recorded(lambda: conformance(mlp(), ADAM, "width", **MLP_KWARGS))


@pytest.mark.parametrize("kind,rule,sign", [pytest.param(kind, rule, sign, id=_mutation_id(kind, rule, sign))
                                            for kind in MLP_KINDS for rule in _rules_of(kind, mlp())
                                            for sign in (1, -1)])
def test_a_primitive_without_its_own_case_fires_on_a_mutated_rule_in_the_mlp(kind, rule, sign):
    """The same negative control for the primitives without a case that the MLP's width run (`test_mlp_width`)
    covers."""
    runs = [("width", MLP_SIZES, _mlp_run, lambda: conformance(mlp(), ADAM, "width", **MLP_KWARGS))]
    _assert_mutation_seen(kind, rule, sign, runs)


@pytest.mark.parametrize("detached", [False, True], ids=["frozen", "stop-gradient"])
def test_expected_quantities_follow_gradient_paths(detached):
    g = Graph()
    d_in, width, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), width, "W_in"), "relu", name="h")
    if detached:
        h = g.stop_gradient(h, "h_detached")
    else:
        g.freeze("W_in")
    # A direct loss also trains the trunk in the detached case, while the auxiliary head does not.
    if detached:
        g.loss(g.linear(g.tensors["h"], d_out, "W_main"))
    g.loss(g.linear(h, d_out, "W_out"))
    checks = conformance(g, ADAM, "width", **MLP)
    assert measured(checks) == expected_quantities(g)
    if detached:
        assert ("grad", "h_detached") not in measured(checks)
        assert ("delta", "h_detached") in measured(checks)
    else:
        assert not measured(checks) & {("grad", "h"), ("grad", "W_in"), ("param", "W_in"),
                                       ("delta", "h"), ("delta", "W_in")}


@pytest.mark.parametrize("quantity", ["forward", "grad", "delta", "param"])
def test_unknown_structural_zero_name_raises(quantity):
    with pytest.raises(KeyError, match="unknown"):
        validate._structural_zeros(mlp())(quantity, "unknown")


@pytest.mark.parametrize("tied", [False, True], ids=["untied", "tied"])
def test_frozen_stream_input_pins_typical_layer_limitation(tied):
    g = deep_transformer(tied=tied)
    g.freeze("embed")
    from tensor_engine.onset import onset
    assert onset(g).change["stream"] == 1
    assert ("delta", "stream") in expected_quantities(g)
    with pytest.raises(ValueError, match="delta stream: unexpected zero RMS"):
        conformance(g, ADAM, "width", ratios=(1, 2), base=TRANSFORMER,
                    base_depth={"stream": 2}, batch=1, seq=2, seeds=1)


def test_primitive_case_rejects_a_quantity_missing_at_all_ratios(monkeypatch):
    real = validate.conformance

    def incomplete(*args, **kwargs):
        return [c for c in real(*args, **kwargs) if (c.quantity, c.name) != ("forward", "h0")]

    monkeypatch.setattr(validate, "conformance", incomplete)
    case = validate.ConformanceCase(mlp, MLP_SIZES, kwargs=tuple(MLP.items()))
    with pytest.raises(ValueError, match="missing"):
        case.measure("width", ADAM)


def test_parameter_and_output_gradient_onsets_are_distinct():
    # Same name, different gradients: the zero input makes dW zero, while the output has a live loss gradient.
    g = Graph()
    x = g.input("x", g.dim("in"))
    z = g.linear(x, g.dim("hidden"), "W_zero", zero_init=True)
    g.loss(g.linear(z, g.dim("out"), "W"))
    zero = validate._structural_zeros(g)
    assert zero("param", "W") and not zero("grad", "W")


@pytest.mark.parametrize("ratio", [2, 32])
def test_a_quantity_present_only_at_one_ratio_raises(monkeypatch, ratio):
    real = validate.measure

    def measure(*args, **kwargs):
        d, rules, data, executed = real(*args, **kwargs)
        data[ratio][("forward", "unknown")] = (1.0, 1.0)
        return d, rules, data, executed

    monkeypatch.setattr(validate, "measure", measure)
    with pytest.raises(ValueError, match="not measured at every ratio"):
        conformance(mlp(), ADAM, "width", **MLP)


def _measure_with_edit(edit):
    return validate.measure(mlp(1), ADAM, "width", (1,), {"in": 4, "hidden": 8, "out": 4}, {}, batch=2, seq=2,
                            seeds=1, init_independent_of=("depth",), edit_rules=edit)


def test_measure_refuses_edited_rules_with_dropped_or_extra_keys():
    def drop(rules):
        return {k: v for k, v in rules.items() if k != "W_out"}

    def add(rules):
        return {**rules, "W_extra": rules["W_out"]}

    def drop_in_place(rules):
        del rules["W_out"]
        return rules

    def add_in_place(rules):
        rules["W_extra"] = rules["W_out"]
        return rules

    for edit in (drop, drop_in_place):
        with pytest.raises(ValueError, match=r"dropped \['W_out'\]"):
            _measure_with_edit(edit)
    for edit in (add, add_in_place):
        with pytest.raises(ValueError, match=r"added \['W_extra'\]"):
            _measure_with_edit(edit)
    with pytest.raises(ValueError, match="must return the rules dict, got NoneType"):
        _measure_with_edit(lambda rules: None)


def test_measure_accepts_an_in_place_value_edit_and_runs_the_edited_rule():
    def widen(rules):
        rules["W_in"] = replace(rules["W_in"], init_std=rules["W_in"].init_std + Mono.of(width=Fraction(1, 2)))
        return rules

    _, rules, _, _ = _measure_with_edit(widen)
    assert rules["W_in"].init_std == Mono.of(width=Fraction(1, 2))


def test_seeds_needed_scans_in_bounded_blocks(monkeypatch):
    """A small allowance needs ~2e6 seeds: the scan returns the first count whose margin is within it, the same with
    blocks of 8 counts, never building an array of more than `SCAN_BLOCK` counts; an allowance needing more than 2^53
    seeds is refused at once."""
    lengths = []
    arange = np.arange

    def recorded(*args, **kwargs):
        out = arange(*args, **kwargs)
        lengths.append(out.size)
        return out
    check, level, allowance = _check(0.0), 0.05, 6.5e-5
    monkeypatch.setattr(np, "arange", recorded)
    n = check.seeds_needed(allowance, level)
    assert check.margin(level, n) <= allowance < check.margin(level, n - 1) and n > 10**6
    assert max(lengths) <= validate.SCAN_BLOCK
    monkeypatch.setattr(validate, "SCAN_BLOCK", 8)
    assert check.seeds_needed(allowance, level) == n
    with pytest.raises(ValueError, match="more than 2\\^53 seeds"):
        check.seeds_needed(1e-12, level)


def test_seeds_needed_refuses_an_allowance_whose_bound_overflows():
    """An allowance so small that (z se / allowance)^2 overflows a float is refused as more than 2^53 seeds."""
    with pytest.raises(ValueError, match="more than 2\\^53 seeds"):
        _check(0.0).seeds_needed(1e-300, 0.05)


# ----- first steps read on a draw (`drawn_inputs.Draw`): the delta rule, and the short convolution's laws -----------

DELTA_SIZES = {"heads": 2, "dk": 8, "dv": 8, "hv": 16, "classes": 4}
DELTA_SEQ, DELTA_GROUP = 8, 4           # positions; sequences sharing a between-sequence draw (as the rule's)
# graph keywords, and whether the output gradient carries a coordinate profile
DELTA_CONFIGS = {"gated delta": ({}, False), "channel delta": ({"decay": "channel"}, False),
                 "delta": ({"decay": None}, False),
                 "gated linear": ({"erase": False, "decay": "channel", "beta": False}, False),
                 "linear": ({"erase": False, "decay": None, "beta": False}, False), "self": ({"same": True}, False),
                 "profiled gradient": ({}, True), "normed output": ({"decay": None, "normed": True}, False)}
# the output norm's eps (a region map's, read jointly): a share of the output's mean square that keeps 1 / (m + eps)
# within the draw's certified error; at a negligible eps, m's few effective squares put the gradient in rare rows
DELTA_EPS = 0.3
# a structurally zero ratio (an L2-normalised source's radial gradient share) read to the float32 scan's rounding
DELTA_ROUNDING = 1e-12
DELTA_SHIFT = -2.0                      # the decay gate's input offset: a gate mean the chain carries
DELTA_VALUE_MEAN = 0.3                  # the values' mean along their features (`Stat.along`)


def _delta_graph(erase=True, decay="head", beta=True, same=False, shift=DELTA_SHIFT, normed=False, eps=DELTA_EPS):
    """The delta rule on graph inputs: q, k L2-normalised over dk, v, a sigmoid write strength and a bounded decay gate
    of a shifted input (each map from a source read in the rule's region), read out by a linear map; with ``normed``
    its output RMS-normalised over dv first (a map after it, in its region)."""
    from tensor_engine.graph import DENSE
    g = Graph()
    heads, dk, dv = g.dim("heads"), g.dim("dk"), g.dim("dv")

    def unit(name):
        return g.norm(g.input(f"{name}_source", (heads, dk), encoding=DENSE), name, gain=False, over=(dk,), kind="l2")
    q = unit("q")
    k = q if same else unit("k")
    v = g.input("v", (heads, dv), encoding=DENSE)
    b = g.act(g.input("beta_source", (heads,), encoding=DENSE), "sigmoid", "beta") if beta else None
    a = None
    if decay is not None:
        a = g.input("decay_source", (heads,) if decay == "head" else (heads, dk), encoding=DENSE)
        a = g.act(a if shift is None else g.offset(a, "shift", value=shift), "bounded_decay", "decay")
    o = g.delta_rule(q, k, v, a, b, "o", erase=erase)
    if normed:
        o = g.norm(o, "o_norm", gain=False, over=(dv,), eps=eps)
    g.loss(g.linear(g.reshape(o, (g.dim("hv"),), "merge"), g.dim("classes"), "W_out"))
    return g


def _ar(rho, profile=None):
    """rho^|t - u| over `DELTA_SEQ` positions, scaled to the variance ``profile``."""
    t = np.arange(DELTA_SEQ)
    m = rho ** np.abs(t[:, None] - t[None, :])
    return m if profile is None else m * np.sqrt(np.outer(profile, profile))


def _delta_laws(correlated=True):
    """The sources' fluctuation law (position correlation within, a shared part across) and the values' mean."""
    from tensor_engine.use_kernels import Uses
    if not correlated:
        return Uses(np.eye(DELTA_SEQ), 0.0), 0.0
    return Uses(_ar(0.6), 0.15), DELTA_VALUE_MEAN


def _source_stats(graph, correlated=True):
    """The graph inputs' Stats (`step_constants`' ``input_stats``) at `_delta_laws`."""
    from tensor_engine.along import INDEPENDENT, Along
    from tensor_engine.use_kernels import Uses
    fluctuation, mean = _delta_laws(correlated)
    m2 = mean * mean
    stats_ = {t.name: Stat(1.0, uses=fluctuation, along=INDEPENDENT, row=GAUSSIAN_ROWS)
              for t in graph.tensors.values() if t.producer is None}
    stats_["v"] = Stat(1.0, uses=Uses(m2 + (1 - m2) * fluctuation.within, m2 + (1 - m2) * fluctuation.across),
                       along=Along(mean), row=GAUSSIAN_ROWS)
    return stats_


def _first_step_of(graph, kind, monkeypatch, correlated=True):
    """The first ``kind`` op's `StepRule` and step context from `step_constants`' sweep at `DELTA_SIZES`."""
    from tensor_engine.step_constants import step_constants
    from tensor_engine.torch_model import GraphModel, Shape
    from tensor_engine.torch_optim import DEFAULT_BETAS
    op = next(o for o in graph.ops if o.kind == kind)
    rule = type(of(op)).first_step
    found = []
    monkeypatch.setattr(type(of(op)), "first_step", lambda self, o, xs, y, sc: found.append(
        (rule(self, o, xs, y, sc), sc)) or found[-1][0])
    d = derive_for(graph, ADAM, init_independent_of=("depth",))
    model = GraphModel(graph, d, parameterize(d, ADAM), Shape(DELTA_SIZES, validate._ratios_of({}), {}))
    step_constants(model, ADAM, betas=DEFAULT_BETAS, batch=2, seq_len=DELTA_SEQ,
                   input_stats=_source_stats(graph, correlated))
    monkeypatch.undo()
    return op, *found[0]


def _delta_gradient(profiled=False):
    """The output gradient's law: a variance profile over the positions, AR(0.4) within, a shared part across, a loss
    kernel of independent uses; with ``profiled`` a coordinate profile over the output's features."""
    from tensor_engine.along import INDEPENDENT
    from tensor_engine.use_kernels import Uses
    profile = np.linspace(0.5, 1.5, DELTA_SEQ)
    features = np.linspace(0.2, 1.8, DELTA_SIZES["hv"])
    return Stat(1.0, uses=Uses(_ar(0.4, profile), 0.05 * np.sqrt(np.outer(profile, profile))), positions=DELTA_SEQ,
                loss_kernel=Uses(np.eye(DELTA_SEQ), 0.0), along=INDEPENDENT,
                profile=features / features.mean() if profiled else None)


def _pair_moments(x):
    """(within, across) position second moments of x (groups, group sequences, positions, coordinates)."""
    count = x.shape[0] * x.shape[1] * x.shape[3]
    within = np.einsum("gstc,gsuc->tu", x, x) / count
    summed = x.sum(axis=1)
    across = (np.einsum("gtc,guc->tu", summed, summed) / count - within) / (x.shape[1] - 1)
    return within, across


def _delta_statistics(sc, out, grads):
    """The rule's quantities from drawn arrays (groups, group sequences, positions, heads, features): the region's output
    and, per source, its value and its gradients for the signals, the loss kernel and a shared gradient."""
    def grouped(x):
        return x.reshape(*x.shape[:3], -1)
    ms = float(np.mean(out ** 2))
    within, across = _pair_moments(grouped(out))
    root = np.sqrt(np.outer(np.diag(within), np.diag(within)))
    found = {"out rms": math.sqrt(ms), "out abs": float(np.mean(np.abs(out))),
             "out kurt": float(np.mean(out ** 4)) / ms ** 2, "out within": within / root, "out across": across / root}
    for name, (value, signal, kernel, shared) in grads.items():
        scale = float(np.mean(signal ** 2))
        found[f"{name} ms"] = scale
        found[f"{name} abs"] = float(np.mean(np.abs(signal)))
        found[f"{name} radial"] = float(np.mean(np.sum(signal * value, -1) ** 2) / np.mean(np.sum(value ** 2, -1))
                                        / scale)
        for kind, x in (("", signal), ("kernel ", kernel)):
            w, a = _pair_moments(grouped(x))
            found[f"{name} {kind}within"], found[f"{name} {kind}across"] = w / scale, a / scale
        w, a = _pair_moments(grouped(shared))
        unit = float(np.mean(shared ** 2))
        rho = (w.sum() - np.trace(w)) / (DELTA_SEQ * (DELTA_SEQ - 1)) / unit
        found[f"{name} share"] = sc.pair_correlation(Stat(1.0, rho, rho_across=float(a.mean()) / unit,
                                                          positions=DELTA_SEQ))
    return found


def _delta_rule_statistics(op, rule, sc, g):
    """``rule``'s quantities (`_delta_statistics`' keys) for the gradient ``g`` at its region's output, and its draw's
    lanes."""
    from tensor_engine.step_constants import StepRule
    (draw,) = sc.draws.values()
    region = rule.region
    out = region.forward(len(region.after) - 1, StepRule(None)) if region.after else rule
    found = {"out rms": out.rms, "out abs": out.abs_mean, "out kurt": out.kurt, "out within": out.uses.within,
             "out across": out.uses.across_matrix}
    for (_, source), (_, x) in zip(draw.sources, region.backward(g)):
        name = source.name
        found[f"{name} ms"], found[f"{name} abs"], found[f"{name} share"] = x.rms ** 2, x.abs, x.share
        found[f"{name} radial"] = x.radial
        found[f"{name} within"], found[f"{name} across"] = x.uses.within, x.uses.across_matrix
        found[f"{name} kernel within"] = x.loss_kernel.within
        found[f"{name} kernel across"] = x.loss_kernel.across_matrix
    return found, len(draw.lane_blocks)


def _coloured(u, groups, columns, generator):
    """(groups, `DELTA_GROUP`, positions, columns) Gaussians with the position law ``u`` within a sequence and across
    the sequences of a group (a Cholesky factor of the joint covariance)."""
    across = u.across_matrix
    joint = np.kron(np.eye(DELTA_GROUP), u.within - across) + np.kron(np.ones((DELTA_GROUP, DELTA_GROUP)), across)
    factor = torch.linalg.cholesky(torch.from_numpy(joint + 1e-12 * np.eye(len(joint))))
    z = factor @ torch.randn(len(joint), groups * columns, generator=generator, dtype=torch.float64)
    return z.reshape(DELTA_GROUP, DELTA_SEQ, groups, columns).permute(2, 0, 1, 3)


def _delta_reference(op, g, groups, seed, sc, normed=False):
    """`_delta_statistics` of the executed region on independently drawn sources of the stated laws (`_coloured`), q
    and k L2-normalised, the gates through their executed activations, the output RMS-normalised with ``normed``, and
    gradients at the sources by autograd; v's read over the root of g's profile where it reaches v unmixed."""
    import torch.nn.functional as F
    from tensor_engine.activations import bounded_decay
    from tensor_engine.torch_ops import delta_rule
    generator = torch.Generator().manual_seed(seed)
    fluctuation, mean = _delta_laws()
    heads, dk, dv = DELTA_SIZES["heads"], DELTA_SIZES["dk"], DELTA_SIZES["dv"]
    n = groups * DELTA_GROUP

    def draw(width, m=0.0):
        z = _coloured(fluctuation, groups, heads * width, generator).reshape(n, DELTA_SEQ, heads, width)
        return (m + math.sqrt(1 - m * m) * z).requires_grad_()
    slots = dict(zip(op.attrs["slots"], op.inputs))
    sources = {"q_source": draw(dk)}
    if slots["k"] is not slots["q"]:
        sources["k_source"] = draw(dk)
    sources["v"] = draw(dv, mean)
    if "beta" in slots:
        sources["beta_source"] = draw(1)
    if "decay" in slots:
        sources["decay_source"] = draw(1 if slots["decay"].dims == op.inputs[0].dims[:-1] else dk)
    s = {"q": F.normalize(sources["q_source"], dim=-1), "v": sources["v"]}
    s["k"] = F.normalize(sources["k_source"], dim=-1) if "k_source" in sources else s["q"]
    if "beta" in slots:
        s["beta"] = torch.sigmoid(sources["beta_source"][..., 0])
    if "decay" in slots:
        shifted = sources["decay_source"] + DELTA_SHIFT
        s["decay"] = bounded_decay(shifted[..., 0] if shifted.shape[-1] == 1 else shifted)
    out = delta_rule(s["q"], s["k"], s["v"], s.get("decay"), s.get("beta"), erase=op.attrs["erase"])
    if normed:
        out = F.rms_norm(out, (dv,), eps=DELTA_EPS)
    root = torch.ones(heads * dv, dtype=torch.float64) if g.profile is None else torch.from_numpy(np.sqrt(g.profile))
    drawn = [_coloured(u, groups, heads * dv, generator).reshape(n, DELTA_SEQ, -1) * root
             for u in (g.uses, g.loss_kernel)]
    drawn.append(torch.randn(groups, 1, 1, heads * dv, generator=generator, dtype=torch.float64)
                 .expand(groups, DELTA_GROUP, DELTA_SEQ, heads * dv).reshape(n, DELTA_SEQ, -1) * root)
    grads = [torch.autograd.grad(out, list(sources.values()), gk.reshape(out.shape), retain_graph=True)
             for gk in drawn]

    def grouped(x, name=None):
        x = x.detach()
        if name == "v" and not normed:
            x = x / root.reshape(heads, dv)
        return x.reshape(groups, DELTA_GROUP, DELTA_SEQ, heads, -1).numpy()
    return _delta_statistics(sc, grouped(out), {name: [grouped(x)] + [grouped(kind[i], name) for kind in grads]
                                                for i, (name, x) in enumerate(sources.items())})


def _delta_mismatches(rule, rule_lanes, op, g, sc, normed=False, batches=20):
    """The quantities of ``rule`` beyond their sampling margin from the reference's mean over ``batches`` independent
    batches (`_delta_reference`) of the rule's own draw size (so the batches' spread is the rule's standard error,
    whatever the estimator; the scaled spread was measured to under-read a share's): a scalar by the t quantile, a
    matrix's Frobenius distance by `norm_sds`."""
    from tests.step_constants_cases import norm_sds
    groups = rule_lanes // (DELTA_GROUP * DELTA_SIZES["heads"])
    reference = [_delta_reference(op, g, groups, seed, sc, normed) for seed in range(1, batches + 1)]
    names = [name for name in reference[0] if name in rule]
    failures = []
    for name in names:
        values = np.array([r[name] for r in reference])
        spread = values.std(axis=0, ddof=1)
        se = spread * np.sqrt(1 + 1 / batches)
        error = np.asarray(rule[name]) - values.mean(axis=0)
        if np.ndim(error) == 0:
            beyond = abs(error) > sampling_sds(batches, len(names)) * se + DELTA_ROUNDING
        else:
            beyond = np.linalg.norm(error) > norm_sds(len(names)) * np.linalg.norm(se)
        if beyond:
            failures.append(name)
    return failures


@pytest.mark.parametrize("config", DELTA_CONFIGS)
def test_delta_rule_first_step_conformance(config, monkeypatch):
    """The region's output statistics (RMS, mean absolute value, kurtosis, position correlation within and across
    sequences) and, per source, its gradient's mean square, mean absolute value, radial share, position covariance,
    loss-kernel transport and shared response, against the executed region on independent draws of the stated laws:
    position-correlated sources with a between-sequence part, values with a mean, a shifted decay gate, a gradient with
    a variance profile over the positions (and over its features), an output norm with its eps."""
    keywords, profiled = DELTA_CONFIGS[config]
    op, rule, sc = _first_step_of(_delta_graph(**keywords), "delta_rule", monkeypatch)
    g = _delta_gradient(profiled)
    normed = keywords.get("normed", False)
    assert _delta_mismatches(*_delta_rule_statistics(op, rule, sc, g), op, g, sc, normed) == []
    assert len(rule.region.after) == normed
    (draw,) = sc.draws.values()
    assert draw.chains[0].maps[-1][1].attrs["norm_kind"] == "l2"       # q is the executed L2 norm of its source


@pytest.mark.parametrize("mutant", ["no erasure", "unit gates", "kernel as signals"])
def test_delta_rule_first_step_conformance_fails_on_a_wrong_rule(mutant, monkeypatch):
    """The rule of an op without its erasure, or without its gates (unit gates), or transporting the signals'
    covariance as the loss kernel, against the gated delta rule's executed scan: the check fires."""
    from tensor_engine.drawn_inputs import Draw, Gradient
    g = _delta_gradient()
    op, _, sc = _first_step_of(_delta_graph(), "delta_rule", monkeypatch)
    keywords = {"no erasure": {"erase": False}, "unit gates": {"decay": None, "beta": False}}.get(mutant, {})
    wrong, rule, wrong_sc = _first_step_of(_delta_graph(**keywords), "delta_rule", monkeypatch)
    if mutant == "kernel as signals":
        gradients = Draw.gradients
        monkeypatch.setattr(Draw, "gradients", lambda self, *args, **kw: {
            x: Gradient(d.signal, d.signal, d.shared, d.radial) for x, d in gradients(self, *args, **kw).items()})
    assert _delta_mismatches(*_delta_rule_statistics(wrong, rule, wrong_sc, g), op, g, sc) != []


def test_a_draw_refuses_a_tail_it_cannot_certify(monkeypatch):
    """The output RMS-normalised over its 8 value channels at a negligible eps: m has few effective squares, so its rare
    small rows carry the keys' gradient and the draw's relative standard error exceeds `DRAW_CERTIFIED_SE`: refused."""
    from tensor_engine.errors import FirstStepRefused
    with pytest.raises(FirstStepRefused, match="cannot certify"):
        _first_step_of(_delta_graph(decay=None, normed=True, eps=1e-12), "delta_rule", monkeypatch)


def test_a_draw_reads_its_sources_position_law(monkeypatch):
    """Two source laws differing only in their uses' correlation (rho, rho_across) give two draws, not one cached."""
    from tensor_engine.drawn_inputs import law_key
    op, _, sc = _first_step_of(_delta_graph(), "delta_rule", monkeypatch)
    assert law_key(sc, Stat(1.0, 0.2, positions=DELTA_SEQ)) != law_key(sc, Stat(1.0, 0.7, rho_across=0.3,
                                                                                    positions=DELTA_SEQ))


@pytest.mark.parametrize("config", [c for c in DELTA_CONFIGS if c not in ("self", "profiled gradient", "normed output")])
def test_delta_rule_first_step_rms_is_the_closed_form_on_independent_positions(config, monkeypatch):
    """Inputs independent across positions, unit keys, gates of a zero-mean Gaussian source: `DeltaRule.predict`'s
    init RMS is exact there (its sigma recursion, `DeltaMemory.erasure_predict_sigma`), and the drawn rule's output RMS
    meets it within the draw's standard error."""
    op, rule, sc = _first_step_of(_delta_graph(**DELTA_CONFIGS[config][0], shift=None), "delta_rule", monkeypatch,
                                  correlated=False)
    xs = [(DELTA_SIZES["dk"] ** -0.5, 0.0) if slot in ("q", "k") else (1.0, 0.0) if slot == "v"
          else of(t.producer).predict(t.producer, [(1.0, 0.0)], sc.ctx) for slot, t in zip(op.attrs["slots"], op.inputs)]
    closed, _ = of(op).predict(op, xs, sc.ctx)
    (draw,) = sc.draws.values()
    assert abs(rule.rms ** 2 / closed ** 2 - 1) <= stats.norm.ppf(1 - validate.ERROR_RATE / 2) * draw.se["o"]


def test_shortconv_first_step_laws_match_the_executed_convolution(monkeypatch):
    """The short convolution's declared laws (`ShortConv.first_step`): over a zero-mean input with independent entries
    its output's entries have mean zero and are uncorrelated across channels (`Stat.along` INDEPENDENT), and its input
    gradient's radial share is 1 (independent of the input's direction), against the executed convolution at random
    taps, within the sampling margin; a mutant input with a mean is caught by the mean check."""
    from tensor_engine.along import INDEPENDENT
    from tensor_engine.primitives.shortconv import conformance_graph, short_conv
    graph = conformance_graph()
    sizes = {"in": 16, "d": 32, "kernel": 4, "out": 8}
    op = next(o for o in graph.ops if o.kind == "shortconv")
    rule = type(of(op)).first_step
    found = []
    monkeypatch.setattr(type(of(op)), "first_step",
                        lambda self, o, xs, y, sc: found.append(rule(self, o, xs, y, sc)) or found[-1])
    from tensor_engine.step_constants import step_constants
    from tensor_engine.torch_model import GraphModel, Shape
    from tensor_engine.torch_optim import DEFAULT_BETAS
    d = derive_for(graph, ADAM, init_independent_of=("depth",))
    model = GraphModel(graph, d, parameterize(d, ADAM), Shape(sizes, validate._ratios_of({}), {}))
    step_constants(model, ADAM, betas=DEFAULT_BETAS, batch=2, seq_len=DELTA_SEQ)
    monkeypatch.undo()
    (step,) = found
    assert step.structured and step.along == INDEPENDENT
    assert step.backward(_delta_gradient())[0].radial == 1.0
    generator = torch.Generator().manual_seed(7)

    def measured(mean):
        x = (torch.randn(4096, DELTA_SEQ, sizes["d"], generator=generator, dtype=torch.float64) + mean)
        x.requires_grad_()
        taps = torch.randn(sizes["d"], sizes["kernel"], generator=generator, dtype=torch.float64)
        y = short_conv(x, taps)
        g = torch.randn(y.shape, generator=generator, dtype=torch.float64)
        (dx,) = torch.autograd.grad(y, x, g)
        rms = y.detach().square().mean().sqrt()
        per_row = y.detach().mean(-1) / rms                                   # the mean entry, per row
        pairs = (y.detach()[..., 0] * y.detach()[..., 1]) / rms ** 2          # two channels' correlation
        radial = (dx * x.detach()).sum(-1) ** 2 / x.detach().square().sum(-1) / dx.square().mean()
        return [(float(s.mean()), float(s.std() / math.sqrt(s.numel()))) for s in (per_row, pairs, radial - 1)]
    k = sampling_sds(4096, 3)
    assert all(abs(m) <= k * se for m, se in measured(0.0))
    mean, se = measured(1.0)[0]
    assert abs(mean) > k * se
