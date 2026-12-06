"""Conformance: the engine's exponents against measured scaling of the real computation (`validate.py`).

Every tensor's forward / loss-gradient / parameter-gradient / per-step-change slope is measured in
torch at several sizes and compared with the engine (`validate.off`: a stated finite-size allowance plus k standard
errors). Exponents the derivation marks as bounds are checked one-sided (`bounds`); known deviations it does not mark
are listed one-sided with the reason (`validate.Deviation`) and must be seen; anything else fails, so a wrong rule, a
missing sum, or drift between the rules and the executor shows up here.
"""
import contextlib
import copy
import dataclasses
import inspect
import math
import re
from contextlib import contextmanager
from dataclasses import replace
from fractions import Fraction
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from scipy import stats
from torch import nn

from tensor_engine import ADAMUON, DUAL, NORMUON, Graph, Mono, derive, parameterize
from tensor_engine.objectives import CROSS_ENTROPY, Objective
from tensor_engine.exponents import ONE, mono_max
from tensor_engine import exchange, measurable, solve, validate
from tensor_engine.calculus import (ADAM, MUON, SGD, Assignment, Chain, Manifold, Orthogonal, Stiefel,
                                    executed_transforms)
from tensor_engine.param_geometry import is_matrix, is_vector
from tensor_engine.bounds import LOWER, UPPER, Bound, bounds, rank_one_lifts
from tensor_engine import primitives
from tensor_engine.primitives import PRIMITIVES, forward_homogeneity_certificates, of
from tensor_engine.primitives.act import nonpositive_claims, range_claims
from tensor_engine.primitives.depth_read import ATTNRES_KWARGS, ATTNRES_SIZES, HEAD_CHANGE, attnres_graph
from tensor_engine.validate import (SMALL_SIZES, UPPER_ONLY_EPS, Check, Deviation, Executed, _classes, _inputs, _ratios,
                                    compare, conformance, engine_slope, expect, expected_quantities, fired, gate,
                                    held_reading, mean_loss, measure, measure_first_step, measured, off,
                                    powered_seeds, stale)
from tensor_engine.frontend import trace
from tensor_engine.onset import orders
from tensor_engine.errors import DerivationError, UnsupportedMeasurementError
from tensor_engine.graph import Count
from tensor_engine.norm_ball import NormBall
from tensor_engine.assumptions import (FIRST_STEP_ALIGNMENT, GROWN_MAP_ATTAINMENT, UNIFORM_IDS, GradientScale,
                                       bounded_input_range, nonpositive_input, positive_input_floor, subgaussian_input)
from tensor_engine.solve import evaluate, evaluate_resolved

from tensor_engine.model_zoo.models import attention_block, deep_transformer, hourglass, mlp, prenorm_attention_block
from tensor_engine.rules import Assumptions, coherent_average_names
from tensor_engine.solve import derive_for, unattained_reasons
from tests import bands
from tests.cached import cache, copied
from tests.diagnosed import DiagnosedMiss, expect_departure
from tests.conftest import is_slow
from tests.known_misses import listed
from tests.rank_counts import damped_crossed, first_step_crossed, first_step_unverified
from tests.slope_null import LEVEL, POWER, SETS, Mean, expected_miss, log_slope, misses, planned

from experiments.models import kimi
from experiments.precision_emulation import recursive_sum
from experiments.release.coord import fit_passes, law_fit, row_law, slope_check
from experiments.reporting import slope
from tensor_engine.claims import SPENT_LEVEL
from tensor_engine.formats import FP16
from tensor_engine.geometry import BLOCK_UNIT_RMS, DEEPSEEK_V41
from tensor_engine.newton_schulz import orthogonalise
from tensor_engine.parameterization import UnitInit
from tensor_engine.precision.accumulation import accumulation_errors
from tensor_engine.primitives.route import moe_block
from tensor_engine.provenance import correlated_operands
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.update_norms import UnitRMS
from tests import slope_checks
from tests.derivation_grid import GRAPHS as DERIVATION_GRAPHS
from tests.lipschitz_harness import OpCheck
from tests.references import KIMI_K2_MLA_QK_CLIP
from tests.step_constants_cases import hashed_seeds, predict, sampling_sds
from tests.test_lineage import _coherent, _correlated, _mla
from tests.test_lipschitz import TOL as LIPSCHITZ_TOL, made, survey
from tests.test_recurrence import _kda_graph
from tests.tp_models import attention_graph, unit

TRANSFORMER = {"vocab": 512, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 86}
# finite-size allowances (`validate.off`): how far a slope at these sizes may sit from its asymptotic exponent
MLP_SIZES = 0.15            # hidden widths 64-1024, fixed in / out: a one-hidden map's subleading 1/sqrt(n) terms
TRANSFORMER_SIZES = 0.3     # d_model 32-256, two heads: a pre-norm block's subleading terms (norms, softmax rows)
DEPTH_SIZES = 0.25          # 2-16 blocks: a residual stream's slopes over few blocks
# Growing channels read out linearly: the outputs' sum, a unit loss gradient per entry (a cross-entropy over them is
# classes^-1/2 per entry, `assumptions.UNIT_LOSS_GRADIENT`)
READOUT = Objective("value", "sum", "mean", "mean")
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
MLP_SEEDS = powered_seeds(29)       # 29 needed at 14 seeds (a relative Adafactor's damped W_in, of degree 2)
TRANSFORMER_SEEDS = powered_seeds(18)    # 18 needed at 16 seeds (the damped q / k norm gains under the uniform law)
DEPTH_SEEDS = powered_seeds(13)     # 13 needed at 12 seeds (the damped q norm gain)
CONVOLUTION_SEEDS, L2_SEEDS, ATTENTION_SEEDS = 16, 3, 8
GRAPH_SEEDS = powered_seeds(50)     # 47 needed at 24 seeds (the weakest node-map check), rounded up to 50
GATE_SEEDS, GRAPH_ATTENTION_SEEDS = 24, validate.powered_seeds(490)     # 487 needed at 163 (GAT's `att`), rounded up
# the transformer width run's known misses (tests/known_misses.py), open below their exponent
HEAD = tuple(Deviation(quantity, name, UPPER, HEAD_CHANGE) for quantity, name in listed("transformer width head"))


class _FixedFactor:
    def __init__(self, graph=None):
        # the graph's derived assumptions (its init coherence) where a rule reads them
        self.assumptions = None if graph is None else solve.resolve_assumptions(graph, Assumptions())

    def factor(self, op):
        return op.factor


RATIOS = {"seq": 1.0}
ROOT = Path(__file__).resolve().parents[1]
# on-change keys (`tests/conftest.py`): the execution path every measurement goes through; a primitive's own case adds
# its rule (`_keyed`)
EXECUTION = ("tensor_engine/validate.py", "tensor_engine/measurable.py", "tensor_engine/torch_ops.py",
             "tensor_engine/torch_bridge.py", "tensor_engine/torch_optim.py", "tensor_engine/calculus.py",
             "tests/known_misses.py", "tests/slope_null.py")
pytestmark = pytest.mark.on_change(*EXECUTION)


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
    other_graph, other, _ = _reduction("sum" if operation == "mean" else "mean")
    forward = _seq_exponent(rules.forward(op, [Mono()], None, _FixedFactor(graph)))
    competing = _seq_exponent(rules.forward(other, [Mono()], None, _FixedFactor(other_graph)))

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

    graph, op, primitive = _reduction(operation)
    coherent = _seq_exponent(rules.delta(op, [Mono()], [Mono()], None, _FixedFactor(graph)))
    clt = _seq_exponent(rules.forward(op, [Mono()], None, _FixedFactor(graph)))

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
    """Whether a trained parameter's rank-one gain differs from its resolved gain, derived at
    `MLP_KWARGS`' counts (`validate.at_measurement`)."""
    measured_graph = validate.at_measurement(graph, MLP_KWARGS["base"], {}, batch=MLP_KWARGS["batch"],
                                             seq=MLP_KWARGS["seq"])
    d = derive_for(measured_graph, opt, init_independent_of=("depth",))
    return bool(rank_one_lifts(d, "width", opt))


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
    assert measured(checks) == expected_quantities(graph, first_step=True)
    assert off(checks, MLP_SIZES) == []
    # one use, no history: a rule with a rank-one lift (AdaMuon's: Sign(M) is exactly rank one, above the flat rule,
    # `update_norms.SIGN_RANK_ONE_STEP`) bounds the changes it reaches from below where the lift grows; exactly those
    # are seen. The upper bounds are the unattained readings' (the relu's change, `act_lipschitz`'s upper_only row)
    lifted = {(c.quantity, c.name) for c in checks if c.bound is not None and c.bound.side == LOWER}
    assert bool(lifted) == _lifts(graph, opt)
    assert _seen_above(checks, MLP_SIZES) == lifted


def test_a_one_use_weight_holds_its_init_clt_reading_without_vanishing_z_dot():
    """Every weight of the mlp is used once and nothing upstream reads it (`measurable.independent_of_weight`), so the
    derivation does not state vanishing Z-dot; the CLT reading of W x at init it rests on instead holds as measured on
    GraphModel across widths."""
    from tensor_engine.assumptions import VANISHING_Z_DOT
    graph = mlp()
    assert VANISHING_Z_DOT not in derive_for(graph, SGD).stated
    checks = [c for c in conformance(graph, SGD, "width", **MLP_KWARGS) if c.quantity == "forward"
              and graph.tensors[c.name].producer is not None and graph.tensors[c.name].producer.kind == "linear"]
    assert checks and off(checks, MLP_SIZES) == []


GAIN_SEEDS = 40     # the slope's seed spread (sd ~0.3 per seed at 4 seeds) brings its t-margin to the size of MLP_SIZES


def _gain_slope(tied: bool) -> tuple[float, float]:
    """The measured width slope of Wf's init RMS over its input's in `models.tied_roundtrip` and its t-margin (two
    tests per caller, the two slopes' standard errors combined): 0 where W is independent of its input (the CLT
    reading at W's fan-in scale), positive where the input is built from W's own entries."""
    from tensor_engine.model_zoo.models import tied_roundtrip
    checks = {c.name: c for c in conformance(tied_roundtrip(tied), ADAM, "width", ratios=(2, 8, 32),
                                             base={"in": 8, "hidden": 32, "code": 8}, batch=1, seq=1, seeds=GAIN_SEEDS)
              if c.quantity == "forward"}
    wf, base = checks["Wf"], checks["a_detached"]
    return wf.measured - base.measured, bands.t(GAIN_SEEDS - 1, tests=2) * math.hypot(wf.se, base.se)


def test_a_weight_reading_its_own_transpose_is_stated_and_breaks_the_clt_reading():
    """Negative control for `measurable.independent_of_weight`: Wf reads W^T c (another use of W upstream), so its
    Z-dot coefficient is nonzero; measured on GraphModel, W amplifies that input by about n^1/2 more than an independent
    input of the same shape (the untied control, whose W is the same draw), and the derivation states vanishing Z-dot."""
    from tensor_engine.assumptions import VANISHING_Z_DOT
    from tensor_engine.model_zoo.models import tied_roundtrip
    assert VANISHING_Z_DOT in derive_for(tied_roundtrip(True), ADAM).stated
    assert VANISHING_Z_DOT not in derive_for(tied_roundtrip(False), ADAM).stated
    (tied, tied_margin), (untied, untied_margin) = _gain_slope(True), _gain_slope(False)
    assert abs(untied) < MLP_SIZES + untied_margin, (untied, untied_margin)
    assert tied - untied > 0.5 - MLP_SIZES - math.hypot(tied_margin, untied_margin), (tied, untied)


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
    g.loss(g.add(g.linear(g.norm(out, "ln_f", gain=False), vocab, "unembed"), g.linear(b, vocab, "U2"), "logits"),
           CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("crossed", [False, True], ids=["one_stream", "crossed_streams"])
def test_a_stream_start_carries_its_blocks_writes_of_the_weight(crossed):
    """Negative control for `measurable.independent_of_weight` through streams: B reads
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
                                           base_depth={"s": 4, "s1": 4}, batch=2, seq=4, seeds=MLP_SEEDS)
                    if (c.quantity, c.name) == ("forward", "B"))
        facts = measurable.analyse(d.graph)
        stated = VANISHING_Z_DOT in measurable.stated(b, facts) and VANISHING_Z_DOT in d.stated
        return stated, bool(measurable.decided(b, facts)), check
    start, update, control = b_forward("start"), b_forward("update"), b_forward("input")
    assert start[:2] == update[:2] == (True, False) and control[:2] == (False, True)
    assert start[2].engine == update[2].engine and all(c.measured < c.engine + MLP_SIZES for c in (start[2], update[2]))
    assert crossed or start[2].measured == update[2].measured
    assert control[2].failure(MLP_SIZES, 1 - LEVEL) is None, control[2]       # the allowance plus the seeds' t-margin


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
    """A rank "auto" is read at the measurement's own counts (`validate.at_measurement`): fixed batch x positions above
    the hidden fan at the base are the rank in the limit, which holds only from where the fan meets them
    (`Derivation.crossed_along`); a row measured across that has no derived exponent over the range and is reported
    undetermined, not compared."""
    g = Graph()
    hidden = g.dim("hidden", width=1)
    h = g.act(g.linear(g.input("x", g.dim("in"), encoding="dense"), hidden, "W_in"), "relu", "h0")
    g.loss(g.linear(g.act(g.linear(h, hidden, "W_h"), "relu", "h1"), g.dim("out"), "W_out"), CROSS_ENTROPY)
    base, ratios = {"in": 32, "hidden": 32, "out": 32}, (1, 2, 4)
    muon = _reading(MUON)
    measured_graph = validate.at_measurement(g, base, {}, batch=64, seq=1)
    crossed = derive_for(measured_graph, muon).crossed_along("width", ratios, step=1)     # conformance measures step 1
    assert crossed
    _assert_crossed_undetermined(conformance(g, muon, "width", ratios=ratios, base=base, batch=64, seq=1, seeds=1),
                                 crossed, g)


def test_a_row_measured_past_a_fixed_fan_out_crossover_is_undetermined():
    """A fixed fan-out above the growing fan-in at the base: the read rank is the fixed fan-out (the limit's), holding
    from where the fan-in meets it at 128 / 32 = 4x ("above"); a measurement across it is reported undetermined, not
    compared."""
    g = Graph()
    hidden = g.dim("hidden", width=1)
    h = g.act(g.linear(g.input("x", g.dim("in"), encoding="dense"), hidden, "W_in"), "relu", "h0")
    g.loss(g.linear(g.act(g.linear(h, hidden, "W_h"), "relu", "h1"), g.dim("out"), "W_out"), CROSS_ENTROPY)
    base, ratios = {"in": 32, "hidden": 32, "out": 128}, (1, 2, 4, 8)
    muon = _reading(MUON)
    crossed = derive_for(validate.at_measurement(g, base, {}, batch=256, seq=1), muon).crossed_along("width", ratios,
                                                                                                     step=1)
    assert any(c.holds == "above" and min(ratios) < c.crossover < max(ratios) for found in crossed.values()
               for c in found)
    _assert_crossed_undetermined(conformance(g, muon, "width", ratios=ratios, base=base, batch=256, seq=1, seeds=1),
                                 crossed, g)


def test_a_later_step_is_bounded_by_the_lifted_crossover_only():
    """16 uses per step below the hidden fan (64) read R; past step one the momentum lifts it above the fan, adding an
    "above" crossover along width (`calculus.LAG_LIFT`). A measurement of step 2 is undetermined on the rows resting on
    it; the same rows at step 1 cross nothing and are compared."""
    g = Graph()
    hidden = g.dim("hidden", width=1)
    h = g.act(g.linear(g.input("x", g.dim("in"), encoding="dense"), hidden, "W_in"), "relu", "h0")
    g.loss(g.linear(g.act(g.linear(h, hidden, "W_h"), "relu", "h1"), g.dim("out"), "W_out"), CROSS_ENTROPY)
    base, ratios = {"in": 64, "hidden": 64, "out": 64}, (1, 2, 4)
    muon = _reading(MUON)
    d = derive_for(validate.at_measurement(g, base, {}, batch=16, seq=1), muon)
    later = d.crossed_along("width", ratios, step=2)
    assert later and all(c.regime == "past step one" for found in later.values() for c in found)
    assert not set(later) & set(d.crossed_along("width", ratios, step=1))
    _assert_crossed_undetermined(conformance(g, muon, "width", ratios=ratios, base=base, batch=16, seq=1, seeds=1,
                                             step=2), later, g, first_step=False)


def _assert_crossed_undetermined(checks, crossed, graph, *, first_step=True):
    """Each crossed row is reported undetermined with its crossovers (and never passes), a parameter's own change with
    its use's, its first displacement only with its own first step's crossover, each with its kind (`Unresolved`:
    coverage lost); every other row is still checked
    against its derived exponent."""
    assert measured(checks) == expected_quantities(graph, first_step=first_step)
    crossed = {**crossed, **{("own", op.param.name): crossed["delta", op.output.name] for op in graph.ops
                             if op.param is not None and ("delta", op.output.name) in crossed}}
    for c in checks:
        if c.quantity == "update" and c.undetermined is not None:
            assert ("own", c.name) in crossed and "its first step's crossover: " in c.undetermined
            assert "rank reading" in c.undetermined and validate.Unresolved.FIRST_STEP_CROSSOVER in c.unresolved
        elif (c.quantity, c.name) in crossed:
            assert c.undetermined is not None and math.isnan(c.engine) and math.isnan(c.error)
            assert validate.Unresolved.CROSSOVER in c.unresolved, c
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
    g.loss(g.linear(merged, g.dim("out"), "W_o"), CROSS_ENTROPY)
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
    g.loss(g.linear(h, g.dim("out"), "W_out"), CROSS_ENTROPY)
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
        if op.param is None or not of(op).applies_matrix(op) or len(op.inputs) != 1:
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
    with pytest.raises(DerivationError, match=re.escape("W_mix: rank 'auto': unknown base uses per step")):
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
    transform's step size). A tangent class's first displacement is undetermined (that premise is not derived at a
    first step); every other row is read. The seeds are the pilot's power rule's (`Check.seeds_needed`), confirmed on
    fresh seeds."""
    kwargs = {**MLP_KWARGS, "seeds": powered_seeds(9)}      # 9 needed by the rows but the first-step ones
    pilot = conformance(mlp(), opt, "width", **kwargs)
    level = validate.ERROR_RATE / validate.n_tests(pilot)
    needed = max(c.seeds_needed(MLP_SIZES, level) or 0 for c in pilot if c.undetermined is None)
    checks = (conformance(mlp(), opt, "width", **{**kwargs, "seeds": powered_seeds(needed),
                                                  "seed_offset": kwargs["seeds"]}) if needed else pilot)
    assert measured(checks) == expected_quantities(mlp(), first_step=True)
    d = derive_for(mlp(), opt)
    tangent = {n for n, r in d.params.items() if (m := opt.manifold_for(r.param, r.geometry)) is not None
               and m.step == "tangent"}
    open_rows = {(c.quantity, c.name) for c in checks if c.undetermined is not None}
    assert open_rows == {("update", n) for n in tangent}
    assert off([c for c in checks if c.undetermined is None], MLP_SIZES) == []


def one_sided_damped(checks) -> set[tuple[str, str]]:
    """The damped rows a run leaves undetermined, checked to be exactly those whose eps is sized on a gradient the
    run's own `param` row bounds above only (`validate._checks`)."""
    eps = {c.name for c in checks if c.quantity == "damped"}
    upper = {c.name for c in checks if c.quantity == "param" and c.bound is not None and c.bound.side == UPPER}
    damped = {("damped", c.name) for c in checks if c.quantity == "damped" and c.undetermined is not None}
    assert damped == {("damped", name) for name in upper & eps}, damped
    return damped


@pytest.mark.parametrize("activation", ["sin", "relu6", "hardsigmoid", "hardswish", "abs", "leaky_relu"])
def test_mlp_width_activation(activation):
    """Frontend-relevant activations (bounded-input ones, and abs, homogeneous) are numerically measured like relu;
    a damped row whose gradient is one-sided (an act without a backward lower bound) is undetermined."""
    checks = conformance(mlp(act=activation), ADAM, "width", **MLP_KWARGS)
    assert measured(checks) == expected_quantities(mlp(act=activation), first_step=True)
    damped = one_sided_damped(checks)
    assert off([c for c in checks if (c.quantity, c.name) not in damped], MLP_SIZES) == []


@pytest.mark.parametrize("slope", [0.3, 0.7])
def test_mlp_width_leaky_relu(slope):
    """leaky_relu at negative slopes s (one registry family: positively homogeneous for s >= 0) is measured like
    relu."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.input("x", d_in)
    for i in range(2):
        h = g.act(g.bias(g.linear(h, n, f"W{i}"), f"b{i}"), "leaky_relu", f"h{i}", negative_slope=slope)
    g.loss(g.bias(g.linear(h, d_out, "W_out"), "b_out"), CROSS_ENTROPY)
    checks = conformance(g, ADAM, "width", **MLP_KWARGS)
    assert measured(checks) == expected_quantities(g, first_step=True)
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
    g.loss(g.bias(g.linear(h, d_out, "W_out"), "b_out"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("opt", [ADAM, SGD], ids=lambda o: o.name)
def test_mlp_width_sqrt_on_a_floored_input(opt):
    """sqrt of an input the graph floors at a positive constant (stated at each sqrt, derived from the graph) is
    measured as derived (forward 0, change dx, gradient g); unfloored, it is refused."""
    claims = range_claims("sqrt")
    assert {s for s in derive(_floored_sqrt()).stated if s.name.startswith("positive input floor")} == {
        positive_input_floor(f"s{i}", "sqrt", claims) for i in range(2)}
    checks = conformance(_floored_sqrt(), opt, "width", **MLP_KWARGS)
    assert measured(checks) == expected_quantities(_floored_sqrt(), first_step=True)
    damped = one_sided_damped(checks)
    assert off([c for c in checks if (c.quantity, c.name) not in damped], MLP_SIZES) == []
    with pytest.raises(DerivationError, match="no positive floor for its input"):
        mlp(act="sqrt")


def _ranged_exp(depth: int = 2) -> Graph:
    """An MLP whose hidden layers are exp(tanh(.)): exp's input lies in [-1, 1] (`assumptions.bounded_input_range`)."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.input("x", d_in)
    for i in range(depth):
        h = g.bias(g.linear(h, n, f"W{i}"), f"b{i}")
        h = g.act(g.act(h, "tanh", name=f"t{i}"), "exp", name=f"e{i}")
    g.loss(g.bias(g.linear(h, d_out, "W_out"), "b_out"), CROSS_ENTROPY)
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
    assert measured(checks) == expected_quantities(_ranged_exp(), first_step=True)
    assert off(checks, MLP_SIZES) == []


def _nonpositive_exp(depth: int = 2) -> Graph:
    """An MLP whose hidden layers are exp(-softplus(.)): exp's input is nonpositive at every step, unbounded below
    (`assumptions.nonpositive_input`)."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.input("x", d_in)
    for i in range(depth):
        soft = g.act(g.bias(g.linear(h, n, f"W{i}"), f"b{i}"), "softplus", name=f"s{i}")
        h = g.act(g.scale(soft, Mono(), f"n{i}", base_factor=-1.0), "exp", name=f"e{i}")
    g.loss(g.bias(g.linear(h, d_out, "W_out"), "b_out"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("opt", [ADAM, SGD], ids=lambda o: o.name)
def test_mlp_width_exp_of_a_nonpositive_input(opt):
    """exp of a negated softplus reads its claims on (-inf, 0] (`assumptions.nonpositive_input`, stated at each exp in
    place of a range or sub-Gaussian premise, with no data premise) and is measured as derived (forward 0, change dx,
    gradient g, exp's attained). Under Adam the eps of each parameter below a softplus is sized on a gradient softplus'
    backward only bounds above (`act_softplus_backward`), so those damped rows are undetermined, under that name."""
    graph = _nonpositive_exp()
    premises = {s for s in derive(graph).stated
                if s.name.startswith(("nonpositive input", "bounded input range", "sub-Gaussian input", "bounded data"))}
    assert premises == {nonpositive_input(f"e{i}", "exp", nonpositive_claims("exp")) for i in range(2)}
    checks = conformance(graph, opt, "width", **MLP_KWARGS)
    assert measured(checks) == expected_quantities(graph, first_step=True)
    undetermined = {(c.quantity, c.name): c.undetermined for c in checks if c.undetermined is not None}
    d = derive_for(graph, opt)
    below = {name for name in graph.params if unattained_reasons(d, name) == ("act_softplus_backward",)}
    assert below == {name for i in range(2) for name in (f"W{i}", f"b{i}")}
    assert set(undetermined) == {("damped", name) for name in below if opt is ADAM}, undetermined
    assert all(why.endswith("rests on the unattained `act_softplus_backward`") for why in undetermined.values())
    assert off([c for c in checks if c.undetermined is None], MLP_SIZES) == []


def test_mlp_width_exp_of_a_sub_gaussian_input():
    """exp of a lookup of a one-hot input (each entry one Gaussian init weight, of variance v = 1) holds in expectation
    only (`assumptions.subgaussian_input`, stated at the exp, no data premise: the input is one-hot); at v = 1 the
    widths are past its crossover e^(2v), and it is measured as derived."""
    graph = mlp(depth=1, act="exp")
    assert _exp_premises(graph) == {subgaussian_input("h0", "exp", range_claims("exp"))}
    assert not [s for s in derive(graph).stated if s.name.startswith("bounded data")]
    checks = conformance(graph, ADAM, "width", **{**MLP_KWARGS, "seeds": powered_seeds(35)})    # 35 needed
    assert measured(checks) == expected_quantities(graph, first_step=True)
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
    g.loss(g.linear(g.scale(h, Mono(), "shrunk", base_factor=math.exp(-9.0)), d_out, "W_out"), CROSS_ENTROPY)
    assert _exp_premises(g) == {subgaussian_input("h0", "exp", range_claims("exp"))}
    checks = conformance(g, ADAM, "width", **{**MLP_KWARGS, "seeds": 50})
    if factor == 1.0:
        assert off(checks, MLP_SIZES) == []
    else:
        assert _fired(checks, MLP_SIZES, "forward h0")


def test_exp_of_an_exp_is_refused():
    """The second exp of an exp MLP reads W exp(W' x): given exp(W' x) a Gaussian of variance ~ |exp(W' x)|^2 / n,
    unconditionally a Gaussian mixture of lognormal variance (E e^(2y) infinite), which no rule reads."""
    with pytest.raises(DerivationError, match="h1: exp is Lipschitz and bounded only on a bounded input range"):
        mlp(act="exp")


SLOW_LAWS = [pytest.param("gaussian"), pytest.param("uniform", marks=pytest.mark.slow),
             pytest.param("orthogonal", marks=pytest.mark.slow)]


@dataclasses.dataclass(frozen=True)
class LrMiss:
    """A diagnosed first-step miss the lr-conformance lead owns, on its ``rows`` ((quantity, name)) alone."""
    rows: frozenset
    diagnosis: str


def lr_miss(diagnosis: str, *rows: tuple[str, str]) -> LrMiss:
    return LrMiss(frozenset(rows), f"lr-conformance lead; docs/todo.md 'lr detection': {diagnosis}")


def gate_rows(checks, allowance: float, miss: LrMiss | None = None) -> None:
    """`gate` at one level over every check, a hard failure on any row but ``miss``'s; ``miss``'s rows each detected
    (failing, not only underpowered) are a strict expected failure (`expected_miss`); any of them conforming fails
    (XPASS), any only underpowered or undetermined fails, so labelled."""
    level = validate.ERROR_RATE / max(validate.n_tests(checks), 1)
    failed, underpowered, undetermined = {}, {}, {}
    for c in checks:
        failing, weak = gate([c], allowance, level)
        failed.setdefault((c.quantity, c.name), []).extend(failing)
        (undetermined if c.undetermined is not None else underpowered).setdefault((c.quantity, c.name), []).extend(weak)
    unresolved = {key: underpowered.get(key, []) + undetermined.get(key, []) for key in failed}
    rows = frozenset() if miss is None else miss.rows
    assert {key: found + unresolved[key] for key, found in failed.items()
            if key not in rows and (found or unresolved[key])} == {}
    if miss is not None:
        if conforming := sorted(key for key in rows if not failed.get(key) and not unresolved.get(key)):
            pytest.fail(f"XPASS(strict): {conforming} conform: {miss.diagnosis}")
        assert not (weak := sorted(key for key in rows if not failed.get(key) and underpowered.get(key))), \
            f"underpowered, the diagnosed miss not detected: {weak}"
        assert not (open_rows := sorted(key for key in rows if not failed.get(key))), \
            f"undetermined, the diagnosed miss not detected: {open_rows}"
        expected_miss([m for key in sorted(rows) for m in failed[key]], miss.diagnosis)


def test_a_diagnosed_miss_excuses_its_rows_alone():
    """`gate_rows`: a diagnosed row missing xfails; a miss on any other row is a hard failure beside it; a diagnosed row
    conforming fails as XPASS, one only underpowered or undetermined fails, so labelled."""
    miss = lr_miss("planted", ("own", "W"))
    hit, wrong, ok = (Check("own", "W", 0.0, 1.0, 0.01, 4), Check("forward", "h", 0.0, 1.0, 0.01, 4),
                      Check("forward", "h", 0.0, 0.0, 0.01, 4))
    with pytest.raises(pytest.xfail.Exception, match="planted"):
        gate_rows([hit, ok], validate.SMALL_SIZES, miss)
    with pytest.raises(AssertionError, match="forward"):
        gate_rows([hit, wrong], validate.SMALL_SIZES, miss)
    with pytest.raises(pytest.fail.Exception, match=r"XPASS\(strict\): \[\('own', 'W'\)\]"):
        gate_rows([replace(hit, measured=0.0), ok], validate.SMALL_SIZES, miss)
    with pytest.raises(AssertionError, match="underpowered, the diagnosed miss not detected"):
        gate_rows([replace(hit, measured=0.0, se=1.0), ok], validate.SMALL_SIZES, miss)
    with pytest.raises(AssertionError, match="undetermined, the diagnosed miss not detected"):
        gate_rows([replace(hit, engine=math.nan, undetermined="crossed"), ok], validate.SMALL_SIZES, miss)


WIDTH_OPTIMIZERS = {o.name: o for o in (ADAM, *map(_reading, (MUON, DUAL, NORMUON, ADAMUON)))}


@cache
def _transformer_width(opt, init_law):
    """One width run of the transformer (the head's deviation attached), shared by the gate and the seen tests."""
    checks = conformance(deep_transformer(modern=True), WIDTH_OPTIMIZERS[opt], "width", ratios=(1, 2, 4, 8),
                         base=TRANSFORMER, base_depth={"stream": 2}, batch=1, seq=4, seeds=TRANSFORMER_SEEDS,
                         gradient_scale="init", init_law=init_law)
    assert measured(checks) == expected_quantities(deep_transformer(modern=True), first_step=True)
    return tuple(expect(checks, HEAD, "width"))


# the diagnosed first-step misses of `test_transformer_width`, by (optimizer, init law): under the uniform law W_down's
# own row detects the same miss (-0.35 se 0.013, as when #476 listed these); under the others it stays in the allowance
WIDTH_MISSES = {("adamuon", law): lr_miss("own rows -0.31 .. -0.66 vs 0: the polar of Sign(M), k=4 sign terms, is "
                                          "unaligned below R_K(k), its gain ∝ n^-1/2 (SIGN_TERM_COUNT)",
                                          *(("own", name) for name in ("W_q", "W_k", "W_v", "W_o", "W_gate", "W_up",
                                                                       *("W_down",) * (law == "uniform"))))
                for law in ("gaussian", "uniform", "orthogonal")}


@pytest.mark.parametrize("opt,init_law", [
    pytest.param(opt, *law.values, marks=law.marks) for opt in WIDTH_OPTIMIZERS for law in SLOW_LAWS])
def test_transformer_width(opt, init_law):
    """Every row passes but those the derivation leaves undetermined over these widths: AdaMuon's eps, sized on its
    step's entry, which a read fixed term count fixes only past an undetermined width (`SIGN_TERM_COUNT`, at 4 uses),
    and the full-rank entry of the unembedding only past width = vocab (`FULL_RANK_GRADIENT`'s fans meeting)."""
    checks = _transformer_width(opt, init_law)
    undetermined = [c for c in checks if c.undetermined is not None]
    assert all(c.quantity == "damped" and ("sign_term_count" in c.undetermined or "full_rank_gradient"
                                           in c.undetermined) for c in undetermined)
    assert bool(undetermined) == (opt == "adamuon")
    gate_rows([c for c in checks if c.undetermined is None], TRANSFORMER_SIZES, WIDTH_MISSES.get((opt, init_law)))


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
    margin = replace(check, bound=None).margin(validate.ERROR_RATE / 2)     # the bend is two-sided, its bound not
    assert abs(check.measured - expected) < margin, (check, expected, margin)
    assert abs(check.measured - float(check.engine)) > margin, (check, margin)


@pytest.mark.parametrize("init_law", SLOW_LAWS)
def test_transformer_depth(init_law):
    checks = conformance(deep_transformer(modern=True), ADAM, "depth", ratios=(1, 2, 4, 8), base=TRANSFORMER,
                         base_depth={"stream": 2}, batch=2, seq=8, seeds=DEPTH_SEEDS, init_law=init_law)
    graph = deep_transformer(modern=True)
    assert measured(checks) == expected_quantities(graph, first_step=True)
    # a stream's change is its blocks' updates summed aligned over depth: an upper bound (`bounds`) the measurement
    # falls below, as the blocks' changes add incoherently at init (docs/findings.md, depth coherence); the other
    # bounds are the unattained readings' (`attainment.Unattained`), upper too
    updates = {("delta", op.output.name) for op in graph.ops if of(op).stream_role == "update"}
    assert {(c.quantity, c.name) for c in checks if c.bound and c.bound.stated is GROWN_MAP_ATTAINMENT} == updates
    assert all(c.bound.side == UPPER for c in checks if c.bound)
    damped = one_sided_damped(checks)
    assert off([c for c in checks if (c.quantity, c.name) not in damped], DEPTH_SIZES) == []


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
    traced = trace(Convolution, example, None, {"x": ("BCT", "BCHW")[rank - 1]}, axes=axes, check=True,
                   objective=READOUT)
    derivation = derive_for(traced.graph, ADAM)
    checks = validate.module_conformance(
        Convolution, example, traced, derivation, parameterize(derivation, ADAM), ADAM,
        ratios=(1, 2, 4), seeds=CONVOLUTION_SEEDS, device="cpu")
    for axis in axes:
        assert expected_quantities(traced.graph) <= measured(checks[axis])
        claimed = [c for c in checks[axis] if c.quantity in ("forward", "grad", "delta", "param")]
        assert off(claimed, CONVOLUTION_SIZES) == []


@cache
def _node_map_setup(aggregate, options):
    from tests.test_frontend_gather import EXAMPLES, MessagePassing
    options = dict(options)

    def build(width):
        return MessagePassing(width, aggregate, **options)

    example = EXAMPLES["TF"]
    traced = trace(build, example, (32, 64), {"x": "TF"})
    derivation = derive_for(traced.graph, ADAM)
    return build, example, traced, derivation, parameterize(derivation, ADAM)


def _node_map_checks(aggregate, edit=lambda rules: rules, seeds=GRAPH_SEEDS, **options):
    """``options``: the module's (`MessagePassing`)."""
    build, example, traced, derivation, rules = _node_map_setup(aggregate, tuple(sorted(options.items())))
    checks = validate.module_conformance(build, example, traced, derivation, edit(rules.copy()), ADAM, ratios=(1, 2, 4),
                                         seeds=seeds, device="cpu")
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
    assert expected_quantities(traced.graph) <= measured(checks)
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
    margin = replace(check, bound=None).margin(validate.ERROR_RATE / 2)     # the bend is two-sided, its bound not
    assert abs(check.measured - weight) < margin, (check, weight, margin)
    assert abs(check.measured - check.engine) > margin, (check, margin)


def _measured_module(build, example, traced, derivation, rules, seeds, ratios):
    """The traced module's width checks at init scale (gradients measured at init read as CLT sums) and every quantity
    the derivation predicts but no FX node observes."""
    checks = validate.module_conformance(build, example, traced, derivation, rules,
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
    def example(model):
        return (torch.randn(4, 6, 16),)

    traced = trace(_TokenGate, example, (32, 64), {"x": "BTF"})
    derivation = derive_for(traced.graph, ADAM)
    return _measured_module(_TokenGate, example, traced, derivation, edit(parameterize(derivation, ADAM)), GATE_SEEDS,
                            (1, 4, 16))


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


@cache
def _attention_trace():
    from tests.test_frontend_gather import EXAMPLES, Attending
    return trace(Attending, EXAMPLES["TF"], (32, 64), {"x": "TF"})


@cache
def _attention_setup():
    traced = _attention_trace()
    derivation = derive_for(traced.graph, ADAM)
    return traced, derivation, parameterize(derivation, ADAM)


def _attention_checks(traced, derivation, rules):
    from tests.test_frontend_gather import EXAMPLES, Attending
    return _measured_module(Attending, EXAMPLES["TF"], traced, derivation, rules, GRAPH_ATTENTION_SEEDS, (1, 2, 4))


@pytest.mark.slow           # ~50 s: 613 seeds
def test_frontend_grouped_softmax_node_map_conformance():
    """Graph attention over a fixed graph: scores contracted with a learned vector, a softmax over each node's incoming
    edges (`feature_softmax` over fixed groups), the weighted messages summed, measured as derived."""
    checks = _attention_checks(*_attention_setup())
    damped = one_sided_damped(checks)
    assert off([c for c in checks if (c.quantity, c.name) not in damped], GRAPH_SIZES) == []


@pytest.mark.slow           # ~50 s: 613 seeds
def test_frontend_grouped_softmax_node_map_conformance_fires_on_a_mutated_rule():
    """The same measurement flags the score vector with its init raised by n^1/2."""
    traced, derivation, rules = _attention_setup()
    att = rules["att"]
    shifted = {**rules, "att": replace(att, init_std=att.init_std + Mono.of(width=Fraction(1, 2)))}
    checks = _attention_checks(traced, derivation, shifted)
    assert any(f.startswith("forward sum_1 ") for f in validate.fired(checks, GRAPH_SIZES))


@pytest.mark.slow           # ~50 s: 613 seeds
def test_frontend_grouped_softmax_conformance_fires_on_a_mutated_softmax_rule():
    """The same measurement flags the grouped softmax's own forward rule lowered by n^1/2, at its weights."""
    from experiments.fuzz.mutants import Mutant, planted
    traced = _attention_trace()
    (weights,) = [op.output.name for op in traced.graph.ops if op.kind == "feature_softmax"]
    with planted(Mutant("feature_softmax", "forward", Fraction(-1, 2))):
        derivation = derive_for(traced.graph, ADAM)
        checks = _attention_checks(traced, derivation, parameterize(derivation, ADAM))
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
    traced = trace(Strided, example, None, {"x": layout}, axes=axes, check=True, objective=READOUT)
    derivation = derive_for(traced.graph, ADAM)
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
    derivation = derive_for(traced.graph, ADAM)
    checks = validate.module_conformance(Power, example, traced, derivation, parameterize(derivation, ADAM), ADAM,
                                         ratios=(1, 4, 16), seeds=validate.powered_seeds(25),   # head's damped row
                                         allow_unobservable=True)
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
    derivation = derive_for(traced.graph, ADAM)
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
    traced = trace(module, example, None, {"x": "BTF"}, axes={axis: (4, 8)}, check=True, objective=CROSS_ENTROPY)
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
                   axes={"batch": (4, 8), "position": (4, 8)}, check=True, objective=CROSS_ENTROPY)
    normalized = _l2_norm(traced)
    correct_count = Mono.of(batch=1) if axis == "batch" else Mono.of(position=1)
    assert normalized.attrs["over"].size == correct_count
    normalized.attrs["over"] = replace(normalized.attrs["over"], extents=(Count(wrong_count),))
    failures = off([_l2_checks(module, example, traced, axis)["forward", normalized.output.name]], L2_SIZES)
    assert failures and "underpowered" not in failures[0]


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
    assert set(training) == set(init) and measured(list(training.values())) == expected_quantities(attention_block())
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
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed", shared="embed"), CROSS_ENTROPY)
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
    g.loss(g.linear(table, g.dim("out"), "head"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("scale", ["training", "init"])
def test_a_position_rows_share_holds_at_both_gradient_scales(scale):
    """The row share is the mean loss's, whichever reading sums the B uses at position t: the step-1 gradient (onset's,
    the CLT reading) carries the same 1 / T, and so does its measured slope along the sequence (the review measured
    exactly -1)."""
    g = position_mean_loss()
    d = derive_for(g, SGD, Assumptions(gradient_scale=scale))
    share = -g.dims["ctx"].size
    use = g.tensors["pos_embed"].producer
    expected = d.grad["pos_embed"] + d.forward["positions"] + use.factor + share
    assert d.params["pos_embed"].grad == expected
    if scale == "training":
        assert orders(d, SGD).at("grad", "pos_embed", 1) == expected
    checks = {(c.quantity, c.name): c for c in conformance(
        g, SGD, "seq", ratios=(1, 4, 16), base={"d": 32, "out": 32, "ctx": 8}, seq=8, batch=4, seeds=3,
        positions=Mono.of(seq=1), gradient_scale=scale)}
    assert off([checks["param", "pos_embed"]], POSITION_TABLE_SIZES) == []


def test_muon_rank_reading_crosses_where_the_width_meets_the_rows_read():
    """A token table read by B T = 128 uses per step at vocab 128 spans up to 128 rows: under Muon's rank reading its
    step has rank min(d, rows), the fixed rows in the limit, holding above the width where d (32 at the base) meets
    them, 4x (the engine read one column per step, rank one, and recorded no crossover)."""
    from tensor_engine.primitives.grouped import GROUPED_BASE, grouped_block
    g = validate.at_measurement(grouped_block(), {**GROUPED_BASE, "vocab": 128}, {}, batch=2, seq=64)
    d = derive_for(g, _reading(MUON))
    rows = [c for c in d.crossovers[("delta", "embed")] if c.tensor == "embed" and c.axis == "width"]
    assert rows and all(c.crossover == pytest.approx(128 / GROUPED_BASE["d_model"]) and c.holds == "above"
                        for c in rows)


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
    shipped.contract = maximal.contract     # evaluated under Adam's derivation's reads: executed under its contract
    init = replace(shipped.assumptions, gradient_scale=GradientScale.INIT)
    reading = evaluate_resolved(graph, shipped.scales, init, shipped.evaluated_factors)
    assert reading.params["W_q"].grad != derive_for(graph, ADAM, init).params["W_q"].grad
    ratios = (1, 2, 4)
    checks = conformance(graph, ADAM, "width", ratios=ratios, base={"vocab": 64, "d_model": 16, "heads": 2, "head_dim": 8},
                         batch=1, seq=4, seeds=1, derivation=shipped, gradient_scale="init")
    from tensor_engine.assumptions import RANDOM_BACKWARD_INDEPENDENCE
    assert RANDOM_BACKWARD_INDEPENDENCE not in shipped.stated
    assert all(RANDOM_BACKWARD_INDEPENDENCE in c.stated for c in checks if c.quantity in ("grad", "param"))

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


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1.0])
def test_a_bad_measurement_raises_instead_of_vanishing(monkeypatch, value):
    """A NaN, infinite or negative RMS (a typed refusal) used to drop its check silently, and the tests' ``>= 25``
    count let it pass."""
    poisoned(monkeypatch, value)
    with pytest.raises(UnsupportedMeasurementError, match="forward h0"):
        conformance(mlp(), ADAM, "width", **MLP)


@pytest.mark.parametrize("zeros, failed", [((2, 8, 32), "exactly zero at every ratio"),
                                           ((8,), "zero at ratios [8] only")])
def test_an_unpredicted_zero_is_a_failing_finding(monkeypatch, zeros, failed):
    """A zero RMS onset does not predict, at every ratio or at some, is a deterministic failure `gate` charges (no
    statistical test), named for where it is zero."""
    real = validate.measure

    def measure(*args, **kwargs):
        d, rules, data, executed = real(*args, **kwargs)
        for ratio in zeros:
            data[ratio][("forward", "h0")] = (0.0, 0.0)
        return d, rules, data, executed
    monkeypatch.setattr(validate, "measure", measure)
    checks = conformance(mlp(), ADAM, "width", **MLP)
    (zero,) = [c for c in checks if (c.quantity, c.name) == ("forward", "h0")]
    assert isinstance(zero, validate.Finding) and zero.failed.startswith(failed)
    assert any(line.startswith("forward h0") for line in gate(checks, validate.SMALL_SIZES)[0])
    assert validate.n_tests([zero]) == 0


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
    g.loss(g.linear(h, d_out, "W_out", zero_init=True), CROSS_ENTROPY)
    got = measured(conformance(g, ADAM, "width", **MLP))
    zero_gradients = {("grad", "W_in"), ("grad", "h"), ("param", "W_in")}    # through the zero readout
    zero_changes = {("delta", "W_in"), ("delta", "h")}                        # W_in does not move on step one
    assert not got & (zero_gradients | zero_changes)
    assert expected_quantities(g, first_step=True) == got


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


def test_only_a_derived_offset_is_spared_being_seen_and_only_where_its_premise_is_stated():
    """An ordinary offset within the allowance must still be seen (`stale`); one derived under a premise
    (`Deviation.derived`, `Deviation.premises`) is not, and attaching it to a run that does not state the premise raises
    (`expect`)."""
    from tensor_engine.assumptions import Stated
    premise = Stated("a test premise", "the offset's theory")
    ordinary = Deviation("forward", "x", UPPER, "a small offset", offset=-0.1)
    derived = replace(ordinary, derived=True, premises=(premise,))
    run = [replace(_check(-0.1), stated=(premise,))]
    assert stale([expect(run, [ordinary], "width")], [ordinary], 0.15) == [ordinary]
    assert stale([expect(run, [derived], "width")], [derived], 0.15) == []
    with pytest.raises(ValueError, match="does not state"):
        expect([_check(-0.1)], [derived], "width")
    with pytest.raises(ValueError, match="derived, but no offset"):
        Deviation("forward", "x", UPPER, "no offset", derived=True, premises=(premise,))
    with pytest.raises(ValueError, match="premises, but not derived"):
        replace(ordinary, premises=(premise,))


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
    for bad in ({"offset": 0.5}, {"offset": -0.5, "cap": 0.5}, {"cap": 0.0}, {"offset": 0.0}, {"offset": math.nan},
                {"offset": -math.inf}, {"cap": math.nan}, {"cap": math.inf}):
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
    check = replace(_check(1.0), bound=Bound(UPPER, "a depth sum", GROWN_MAP_ATTAINMENT))
    assert f"`{GROWN_MAP_ATTAINMENT.name}`" in off([check], 0.15)[0]


def test_bounds_merge_one_side_and_refuse_two():
    from tensor_engine.bounds import _merged
    merged = _merged("k", Bound(UPPER, "a"), Bound(UPPER, "b", floor=Mono()))
    assert merged == Bound(UPPER, "a; b", floor=Mono())
    with pytest.raises(DerivationError, match="both sides"):
        _merged("k", Bound(UPPER, "a"), Bound(LOWER, "b"))
    with pytest.raises(DerivationError, match="floors"):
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


def test_a_nan_slope_fails_an_undetermined_row_under_its_status_and_fewer_than_two_seeds_refuse():
    assert "NaN slope" in off([_check(float("nan"))], 0.15)[0]
    undetermined = replace(_check(0.5), engine=float("nan"), undetermined="a test reason")
    assert off([undetermined], 0.15) == ["forward x                UNDETERMINED measured +0.50: a test reason"]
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
    assert validate.fit(x, seeds, 1, varying=False) == pytest.approx((*whole, 1.0))     # paired: every seed's share
    assert validate.fit(x, seeds, 2, varying=False) == pytest.approx((*(v / 2 for v in whole), 1.0))


def _fires(runs, allowance, shift=0.0) -> float:
    """The fraction of ``runs`` (per-seed slopes, engine 0, fitted by `fit` over two ratios e apart) the gate at
    ERROR_RATE fails, each shifted by ``shift`` (alternating in sign if a pair)."""
    shifts = np.resize(np.atleast_1d(shift), len(runs))
    def check(slopes):
        f = validate.fit(np.array([0.0, 1.0]), np.stack([np.ones_like(slopes), np.exp(slopes)]), 1, varying=False)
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
    """A lifted first-step change is a derived lower bound, open above; lrs off by n^-1 on the hidden weight and the
    input weight before it push the hidden change below the bound, which fails. No shipped rule keeps a one-use lift at
    declared counts, so the subject is the stated-full Sign-Muon fixture (`tests.test_bounds_rank.LIFTED`). Leaky ReLU,
    whose change is attained (`act_leaky_relu_change_lower`): relu's is not, so h1's change would be bounded on both
    sides, which `bounds` refuses."""
    from tests.test_bounds_rank import LIFTED
    graph = mlp(act="leaky_relu")
    assert _lifts(graph, LIFTED)
    shift = {("W_in", "lr"): Fraction(-1), ("W_h1", "lr"): Fraction(-1)}
    checks = conformance(graph, LIFTED, "width", **MLP_KWARGS, edit_rules=_shifted(shift))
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
    """The pool case along compression with its values' multiplier r^+1 off: the positional bias's gradient, a
    deviation offset by its derived +1/2 (`Pool.conformance_case`), rises beyond the offset's band, which fails."""
    case = _cases()["pool"]
    checks = expect(conformance(case.graph(), ADAM, "compression", **dict(case.kwargs),
                                edit_rules=_shifted({("W_v", "multiplier"): Fraction(1)}, "compression")),
                    case.deviations(), "compression")
    fired = _fired(checks, case.allowance, "param   pooled_bias ")
    assert fired and "(lower deviation, offset +0.50)" in fired[0], validate.fired(checks, case.allowance)


@pytest.mark.parametrize("bias, skip, expected", [(False, False, ["W_z"]), (True, False, ["W_z", "p_bias"]),
                                                  (False, True, []), (True, True, ["p_bias"])])
def test_the_pool_logits_deviation_covers_the_parameters_reaching_the_loss_only_through_its_logits(bias, skip,
                                                                                                   expected):
    """The logits' map and the bias carry it, with or without a bias; a map whose output is also read out (a skip)
    and the shared input map (upstream of the values too) do not."""
    from tensor_engine.graph import DENSE
    from tensor_engine.primitives.pool import _through_logits
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("x", g.dim("feats"), encoding=DENSE), d, "W_in")
    z = g.linear(h, d, "W_z")
    out = g.pool(g.linear(h, d, "W_v"), z, g.dim("block", compression=1), "p", bias=bias)
    g.loss(g.linear(out, g.dim("classes"), "W_out"))
    if skip:
        g.loss(g.linear(z, g.dim("skip"), "W_skip"))
    assert _through_logits(g, out.producer) == expected


@pytest.mark.parametrize("copied", [True, False])
def test_a_multi_stream_mixing_s_own_gradient_is_an_upper_bound_where_its_reading_is_the_bound(copied):
    """`COEFFICIENT_GRADIENT`'s unattained reading cuts the mixing's gradient alone (`HyperResidual.unattained_inputs`),
    on streams that start apart too (findings_log 2026-11-24). Grad B is an upper bound where its exponent is the
    full count's Cauchy-Schwarz bound: along depth, and along width in the training reading. Along width at init it is
    the sqrt(count) reading of `COEFFICIENT_GRADIENT_INDEPENDENCE`, stated and two-sided. The write's (C) gradient is
    bounded nowhere; a mix weight's (A) wherever the write's branch input is cut (its training reading, the coherent
    weighted sum: an upper_only row), as its only path runs through the branch."""
    from tensor_engine.assumptions import COEFFICIENT_GRADIENT_INDEPENDENCE
    from tensor_engine.claims import COEFFICIENT_GRADIENT
    from tensor_engine.primitives.hyper_residual import conformance_graph
    from tensor_engine.solve import unattained_paths
    g = conformance_graph(copied=copied)
    (op,) = (op for op in g.ops if op.kind == "hyper_residual")
    assert of(op).unattained_inputs(op, COEFFICIENT_GRADIENT, g) == frozenset({1})
    d = derive_for(g, ADAM, init_independent_of=())
    init = evaluate_resolved(g, d.scales, replace(d.assumptions, gradient_scale=GradientScale.INIT),
                             d.evaluated_factors)
    marked = {(grads.assumptions.gradient_scale, axis): bounds(d, grads, axis, None)
              for grads in (d, init) for axis in ("width", "depth")}
    two_sided = (GradientScale.INIT, "width")
    assert {key for key, found in marked.items() if ("grad", "B") not in found} == {two_sided}
    assert all(found[("grad", "B")].side == UPPER for key, found in marked.items() if key != two_sided)
    assert COEFFICIENT_GRADIENT_INDEPENDENCE in d.stated      # a `Check`'s stated assumptions are the derivation's
    assert all(("grad", "C") not in found for found in marked.values())
    zero = {name for name, p in g.params.items() if p.zero_init}
    branch = op.inputs.index(g.tensors["W_down"])
    cut = {grads.assumptions.gradient_scale for grads in (d, init)
           if (id(op), branch) in unattained_paths(g, grads.assumptions, zero).edges}
    assert cut == {GradientScale.TRAINING}
    assert {key for key, found in marked.items() if ("grad", "A") in found} == {
        (scale, axis) for scale in cut for axis in ("width", "depth")}


@pytest.mark.parametrize("step", [0, -1, True, 1.5, (), (3, 1), (1, 1), (1, True)])
def test_measure_rejects_invalid_selected_steps(step):
    with pytest.raises(ValueError, match="positive integer selected step"):
        validate.measure(mlp(), ADAM, "width", **MLP, base_depth={}, step=step)


def test_measure_runs_updates_through_the_selected_step(monkeypatch):
    """The measured run's optimizer events; the first step's class probes (`validate._class_changes`) step their own
    optimizers, which are not recorded."""
    events, probing = [], [False]
    real_optimizer, real_changes = validate.EngineOptimizer, validate._class_changes

    class RecordingOptimizer:
        def __init__(self, groups, **options):
            self.optimizer, self.recorded = real_optimizer(groups, **options), not probing[0]

        def __getattr__(self, name):        # the damped records (`validate.damped_sizes`)
            return getattr(self.optimizer, name)

        def zero_grad(self):
            events.append("zero_grad")
            self.optimizer.zero_grad()

        def step(self):
            if self.recorded:
                events.append("step")
            self.optimizer.step()

    def probed(*args):
        probing[0] = True
        try:
            return real_changes(*args)
        finally:
            probing[0] = False

    monkeypatch.setattr(validate, "EngineOptimizer", RecordingOptimizer)
    monkeypatch.setattr(validate, "_class_changes", probed)
    kwargs = dict(ratios=(2,), base=MLP["base"], batch=1, seq=1, seeds=1, base_depth={})

    validate.measure(mlp(), ADAM, "width", **kwargs, step=1)
    assert events == ["zero_grad", "step"]

    events.clear()
    validate.measure(mlp(), ADAM, "width", **kwargs, step=2)
    assert events == ["zero_grad", "step", "zero_grad", "step"]


def _norm_ball_lookup():
    """A width-wide lookup whose columns a norm ball renormalises in place as the forward reads them."""
    g = Graph()
    y = g.linear(g.input("x", g.dim("vocab")), g.dim("hidden", width=1), "E")
    g.limit_columns(y, NormBall(0.01))
    g.loss(g.linear(g.act(y, "tanh"), g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g


class _DrawingOptimizer(validate.EngineOptimizer):
    """An update that draws from the RNG (as a stochastic rounding would)."""

    def step(self):
        torch.rand(())
        super().step()


@pytest.mark.parametrize("kind", ["dropout", "keymask", "norm ball", "drawing step", "decay", "float64 rerun"])
def test_one_run_measures_every_selected_step_as_a_run_per_step(kind, monkeypatch):
    """`validate.measure` at steps (1, 3) equals it at each step, exactly, where the passes draw dropout masks
    or top-k selections, the after-step forward renormalises a norm ball's columns, the update draws from the RNG
    (a measured update leaves the parameters and the RNG as an unmeasured one), the steps decay, or a damped unit at
    roundoff is read again in float64 (one rerun through step 3 standing for one per step); step 1 records its
    first-step rows (own; update without a decay)."""
    if kind == "norm ball":
        graph, kwargs = _norm_ball_lookup(), {"base": {"vocab": 64, "hidden": 16, "out": 4}, "batch": 2, "seq": 4}
    else:
        case = _cases()["keymask" if kind == "keymask" else "dropout"]
        kwargs = {k: v for k, v in case.kwargs if k in ("base", "batch", "seq")}
        graph = case.graph()
    if kind == "drawing step":
        monkeypatch.setattr(validate, "EngineOptimizer", _DrawingOptimizer)
    reread = []
    if kind == "float64 rerun":
        real_smallest, real_resolved = validate.smallest_damped, validate.resolved_roundoff

        def at_roundoff(steps, blocks):     # every parameter's unit 0 at roundoff at the last step
            sizes, _ = real_smallest(steps, blocks)
            return sizes, {name: {0: {len(steps) - 1: validate.AtRoundoff(1e-7)}} for name, units in sizes.items()
                           if units}

        def resolved(sizes, roundoff, narrow, wide):
            reread.append(len(wide))
            return real_resolved(sizes, roundoff, narrow, wide)
        monkeypatch.setattr(validate, "smallest_damped", at_roundoff)
        monkeypatch.setattr(validate, "resolved_roundoff", resolved)
    graph = validate.at_measurement(graph, kwargs["base"], {}, batch=kwargs["batch"], seq=kwargs["seq"])
    run = dict(kwargs, base_depth={}, seeds=2, derivation=derive_for(graph, ADAM),
               base_weight_decay=0.1 if kind == "decay" else None)
    together = validate.measure(graph, ADAM, "width", (1, 2), **run, step=(1, 3))
    # per ratio and seed, the one rerun's prefixes: step 1's, then step 3's
    assert reread == ([1, 3] * 4 if kind == "float64 rerun" else [])
    for step in (1, 3):
        assert repr(together[step][2:]) == repr(validate.measure(graph, ADAM, "width", (1, 2), **run, step=step)[2:])
    first = {quantity for quantity, _ in together[1][2][1]}
    assert together[1][3].first_step is not None and "own" in first and ("update" in first) == (kind != "decay")


class _FailingUpdate(validate.EngineOptimizer):
    """An update that raises at its ``FAILS``-th step."""
    FAILS = 3

    def step(self):
        self.taken = getattr(self, "taken", 0) + 1
        if self.taken == self.FAILS:
            raise RuntimeError("a later step's error")
        super().step()


@pytest.mark.parametrize("fault", ["update 2", "update 3", "null flags 3"])
@pytest.mark.parametrize("first_fails", [False, True])
def test_one_run_raises_a_later_steps_error_after_the_earlier_steps_null_check(fault, first_fails, monkeypatch):
    """With steps (1, 3), an error at the unmeasured update 2, at the measured update 3 or in step 3's null flags
    surfaces after step 1's float64 null check (`_cancellations`) runs and only if that passes, as separate runs raise
    them."""
    real, checked = validate._cancellations, []

    def cancellations(residues, seeds, run, remeasure, nulls):
        checked.append(run[2])
        if first_fails:
            raise ValueError("step 1's null check")
        return real(residues, seeds, run, remeasure, nulls)

    def null_flags(d, step):
        if step == 3:
            raise RuntimeError("a later step's error")
        return real_flags(d, step)

    real_flags = validate._null_flags
    if fault == "null flags 3":
        monkeypatch.setattr(validate, "_null_flags", null_flags)
    else:
        monkeypatch.setattr(_FailingUpdate, "FAILS", int(fault[-1]))
        monkeypatch.setattr(validate, "EngineOptimizer", _FailingUpdate)
    monkeypatch.setattr(validate, "_cancellations", cancellations)
    with pytest.raises(ValueError if first_fails else RuntimeError, match="null check" if first_fails else "later"):
        validate.measure(mlp(), ADAM, "width", (1, 2), MLP["base"], {}, batch=1, seq=1, seeds=2, step=(1, 3))
    assert checked == [1]


# ----- every primitive's own case (`Primitive.conformance_case`): a new primitive is measured automatically --------

def _optimizer(name):
    from tensor_engine.calculus import SGD
    from tensor_engine.geometry import HYPERP
    return {"adam": ADAM, "muon": MUON, "sgd": SGD, "hyperp": HYPERP}[name]


def _runs(case):
    return [(axis, opt) for axis in case.axes for opt in case.optimizers]


QUERY_UPDATE = lr_miss("pooled own reads: QUERY_UPDATE's representative block l=L; the last block conforms (-1.006), "
                       "early blocks dominate the pooled mean square (≈ -0.56)", ("own", "read_attn0"),
                       ("own", "read_mlp0"))
ATTNRES_QUERIES = ("read_attn0", "read_mlp0", "read_attn1", "read_mlp1")
# the damped rows `test_primitive_case`'s runs leave undetermined below their eps reading's depth range
# (`solve.EARLIEST_DEPTH`; checked from 8 blocks by `test_attnres_query_eps_holds_from_eight_blocks`), by run
SHALLOW = {run: {("damped", query) for query in ATTNRES_QUERIES}
           for run in (("depth_push", "depth", "adam"), ("depth_stack", "depth", "muon"))}
# the diagnosed first-step misses of `test_primitive_case`, by run
CASE_MISSES = {
    ("depth_push", "depth", "adam"): QUERY_UPDATE,
    ("depth_stack", "depth", "muon"): QUERY_UPDATE,
}


# the own rows of `test_primitive_case` its first steps leave undecided on `FIRST_STEP_ALIGNMENT` (too few seeds to
# place the overlaps' shift against the allowance), by run: a new one is a failure, a removed one a diff
UNDECIDED = {("grouped", "width", "adam"): {"W_block", "W_o", "unembed"}}


def _keyed(kind):
    """A primitive's case reruns when its rule (its primitive's module) or the execution path changes."""
    path = Path(inspect.getsourcefile(type(PRIMITIVES[kind]))).resolve().relative_to(ROOT).as_posix()
    return pytest.mark.on_change(path, *EXECUTION)


def _case_ids():
    from tensor_engine.primitives import conformance_cases
    return [pytest.param(kind, axis, opt, marks=_keyed(kind))
            for kind, case in sorted(conformance_cases().items()) for axis, opt in _runs(case)]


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
    """The run conforms: no check fails or is underpowered. The only rows without an exponent are the first
    displacements and own changes whose first step crosses a crossover inside the ratios (`first_step_crossed`), the
    first-step rows resting on a count no one step shows (`first_step_unverified`), the own rows whose first steps
    refute or do not decide `FIRST_STEP_ALIGNMENT` (`validate.aligned_rows`; the undecided pinned in `UNDECIDED`), and
    the damped rows the engine reports undetermined (an eps sized on a gradient it only bounds above, naming the
    unattained claims, across an eps crossover, its premise, or on an earliest layer's reading measured below its depth
    range: exactly those of `SHALLOW`)."""
    checks, d = _case_run(kind, axis, opt)
    case = _cases()[kind]
    crossed = first_step_crossed(d, _optimizer(opt), axis, dict(case.kwargs).get("ratios", validate.DEFAULT_RATIOS))
    labels = {c.name: _alignment_label(c) for c in checks if c.quantity == "own" and FIRST_STEP_ALIGNMENT in c.stated}
    unaligned = {("own", name) for name, label in labels.items() if label in ("refuted", "undecided")}
    assert {name for name, label in labels.items() if label == "undecided"} == UNDECIDED.get((kind, axis, opt), set())
    unverified = first_step_unverified(d, _optimizer(opt), case.graph())
    damped = [c for c in checks if c.quantity == "damped" and c.undetermined is not None]
    shallow = {(c.quantity, c.name) for c in damped
               if c.undetermined.startswith("outside the asymptotic claim's depth range")}
    assert shallow == SHALLOW.get((kind, axis, opt), set())
    assert all("rests on the unattained `" in c.undetermined or " under [" in c.undetermined
               or (c.quantity, c.name) in shallow for c in damped)
    assert {(c.quantity, c.name) for c in checks if c.undetermined is not None} == \
        crossed | unverified | unaligned | {(c.quantity, c.name) for c in damped}
    gate_rows([c for c in checks if c.undetermined is None], case.allowance, CASE_MISSES.get((kind, axis, opt)))


def _blocks(d, name):
    """(members, contracted) of class ``name``'s one use where its input ends in its members then its contracted dims
    (members the input does not carry read the same rows), else None."""
    uses = validate.param_uses(d.graph, name)
    if len(uses) != 1:
        return None
    (op,) = uses
    roles = list(zip(op.param.shape, of(op).param_roles(op)))
    contracted = tuple(dim for dim, role in roles if role == "in")
    members = tuple(dim for dim, role in roles if role == "diag" and dim in op.inputs[0].dims)
    dims = op.inputs[0].dims
    return (members, contracted) if dims[len(dims) - len(members) - len(contracted):] == members + contracted else None


def _executed_overlaps(d, case, axis, opt, names) -> dict:
    """Per class of ``names`` (`_blocks`), nu per ratio and seed from its use's input on each executed first step: per
    member block, the explicit overlap matrix less its mean over the own terms, the largest over the blocks; the graph
    built and fed as `validate.measure` builds it."""
    kwargs = dict(case.kwargs)
    graph, rules = d.graph, parameterize(d, _optimizer(opt))
    found = {name: [] for name in names}
    for ratio in kwargs.get("ratios", validate.DEFAULT_RATIOS):
        shape = validate.Shape(kwargs["base"], validate._ratios(axis, ratio), kwargs.get("base_depth", {}))
        batch, seq = kwargs.get("batch", validate.BATCH), kwargs.get("seq", validate.SEQ)
        T = validate._positions(seq, kwargs.get("positions", ONE), shape.ratios)
        by_seed = {name: [] for name in names}
        for seed in range(kwargs.get("seeds", 3)):
            torch.manual_seed(seed)
            model = validate.GraphModel(graph, d, rules, shape)
            inputs = validate._inputs(graph, shape, batch, T)
            with torch.no_grad():
                _, rec = model(None, record=True, inputs=inputs)
            for name in names:
                members, contracted = _blocks(d, name)
                x = validate.param_uses(graph, name)[0].inputs[0]
                values = [inputs[x.name]] if x.producer is None else rec[x.name]
                block = len(members) + len(contracted)
                rows = torch.cat([v.reshape(-1, math.prod(v.shape[v.dim() - block:v.dim() - len(contracted)]),
                                            math.prod(v.shape[v.dim() - len(contracted):])).double() for v in values])
                nus = []
                for member in rows.unbind(1):
                    overlaps = member @ member.T
                    cross = overlaps[~torch.eye(len(member), dtype=torch.bool)]
                    nus.append(((cross - cross.mean()).pow(2).sum() / overlaps.diagonal().pow(2).sum()).item())
                by_seed[name].append(max(nus))
        for name in names:
            found[name].append(tuple(by_seed[name]))
    return found


def _alignment_label(check) -> str | None:
    """A stating own row's alignment verdict: held (determined), refuted or undecided; None: undetermined otherwise."""
    if check.undetermined is None:
        return "held"
    return next((v for v in ("refuted", "undecided") if f"`{FIRST_STEP_ALIGNMENT.name}`, {v}" in check.undetermined),
                None)


@pytest.mark.parametrize("kind,axis,opt,labels", [
    ("pool", "compression", "adam", {"W_out": "refuted"}),
    ("grouped", "width", "adam", {"W_block": "undecided"}),
    ("delta_rule", "width", "adam", {"W_q": "held"})])
def test_primitive_case_alignment_verdicts_are_the_executed_inputs(kind, axis, opt, labels):
    """The own rows' `FIRST_STEP_ALIGNMENT` verdicts (refuted, undecided, held) of a case's classes, members included,
    are those read from nu recomputed on the executed first steps' inputs (plain torch, per member block) at the gate's
    level and the case's allowance. Only nu is independent: the slope, margin and thresholds are the shared
    `_alignment_verdict`'s. ``labels`` pins the classes the cases exist for (pool's refuted readout, grouped's member
    matrix, a held class)."""
    checks, d = _case_run(kind, axis, opt)
    case = _cases()[kind]
    own = {c.name: c for c in checks if c.quantity == "own" and FIRST_STEP_ALIGNMENT in c.stated
           and _alignment_label(c) is not None}
    names = [name for name in own if _blocks(d, name) is not None]
    ratios = dict(case.kwargs).get("ratios", validate.DEFAULT_RATIOS)
    nus = _executed_overlaps(d, case, axis, opt, names)
    level = validate.ERROR_RATE / max(validate.n_tests(checks), 1)

    def verdict(name):
        margin, why = validate._alignment_verdict(nus[name], tuple(np.log(ratios)), level, case.allowance)
        return "undecided" if margin is None else "refuted" if why else "held"
    expected = {name: verdict(name) for name in names}
    assert {name: _alignment_label(own[name]) for name in names} == expected
    assert labels.items() <= expected.items()


@pytest.mark.parametrize("kind", [pytest.param(kind, marks=_keyed(kind)) for kind, case in sorted(_cases().items())
                                  if case.deviations is not tuple])
def test_primitive_case_deviations_are_seen(kind):
    """Each deviation of a case but those derived under premises is seen, beyond the allowance on its side, in some run
    of the case (`stale`)."""
    case = _cases()[kind]
    assert stale([_case_checks(kind, axis, opt) for axis, opt in _runs(case)], case.deviations(), case.allowance) == []


def test_primitive_case_misses_are_listed():
    """A case's deviations but the derived ones (`Deviation.derived`) are known misses: exactly tests/known_misses.py's,
    at its caps."""
    misses = {(kind, d.axis, d.quantity, d.name): d.cap for kind, case in _cases().items() for d in case.deviations()
              if not d.derived}
    known = listed("primitive deviations")
    assert sorted(misses.keys() - known.keys(), key=str) == [], "unlisted: add them to tests/known_misses.py"
    assert sorted(known.keys() - misses.keys(), key=str) == [], "closed: remove them from tests/known_misses.py"
    assert {key: cap for key, cap in misses.items() if known[key] != cap} == {}, "caps differ from the list's"


SEEDS_FROM_EIGHT = 16      # the queries' damped rows within the allowance at 8-32 blocks


@pytest.mark.slow
@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="the queries' gradient rests on the unattained `propagation_split`: their damped rows are "
                          "undetermined (docs/todo.md: Damped rows over upper-only gradients)")
def test_attnres_query_eps_holds_from_eight_blocks():
    """The AttnRes queries' damped rows, their eps sized on the earliest layer's step-1 reading (`solve.earliest_layer`,
    two-sided), conform along depth from 8 blocks (8-32), where that O(1) block is separated from the representative's
    L (`solve.EARLIEST_DEPTH`); at the case's 2-8 blocks they are undetermined (`test_primitive_case`). An eps
    exponent shifted by L^(+-1/2) fails some row there: the rows detect a change of the eps's depth exponent itself."""
    # the case's models (base 2 blocks) at 8-32 blocks
    kwargs = {**dict(ATTNRES_KWARGS), "ratios": (4, 8, 16), "seeds": SEEDS_FROM_EIGHT}
    checks = conformance(attnres_graph(), ADAM, "depth", **kwargs)
    rows = [c for c in checks if c.quantity == "damped" and c.name in ATTNRES_QUERIES]
    assert sorted(c.name for c in rows) == sorted(ATTNRES_QUERIES)
    assert all(c.undetermined is None and c.bound is None and c.engine == -2 for c in rows), rows
    level = validate.ERROR_RATE / validate.n_tests(rows)        # the rows this test checks
    assert gate(rows, ATTNRES_SIZES, level) == ([], [])
    for shift in (0.5, -0.5):       # detected by some row, as a mutation is: failing, not only underpowered
        assert gate([replace(c, engine=c.engine + shift) for c in rows], ATTNRES_SIZES, level)[0], shift


def test_state_direction_bends_are_the_same_under_each_case_optimizer():
    """A case's `depth_read.STATE_SHARE` offsets render Adam's init for all its runs: each query's bend is the same
    under each optimizer the case runs."""
    from tensor_engine.primitives.depth_read import STATE_SHARE, state_direction_bends
    checked = 0
    for kind, case in sorted(_cases().items()):
        offsets = {} if case.deviations is tuple else {d.name: d.offset for d in case.deviations()
                                                       if d.why == STATE_SHARE}
        for opt in case.optimizers if offsets else ():
            checked += 1
            with _deriving(_plain_derivation(case), solve):
                assert state_direction_bends(case.graph(), _optimizer(opt), dict(case.kwargs)) == pytest.approx(
                    offsets, abs=1e-9), (kind, opt)
    assert checked, "no case carries a query's finite-depth bend"


def test_a_depth_reads_forward_is_a_lower_bound_along_the_stacks_depth_only():
    """A zero-query read at block l is the stack's state over l (L^-1 at the representative l = L); its copies pooled
    over the blocks are at least that (L^-1/2 measured): a lower bound along depth, stopped by the norm after it, and
    two-sided along width, where the blocks' reads scale alike. The final read runs once, at l = L: two-sided, so a
    final read measured half a power off its exponent fails."""
    from tensor_engine.bounds import bounds
    from tensor_engine.primitives.depth_read import attnres_graph
    d = derive_for(attnres_graph(), ADAM, init_independent_of=())
    reads = {op.output.name for op in d.graph.ops if op.kind == "depth_read"} - {"read_out"}
    forward = {axis: {name: b.side for (q, name), b in bounds(d, d, axis, None).items() if q == "forward"}
               for axis in ("depth", "width")}
    assert forward == {"depth": dict.fromkeys(reads, LOWER), "width": {}}
    final = bounds(d, d, "depth", None).get(("forward", "read_out"))
    high = Check("forward", "read_out", -1.0, -0.5, 0.01, 8, bound=final)
    assert high.failure(0.1, 0.05) is not None


@pytest.mark.parametrize("pooled", [True, False])
def test_an_in_block_reads_lower_bound_holds_only_on_a_measurement_pooling_its_copies(pooled):
    """`validate.compare` given an in-block read half a power above its exponent along depth: pooled over the blocks
    (its copy count varies, `Executed.varying`) the early reads lift it, a lower bound; the last block's alone has no
    early copies, two-sided, and fails."""
    from tensor_engine.primitives.depth_read import attnres_graph
    d = derive_for(attnres_graph(), ADAM, init_independent_of=())
    key, ratios = ("forward", "read_attn0"), (1, 2, 4, 8)
    high = float(d.forward["read_attn0"].get("depth")) + 0.5
    noise = np.random.default_rng(0).standard_normal((len(ratios), 8))
    data = {r: {key: tuple(r ** high * (1 + 0.01 * noise[i]))} for i, r in enumerate(ratios)}
    floored = validate._floored(d.graph)        # the synthetic rows stand for runs on every divisor's branch
    executed = validate.Executed(tuple(np.log(ratios)), None, True, varying=frozenset({key} if pooled else ()),
                                 on_branch=floored, above_eps=floored)
    [check] = validate.compare(d.graph, d, "depth", ratios, data, executed=executed)
    assert (check.side == LOWER) is pooled
    assert (check.failure(0.1, 0.05) is None) is pooled


def test_an_early_reads_lower_bound_crosses_only_a_rising_slot():
    """The bound follows a slot whose output rises with it, its tied slots moved along: a sum's tied addend carries
    it, a denominator (degree -1) or a pinned slot (an op without a rescaling rule) stops it."""
    from fractions import Fraction
    from tensor_engine.bounds import _joint_degree
    from tensor_engine.primitives.base import Rescaling, equal
    add = Rescaling({0: Fraction(1), 1: Fraction(0)}, equal(0, 1))
    ratio = Rescaling({0: Fraction(1), 1: Fraction(-1)}, ())
    pinned = Rescaling({}, ({0: Fraction(1)},))
    assert [_joint_degree(add, 0), _joint_degree(add, 1)] == [1, 1]
    assert [_joint_degree(ratio, 0), _joint_degree(ratio, 1)] == [1, -1]
    assert _joint_degree(pinned, 0) == 0


# seeds of the fast routed run: the power rule's need on route experts / Muon
ROUTED_FAST_SEEDS = powered_seeds(56)


def test_routed_experts_run_in_the_fast_tier():
    """Route's full runs and its `stale` are slow: its experts / Muon run at ROUTED_FAST_SEEDS conforms, its members'
    first-step rows undetermined (their rank reads a routing share no one step shows: `first_step_unverified`), and
    the damped rows its ratios cross or whose eps is sized on a one-sided gradient."""
    case = _cases()["route"]
    assert dict(case.kwargs)["seeds"] == ROUTED_FAST_SEEDS
    checks, d = _case_run("route", "experts", "muon")
    crossed = first_step_crossed(d, _optimizer("muon"), "experts", dict(case.kwargs)["ratios"])
    unverified = first_step_unverified(d, _optimizer("muon"), case.graph())
    assert {("own", name) for name in ("W_gate", "W_up", "W_down")} <= unverified
    # the damped rows whose crossovers its experts' ratios cross, its eps operand's selection tail among them: at
    # P k / N = 16 the bound admits no expert move (`route.SelectionTail`)
    selected = damped_crossed(d, _optimizer("muon"), "experts", dict(case.kwargs)["ratios"])
    assert {("damped", name) for name in ("W_gate", "W_up", "W_down")} <= selected
    # a damped row is open where it crosses, or where its eps is sized on an upper-only gradient (`validate._checks`)
    open_damped = {(c.quantity, c.name): c.undetermined for c in checks
                   if c.undetermined is not None and c.quantity == "damped"}
    assert selected <= open_damped.keys() and all(key in selected or why.startswith(UPPER_ONLY_EPS)
                                                  for key, why in open_damped.items())
    assert {(c.quantity, c.name) for c in checks if c.undetermined is not None} == \
        crossed | unverified | open_damped.keys()
    assert gate([c for c in checks if c.undetermined is None], case.allowance) == ([], [])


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
                    bend = final_gain_mean(case.graph(), _optimizer(opt), dict(case.kwargs))[0].offset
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

    patch.setitem(vars(primitive), rule, shifted)       # setattr's undo leaves the bound method on the instance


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
    `source`), `derived_with`, the orders and row-floor memos, the `EVIDENCE` fields and closures: key is the entry of
    a dict field that differs, None for another field."""
    out = []
    for f in dataclasses.fields(d):
        before, after = getattr(base_d, f.name), getattr(d, f.name)
        if f.name in ("graph", "source", "derived_with", "orders_memo", "row_floors", *EVIDENCE) or callable(after):
            continue
        if isinstance(after, dict) and isinstance(before, dict):
            out += [(f.name, k) for k in before.keys() | after.keys() if not _same(before.get(k), after.get(k))]
        elif not _same(before, after):
            out.append((f.name, None))
    return out


def _same(before, after) -> bool:
    """Equal values: sets by their members (a set's repr carries its iteration order, not its contents), tuples
    entrywise (`Derivation.unattained_grads` is a pair of sets), anything else by its repr."""
    if isinstance(after, frozenset):
        return before == after
    if isinstance(after, tuple) and isinstance(before, tuple):
        return len(before) == len(after) and all(map(_same, before, after))
    return repr(before) == repr(after)


def test_derivation_differences_read_a_set_by_its_members():
    """Equal `gradient_uses` (or `unattained_grads`' sets) built in different orders are no difference; a member more
    is one."""
    class Reordered(frozenset):
        """The same members, printed in another order (as a set built another way can be)."""
        def __repr__(self):
            return f"frozenset({sorted(self, reverse=True)})"

    base = derive_for(mlp(2), ADAM)
    same = dataclasses.replace(base, gradient_uses=Reordered(base.gradient_uses))
    assert repr(same.gradient_uses) != repr(base.gradient_uses) and _differences(base, same) == []
    assert _differences(base, dataclasses.replace(base, gradient_uses=base.gradient_uses | {"x"})) == [
        ("gradient_uses", None)]
    weak, tensors = base.unattained_grads
    assert _differences(base, dataclasses.replace(base, unattained_grads=(Reordered(weak), Reordered(tensors)))) == []
    assert _differences(base, dataclasses.replace(base, unattained_grads=(weak | {"x"}, tensors))) == [
        ("unattained_grads", None)]


def _unexplained(label, baseline, base_d, checks, d, allowance) -> str | None:
    """Why a silent mutated run (``checks``, ``d``) is not explained, None if it is: the mutant is equivalent (no field
    of the derivation and no check's exponent, bound, floor or status differs), only forward, change or gradient
    entries of identically zero outputs differ, or every exponent it moved is a derived bound open on the side it
    moved to, in the baseline as well. A changed derivation moving no checked exponent is a coverage gap."""
    base = {(c.quantity, c.name): c for c in baseline}
    moved = {(c.quantity, c.name): c for c in checks if c.undetermined is None is base[c.quantity, c.name].undetermined
             and c.engine != base[c.quantity, c.name].engine}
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


def _rule_outputs(kind, rule, graph) -> set[tuple[str, str]]:
    """The (quantity, name) a ``rule`` of every ``kind`` op of ``graph`` returns: its output's change, its inputs'
    gradients, its parameter's gradient (a forward has no bound type: none)."""
    ops = [op for op in graph.ops if op.kind == kind]
    if rule == "delta":
        return {("delta", op.output.name) for op in ops}
    if rule == "backward":
        return {("grad", t.name) for op in ops for t in op.inputs}
    if rule == "param_activation":
        return {("param", op.param.name) for op in ops if op.param is not None}
    return set()


def _loosened(kind, rule, sign, axis, base_d) -> set[tuple[str, str]]:
    """The quantities a shifted rule returns where every one is, in the unmutated derivation, a bound open on the
    shift's side (an upper bound raised, a lower one lowered: still a bound, so no measurement can refute it, nor
    what the solve derives from it); empty where one is not."""
    found, side = bounds(base_d, base_d, axis, None), UPPER if sign > 0 else LOWER
    outputs = _rule_outputs(kind, rule, base_d.graph)
    return outputs if outputs and all(key in found and found[key].side == side for key in outputs) else set()


def _mutation_verdict(kind, rule, sign, axis, allowance, baseline, measure):
    """Whether this run detects the shifted rule, and any unexplained silence. Bypass the separately tested
    homogeneity guard on certified forward rules so the numerical detector runs."""
    base_checks, base_d = baseline
    with pytest.MonkeyPatch.context() as patch:
        _shifted_rule(patch, PRIMITIVES[kind], rule, Mono.of(**{axis: Fraction(sign, 2)}))
        if rule == "forward" and kind in CERTIFIED_FORWARD:
            patch.setattr(primitives, "check_forward_homogeneity", lambda *args: None)
        try:
            checks, d = _recorded(measure)
        except DerivationError:
            return True, None
    assert measured(checks) == measured(base_checks)
    # a row the unmutated run already leaves undetermined detects nothing; one only the mutant leaves undetermined (its
    # derivation no longer has the exponent the unmutated run compared) detects it, though `gate` leaves it unresolved
    open_rows = {(c.quantity, c.name) for c in base_checks if c.undetermined is not None}
    judged = [c for c in checks if (c.quantity, c.name) not in open_rows]
    level = validate.ERROR_RATE / validate.n_tests(checks)       # the full run's threshold, as production gates it
    if any(c.undetermined is not None for c in judged) or validate.gate(judged, allowance, level)[0]:
        return True, None
    label = f"{kind} {rule} {sign:+d}/2"
    reason = _unexplained(label, base_checks, base_d, checks, d, allowance)
    if reason is not None and _loosened(kind, rule, sign, axis, base_d):
        return False, None      # it only loosens bounds the unmutated derivation already gives on its side
    return False, reason


def _assert_mutation_seen(kind, rule, sign, verdicts):
    """Some run detects the mutation or every silent run is explained, subject to strict expected misses."""
    reasons = []
    for detected, reason in verdicts:
        if detected:
            reasons.clear()
            break
        if reason:
            reasons.append(reason)
    if (kind, rule, sign) in listed("primitive mutation misses"):
        expected_miss(reasons, f"{kind} {rule} {sign:+d}/2 (tests/known_misses.py)")
    assert not reasons, "; ".join(reasons)


def _mutation_id(kind, rule, sign):
    return f"{kind}-{rule}-{'up' if sign > 0 else 'down'}"


@cache
def _case_mutation(kind, rule, sign, axis, opt):
    """One mutant run's verdict, on a fresh case so the patch reaches all its derivations."""
    case = PRIMITIVES[kind].conformance_case()
    return _mutation_verdict(kind, rule, sign, axis, case.allowance, _case_run(kind, axis, opt),
                             partial(case.measure, axis, _optimizer(opt)))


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
        out.append(pytest.param(kind, rule, id=_mutation_id(kind, rule, 1), marks=_keyed(kind)))
    return out


@pytest.mark.parametrize("kind,rule", _fast_ids())
def test_primitive_case_fires_on_a_mutated_own_rule_in_its_cheapest_run(kind, rule):
    """The structural subset of the negative control: see `_assert_mutation_seen`, judged in the cheapest run only."""
    verdict = _case_mutation(kind, rule, 1, *_cheapest_run(kind))
    _assert_mutation_seen(kind, rule, 1, (verdict,))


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
    verdict = _mutation_verdict(kind, rule, sign, "width", MLP_SIZES, _mlp_run(),
                                lambda: conformance(mlp(), ADAM, "width", **MLP_KWARGS))
    _assert_mutation_seen(kind, rule, sign, (verdict,))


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
        g.loss(g.linear(g.tensors["h"], d_out, "W_main"), CROSS_ENTROPY)
    g.loss(g.linear(h, d_out, "W_out"), CROSS_ENTROPY)
    checks = conformance(g, ADAM, "width", **MLP)
    assert measured(checks) == expected_quantities(g, first_step=True)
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
def test_a_frozen_stream_input_is_read_literally_at_the_stream_start(tied):
    """Onset's stream start is a typical layer, which the blocks change; the recorded one is its input, which nothing
    does: no change is expected of it, and the run measures everything else."""
    g = deep_transformer(tied=tied)
    g.freeze("embed")
    from tensor_engine.onset import onset
    assert onset(g).change["stream"] == 1
    assert ("delta", "stream") not in expected_quantities(g)
    checks = conformance(g, ADAM, "width", ratios=(1, 2), base=TRANSFORMER, base_depth={"stream": 2}, batch=1, seq=2,
                         seeds=1)
    assert measured(checks) == expected_quantities(g, first_step=True)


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


@pytest.mark.parametrize("zero_readout", [True, False])
def test_a_decay_reaching_the_loss_only_through_a_zero_weight_is_a_structural_zero(zero_readout):
    """A nonzero weight's decay moves its output, but the loss inputs only through the readout: zero there at step one
    (`onset.changed_alone`), as a class's step whose gradient is zero; with a nonzero readout both are live."""
    g = Graph()
    h = g.act(g.linear(g.input("x", g.dim("in")), g.dim("hidden", width=1), "W_in"), "relu", name="h")
    g.loss(g.linear(h, g.dim("out"), "W_out", zero_init=zero_readout))
    zero = validate._structural_zeros(g)
    assert [zero(q, "W_in") for q in ("decay", "step", "own")] == [zero_readout] * 3
    assert not any(zero(q, "W_out") for q in ("step", "own"))     # a zero weight's decay is not measured


@copied
def _grown_branch_checks(gradient_scale: str) -> dict:
    """y = h + W_down relu(W_up h), h unit-L2 (coordinates n^-1/2), W_down zero at init, read out by W_out (archfuzz
    "normalised-stream layer before a residual MLP"): its checks by (quantity, name)."""
    g = Graph()
    n = g.dim("n", width=1)
    h = g.norm(g.linear(g.input("x", g.dim("in")), n, "W_in"), "h", gain=False, kind="l2")
    y = g.add(h, g.linear(g.act(g.linear(h, n, "W_up"), "relu", name="a"), n, "W_down", zero_init=True), "y")
    g.loss(g.linear(y, g.dim("out"), "W_out"), CROSS_ENTROPY)
    assert derive(g).forward["y"] == ONE        # W_down's grown branch
    return {(c.quantity, c.name): c for c in conformance(g, ADAM, "width", ratios=(2, 8, 32),
                                                         base={"in": 32, "n": 32, "out": 32}, batch=1, seq=1, seeds=4,
                                                         gradient_scale=gradient_scale)}


def test_a_forward_led_by_a_zero_init_weights_grown_part_is_compared_at_init():
    """The derived forward of y is W_down's grown branch, n^0; measured at init y = h, so the referee compares
    `onset.init_reading`'s n^-1/2 and the readout's n^-1 below it, at either gradient scale; at the init scale (the
    archfuzz referee's) the readout's gradient reads y at init (n^-1/2). The measurement attains each."""
    for scale in ("training", "init"):
        checks = _grown_branch_checks(scale)
        rows = [checks["forward", "y"], checks["forward", "W_out"]] + ([checks["param", "W_out"]] if scale == "init"
                                                                       else [])
        assert [c.engine for c in rows] == pytest.approx([-0.5, -1.0, -0.5][:len(rows)]), scale
        assert off(rows, MLP_SIZES) == [], scale


def _o22(check: Check) -> None:
    """The O22 row present, powered, and either conforming or below its exponent (the diagnosed init reading)."""
    failing, underpowered = gate([check], MLP_SIZES)
    assert underpowered == [], underpowered
    expect_departure(bool(failing), (check.error,), -1, str(check))


@pytest.mark.parametrize("measured,se,expected", [(-0.24, 0.008, DiagnosedMiss), (0.24, 0.008, AssertionError),
                                                   (-0.24, 0.5, AssertionError), (0.0, 0.008, None)])
def test_the_o22_xfails_expect_only_their_diagnosed_departure(measured, se, expected):
    """Below its exponent and powered: the diagnosed miss; above it, or underpowered: a failure; within: a pass."""
    check = Check("delta", "W_out", 0.0, measured, se, 4)
    if expected is None:
        _o22(check)
    else:
        with pytest.raises(expected):
            _o22(check)


@pytest.mark.xfail(strict=True, raises=DiagnosedMiss,
                   reason="owner: lead of PR 489 (todo O22): the readout's first-step change reads its input at init, "
                          "n^-1/2 below the grown branch's n^0 (measured -0.24); no first-step change reading is derived")
def test_a_readout_of_a_zero_init_weights_grown_part_changes_as_derived_at_its_first_step():
    _o22(_grown_branch_checks("training")["delta", "W_out"])


@pytest.mark.xfail(strict=True, raises=DiagnosedMiss,
                   reason="owner: lead of PR 489 (todo O22): at the training gradient scale the first-pass readout "
                          "gradient reads y at its trained size (n^0); measured at init it is n^-1/2")
def test_a_readout_of_a_zero_init_weights_grown_part_has_its_training_scale_gradient_at_the_first_pass():
    _o22(_grown_branch_checks("training")["param", "W_out"])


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


def test_declared_entry_floors_hold_on_every_executed_op():
    """`Primitive.entry_floor`: where the graph derives a floor (`base.entry_floor`), every executed entry meets it (a
    positive floor: no entry at or below zero), on every conformance case and executed grid graph; the softmax kinds,
    whose floor the fixed-member spread routing reads (`route.spreads`), among them."""
    from tests.measurable_cases import case_tapes
    from tensor_engine.primitives.base import NONNEGATIVE, entry_floor
    floored = set()
    for _, _, tape in case_tapes():
        for op, _, _, out in tape:
            floor = entry_floor(op.output)
            if floor is None:
                continue
            floored.add(op.kind)
            assert bool((out >= 0).all() if floor == NONNEGATIVE else (out > 0).all()), (op.kind, op.output.name)
    assert {"softmax", "feature_softmax", "sink_softmax"} <= floored, floored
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


@pytest.mark.parametrize("factor", [0.9, 1.1])
def test_seeds_needed_confirms_the_vector_scan_with_the_scalar_margin(monkeypatch, factor):
    scalar = validate.t_ppf
    monkeypatch.setattr(validate, "t_ppf", lambda q, df: factor * scalar(q, df))
    check, allowance, level = _check(0.0, se=0.1), 0.02, 0.05
    count = check.seeds_needed(allowance, level)
    assert count is not None
    assert check.margin(level, count) <= allowance < check.margin(level, count - 1)


def test_seeds_needed_refuses_an_allowance_whose_bound_overflows():
    """An allowance so small that (z se / allowance)^2 overflows a float is refused as more than 2^53 seeds."""
    with pytest.raises(ValueError, match="more than 2\\^53 seeds"):
        _check(0.0).seeds_needed(1e-300, 0.05)


# ----- folded cases: the only executed check of a shipped rule outside its primitive's own case -----------------------

# First steps through a feature concat (`Concat.first_step`) and a feature slice (`Reshape.first_step`) against the
# shipped execution (`validate.measure_first_step`, float64, hashed seeds). A slice's backward pads the gradient with
# zeros: its mean square is diluted by the kept fraction (claim `reshape_backward_scatter`) and the zero rows are the
# same at every use (`Stat.profile`), which a sign step reads (a linear whose output keeps a quarter has 3/4 zero
# gradient rows: its Adam gain is half of a flat signal's of the same mean square, its step a quarter of the entries).
# Error budget, for the gain and the step's Frobenius norm alike: 15% for Adam plus the sampling margin of the seeds
# (`sampling_sds`).
SLICE_CONCAT_BASE = {"in": 32, "in2": 32, "hidden": 64, "quarter": 16, "rest": 48, "narrow": 16, "joined": 80,
                     "classes": 10, "heads": 8, "head_dim": 8, "half": 4, "mid": 8, "merged": 32}
SLICE_CONCAT_SEEDS = 50
SLICE_CONCAT_SEED_BLOCK = 4     # `hashed_seeds` block (0-3: the attention, selection and signal tests')
SLICE_CONCAT_TOLERANCE = 0.15


def _slice_concat_graph(kind):
    """``sliced``: W_in's output keeps its first quarter; ``joined``: two linears concatenated (16 + 64 features) before
    a tanh."""
    g = Graph()
    hidden, classes = g.dim("hidden", width=1), g.dim("classes")
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), hidden, "W_in")
    if kind == "sliced":
        quarter = {0: (Fraction(0), Fraction(1, 4))}
        g.loss(g.linear(g.slice(h, (g.dim("quarter", width=1),), "kept", select=quarter), classes, "W_out"),
               CROSS_ENTROPY)
        return g
    a = g.linear(g.input("x2", g.dim("in2"), encoding="dense"), g.dim("narrow", width=1), "W_a")
    g.loss(g.linear(g.act(g.concat([a, h], (g.dim("joined", width=1),), "joined"), "tanh", name="act"), classes,
                    "W_out"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("kind", ["sliced", "joined"])
def test_first_steps_through_feature_slices_and_concats_match_the_executed_step(kind):
    graph = _slice_concat_graph(kind)
    sc = predict(graph, ADAM, SLICE_CONCAT_BASE, {"width": 1.0}, 1, 1)
    ms = [measure_first_step(graph, ADAM, SLICE_CONCAT_BASE, {"width": 1.0}, batch=1, seq=1, seed=s)
          for s in hashed_seeds(SLICE_CONCAT_SEEDS, SLICE_CONCAT_SEED_BLOCK)]
    k = sampling_sds(len(ms), 2 * len(sc.params))
    failures = []
    for key, p in sc.params.items():
        for name, predicted in (("gain", p.gain), ("step_fro", p.step_fro)):
            values = np.array([getattr(m, name)[key] for m in ms])
            ratio, se = predicted / values.mean(), values.std() / math.sqrt(len(values)) / values.mean()
            if k * se > SLICE_CONCAT_TOLERANCE:
                failures.append((key, name, "underpowered", se))
            elif abs(ratio - 1) > SLICE_CONCAT_TOLERANCE + k * se:
                failures.append((key, name, "off", ratio, se))
    assert not failures, failures
    if kind == "sliced":            # 48 of 64 rows identically zero, the rest at 4x the diluted mean square
        profile = sc.params[("W_in", 0)].law.delta.profile
        np.testing.assert_array_equal(profile, np.repeat([4.0, 0.0], [16, 48]))


# A group norm's coefficients against the traced module (`module_conformance`) along width: a 3x3 conv, a group norm
# and a pooled head. Finite-size allowance (`validate.off`): the pooled map's subleading terms; and the seeds giving
# every check k se within it (`validate.off`'s power rule).
GROUP_NORM_SIZES, GROUP_NORM_SEEDS = 0.15, 80


class _GroupedStack(nn.Module):
    """Bias-free, so every quantity is observed (a pre-bias output has no FX node): an affine norm's bias is a frozen
    zero, which the trace leaves out."""

    def __init__(self, width, affine):
        super().__init__()
        self.conv = nn.Conv2d(3, width, 3, padding=1, bias=False)
        self.norm = nn.GroupNorm(4, width, affine=affine)
        if affine:
            self.norm.bias.requires_grad_(False)
        self.mix = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.out = nn.Linear(width, 3, bias=False)

    def forward(self, image):
        return self.out(self.mix(F.silu(self.norm(self.conv(image)))).mean((2, 3)))


def test_group_norm_coefficients_conform_across_widths():
    build = lambda width: _GroupedStack(width, True)  # noqa: E731
    example = lambda m: (torch.randn(4, 3, 4, 4),)  # noqa: E731
    traced = trace(build, example, (8, 16), {"image": "BCHW"})
    derivation = derive_for(traced.graph, ADAM)
    checks = validate.module_conformance(build, example, traced, derivation, parameterize(derivation, ADAM), ADAM,
                                         ratios=(4, 8, 16), seeds=GROUP_NORM_SEEDS, device="cpu")
    assert {(check.quantity, check.name) for check in checks["width"]} >= {
        ("forward", "norm.weight"), ("grad", "norm.weight"), ("delta", "norm.weight"), ("forward", "mix.weight")}
    failures = [f for axis_checks in checks.values() for f in validate.off(axis_checks, GROUP_NORM_SIZES)]
    assert not failures, "\n".join(map(str, failures))


# The unit gauge's coherent forward use of a shared query / key projection stays order one; a CLT multiplier would
# instead produce width^1/2. Finite-size allowances (`validate.off`) on the coherent scale's slope over width 32..128,
# and on the CLT reading's gap to it (exactly width^1/2 in the engine), and the seeds giving each k se within them.
UNIT_RATIOS = (1, 2, 4)
UNIT_SIZES, CLT_GAP_SIZES = 0.3, 0.1
UNIT_SEEDS = 3


def _unit_forward_seeds(graph, derivation, base, target):
    """The target's forward RMS at each width ratio, per seed, in the unit gauge, and its reading
    (`validate.seed_slopes`)."""
    _, _, data, executed = measure(graph, SGD, "width", UNIT_RATIOS, base, {}, seeds=UNIT_SEEDS, derivation=derivation,
                                   gauge=UnitInit())
    return [data[r][("forward", target)] for r in UNIT_RATIOS], ("forward", target) in executed.varying


def test_unit_gauge_coherent_forward_conforms_at_three_widths():
    graph = unit(lambda: attention_graph(shared_qk=True, scale_heads=False), "scores")()
    base = {"vocab": 32, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 64, "ctx": 4}
    derivation = derive_for(graph, SGD)
    coherent, varying = _unit_forward_seeds(graph, derivation, base, "scores")
    engine = engine_slope(derivation.forward["scores"], "width", UNIT_RATIOS)
    assert engine == 0
    check = slope_checks.slope_check("forward", "scores", engine, UNIT_RATIOS, coherent, varying=varying)
    assert off([check], UNIT_SIZES) == []

    clt = derive_for(graph, SGD, Assumptions(init_coherent=()))
    clt_seeds, clt_varying = _unit_forward_seeds(graph, clt, base, "scores")
    # The readings' derived scores factors (`Derivation.factors`) differ by width^1/2; comparing paired slopes
    # avoids accepting a shared finite-width bias merely because it happens to have the convenient sign.
    gap = [[a / b for a, b in zip(c, o)] for c, o in zip(clt_seeds, coherent)]
    engine_gap = (engine_slope(clt.factors["scores"], "width", UNIT_RATIOS)
                  - engine_slope(derivation.factors["scores"], "width", UNIT_RATIOS))
    varying |= clt_varying
    assert off([slope_checks.slope_check("forward", "CLT over coherent", engine_gap, UNIT_RATIOS, gap,
                                         varying=varying)], CLT_GAP_SIZES) == []
    # no gap (the readings agree) fires, at the level of the run's two slope checks
    refuted = slope_checks.slope_check("forward", "CLT over coherent", 0.0, UNIT_RATIOS, gap, varying=varying)
    assert str(refuted) in fired([check, refuted], CLT_GAP_SIZES)


# Exchange certificates (`exchange.certify`), executed: the exchanged points' rules trained through `GraphModel` and
# `EngineOptimizer` give one loss trajectory where the certificate fires.
EXCHANGE_BASE = {"vocab": 16, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32}


def _exchange_points(graph, optimizer):
    """The derivation, and its exchange at each order's maximal point."""
    d = derive_for(graph, optimizer)
    (traded,) = d.exchanges
    return d, [exchange.order_point(d, optimizer, Assumptions(), (), None, traded, k) for k in range(traded.orders)]


def _exchange_losses(d, rules, optimizer, shape, steps=6, scale=1.0, degree=1):
    """The loss before each of ``steps`` steps (lr 0.1 / ``scale`` ** ``degree`` on the loss times ``scale``: for a
    step of that gradient degree, the same unclipped dynamics on gradients ``scale`` times larger; eps 1e-3, decoupled
    weight decay 0.1), in float64."""
    dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        torch.manual_seed(0)
        model = GraphModel(d.graph, d, rules, shape)
        opt = EngineOptimizer(param_groups(model, 0.1 / scale ** degree, 1e-3, optimizer=optimizer,
                                           base_weight_decay=0.1, base_betas=(0.9, 0.99)))
        out = []
        for step in range(steps):
            torch.manual_seed(100 + step)
            inputs = _inputs(d.graph, shape, 2, 4)
            targets = torch.randint(0, _classes(d.graph, shape), (2, 4))
            opt.zero_grad()
            loss = mean_loss(d.graph, model(None, inputs=inputs)[0], targets, 2)
            (loss * scale).backward()
            opt.step()
            out.append(loss.item())
        return out
    finally:
        torch.set_default_dtype(dtype)


def _exchange_gap(a, b) -> float:
    return max(abs(x - y) / abs(x) for x, y in zip(a, b))


def test_certified_points_train_identically_at_two_depths():
    """Fourth-power depth ratios make the quarter-power gain shifts binary: identical loss trajectories.
    The check can fire: the order's point with one coefficient of a moved gain left at the
    midpoint's departs."""
    d, others = _exchange_points(DERIVATION_GRAPHS["deep_alpha_half"](), ADAM)
    assert d.exchange_certificates
    rules = parameterize(d, ADAM)
    for ratio in (1 / 16, 16):
        shape = Shape(EXCHANGE_BASE, _ratios("depth", ratio), {"stream": 2})
        mid = _exchange_losses(d, rules, ADAM, shape)
        for other in others:
            assert mid == _exchange_losses(other, parameterize(other, ADAM), ADAM, shape)
    other = parameterize(others[0], ADAM)
    broken = {**other, "q_norm": replace(other["q_norm"], lr=rules["q_norm"].lr)}
    assert _exchange_gap(mid, _exchange_losses(others[0], broken, ADAM, shape)) > 1e-6


# Source lineage (`tensor_engine.lineage`) of multi-head latent attention, executed: weights and values both map the
# fixed-size latent, so they meet at each key (E[p_s v_s] does not vanish with T) and the average over the keys is a
# coherent sum, Theta(1) in T as executed (the CLT reading's T^-1/2 is off); values of a latent of an independent input
# average down by T^-1/2, as executed. Finite-size allowance (`validate.off`): positions 16-256 around a weighted read,
# its subleading terms; and the seeds giving the check k se within it (`validate.off`'s power rule).
READ_SIZES, READ_SEEDS = 0.15, 24


def _read_conformance(graph, axis: str, base: dict, out: str, **kwargs):
    """The engine's and the executed exponent of ``out``'s RMS along ``axis`` at init (`validate.conformance`)."""
    checks = conformance(graph, ADAM, axis, ratios=(1, 4, 16), base=base, batch=4, seeds=READ_SEEDS,
                         gradient_scale="init", **kwargs)
    return next(c for c in checks if (c.quantity, c.name) == ("forward", out))


def test_mla_with_a_fixed_size_latent_reads_a_growing_sequence_coherently():
    found = correlated_operands(_mla())[0]
    assert [str(c) for c in found] == [_correlated("o", "attend", "probs", "W_vb", "W_a") + _coherent("seq")]
    assert coherent_average_names(derive_for(_mla(), ADAM).assumptions) == ("o",)
    assert coherent_average_names(derive_for(_mla(own_values=True), ADAM).assumptions) == ()
    base = {"width": 16, "latent": 4, "heads": 1, "hd": 8, "vocab": 64, "out": 3}
    for graph, engine in ((_mla(), 0), (_mla(own_values=True), -0.5)):
        check = _read_conformance(graph, "seq", base, "o", seq=16, positions=Mono.of(seq=1))
        assert check.engine == pytest.approx(engine) and validate.off([check], READ_SIZES) == []


# Primitive Lipschitz bounds (`lipschitz`, `Primitive.bound`) hold at random points and at the worst points a gradient
# ascent on the ratio finds, on a model of `test_lipschitz`'s corpus.
def _broken(m, name: str) -> list[str]:
    """The ops whose bound fails between their executed inputs and perturbed ones (inputs and weight), at random points
    or at the worst points a gradient ascent on the ratio finds, or whose magnitude bounds fail at either; an op is
    skipped only where its own rule is unbounded."""
    failures = []
    for op, _, reasons in survey(name):
        if reasons:
            continue
        change, magnitude = OpCheck(m.model, op, m.values, m.certificate, m.seq).worst(trials=6, steps=25)
        if change > LIPSCHITZ_TOL or magnitude > LIPSCHITZ_TOL:
            failures.append(f"{op.kind} {op.output.name}: change ratio {change:.6g}, magnitude ratio {magnitude:.6g}")
    return failures


def test_primitive_bounds_hold():
    failures = _broken(made("mlp"), "mlp")
    assert not failures, "\n".join(failures)


# Granularity (fine-grained experts: N and k grow, each expert's hidden width shrinks) along the routed down projection
# of a member-private hidden, at the init reading (`GRANULARITY_INIT`).
GRANULARITY_INIT = Assumptions(gradient_scale="init")       # a first step measured at init


def _granularity_checks_bound() -> int:
    """The most statistical checks one test of this kind makes: a slope margin and a law's F on each forward and change
    row of the largest graph measured (`moe_block`), each Bonferroni share of the family's rate (`GRANULARITY_LEVEL`)."""
    graph = moe_block("sqrt_softplus", shared_act="softplus")
    return 2 * sum(quantity in ("forward", "delta") for quantity, _ in expected_quantities(graph))


# each statistical check's false-alarm rate under its null: gate 1a.1's whole rate (`claims.SPENT_LEVEL`'s two shares)
# over the most checks one test makes (Bonferroni)
GRANULARITY_LEVEL = float(SPENT_LEVEL.value("fail") + SPENT_LEVEL.value("pass")) / _granularity_checks_bound()


class _Measured(dict):
    """`measure`'s per-ratio data with the floored divisors' evidence of its runs (`Executed`), which a reread of the
    same measurement under another derivation (`_row`) carries."""
    def __init__(self, data, executed):
        super().__init__(data)
        self.executed = executed


def _granularity_measured(graph, optimizer, axis: str, ratios, base: dict, *, seeds: int, batch: int, seq: int,
                          assumptions=GRANULARITY_INIT):
    """The derivation (by default at the init reading), its checks along ``axis`` and the per-seed RMS ({ratio: {key:
    [seeds]}})."""
    d, rules, data, executed = measure(graph, optimizer, axis, ratios, base, {}, batch=batch, seq=seq, seeds=seeds,
                                       assumptions=assumptions)
    checks = compare(d.graph, d, axis, ratios, data, rules, executed=executed)
    return d, _Measured(data, executed), {(c.quantity, c.name): c for c in checks}


def _row(graph, derivation, axis: str, ratios, data, key):
    """``key``'s check against another derivation of the same graph, on the same measurement (every one here runs
    batch x positions > 1 uses: not a first one-use step; one layer, so no pooled copies vary: the paired reading)."""
    (check,) = compare(graph, derivation, axis, ratios, {r: {key: data[r][key]} for r in ratios},
                       executed=Executed(tuple(np.log(np.array(ratios, dtype=float))), None, True,
                                         on_branch=data.executed.on_branch, above_eps=data.executed.above_eps,
                                         off_branch=data.executed.off_branch))
    return check


def _judged(check, derivation, axis: str, ratios, data):
    """(why the crossovers along ``axis`` leave a forward or change row undetermined, else None; its slope check; its
    judged low-side fit, None where no crossover moves it) by the gate's own rule (`coord.row_law`, `coord.slope_check`,
    `coord.law_fit`, `coord.fit_passes`) at SMALL_SIZES plus the slope's margin and GRANULARITY_LEVEL: two-sided where
    no crossover moves it (`Derivation.crossover_reach`), else one-sided below (above) where they lower (raise) it,
    with their joint law fitted per seed (a mix's against its stated null set; a mix of several gaps undetermined),
    normalised by its own seeds (`coord.low_side`'s pilot mode: no level is claimed, and its error can only fail a
    correct row, never pass a wrong one). The measured passes hold the selections, so the rows are ``derivation``'s
    held reading (`validate.held_reading`)."""
    reached = held_reading(derivation).crossover_reach(axis).get((check.quantity, check.name), ())
    direction, _, _, undetermined, _ = row_law(reached)
    if undetermined:
        return undetermined, False, None
    seeds = [list(s) for s in zip(*(data[r][check.quantity, check.name] for r in ratios))]
    row = {"quantity": check.quantity, "tensor": check.name, "direction": direction, "predicted": check.engine,
           "measured": check.measured, "slope": {"se": check.se, "seeds": len(seeds)}}
    slope = slope_check(row).failure(SMALL_SIZES, GRANULARITY_LEVEL) is None
    if direction is None:
        return None, slope, None
    undetermined, fits, _ = law_fit(reached, check.engine, ratios, seeds)
    if undetermined:
        return undetermined, slope, None
    (fit,) = fits
    fit_passes(fit, GRANULARITY_LEVEL, GRANULARITY_LEVEL)
    return None, slope, fit


def _holds(check, derivation, axis: str, ratios, data) -> bool:
    """Whether a forward or change row conforms to ``derivation`` (`_judged`): determined, its slope check holds and
    its law fits with a leading coefficient significantly positive."""
    undetermined, slope, fit = _judged(check, derivation, axis, ratios, data)
    return undetermined is None and slope and (fit is None or fit["passed"])


@contextlib.contextmanager
def _aligned_members():
    """The route's reading of values that are not member-private (`route.member_values` false): every member's change
    summed aligned, the reading before task 37."""
    from tensor_engine.primitives import route as module
    saved, module.member_values = module.member_values, lambda op: False
    try:
        yield
    finally:
        module.member_values = saved


def _private_down_projection_block() -> Graph:
    """A routed down projection of a member-private hidden (each member's own silu(W_u x)). The scores are a fixed
    i.i.d. input, so the routed change is the members' term. Derived at the measured counts (`at_measurement`,
    reference k = 2)."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    ff = g.dim("ff", width=1, granularity=-1)
    experts = g.dim("experts", base_size=1, experts=1, granularity=1)
    topk = g.dim("topk", base_size=1, granularity=1)
    h = x = g.input("x", d, encoding="dense")
    scores = g.act(g.input("logits", experts, encoding="dense"), "sqrt_softplus", "scores")
    u = g.act(g.grouped(g.norm(x, "ln"), experts, ff, "W_u"), "silu", "u")
    g.freeze("ln", "W_u")
    h = g.add(h, g.route(scores, g.grouped(u, experts, d, "W_down"), experts, topk, "routed"), "res")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed"), CROSS_ENTROPY)
    return g


def test_granularity_conformance_member_input():
    """On a member-private input the members' sign fluctuations add as sqrt(k): the routed change conforms and the
    aligned reading fails (6 seeds: its fits' a / spread measured >= 19, power ~1 at the level). Four sizes, the tied
    rows' path mix to second order (`coord.law_drops`)."""
    base = {"vocab": 64, "d_model": 32, "ff": 64, "experts": 4, "topk": 2}
    ratios, key = (4, 8, 16, 32), ("delta", "routed")
    graph = _private_down_projection_block()
    d, data, checks = _granularity_measured(graph, ADAM, "granularity", ratios, base, seeds=6, batch=16, seq=16)
    routed = checks[key]
    assert _holds(routed, d, "granularity", ratios, data), routed
    with _aligned_members():
        aligned = derive_for(copy.deepcopy(d.graph), ADAM, GRANULARITY_INIT)
    assert not _holds(_row(graph, aligned, "granularity", ratios, data, key), aligned, "granularity", ratios, data)


# A stack through a crossed init (hourglass's merge and split inits, solved jointly): every forward and change conforms
# along both widths. Finite-size allowance (`validate.off`): base widths 32-64 up to x8 through norms and residual
# streams, where subleading terms bend a per-step change's slope (measured up to 0.29 off, hourglass); and the seeds
# giving each run's checks k se within it (`validate.off`'s power rule).
STACK_SIZES, STACK_SEEDS = 0.35, 8


def _stack_gate(graph, optimizer, base):
    """Check each axis's forward and change at STACK_SIZES using one derivation at the measurement counts; the only
    rows without an exponent are the changes its first step's eps damping crosses (`validate.first_step_eps_crossed`)."""
    counted = validate.at_measurement(graph, base, {}, batch=validate.BATCH, seq=validate.SEQ)
    d = derive_for(counted, optimizer, init_independent_of=("depth",))
    ratios = (1, 2, 4, 8)

    def gate(axis):
        checks = validate.conformance(graph, optimizer, axis, ratios=ratios, base=base, base_depth={},
                                      seeds=STACK_SEEDS, derivation=d)
        checks = validate.expect([c for c in checks if c.quantity in ("delta", "forward")], (), axis)
        changes = {(c.quantity, c.name) for c in checks if c.quantity == "delta"}
        assert {(c.quantity, c.name) for c in checks if c.undetermined is not None} == \
            validate.first_step_eps_crossed(d, optimizer, axis, ratios).keys() & changes
        assert validate.off([c for c in checks if c.undetermined is None], STACK_SIZES) == []
        return checks

    return gate


def test_the_crossed_init_conforms():
    gate = _stack_gate(hourglass(), ADAM, {"a": 32, "b": 32, "in": 8, "out": 8})
    for axis in ("outer", "inner"):
        gate(axis)


def test_adam_tangent_orbit_runs_on_the_shipped_step():
    """`decay_adam_tangent_orbit` on the shipped Adam step with coupled decay: from the orbit's state at t (stationary
    buffers, bias corrections at their limit 1, i.e. zero beta products), with autograd's gradient of
    F = log(y^2 / x^2) / 2, one step gives the orbit's state at t + 1. Adam from zero buffers is not the orbit. The
    claim's identity proves the loss's gradient, not only the vector field it names."""
    from tensor_engine.claims import DECAY_ADAM_TANGENT_ORBIT
    assert "HasDerivAt (fun x' : ℝ => Real.log (y ^ 2 / x' ^ 2) / 2) (-1 / x) x" in DECAY_ADAM_TANGENT_ORBIT.lean_identity
    eps = 0.25
    a, eta, beta1, beta2 = 0.5, 0.1, 0.5, 0.75
    kappa = (1 - beta1) / (1 + beta1)
    c, d = eta / (1 - a), eta * kappa / (1 + a)
    H, b = 2 * c / (1 + math.sqrt(1 + 4 * eps * c)), 2 * d / (1 + math.sqrt(1 + 4 * eps * d))
    weight = torch.zeros(1, 2, dtype=torch.float64, requires_grad=True)
    opt = EngineOptimizer([{"optimizer": ADAM, "betas": (beta1, beta2), "params": [weight], "lr": eta,
                            "weight_decay": (1 - a) / eta, "direction": "adam", "eps": eps}])
    sign = lambda t: (-1.0) ** t
    point = lambda t: torch.tensor([[H, sign(t) * b]], dtype=torch.float64)
    first = lambda t: torch.tensor([[-1 / H, kappa * sign(t) / b]], dtype=torch.float64)
    second = torch.tensor([[1 / H ** 2, 1 / b ** 2]], dtype=torch.float64)
    # every quantity is at most 16 roundings deep, and the alternating coordinate's two cancellations (its buffer and
    # its decayed step) each lose at most a factor 1 + 2 max(a, beta1) = 2: 4 * 16 ulps
    tol = 64 * 2.0 ** -53
    for t in range(1, 5):
        with torch.no_grad():
            weight.copy_(point(t))
        opt.state[weight] = {"t": t, "m": first(t - 1), "v": second.clone(), "m_beta_product": 0.0,
                             "m_constant_beta": None, "v_beta_product": 0.0, "v_constant_beta": None}
        x, y = weight[0, 0], weight[0, 1]
        (weight.grad,) = torch.autograd.grad(torch.log(y ** 2 / x ** 2) / 2, weight)
        opt.step()
        state = opt.state[weight]
        for executed, orbit in ((weight.detach(), point(t + 1)), (state["m"], first(t)), (state["v"], second)):
            assert ((executed - orbit).abs() <= tol * orbit.abs()).all(), (executed, orbit)


# Kimi K3's regime (heads grow with width, head dim fixed): every forward / gradient / parameter-gradient /
# per-step-change slope within the allowance of the engine. Finite-size allowance (`validate.off`): d 64-1024 with
# heads 4-64 at a fixed head dim, the scan's subleading terms; and the seeds giving every check k se within the
# allowance (`validate.off`'s power rule).
HEADS_SIZES = 0.2
HEADS_SEEDS = 10
HEADS_KWARGS = dict(ratios=(1, 4, 16), base={"in": 16, "d": 64, "heads": 4, "dk": 16, "dv": 16, "hv": 64, "out": 16},
                    batch=1, seq=16, seeds=HEADS_SEEDS, gradient_scale="init")


def test_heads_regime_conforms():
    """Under Adam no class meets the first step's rank crossover (`validate.first_step_crossings`) inside the ratios."""
    checks = conformance(_kda_graph(head_dim_grows=False), ADAM, "width", **HEADS_KWARGS)
    assert measured(checks) == expected_quantities(_kda_graph(head_dim_grows=False), first_step=True)
    graph = validate.at_measurement(_kda_graph(head_dim_grows=False), HEADS_KWARGS["base"], {},
                                    batch=HEADS_KWARGS["batch"], seq=HEADS_KWARGS["seq"])
    d = derive_for(graph, ADAM, init_independent_of=("depth",))
    crossed = first_step_crossed(d, ADAM, "width", HEADS_KWARGS["ratios"])
    assert not crossed
    assert {(c.quantity, c.name) for c in checks if c.undetermined is not None} == crossed
    assert off([c for c in checks if c.undetermined is None], HEADS_SIZES) == []


# Accumulation precision (`precision.accumulation`): repeated positive terms (Higham-Mary's constant vectors) summed
# with every partial sum rounded to fp16 reach the derived worst exponent K under round to nearest; each slope over
# independent seed sets rejects the exponent of the other rounding with power. Slopes are log-log over 5 sizes (a
# factor 16) of an rms over 512 rows, read through `tests/slope_null.py`.
ACCUMULATION_ROWS = 512


def _fp16_exponents():
    """(error, worst) exponents along the sum's length of fp16 accumulation, as the engine derives them for each
    rounding."""
    d = derive(prenorm_attention_block())
    out = {}
    for rounding in ("nearest", "stochastic"):
        entry = next(e for e in accumulation_errors(d, FP16, rounding, {("ln", "mean square"): 32})
                     if (e.op, e.sum.what) == ("ln", "mean square"))
        out[rounding] = float(entry.error.exponent.get("width")), float(entry.worst.exponent.get("width"))
    return out


def test_adversarial_same_sign_terms():
    """Round to nearest attains the derived worst exponent K and stays under the worst-case bound u K."""
    lengths = [32, 64, 128, 256, 512]
    error_e, worst_e = _fp16_exponents()["nearest"]
    curves = []
    for first in range(SETS):
        errors = []
        for k in lengths:
            gen = torch.Generator().manual_seed(1000 * first + k)
            terms = (0.5 + 0.5 * torch.rand(ACCUMULATION_ROWS, 1, dtype=torch.float64, generator=gen)).expand(
                ACCUMULATION_ROWS, k)
            exact = terms.sum(1)
            error = (recursive_sum(terms, torch.float16, False) - exact).abs().mean() / exact.pow(2).mean().sqrt()
            assert float(error) <= float(FP16.unit_roundoff) * k
            errors.append(float(error))
        curves.append(errors)
    mean = Mean.of([slope(lengths, curve) for curve in curves])
    assert mean.rejects(error_e, at=worst_e), (mean, worst_e, error_e)
    assert not misses({None: mean}, {None: worst_e}, {}), mean


# The shipped optimizer clips a full MLA logit through its additive NoPE/RoPE structure (Kimi K2).
def test_kimi_k2_mla_qk_clip_follows_the_decoupled_split():
    from tensor_engine.frontend import _build_check_graph
    from tensor_engine.score_clip import ScoreClip, clip_plan

    torch.manual_seed(4)
    replica = kimi.KimiK2MLA()
    traced = trace(lambda width: kimi.KimiK2MLA(width), lambda model: (torch.randint(0, 64, (2, 8)),),
                   (32, 64), {"idx": "BT"})
    model, _ = _build_check_graph(traced, replica)
    score = next(op for op in traced.graph.ops if of(op).bilinear_score)
    plan = clip_plan(traced.graph, score)
    shares = {name.removesuffix(".weight"): share for name, _, share, _ in plan.entries}
    assert shares == {name: float(share) for name, share in KIMI_K2_MLA_QK_CLIP.items() if share}

    tokens = torch.randint(0, 64, (3, 8), generator=torch.Generator().manual_seed(7))
    _, recorded = model(tokens, record=True)
    before_logits = recorded[score.output.name][0]
    before_max = before_logits.abs().amax(dim=(0, 1, 2))
    tau = 0.7 * before_max.max().item()
    clip = ScoreClip(model, tau=tau)
    before = {name: model.params[model.key(f"{name}.weight", 0)].clone()
              for name in KIMI_K2_MLA_QK_CLIP}
    model(tokens)[0][0].sum().backward()
    optimizer = EngineOptimizer([{"optimizer": SGD, "betas": (0.9, 0.99), "params": list(model.parameters()), "lr": 0.0,
                                  "direction": "sgd"}],
                                score_clip=clip)
    optimizer.step()

    eta = (tau / before_max).clamp(max=1.0)
    for name, share in KIMI_K2_MLA_QK_CLIP.items():
        parameter = model.params[model.key(f"{name}.weight", 0)]
        expected = before[name] if not share else before[name].view(4, -1, 32) * eta.pow(float(share))[:, None, None]
        assert torch.allclose(parameter.view_as(expected), expected)
    _, recorded = model(tokens, record=True)
    after_max = recorded[score.output.name][0].abs().amax(dim=(0, 1, 2))
    assert torch.allclose(after_max, before_max.clamp(max=tau), rtol=1e-6, atol=1e-8)
    assert after_max.max().item() == pytest.approx(tau, rel=1e-6)


# A broadcast stack of heads (growing count, fixed head_dim) read by a class readout: one member's sqrt(max(rows,
# cols)) is width's, the stacked matrix's heads x head_dim's.
PER_HEAD_BASE, PER_HEAD_BATCH, PER_HEAD_SEQ = {"width": 32, "heads": 16, "head_dim": 4, "classes": 16}, 2, 16


def _per_head_graph():
    graph = Graph()
    width, heads = graph.dim("width", width=1), graph.dim("heads", heads=1)
    head_dim, classes = graph.dim("head_dim"), graph.dim("classes")
    q = graph.grouped(graph.input("x", width, encoding="dense"), heads, head_dim, "query")
    graph.loss(graph.linear(q, classes, "readout"), CROSS_ENTROPY)
    return graph


def test_per_head_unit_rms_executes_member_by_member():
    """The shipped step of each preset's stack member is gamma sqrt(max(rows, cols)) NS(M) of that member alone; the
    stacked matrix's step (another multiplier and cross-head orthogonalisation) is not it."""
    graph, base, batch, seq = _per_head_graph(), PER_HEAD_BASE, PER_HEAD_BATCH, PER_HEAD_SEQ
    for optimizer, gamma in ((DEEPSEEK_V41, 0.18), (BLOCK_UNIT_RMS, 0.2)):
        model, inputs = validate._model_and_inputs(graph, optimizer, base, {}, batch=batch, seq=seq, seed=0,
                                                   base_depth=None, data=None, derivation=None, init_independent_of=())
        logits, _ = model(None, inputs=inputs)
        validate.mean_loss(graph, logits, None, batch).backward()
        opt = EngineOptimizer(param_groups(model, 1e-2, 1e-8, optimizer=optimizer, base_betas=(0.9, 0.99)))
        group = next(g for g in opt.param_groups if g["name"] == "query__0")
        assert isinstance(group["transform"], UnitRMS)
        (weight,) = group["params"]
        before = weight.detach().clone()
        grad = weight.grad
        momentum = (1 + group["transform"].inner.momentum) * grad      # the first Nesterov step: G + mu M, M = G
        rows, cols = grad.shape[1:]
        lr, eps = group["lr"], group["eps"]
        expected = lr * gamma * math.sqrt(max(rows, cols)) * torch.stack(
            [orthogonalise(member, eps=eps) for member in momentum])
        whole = momentum.flatten(0, 1)
        flat_step = lr * gamma * math.sqrt(max(whole.shape)) * orthogonalise(whole, eps=eps)
        opt.step()
        change = before - weight.detach()
        roundoff = 8 * torch.finfo(change.dtype).eps * (before.abs() + expected.abs()).max().item()
        torch.testing.assert_close(change, expected, rtol=0, atol=roundoff)
        assert not torch.allclose(change, flat_step.view_as(change), rtol=0, atol=roundoff)


def test_per_head_unit_rms_conforms_to_ratio_16():
    """The stack's measured forward, gradient, change, parameter, step and damped-row (UnitRMS's eps) slopes under
    BLOCK_UNIT_RMS match the derivation."""
    checks = validate.conformance(_per_head_graph(), BLOCK_UNIT_RMS, "width", ratios=(1, 2, 4, 8, 16),
                                  base=PER_HEAD_BASE, batch=PER_HEAD_BATCH, seq=PER_HEAD_SEQ, seeds=12,
                                  gradient_scale="init")
    query = [check for check in checks if check.name == "query"]
    assert {check.quantity for check in query} == {"forward", "grad", "delta", "param", "update", "own", "damped"}
    assert validate.off(query, validate.SMALL_SIZES) == []
