"""Every premise check fires on a planted violation of what it checks, through the shipped path, and passes a
clean control: the registry covers `premise_checks.CHECKS` exactly; each entry's planted model must be refuted (or,
for a check that can only show its premise, left unconfirmed) at exactly the planted sites, and its clean model held
(a statistical test's: not rejected) with every clean site read, so a check that always refutes (or never passes)
fails here. A check no feasible build can pass says so (`NO_CLEAN_CASE`) in place of a clean control."""
import math
import re
from fractions import Fraction

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, ADAM_MINI, SHAMPOO, Sphere, derive_for, premise_checks
from tensor_engine.assumptions import (BOUNDED_RADIAL_SHARE, DENSE_GRADIENT_SUPPORT, FIXED_NORM_GROUP_ENTRIES,
                                       LOSS_INVARIANT_PARAMETER, NORM_EPS_DOMINANCE, SPREAD_ATTENTION,
                                       UNCORRELATED_COPY_GRADIENTS, UNIFORM_IDS, UNREACHED_PARAMETER, USE_POSITIONS,
                                       USE_SUM_NONCANCELLATION, ZERO_PRODUCTS, DataLaw, Stated)
from tensor_engine.calculus import (BLOCK_SECOND_MOMENT, CAPPED_RANK_GRADIENT, DAMPING_ABOVE_ROUNDOFF,
                                    FULL_RANK_GRADIENT, RANK_ONE_GRADIENT)
from tensor_engine.formats import BF16, E4M3
from tensor_engine.graph import Graph
from tensor_engine.liveness import LOSS_READS_ALL
from tensor_engine.model_zoo import models as M
from tensor_engine.newton_schulz import NEWTON_SCHULZ_LINEAR_GAIN, ORTHOGONAL_LINEAR_BRANCH, ROW_BLOCK_SATURATION
from tensor_engine.parts import GRADIENT_FREE_SLICE, LOSS_INVARIANT_SLICE, gradient_free_parts, slices_of
from tensor_engine.precision.rounding import NORMAL_RANGE, rounding_noise
from tensor_engine.primitives import of
from tensor_engine.primitives.base import Sums, UndeclaredSums
from tensor_engine.primitives.depth_push import UNCORRELATED
from tensor_engine.primitives.mix import ORTHOGONAL_TERMS
from tensor_engine.primitives.position_reduce import INDEPENDENT_POSITIONS
from tensor_engine.primitives.residual import UNCORRELATED_WRITES
from tensor_engine.primitives.route import UNCORRELATED_MEMBERS
from tensor_engine.primitives.shortconv import TAP_INDEPENDENCE
from tensor_engine.primitives.norm import NORM_STATISTIC_AT_MEAN
from tensor_engine.primitives.sinkhorn import BOUNDED_LOGITS
from tensor_engine.provenance import UNCORRELATED_COORDINATES
from tensor_engine.sde import TrainingScale
from tensor_engine.solve import COPY_COMMON_PREFIX, upstream_params
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_model import GraphModel
from tensor_engine.update_norms import DENSE_RANK_ONE_FACTOR
from tensor_engine.validate import BATCH, SEQ, Outcome, ShippedModel, Stepped, Stepping
from tensor_engine import MUON
from tensor_engine.calculus import Chain, Elementwise
from tensor_engine.filter_transforms import ADEMAMIX, ADEMAMIX_SLOW_BOUND, AdEMAMix
from tensor_engine.calculus import RANK_READING, TANGENT_STEP, Orthogonal
from tensor_engine.capture import CENTERED_REMAINDER
from tensor_engine.exponents import Mono
from tests.derivation_grid import _rank_graph
from tensor_engine.newton_schulz import orthogonal_saturated_branch
from tensor_engine.relative import LAMB, RELATIVE_WEIGHT_SCALE
from tensor_engine.update_norms import ADAFACTOR, UPDATE_CLIPPING, Clipped
from tensor_engine.premise_checks import (block_second_moment, bounded_radial_share, buffers_coincide,
                                          capped_rank_gradient, damping_above_roundoff, dense_gradient_support,
                                          dense_rank_one_factor, fixed_norm_group_entries, full_rank_gradient,
                                          gradient_free_slice, loss_invariant_slice, loss_reads_all,
                                          norm_eps_dominance, normal_range, orthogonal_linear_branch,
                                          rank_one_gradient, regular_parameter_map, row_block_saturation,
                                          spread_attention, uncorrelated_coordinates,
                                          uncorrelated_copy_gradients, uncorrelated_writes, uniform_ids,
                                          unreached_parameter, use_sum_noncancellation)
from tests import test_dense_gradient_support_check as support
from tests import test_exact_base_build_check as exact
from tests import test_first_step_check as first_step
from tests import test_gradient_checks as grad
from tests import test_gradient_spectrum_check as spectrum
from tests import test_init_uncorrelated_check as uncorrelated
from tests import test_input_maps_check as maps
from tests import test_norm_eps_dominance as eps
from tests import test_structural_premise_checks as premises
from tests import test_uncorrelated_terms_check as terms
from tests import test_use_sum_noncancellation as use_sum
from tests.derivation_grid import BASE, STACK
from tests.premise_fixtures import FUSED_SIZES, MLP, dense_mlp, shipped
from tests.test_lineage import _over_two
from tests.test_liveness import fused_attention_graph


def _norm_eps(value):
    return lambda monkeypatch: (norm_eps_dominance(eps._shipped(eps._norm_mlp("rms", value), eps.NORM_MLP, batch=4,
                                                                seq=4)), {"norm"})


def _structural_zero(monkeypatch):
    """A fused map's unread fourth part: dead in both W_qkv and b_qkv, rows no slice reads, so none derived dead."""
    graph = fused_attention_graph(parts=4)
    return dense_gradient_support(shipped(graph, {**FUSED_SIZES, "fused": 16})), {"W_qkv", "b_qkv"}


def _invariant_slice(rows):
    """The fused qkv bias's derived dead rows (its key third), or ``rows`` planted in their place."""
    def reading(monkeypatch):
        model = shipped(fused_attention_graph(), FUSED_SIZES)
        if rows is not None:
            model.derivation.dead_rows = {"b_qkv": rows}
        return loss_invariant_slice(model), {"b_qkv"}
    return reading


def _dense_support(monkeypatch):
    return dense_gradient_support(shipped(dense_mlp(), MLP)), {"W_in", "W_out"}


def _radial(edit):
    return lambda monkeypatch: (bounded_radial_share(shipped(dense_mlp(radial=True), MLP, edit=edit)), {"norm"})


def _ids(data):
    return lambda monkeypatch: (uniform_ids(shipped(M.transformer(), BASE, {}, data=data, inputs_are_data=True)),
                                {"embed"})


def _zipf() -> DataLaw:
    law = np.arange(1, BASE["vocab"] + 1) ** -1.2
    return DataLaw(tokens=tuple(map(float, law / law.sum())))


def _query_init(factor: float):
    def read(monkeypatch):
        model = shipped(M.transformer(), BASE, {}, inputs_are_data=True)
        linear = type(of(next(op for op in model.derivation.graph.ops if op.output.name == "W_q0")))
        init = linear.init
        monkeypatch.setattr(linear, "init", lambda self, op, shape, scale, ctx:
                            init(self, op, shape, scale, ctx) * (factor if op.param.name == "W_q0" else 1.0))
        return spread_attention(model), {"probs0", "attn0"}
    return read


def _activation(act):
    return lambda monkeypatch: (use_sum_noncancellation(use_sum._shipped(act)), {"W_in", "W_out"})


def _rotated_coordinates(monkeypatch):
    model = shipped(M.deep_transformer(modern=True), BASE, STACK, inputs_are_data=True)
    return uncorrelated_coordinates(model), uncorrelated._sites(model.derivation, uncorrelated_coordinates)


def _random_writes(monkeypatch):
    model = shipped(M.prenorm_mlp_stack(stream="normalized"), uncorrelated.STACK_BASE, STACK, inputs_are_data=True)
    return uncorrelated_writes(model), {"res"}


def _separated_copies(monkeypatch):
    """The deep modern transformer's norm gains, read over their heads' copies (`_differing_copies`' one gain, its
    copies coupled through a 4-copy loss at this build, is no clean control at seed-level power)."""
    model = shipped(M.deep_transformer(modern=True), BASE, STACK, inputs_are_data=True)
    return uncorrelated_copy_gradients(model), {"q_norm", "k_norm"}


def _group(size):
    return lambda monkeypatch: (fixed_norm_group_entries(shipped(exact.undeclared_group_graph("rms"), {"d": size}, {})),
                                {"norm"})


def _buffers(layer_dependent):
    def read(monkeypatch):
        if layer_dependent:
            executed = GraphModel.fixed_buffer
            monkeypatch.setattr(GraphModel, "fixed_buffer",
                                lambda self, name, layer: executed(self, name, layer) + layer)
        return buffers_coincide(exact._shipped_buffers(exact.ONES)), {"res_c"}
    return read


def _side(reads):
    return lambda monkeypatch: (unreached_parameter(exact.side_module(reads=reads)), {"side.weight"})


def _map(constant):
    """cos(g - 1) traced at g = 0 (f' = sin 1), its graph's constant ``constant`` (None: the traced one)."""
    return lambda monkeypatch: (regular_parameter_map(maps.mapped(lambda g: torch.cos(g - 1), 0.0, constant)[1]),
                                {"mul"})


def _dead_block_slice(monkeypatch):
    return block_second_moment(shipped(fused_attention_graph(), FUSED_SIZES, optimizer=ADAM_MINI)), {"b_qkv"}


def _dense_blocks(monkeypatch):
    return block_second_moment(shipped(dense_mlp(), MLP, optimizer=ADAM_MINI)), {"W_in", "W_out"}


def _loss_positions(last_only):
    def read(monkeypatch):
        if last_only:
            support.last_position_only(monkeypatch)
        return loss_reads_all(shipped(dense_mlp(), MLP, optimizer=ADAM)), {"W_out"}
    return read


def _full_rank(edit):
    return lambda monkeypatch: (full_rank_gradient(shipped(dense_mlp(), spectrum.NARROW, optimizer=SHAMPOO,
                                                           edit=edit)), {"W_out"})


def _capped(base, **sizes):
    return lambda monkeypatch: (capped_rank_gradient(shipped(spectrum._branch(), base, {"stream": 1},
                                                             optimizer=spectrum.CAP, **sizes)), {"W_a"})


def _rank_one(batch):
    return lambda monkeypatch: (rank_one_gradient(shipped(dense_mlp(), spectrum.NARROW, optimizer=spectrum.RANK_ONE,
                                                          batch=batch, seq=1)), {"W_in", "W_out"})


def _rank_one_factor(act, base):
    return lambda monkeypatch: (dense_rank_one_factor(shipped(dense_mlp(act), base, optimizer=spectrum.BALANCED_ONE,
                                                              batch=1, seq=1)), {"W_in", "W_out"})


def _linear_branch(monkeypatch):
    return orthogonal_linear_branch(shipped(fused_attention_graph(), FUSED_SIZES, optimizer=spectrum.LINEAR)), {"W_qkv"}


def _slice(scale, seeds):
    return lambda monkeypatch: (row_block_saturation(spectrum.banded(scale), seeds=seeds), {"W_f"})


def _eigenbasis(dtype):
    return lambda monkeypatch: (damping_above_roundoff(first_step.soap_mlp(), dtype=dtype), first_step.MATRICES)


def _stored_range(fmt, **stepping):
    def read(monkeypatch):
        model, noise = first_step.adam_mlp(fmt, **stepping)
        return normal_range(model), set(noise)
    return read


def _detached_slice(optimizer, **stepping):
    return lambda monkeypatch: (gradient_free_slice(first_step.detached(optimizer, module=False, **stepping)),
                                {"qkv.weight"})


def _routed(monkeypatch):
    return premise_checks.uncorrelated_terms(terms._shipped("route")), {"routed"}


def _zero_products(dtype):
    return lambda monkeypatch: premises.zero_product_step(dtype)


def _muon(eps):
    stepping = Stepping() if eps is None else Stepping(base_eps=eps)
    return lambda monkeypatch: (premise_checks.saturated_newton_schulz_branch(
        shipped(dense_mlp(), MLP, optimizer=MUON, stepping=stepping)), {"W_in", "W_out"})


def _clipped(d):
    optimizer = Chain(Clipped(Elementwise(power=2, moment="factored"), d), "adafactor")
    return lambda monkeypatch: (premise_checks.clip_inactive(shipped(dense_mlp(), MLP, optimizer=optimizer)),
                                {"W_in", "W_out"})


def _lamb(lr):
    return lambda monkeypatch: (premise_checks.relative_step_scale(
        shipped(dense_mlp(), MLP, optimizer=LAMB, stepping=Stepping(base_lr=lr))), {"W_in", "W_out"})


def _mean_law(act):
    return lambda monkeypatch: (premise_checks.centred_remainder(
        shipped(dense_mlp(act), MLP, optimizer=MUON, inputs_are_data=True)), {"W_out"})


TANGENT_SPHERE = Sphere(MUON, per="row", step="tangent")


def _tangent(fan_in):
    return lambda monkeypatch: (premise_checks.tangent_share(
        shipped(dense_mlp(), {**MLP, "in": fan_in}, optimizer=TANGENT_SPHERE)), {"W_in"} if fan_in == 1 else
        {"W_in", "W_out"})


def _ademamix(memory):
    optimizer = Chain(AdEMAMix(memory=memory), "ademamix")
    return lambda monkeypatch: (premise_checks.ademamix_slow_moment_bound(
        shipped(dense_mlp(), MLP, optimizer=optimizer, stepping=Stepping(base_betas=(0.9, 0.999)))), {"W_in", "W_out"})


# check function -> (its planted violation, its clean control: monkeypatch -> (its reading, the sites)), whether it
# can refute
PLANTED = {
    norm_eps_dominance: (_norm_eps(1e3), _norm_eps(1e-6), True),
    dense_gradient_support: (_structural_zero, _dense_support, True),
    bounded_radial_share: (_radial(grad._columns_equal), _radial(lambda model: None), True),
    uniform_ids: (_ids(_zipf()), _ids(None), True),
    spread_attention: (_query_init(4.0), _query_init(1.0), True),
    use_sum_noncancellation: (_activation("tanh"), _activation("relu"), False),   # cancelling is partial
    uncorrelated_coordinates: (lambda monkeypatch: uncorrelated.copied_coordinates(), _rotated_coordinates, True),
    uncorrelated_writes: (uncorrelated.aligned_writes, _random_writes, True),
    uncorrelated_copy_gradients: (uncorrelated.tied_copies, _separated_copies, True),
    premise_checks.uncorrelated_terms: (terms.tied_members, _routed, True),
    fixed_norm_group_entries: (_group(1), _group(2), True),
    buffers_coincide: (_buffers(True), _buffers(False), True),
    unreached_parameter: (_side(True), _side(False), True),
    premise_checks.loss_invariant_parameter: (
        lambda monkeypatch: premises.gain_before_norm(100.0, monkeypatch),
        lambda monkeypatch: premises.gain_before_norm(None, monkeypatch), True),
    regular_parameter_map: (_map(1.0), _map(None), True),          # f' = 0 at one
    premise_checks.use_positions: (lambda monkeypatch: premises.pairwise_use(4),
                                   lambda monkeypatch: premises.pairwise_use(1), True),
    block_second_moment: (_dead_block_slice, _dense_blocks, True),
    loss_reads_all: (_loss_positions(True), _loss_positions(False), True),
    full_rank_gradient: (_full_rank(spectrum._confined_hidden), _full_rank(lambda model: None), True),
    capped_rank_gradient: (_capped({**spectrum.BRANCH, "in": 8}), _capped(spectrum.BRANCH, batch=1, seq=4), True),
    rank_one_gradient: (_rank_one(2), _rank_one(1), True),
    dense_rank_one_factor: (_rank_one_factor("relu", spectrum.WIDE), _rank_one_factor("tanh", spectrum.NARROW),
                              True),
    orthogonal_linear_branch: (_linear_branch, None, True),     # `NO_CLEAN_CASE`
    row_block_saturation: (_slice(1e-4, 3), _slice(1.0, 10), True),
    damping_above_roundoff: (_eigenbasis(torch.float32), _eigenbasis(None), True),
    normal_range: (_stored_range(E4M3, base_lr=1e3), _stored_range(BF16), True),
    # a sphere of one radius per matrix rescales the free rows; decoupled decay is set aside (its own rule's)
    gradient_free_slice: (_detached_slice(Sphere(ADAM)), _detached_slice(ADAM, base_weight_decay=0.1), True),
    premise_checks.exact_zero_products: (_zero_products(torch.float16), _zero_products(None), True),
    # the query third planted as dead: its gradient is witnessed nonzero
    loss_invariant_slice: (_invariant_slice(((Fraction(0), Fraction(1, 3)),)), _invariant_slice(None),
                           True),
    # sweep B: first-step premises of a transform's own step
    premise_checks.saturated_newton_schulz_branch: (_muon(1e6), _muon(None), True),     # eps dwarfing ||M||_F
    premise_checks.clip_inactive: (_clipped(1.0), _clipped(2.0), True),     # Adafactor's d = 1 binds at step one
    premise_checks.relative_step_scale: (_lamb(2.0), _lamb(1e-3), True),
    premise_checks.ademamix_slow_moment_bound: (_ademamix(1000.0), _ademamix(10.0), True),     # the paper's beta3
    # GELU's mean is below its spread at init (rule B's remainder dominates); sigmoid's is far above it
    premise_checks.centred_remainder: (_mean_law("gelu"), _mean_law("sigmoid"), True),
    # rows of one entry: every gradient of a row-sphere point is radial, W_in has no tangent part
    premise_checks.tangent_share: (_tangent(1), _tangent(16), True),
}


# ----- sweep A: the checks split from labelled premises --------------------------------------------------------------
from dataclasses import replace  # noqa: E402

from tensor_engine.assumptions import (BOUNDED_CENTRED_SHARE, DECAY_STEP_STATIONARITY, EXACT_COPIES,  # noqa: E402
                                       MULTIPLIER_SCALE_BOUNDS, RESONANT_BASE_CONSTANTS)
from tensor_engine.copies import computed  # noqa: E402
from tensor_engine.graph import Graph  # noqa: E402
from tensor_engine.primitives.hyper_residual import conformance_graph  # noqa: E402


def _routed_decay(**stepping):
    """The MoE block at ``stepping``; its sites: every decayed parameter (`DECAY_STEP_STATIONARITY`) and the router
    (`RESONANT_BASE_CONSTANTS`)."""
    def read(monkeypatch):
        model = replace(terms._shipped("route"), stepping=Stepping(**stepping))
        decayed = {name for name, rule in model.rules.items() if DECAY_STEP_STATIONARITY in rule.assumes}
        return premise_checks.decay_product(model), decayed | {"routed"}
    return read


def gained_mlp() -> Graph:
    """Dense x -> W_in -> a learned per-feature gain -> tanh -> W_out."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.linear(g.input("x", d_in, encoding="dense"), n, "W_in")
    g.loss(g.linear(g.act(g.gain(h, "gain", dims=(n,)), "tanh", name="h"), d_out, "W_out"))
    return g


def _zero_first_gain(model):
    for key, p in model.params.items():
        if key.rsplit("__", 1)[0] == "gain":
            p.view(-1)[0] = 0.0


def _gain(edit):
    return lambda monkeypatch: (premise_checks.nonzero_multipliers(shipped(gained_mlp(), MLP, edit=edit)), {"gain"})


HYPER = {"vocab": 8, "d": 16, "n": 4, "d_ff": 32}


def hyper_streams():
    return shipped(conformance_graph(eps=0.0), HYPER, {"stream": 1})


def _hyper_copies(broken):
    """mHC's stream copies (and the norm of them) as executed; ``broken``: the stream's kernel moves one entry by one
    ulp, as a position-dependent summation order does."""
    def read(monkeypatch):
        if broken:
            primitive = type(of(next(op for op in conformance_graph(eps=0.0).ops if op.output.name == "stream")))
            run = primitive.run

            def nudged(self, op, xs, w, ctx):
                out = run(self, op, xs, w, ctx).clone()
                out.view(-1)[-1] = torch.nextafter(out.view(-1)[-1], torch.tensor(math.inf, dtype=out.dtype))
                return out
            monkeypatch.setattr(primitive, "run", nudged)
        return premise_checks.bitwise_copies(hyper_streams()), {"stream", "xh"}
    return read


PLANTED.update({
    # lr wd = 1 exactly at the base build (ratios 1): no stationary decay, and the router's resonance
    premise_checks.decay_product: (_routed_decay(base_lr=0.5, base_weight_decay=2.0),
                                   _routed_decay(base_weight_decay=0.1), True),
    premise_checks.nonzero_multipliers: (_gain(_zero_first_gain), _gain(None), True),
    premise_checks.bitwise_copies: (_hyper_copies(True), _hyper_copies(False), True),
})


def layer_mlp() -> Graph:
    """Dense x -> W_in -> LayerNorm -> W_out: a centred norm read by a linear readout."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    g.loss(g.linear(g.norm(g.linear(g.input("x", d_in, encoding="dense"), n, "W_in"), "norm", kind="layer"), d_out,
                    "W_out"))
    return g


@pytest.mark.parametrize("planted", [True, False], ids=["constant", "clean"])
def test_bounded_radial_share_reads_a_centred_norms_share_in_span_one_y(planted):
    """`BOUNDED_CENTRED_SHARE` through `bounded_radial_share`: a readout reading every centred entry alike (equal
    W_out columns) makes u constant, in span{1, y}, refuted; a generic readout held."""
    reading = bounded_radial_share(shipped(layer_mlp(), MLP, edit=grad._columns_equal if planted else None))
    assert {s.name for found in reading.premises.values() for s in found} == {BOUNDED_CENTRED_SHARE.name}
    assert reading.outcomes == {"norm": Outcome.REFUTED if planted else Outcome.HELD}


def test_decay_product_reads_stationarity_and_resonance_apart():
    """lr wd > 1 breaks stationarity but is no resonance; no decay given leaves stationarity unmeasured, no resonance."""
    model = terms._shipped("route")
    large = premise_checks.decay_product(replace(model, stepping=Stepping(base_weight_decay=1e5))).outcomes
    assert large.pop("routed") is Outcome.HELD and set(large.values()) == {Outcome.REFUTED}
    none = premise_checks.decay_product(model).outcomes
    assert none.pop("routed") is Outcome.HELD and set(none.values()) == {Outcome.UNMEASURED}



# ----- sweep C's checks: their planted violations and clean controls -------------------------------------------------

MULTI_STREAM = {"vocab": 8, "d": 16, "n": 4, "d_ff": 32}


def _sinkhorn_gates(scale):
    """The mHC stack's Sinkhorn logit maps scaled by ``scale``: the zoo's (1) has |Z| near 3 at eps = 1e-6, past
    4 exp(8 H) eps <= 1; mHC's gate scale (0.1 here) keeps H near 0.3."""
    def edit(model):
        for name, p in model.params.items():
            if name.startswith(("W_res", "S_res")):
                p.mul_(scale)
    return lambda monkeypatch: (premise_checks.bounded_sinkhorn_logits(
        shipped(M.multi_stream(), MULTI_STREAM, inputs_are_data=True, edit=edit)), {"B0", "B1", "B2"})



def _zero_stream_rows(planted):
    """The transformer, with ``planted`` half the vocabulary's embedding columns and every block's output map zeroed:
    those tokens' stream rows sit at the zero atom at every norm reading its statistic at its mean."""
    def edit(model):
        for name, p in model.params.items():
            if name.startswith(("W_o", "W_down")):
                p.zero_()
        embed = model.params["embed__0"]
        embed[:, : embed.shape[1] // 2] = 0
    return lambda monkeypatch: (premise_checks.norm_statistic_at_mean(
        shipped(M.transformer(), BASE, {}, inputs_are_data=True, edit=edit if planted else None)),
        {"ln_mlp0", "ln_attn1", "ln_mlp1", "ln_f"})


def gated_copies(gate: str = "sigmoid") -> Graph:
    """An embedding copied into n streams, read back through a ``gate`` per stream: a positive one (sigmoid) gives the
    copies' gradients its common sign; a sign-symmetric one (tanh) none."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n", base_size=4)
    x = g.expand(g.linear(g.input("tokens", vocab), d, "embed"), (n, d), "copies", new=(0,))
    gate = g.act(g.bias(g.linear(g.norm(x, "xh", gain=False), (n,), "W_pre"), "S_pre"), gate, name="gate")
    g.loss(g.linear(g.norm(g.mix(gate, x, n, "read"), "ln"), vocab, "head"))
    return g


GATED_COPIES = {"vocab": 8, "d": 16, "n": 4}


def _common_copies(planted):
    """Planted: the zoo mHC stack, whose post-gate copies (C expanded over the features) show no common part over the
    first steps (their excess stays below zero); clean: `gated_copies`."""
    if planted:
        return lambda monkeypatch: (premise_checks.common_copy_part(
            shipped(M.multi_stream(), MULTI_STREAM, inputs_are_data=True)), {"Cx0", "Cx1", "Cx2"})
    return lambda monkeypatch: (premise_checks.common_copy_part(
        shipped(gated_copies(), GATED_COPIES, inputs_are_data=True)), {"copies"})

PLANTED |= {
    premise_checks.bounded_sinkhorn_logits: (_sinkhorn_gates(1.0), _sinkhorn_gates(0.1), True),
    premise_checks.norm_statistic_at_mean: (_zero_stream_rows(True), _zero_stream_rows(False), True),
    premise_checks.common_copy_part: (_common_copies(True), _common_copies(False), False),     # not shown: partial
}

# the checks no build feasible at test size can pass, and why (their clean control is None in `PLANTED`)
FEASIBLE_RANK = 2 ** 14         # a 2^14 x 2^14 float64 gradient is 2 GiB
NO_CLEAN_CASE = {
    # s_1 / ||G||_F >= r^-1/2, so a^-K over it is at least 1 only at counted rank r >= a^(2K)
    orthogonal_linear_branch: lambda: NEWTON_SCHULZ_LINEAR_GAIN ** 2,
}


def test_every_check_has_a_planted_violation_and_a_clean_control_or_says_why_none():
    assert set(PLANTED) == set(premise_checks.CHECKS.values())
    assert {check for check, (_, clean, _) in PLANTED.items() if clean is None} == set(NO_CLEAN_CASE)


@pytest.mark.parametrize("check", NO_CLEAN_CASE, ids=lambda f: f.__name__)
def test_a_check_with_no_clean_case_needs_a_rank_beyond_any_feasible_build(check):
    assert NO_CLEAN_CASE[check]() > FEASIBLE_RANK


@pytest.mark.parametrize("check", PLANTED, ids=lambda f: f.__name__)
def test_each_check_fires_on_its_planted_violation(check, monkeypatch):
    planted, _, refutes = PLANTED[check]
    reading, sites = planted(monkeypatch)
    assert not reading.confirmed and all(s.check == check.check for found in reading.premises.values() for s in found)
    assert set(reading.refuted if refutes else reading.partial) == sites


def pytest_generate_tests(metafunc):
    """The clean controls, read once the module (whose later sections add to `PLANTED`) is loaded."""
    if metafunc.function is test_each_check_holds_on_its_clean_control:
        metafunc.parametrize("check", [c for c, (_, clean, _) in PLANTED.items() if clean is not None],
                             ids=lambda f: f.__name__)


def test_each_check_holds_on_its_clean_control(check, monkeypatch):
    """Every clean site read and held, or (a statistical test's) not rejected: never confirmed by a test."""
    _, clean, _ = PLANTED[check]
    reading, sites = clean(monkeypatch)
    assert sites and sites <= set(reading.margins) and reading.consistent
    assert set(reading.outcomes.values()) == {Outcome.NOT_REJECTED if reading.tested else Outcome.HELD}


# ----- each premise a check runs is bound to exactly the sites its derivation states it on ---------------------------

def _stated_by_rules(model, name):
    d = model.derivation
    return {op.output.name for op in d.graph.ops if any(s.name == name for s in of(op).stated(op, d.assumptions))}


def _stated_by_sums(model, name):
    d = model.derivation
    found = set()
    for op in d.graph.ops:
        try:
            sums = of(op).accumulations(op, d) if of(op).sums is Sums.DECLARED else ()
        except UndeclaredSums:
            continue
        if any(s.name == name for acc in sums for s in acc.assumes):
            found.add(op.output.name)
    return found


def _stated_by_rules_or_sums(model, name):
    return _stated_by_rules(model, name) | _stated_by_sums(model, name)


def _stated_on_params(model, name, table="param_stated"):
    return {p for p, items in getattr(model.derivation, table).items() if any(s.name == name for s in items)}


def _stated_unstepped(model, name):
    return _stated_on_params(model, name, "unstepped")


def _stated_upstream(model, name):
    """The norms stating it on the trainable parameters upstream of them (`Primitive.upstream_stated`)."""
    d = model.derivation
    return {op.output.name for op in d.graph.ops
            if upstream_params(list(op.inputs)) & d.params.keys()
            and any(s.name == name for s in of(op).upstream_stated(op, d, model.optimizer))}


def _named_in_statement(model, name):
    """The tensors the derivation's statement of it names as its sites (its text's prefix, before ": ")."""
    d = model.derivation
    (statement,) = {s.statement for s in d.stated if s.name == name}
    prefix = statement.split(": ")[0]
    return {t for t in d.graph.tensors if re.search(rf"(^|, ){re.escape(t)}( \(|,|$)", prefix)}


def _value_mapped(model, name):
    d = model.derivation
    stated = any(s.name == name for s in d.stated)
    return {op.output.name for op in d.graph.ops if op.value_mapped} if stated else set()


def _rounding_records(model, name):
    noise = rounding_noise(model.derivation, model.optimizer, TrainingScale(), model.stepping.storage)
    return {p for p, record in noise.items() if any(s.name == name for s in record.assumes)}


def _loss_and_returned(model, name):
    """No derivation states it (liveness's convention, `liveness.LOSS_READS_ALL`): the tensors the loss reads."""
    graph = model.derivation.graph
    return {t.producer.output.name for t in (*graph.loss_inputs, *graph.return_inputs) if t.producer is not None}


def _stated_on_captures(model, name):
    return {p for p, capture in model.derivation.capture.items() if any(s.name == name for s in capture.stated)}


def _readout_zero_products():
    _, optimizer, d, _ = premises._coupled_readout(False)
    return ShippedModel(d, optimizer, premises.READOUT, {}, stepping=Stepping(base_weight_decay=0.1))


def _invariant_gain():
    graph = premises._gain_before_norm(premises.GAIN_PLACEMENTS["direct"])(lambda dim: ())
    return ShippedModel(derive_for(graph, ADAM), ADAM, {"vocab": 8, "d": 16}, {})


TRANSFORMER = lambda: shipped(M.transformer(), BASE, {}, inputs_are_data=True)      # noqa: E731

# premise -> (its check, a model whose derivation states it, the sites it states it on there)
BINDINGS = {
    NORM_EPS_DOMINANCE: (norm_eps_dominance, lambda: eps._shipped(eps._norm_mlp("rms", 1e-6), eps.NORM_MLP),
                         _stated_by_rules),
    BOUNDED_RADIAL_SHARE: (bounded_radial_share, lambda: shipped(dense_mlp(radial=True), MLP), _stated_by_rules),
    UNIFORM_IDS: (uniform_ids, TRANSFORMER, _stated_by_rules),
    SPREAD_ATTENTION: (spread_attention, TRANSFORMER, _stated_by_rules),
    DENSE_GRADIENT_SUPPORT: (dense_gradient_support, lambda: shipped(dense_mlp(), MLP), _stated_on_params),
    BLOCK_SECOND_MOMENT: (block_second_moment, lambda: shipped(dense_mlp(), MLP, optimizer=ADAM_MINI),
                          _stated_on_params),
    USE_SUM_NONCANCELLATION: (use_sum_noncancellation, lambda: use_sum._shipped("relu"), _stated_on_params),
    UNCORRELATED_COPY_GRADIENTS: (uncorrelated_copy_gradients,
                                  lambda: shipped(uncorrelated._differing_copies(), inputs_are_data=True),
                                  _stated_on_params),
    UNCORRELATED_COORDINATES: (uncorrelated_coordinates,
                               lambda: shipped(M.deep_transformer(modern=True), BASE, STACK, inputs_are_data=True),
                               _named_in_statement),
    UNCORRELATED_WRITES: (uncorrelated_writes, lambda: shipped(M.prenorm_mlp_stack(stream="normalized"),
                                                               uncorrelated.STACK_BASE, STACK, inputs_are_data=True),
                          _stated_by_sums),
    UNCORRELATED: (premise_checks.uncorrelated_terms, lambda: terms._shipped("depth_push"), _stated_by_rules_or_sums),
    UNCORRELATED_MEMBERS: (premise_checks.uncorrelated_terms, lambda: terms._shipped("route"),
                           _stated_by_rules_or_sums),
    TAP_INDEPENDENCE: (premise_checks.uncorrelated_terms, lambda: terms._shipped("shortconv"),
                       _stated_by_rules_or_sums),
    INDEPENDENT_POSITIONS: (premise_checks.uncorrelated_terms, lambda: terms._shipped("position_reduce"),
                            _stated_by_rules_or_sums),
    ORTHOGONAL_TERMS: (premise_checks.uncorrelated_terms,
                       lambda: shipped(_over_two("mix", "copy_c"),
                                       {"vocab": 8, "d": 8, "h": 4, "o": 4, "c": 2, "b": 4, "a": 2}, {},
                                       inputs_are_data=True),
                       _stated_by_rules_or_sums),
    FIXED_NORM_GROUP_ENTRIES: (fixed_norm_group_entries,
                               lambda: shipped(exact.undeclared_group_graph("rms"), {"d": 2}, {}), _stated_upstream),
    "per-layer buffers coincide": (buffers_coincide, lambda: exact._shipped_buffers(exact.ONES), _named_in_statement),
    UNREACHED_PARAMETER: (unreached_parameter, lambda: exact.side_module(reads=False), _stated_unstepped),
    LOSS_INVARIANT_PARAMETER: (premise_checks.loss_invariant_parameter, _invariant_gain, _stated_unstepped),
    "regular map of a constant parameter": (regular_parameter_map, lambda: maps.mapped(lambda g: 1 + g, 0.0)[1],
                                            _value_mapped),
    USE_POSITIONS: (premise_checks.use_positions, lambda: ShippedModel(
        derive_for(premises._pairwise_gain(), ADAM), ADAM, premises.ATTENTION, {}, seq=1), _stated_on_params),
    LOSS_READS_ALL: (loss_reads_all, lambda: shipped(dense_mlp(), MLP), _loss_and_returned),
    FULL_RANK_GRADIENT: (full_rank_gradient, lambda: shipped(dense_mlp(), spectrum.NARROW, optimizer=SHAMPOO),
                         _stated_on_params),
    CAPPED_RANK_GRADIENT: (capped_rank_gradient, lambda: shipped(spectrum._branch(), spectrum.BRANCH, {"stream": 1},
                                                                 optimizer=spectrum.CAP, batch=1, seq=4),
                           _stated_on_params),
    RANK_ONE_GRADIENT: (rank_one_gradient, lambda: shipped(dense_mlp(), spectrum.NARROW, optimizer=spectrum.RANK_ONE,
                                                           batch=1, seq=1), _stated_on_params),
    DENSE_RANK_ONE_FACTOR: (dense_rank_one_factor, lambda: shipped(dense_mlp("tanh"), spectrum.NARROW,
                                                                   optimizer=spectrum.BALANCED_ONE, batch=1, seq=1),
                            _stated_on_params),
    ORTHOGONAL_LINEAR_BRANCH: (orthogonal_linear_branch, lambda: shipped(fused_attention_graph(), FUSED_SIZES,
                                                                         optimizer=spectrum.LINEAR), _stated_on_params),
    ROW_BLOCK_SATURATION: (row_block_saturation, spectrum.banded, _stated_on_params),
    DAMPING_ABOVE_ROUNDOFF: (damping_above_roundoff, first_step.soap_mlp, _stated_on_params),
    NORMAL_RANGE: (normal_range, lambda: first_step.adam_mlp(BF16)[0], _rounding_records),
    GRADIENT_FREE_SLICE: (gradient_free_slice, lambda: first_step.detached(ADAM, module=False), _stated_on_params),
    ZERO_PRODUCTS: (premise_checks.exact_zero_products, _readout_zero_products, _stated_on_params),
    LOSS_INVARIANT_SLICE: (loss_invariant_slice, lambda: shipped(fused_attention_graph(), FUSED_SIZES),
                           _stated_on_params),
    # sweep B
    orthogonal_saturated_branch(): (premise_checks.saturated_newton_schulz_branch,
                                    lambda: shipped(dense_mlp(), MLP, optimizer=MUON), _stated_on_params),
    UPDATE_CLIPPING: (premise_checks.clip_inactive, lambda: shipped(dense_mlp(), MLP, optimizer=ADAFACTOR),
                      _stated_on_params),
    RELATIVE_WEIGHT_SCALE: (premise_checks.relative_step_scale, lambda: shipped(dense_mlp(), MLP, optimizer=LAMB),
                            _stated_on_params),
    ADEMAMIX_SLOW_BOUND: (premise_checks.ademamix_slow_moment_bound,
                          lambda: shipped(dense_mlp(), MLP, optimizer=ADEMAMIX), _stated_on_params),
    CENTERED_REMAINDER: (premise_checks.centred_remainder,
                         lambda: shipped(dense_mlp("sigmoid"), MLP, optimizer=MUON, inputs_are_data=True),
                         _stated_on_captures),
    TANGENT_STEP: (premise_checks.tangent_share, lambda: shipped(dense_mlp(), MLP, optimizer=TANGENT_SPHERE),
                   _stated_on_params),
    RANK_READING: (capped_rank_gradient, lambda: shipped(_rank_graph("dense", 16, Mono()),
                                                         optimizer=Chain(Orthogonal(rank="auto"))), _stated_on_params),
}


# ----- sweep A: bindings of the checks split from labelled premises ------------------------------------------------

def _stated_in_rules(model, name):
    return {p for p, rule in model.rules.items() if any(s.name == name for s in rule.assumes)}


def _routed_decayed():
    return replace(terms._shipped("route"), stepping=Stepping(base_weight_decay=0.1))


BINDINGS.update({
    DECAY_STEP_STATIONARITY: (premise_checks.decay_product, _routed_decayed, _stated_in_rules),
    RESONANT_BASE_CONSTANTS: (premise_checks.decay_product, _routed_decayed, _stated_by_rules),
    MULTIPLIER_SCALE_BOUNDS: (premise_checks.nonzero_multipliers, lambda: shipped(gained_mlp(), MLP),
                              _stated_by_rules),
    BOUNDED_CENTRED_SHARE: (bounded_radial_share, lambda: shipped(layer_mlp(), MLP), _stated_by_rules),
    EXACT_COPIES: (premise_checks.bitwise_copies, hyper_streams,
                   lambda model, _: set(computed(model.derivation.graph))),
})


# ----- sweep C's bindings -------------------------------------------------------------------------------------------

def _stated_by_first_step(model, name):
    """The ops whose first-step rules state it (`StepConstants.rules_sites`) at the base build."""
    constants = step_constants(model.engine_model(SEQ), model.optimizer, betas=model.stepping.base_betas, batch=BATCH,
                               seq_len=SEQ)
    return {site for s, sites in constants.rules_sites.items() if s.name == name for site in sites}



COPIES_COMMON = f"{COPY_COMMON_PREFIX}copies"


def _stated_copy_sites(model, name):
    """The sums over copies the derivation states it at: the site its name carries."""
    return {s.name[len(COPY_COMMON_PREFIX):] for s in model.derivation.stated if s.name == name}

BINDINGS |= {
    BOUNDED_LOGITS: (premise_checks.bounded_sinkhorn_logits,
                     lambda: shipped(M.multi_stream(), MULTI_STREAM, inputs_are_data=True), _stated_by_rules),
    NORM_STATISTIC_AT_MEAN: (premise_checks.norm_statistic_at_mean, TRANSFORMER, _stated_by_first_step),
    COPIES_COMMON: (premise_checks.common_copy_part,
                    lambda: shipped(gated_copies(), GATED_COPIES, inputs_are_data=True), _stated_copy_sites),
}


def _name(premise) -> str:
    return premise if isinstance(premise, str) else premise.name


def _checked_statements() -> set[str]:
    """Every statement a premise check runs: the engine's constants carrying a check, and those built at a use (by
    their name, `Stated` calls carrying a `Check` constant in place of a `Check(...)` call)."""
    import importlib
    import pkgutil

    import tensor_engine
    constants = {value.name for info in pkgutil.walk_packages(tensor_engine.__path__, "tensor_engine.")
                 for value in vars(importlib.import_module(info.name)).values()
                 if isinstance(value, Stated) and value.check is not None}
    return constants | {"per-layer buffers coincide", "regular map of a constant parameter", COPIES_COMMON,
                        orthogonal_saturated_branch().name, "dense input law"}


def test_every_checked_statement_has_a_binding():
    assert {_name(p) for p in BINDINGS} == _checked_statements() and len(BINDINGS) == len(_checked_statements())


@pytest.mark.parametrize("premise", BINDINGS, ids=_name)
def test_each_premise_binds_its_check_to_exactly_the_sites_it_is_stated_on(premise):
    """On a model stating it, the check's reading names this premise at exactly the sites the derivation states it on
    (its rules, sums, parameters, statement text or records), each read, and at no other."""
    check, make, stating = BINDINGS[premise]
    name = _name(premise)
    model = make()
    sites = stating(model, name)
    reading = check(model)
    bound = reading.of_premise(name)
    assert sites and set(bound.premises) == sites
    assert {site for site, items in reading.premises.items() if any(s.name == name for s in items)} == sites
    assert all(s.name == name and s.check == check.check for items in bound.premises.values() for s in items)
    assert set(bound.outcomes) == sites


# ----- what a check reads nothing at, or reads only in part, is never a pass --------------------------------------

def test_a_refutation_at_one_seed_stands_where_another_seed_is_unread():
    model = eps._shipped(eps._norm_mlp("rms", 1e-5), eps.NORM_MLP, batch=4, seq=4)
    small = [([torch.full((4, 4, 32), 1e-4)], None, None)]       # mean square 1e-8, below eps
    found = norm_eps_dominance(eps.Replayed(model.derivation, lambda ops, seed: {
        op: small if seed == 0 else "not executed at this seed" for op in ops}))
    assert found.outcomes == {"norm": Outcome.REFUTED} and found.unmeasured == {"norm": "not executed at this seed"}


def test_correlations_of_zero_coordinates_are_not_read():
    zero = premise_checks._correlations(torch.zeros(2, 5, 3, dtype=torch.float64))
    one = premise_checks._correlations(torch.cat([torch.randn(2, 5, 2, dtype=torch.float64),
                                                  torch.zeros(2, 5, 1, dtype=torch.float64)], -1))
    unmeasured = {}
    tests, partial = premise_checks._correlation_tests({("zero", 0): [zero, zero], ("one", 0): [one, one]}, unmeasured)
    assert set(unmeasured) == {"zero"} and "no correlation is read" in unmeasured["zero"]
    assert set(tests) == {("one", 0)} and partial == {"one": "4 of 12 coordinates are zero over a block's sampled "
                                                             "rows: their correlations are not read"}


def test_a_value_mapped_op_with_no_layer_read_is_unmeasured(monkeypatch):
    model = maps.mapped(lambda g: 1 + g, 0.0)[1]
    monkeypatch.setattr(type(model), "parameters", lambda self, ops, seed: {op: [] for op in ops})
    found = regular_parameter_map(model)
    assert found.premises and set(found.outcomes.values()) == {Outcome.UNMEASURED} and not found.margins


def _copy(after, grad=None, state=None, group=None):
    return Stepped("w", torch.zeros_like(after), after, grad, state or {}, group)


def test_a_non_finite_stepped_value_or_state_refutes():
    nan = torch.tensor([1.0, float("nan")])
    assert premise_checks._normal_margin([_copy(nan)], BF16) == (0.0, "w: a stepped value is not finite")
    zero = torch.zeros(2)
    assert premise_checks._zero_product_margin([_copy(zero, zero, {"exp_avg_sq": nan})]) == (
        0.0, "w: its optimizer state is not finite")
    assert premise_checks._zero_product_margin([_copy(zero, zero, {"exp_avg_sq": zero})]) == (math.inf, None)


def _eigenbasis_copy(singular_values):
    """One rotated step's state on a 3 x 3 gradient U diag(s) V^T: its eigenbases from eigh, as SOAP keeps them."""
    generator = torch.Generator().manual_seed(0)
    u, v = (torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64, generator=generator))[0] for _ in range(2))
    g = u @ torch.diag(torch.tensor(singular_values, dtype=torch.float64)) @ v.T
    left, right = g @ g.T, g.T @ g
    ql, qr = torch.linalg.eigh(left)[1], torch.linalg.eigh(right)[1]
    beta2 = 0.999
    state = {"QL": ql, "QR": qr, "L": left, "R": right, "v": (ql.T @ g @ qr) ** 2 * (1 - beta2),
             "v_beta_product": beta2}
    return Stepped("w", g, g, g, state, {"eps": 1e-8})


def test_rotation_freedom_within_repeated_singular_values_is_not_read():
    """Distinct singular values: every off-diagonal rotated entry is roundoff, read and held. A repeated pair: its
    eigenspace has no unique basis, so its off-diagonal block is not read (partial), never refuted."""
    distinct, note = premise_checks._roundoff_margin([_eigenbasis_copy([3.0, 2.0, 1.0])])
    assert distinct > 1e3 and note is None
    repeated, note = premise_checks._roundoff_margin([_eigenbasis_copy([3.0, 1.0, 1.0])])
    assert repeated > 1e3 and note.startswith("2 of 6 off-diagonal entries lie within unresolved clusters")


def test_the_gradient_free_slice_is_read_on_its_declared_rows():
    model = first_step.detached(ADAM, module=False)
    d = model.derivation
    slices = slices_of(d.graph)
    (part, relied), = gradient_free_parts(slices).items()
    name, readers = slices.parts[part].param, [slices.parts[part].reader]
    assert relied is None
    copies = model.step([name], 0, None)[name]
    assert premise_checks._free_slice_margin(d.graph, name, readers, copies) == (math.inf, None)
    carried = [c._replace(grad=torch.ones_like(c.before)) for c in copies]
    margin, why = premise_checks._free_slice_margin(d.graph, name, readers, carried)
    assert margin == 0 and why.endswith("rows of its declared gradient-free slices carry an executed gradient")


# ----- leftover sweep: the remaining labelled premises' finite parts ------------------------------------------------

from tensor_engine import Sphere  # noqa: E402
from tensor_engine.assumptions import RAW_SPHERE_ON_RADIUS  # noqa: E402
from tensor_engine.torch_optim import EngineOptimizer  # noqa: E402

RAW_ROW_SPHERE = Sphere(ADAM, per="row", step="raw")


def _raw_sphere(skip_retraction):
    """The pre-norm branch on nGPT's raw per-row sphere; planted: the executor's retraction skipped, so its iterates
    leave their radius."""
    def run(monkeypatch):
        if skip_retraction:
            monkeypatch.setattr(EngineOptimizer, "_retract", lambda self, m, group, state: None)
        model = shipped(spectrum._branch(), spectrum.BRANCH, {"stream": 1}, optimizer=RAW_ROW_SPHERE)
        return premise_checks.sphere_iterates_on_radius(model), {"W_a", "W_b"}
    return run


PLANTED |= {premise_checks.sphere_iterates_on_radius: (_raw_sphere(True), _raw_sphere(False), True)}

BINDINGS |= {
    RAW_SPHERE_ON_RADIUS: (premise_checks.sphere_iterates_on_radius,
                           lambda: shipped(spectrum._branch(), spectrum.BRANCH, {"stream": 1},
                                           optimizer=RAW_ROW_SPHERE),
                           _stated_on_params),
}


from tensor_engine.assumptions import BALANCED_EXPOSURE  # noqa: E402
from tensor_engine.primitives.route import MOE_BASE, moe_block  # noqa: E402

WIDE_VOCAB = {**MOE_BASE, "vocab": 4096}        # P / V = 64 / 4096: a selector's per-token imbalance averages out


def shared_mean_tokens(model):
    """Every token's embedding shifted by one shared random vector (twice the entries' sd): the router reads a common
    mean, which fixes unequal selection probabilities given the selector."""
    embed = model.params["embed__0"]
    shift = torch.randn(embed.shape[0], 1, generator=torch.Generator().manual_seed(1), dtype=embed.dtype)
    embed.add_(shift * embed.std() * 2)


def routed(edit=None) -> ShippedModel:
    return shipped(moe_block(), WIDE_VOCAB, {}, inputs_are_data=True, batch=4, edit=edit)


ROUTED_SITES = {"routed", "W_router", "W_gate", "W_up", "W_down"}
PLANTED |= {premise_checks.balanced_exposure: (
    lambda monkeypatch: (premise_checks.balanced_exposure(routed(shared_mean_tokens)), ROUTED_SITES),
    lambda monkeypatch: (premise_checks.balanced_exposure(routed()), ROUTED_SITES), True)}


def _stated_by_rules_or_params(model, name):
    return _stated_by_rules(model, name) | _stated_on_params(model, name)


BINDINGS |= {BALANCED_EXPOSURE: (premise_checks.balanced_exposure, routed, _stated_by_rules_or_params)}


def test_load_dispersion_is_one_in_mean_for_independent_balanced_selections():
    """Independent uniform k-sets of N members: mean dispersion within 4 standard errors of 1; one member always
    selected (k = 1 of 4) its exact value; every member selected (k = N) 0."""
    rng = torch.Generator().manual_seed(0)
    found = [premise_checks.load_dispersion(torch.rand(64, 4, generator=rng).topk(2, -1).indices, 4)
             for _ in range(2000)]
    assert abs(np.mean(found) - 1) < 4 * np.std(found) / math.sqrt(len(found))
    stuck = premise_checks.load_dispersion(torch.zeros(64, 1, dtype=torch.long), 4)    # c = (64, 0, 0, 0)
    assert stuck == (48 ** 2 + 3 * 16 ** 2) / (16 * 4 * 0.75)
    assert premise_checks.load_dispersion(torch.arange(4).expand(8, 4), 4) == 0.0


from tensor_engine.assumptions import SYMMETRIC_ACT_INPUT  # noqa: E402
from tensor_engine.claims.attainment import InitStructure  # noqa: E402
from tensor_engine.nondegeneracy import _zero  # noqa: E402
from tensor_engine.onset import zero_at_init  # noqa: E402
from tests.test_claims_positivity import _act, _divided  # noqa: E402

DIVIDED = {"in": 16, "d": 16, "flat": 16, "out": 8}


def paired_act(shift: float) -> ShippedModel:
    """silu on a width-sized linear map's output shifted by ``shift`` (stated: no flip negates it), or relu6 unshifted
    (stated for its Gaussian fourth moment; its input symmetric)."""
    graph = (_divided(lambda g, h: g.act(g.offset(h, "shift", value=shift), "silu", "act")) if shift else
             _act("relu6"))
    return shipped(graph, DIVIDED, inputs_are_data=True)


PLANTED |= {premise_checks.symmetric_act_input: (
    lambda monkeypatch: (premise_checks.symmetric_act_input(paired_act(-1.0)), {"act"}),
    lambda monkeypatch: (premise_checks.symmetric_act_input(paired_act(0.0)), {"act"}), True)}


def reading_sites(d, name) -> set[str]:
    """The ops derivation ``d``'s attainment readings state premise ``name`` at (`InitStructure.readings`)."""
    readings = InitStructure(d.graph, *zero_at_init(d.graph, _zero(d))).readings()
    return {op.output.name for reading, ops in readings.items() if reading.name == name and reading in d.stated
            for op in ops}


def _stated_at_readings(model, name):
    return reading_sites(model.derivation, name)


BINDINGS |= {SYMMETRIC_ACT_INPUT: (premise_checks.symmetric_act_input, lambda: paired_act(-1.0), _stated_at_readings)}


def test_paired_asymmetry_is_odd_and_reads_a_shift():
    model = paired_act(-1.0)
    op = next(op for op in model.derivation.graph.ops if op.output.name == "act")
    z = torch.randn(64, 16, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    runs = [([z - 1], None, None)]
    flipped = [([1 - z], None, None)]
    assert premise_checks.paired_asymmetry(op, runs) == -premise_checks.paired_asymmetry(op, flipped) < -0.5


# ----- leftover B: the group's shared damping and the dense inputs' Gaussian law -------------------------------------
from tensor_engine.calculus import SHARED_DAMPING, Grafted, Rotated  # noqa: E402
from tensor_engine.channel_law import ISOTROPIC_SOURCE  # noqa: E402
from tensor_engine.update_norms import NORMUON  # noqa: E402
from tests import test_delta_rule_gate_laws as gates  # noqa: E402
from tests.premise_fixtures import Drawn, anisotropic  # noqa: E402


def _normuon(eps):
    stepping = Stepping() if eps is None else Stepping(base_eps=eps)
    return lambda monkeypatch: (premise_checks.damping_guard(
        shipped(dense_mlp(), MLP, optimizer=NORMUON, stepping=stepping)), {"W_in", "W_out"})


def _drawn(law):
    model = shipped(dense_mlp(), MLP)
    return lambda monkeypatch: (premise_checks.gaussian_inputs(
        Drawn(model.derivation, ADAM, MLP, inputs_are_data=True, law=law)), {"x"})


PLANTED |= {
    # eps = 1 above NorMuon's sqrt(V) (the row RMS of an orthogonal step, about n^-1/2)
    premise_checks.damping_guard: (_normuon(1.0), _normuon(None), True),
    premise_checks.gaussian_inputs: (_drawn(anisotropic), _drawn(lambda name, x: x), True),
}


def _stated_input_laws(model, name):
    """The dense inputs whose first-step constants state their law under ``name`` (`StepConstants.input_stated`)."""
    constants = step_constants(model.engine_model(SEQ), model.optimizer, betas=model.stepping.base_betas, batch=BATCH,
                               seq_len=SEQ)
    return {site for site, stated in constants.input_stated.items() if stated.name == name}


BINDINGS |= {
    SHARED_DAMPING: (premise_checks.damping_guard, lambda: shipped(dense_mlp(), MLP, optimizer=NORMUON),
                     _stated_on_params),
    ISOTROPIC_SOURCE: (premise_checks.gaussian_inputs,
                       lambda: shipped(gates.graph("head"), gates.BASE, {}, inputs_are_data=True), _stated_by_rules),
    "dense input law": (premise_checks.gaussian_inputs, lambda: shipped(dense_mlp(), MLP, inputs_are_data=True),
                        _stated_input_laws),
}


def test_the_damping_guard_reads_what_a_grafts_own_step_adds_eps_to():
    """Adam#SOAP adds its eps to Adam's sqrt(v) and to SOAP's rotated sqrt(v), L and R (eps I: their diagonals): each
    read as its step code adds it, never by the optimizer's name."""
    added = []
    g = torch.randn(32, 16, dtype=torch.float64)
    Grafted(Elementwise(), Rotated()).execute(g, {}, 1, (0.9, 0.95), premise_checks.DampingTrace.of(1e-8, added),
                                              weight=g)
    assert sorted(tuple(q.shape) for q, _ in added) == [(16, 16), (32, 16), (32, 16), (32, 32)]
    for quantity, term in added:
        unit = torch.eye(len(quantity), dtype=term.dtype) if term.dim() else torch.ones((), dtype=term.dtype)
        expected = 1e-8 * unit
        assert torch.allclose(term, expected, rtol=1e-6, atol=0) and type(quantity) is torch.Tensor


# ----- leftover sweep (cont.): the router's own descent over the first step -----------------------------------------

from tensor_engine.assumptions import ROUTER_OWN_DESCENT, Assumptions, Propagation  # noqa: E402

INIT_READING = Assumptions(gradient_scale="init", propagation=Propagation(default=None))


def init_routed(top: int) -> ShippedModel:
    """The MoE block at the init reading (where the route states its own descent), k = ``top`` of 4 experts: k = 2
    normalised weights make the two products one-signed (v_e - u = +-w_other (v_1 - v_2), dw_1 = -dw_2); at k = 3 the
    step's shared router change mixes them."""
    return ShippedModel(derive_for(moe_block(), ADAM, INIT_READING), ADAM, {**WIDE_VOCAB, "topk": top}, {},
                        inputs_are_data=True, batch=4)


PLANTED |= {premise_checks.router_own_descent: (
    lambda monkeypatch: (premise_checks.router_own_descent(init_routed(3)), {"routed"}),
    lambda monkeypatch: (premise_checks.router_own_descent(init_routed(2)), {"routed"}), True)}
BINDINGS |= {ROUTER_OWN_DESCENT: (premise_checks.router_own_descent, lambda: init_routed(2), _stated_by_rules)}


# ----- leftover sweep (cont.): the multi-stream blocks' writes across blocks -----------------------------------------

from tensor_engine.primitives.hyper_residual import FIXED_MIXING  # noqa: E402


def copied_blocks(model):
    """Every block's parameters set to the first block's: the blocks write alike."""
    for key, p in model.params.items():
        name, _, layer = key.rpartition("__")
        if layer.isdigit() and int(layer) > 0 and f"{name}__0" in model.params:
            p.copy_(model.params[f"{name}__0"])


def two_block_streams(edit=None) -> ShippedModel:
    return shipped(conformance_graph(eps=0.0), HYPER, {"stream": 2}, inputs_are_data=True, edit=edit)


PLANTED |= {premise_checks.writes_across_blocks: (
    lambda monkeypatch: (premise_checks.writes_across_blocks(two_block_streams(copied_blocks)), {"res"}),
    lambda monkeypatch: (premise_checks.writes_across_blocks(two_block_streams()), {"res"}), True)}
BINDINGS |= {FIXED_MIXING: (premise_checks.writes_across_blocks, two_block_streams, _stated_by_rules_or_sums)}
