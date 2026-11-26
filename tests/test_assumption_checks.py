"""Every premise check fires on a planted violation of what it checks, through the shipped path, and passes a
clean control: the registry covers `premise_checks.CHECKS` exactly; each entry's planted model must be refuted (or,
for a check that can only show its premise, left unconfirmed) at exactly the planted sites, and its clean model held
(a statistical test's: not rejected) with every clean site read, so a check that always refutes (or never passes)
fails here. A check no feasible build can pass says so (`NO_CLEAN_CASE`) in place of a clean control."""
import math
import re
from dataclasses import dataclass, replace
from fractions import Fraction

import numpy as np
from scipy import stats
import pytest
import torch

from tensor_engine import ADAM, ADAM_MINI, MUON, SHAMPOO, Sphere, derive, derive_for, premise_checks
from tensor_engine.assumptions import (BOUNDED_CENTRED_SHARE, DECAY_STEP_STATIONARITY, NORM_EPS_DOMINANCE,
                                       ZERO_PRODUCTS, Assumptions, Check, DataLaw, Propagation)
from tensor_engine import calculus
from tensor_engine import finite_width as fw
from tensor_engine.calculus import Chain, Elementwise, Grafted, Orthogonal, Rotated
from tensor_engine.claims.attainment import InitStructure
from tensor_engine.copies import computed
from tensor_engine.effective_positions import declared
from tensor_engine.exponents import Mono
from tensor_engine.filter_transforms import ADEMAMIX, AdEMAMix
from tensor_engine.formats import BF16, E4M3
from tensor_engine.graph import Graph, Param
from tensor_engine.liveness import LOSS_READS_ALL
from tensor_engine.model_zoo import models as M
from tensor_engine.newton_schulz import NEWTON_SCHULZ_LINEAR_GAIN
from tensor_engine.nondegeneracy import zero_scale_params
from tensor_engine.norm_ball import NormBall
from tensor_engine.onset import zero_at_init
from tensor_engine.parts import gradient_free_parts, slices_of
from tensor_engine.precision.rounding import NORMAL_RANGE, rounding_noise
from tensor_engine.premise_checks import (block_second_moment, bounded_radial_share, buffers_coincide,
                                          capped_rank_gradient, damping_above_roundoff, dense_gradient_support,
                                          dense_rank_one_factor, fixed_norm_group_entries, full_rank_gradient,
                                          gradient_free_slice, loss_invariant_slice, loss_reads_all,
                                          norm_eps_dominance, normal_range, orthogonal_linear_branch,
                                          rank_one_gradient, regular_parameter_map, row_block_saturation,
                                          spread_attention, uncorrelated_coordinates, uncorrelated_copy_gradients,
                                          uncorrelated_writes, uniform_ids, unreached_parameter,
                                          use_sum_noncancellation)
from tensor_engine.primitives import of
from tensor_engine.primitives.base import OUTPUT, PARAM, Sums, UndeclaredSums
from tensor_engine.primitives.hyper_residual import conformance_graph
from tensor_engine.primitives.mix import _conformance_graph as _mix_graph
from tensor_engine.primitives.route import MOE_BASE, moe_block
from tensor_engine.relative import LAMB
from tensor_engine.sde import TrainingScale
from tensor_engine.solve import COPY_COMMON_PREFIX, upstream_params
from tensor_engine.torch_model import GraphModel
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.update_norms import ADAFACTOR, NORMUON, Clipped
from tensor_engine.validate import (ERROR_RATE, CheckReading, GradientPass, Outcome, ShippedModel, Stepped, Stepping,
                                     UserModule)
from tests import test_delta_rule_gate_laws as gates
from tests import test_dense_gradient_support_check as support
from tests import test_exact_base_build_check as exact
from tests import test_first_step_check as first_step
from tests import test_gradient_checks as grad
from tests import test_gradient_spectrum_check as spectrum
from tests import test_init_uncorrelated_check as uncorrelated
from tests import test_input_maps_check as maps
from tests import test_nonnegative_terms_check as nonnegative
from tests import test_norm_eps_dominance as eps
from tests import test_structural_premise_checks as premises
from tests import test_term_moments_check as moments
from tests import test_uncorrelated_terms_check as terms
from tests import test_use_sum_noncancellation as use_sum
from tests.derivation_grid import BASE, STACK, _rank_graph
from tests.premise_fixtures import FUSED_SIZES, MLP, Drawn, Edited, anisotropic, dense_mlp, shipped
from tests.test_claims_positivity import _act, _divided
from tests.test_lineage import _over_two
from tests.test_liveness import fused_attention_graph

# the models the planted violations and clean controls read, grouped as `premise_checks` groups its checks

# exact reads at init


def _norm_eps(value):
    return lambda monkeypatch: (norm_eps_dominance(eps._shipped(eps._norm_mlp("rms", value), eps.NORM_MLP, batch=4,
                                                                seq=4)), {"norm"})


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


def balled_table(radius: float) -> ShippedModel:
    """A frozen lookup table at init width^-1 (its column 2-norm shrinks: the ball is stated inactive) under a norm
    ball of ``radius``; its base columns' 2-norm is about 4 (16 entries of RMS 1)."""
    g = Graph()
    vocab = g.dim("vocab")
    h = g.linear(g.input("tokens", vocab), g.dim("d", width=1), "embed")
    g.limit_columns(h, NormBall(radius))
    g.loss(g.linear(h, vocab, "head"))
    g.freeze("embed")
    return ShippedModel(derive(g, init={"embed": Mono.of(width=-1)}, optimizer=ADAM), ADAM, {"vocab": 8, "d": 16}, {})


# gradient reads at init


def _structural_zero(monkeypatch):
    """A fused map's unread fourth part: dead in both W_qkv and b_qkv, rows no slice reads, so none derived dead."""
    graph = fused_attention_graph(parts=4)
    return dense_gradient_support(shipped(graph, {**FUSED_SIZES, "fused": 16})), {"W_qkv", "b_qkv"}


def _dense_support(monkeypatch):
    return dense_gradient_support(shipped(dense_mlp(), MLP)), {"W_in", "W_out"}


def _dead_block_slice(monkeypatch):
    return block_second_moment(shipped(fused_attention_graph(), FUSED_SIZES, optimizer=ADAM_MINI)), {"b_qkv"}


def _dense_blocks(monkeypatch):
    return block_second_moment(shipped(dense_mlp(), MLP, optimizer=ADAM_MINI)), {"W_in", "W_out"}


def _radial(edit):
    return lambda monkeypatch: (bounded_radial_share(shipped(dense_mlp(radial=True), MLP, edit=edit)), {"norm"})


def layer_mlp() -> Graph:
    """Dense x -> W_in -> LayerNorm -> W_out: a centred norm read by a linear readout."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    g.loss(g.linear(g.norm(g.linear(g.input("x", d_in, encoding="dense"), n, "W_in"), "norm", kind="layer"), d_out,
                    "W_out"))
    return g


def _invariant_slice(rows):
    """The fused qkv bias's derived dead rows (its key third), or ``rows`` planted in their place."""
    def reading(monkeypatch):
        model = shipped(fused_attention_graph(), FUSED_SIZES)
        if rows is not None:
            model.derivation.dead_rows = {"b_qkv": rows}
        return loss_invariant_slice(model), {"b_qkv"}
    return reading


def _loss_positions(last_only):
    def read(monkeypatch):
        if last_only:
            support.last_position_only(monkeypatch)
        return loss_reads_all(shipped(dense_mlp(), MLP, optimizer=ADAM)), {"W_out"}
    return read


def _mean_law(act):
    return lambda monkeypatch: (premise_checks.centred_remainder(
        shipped(dense_mlp(act), MLP, optimizer=MUON, inputs_are_data=True)), {"W_out"})


# the gradient's rank and spectrum at init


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


# stepped reads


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


def _zero_products(dtype):
    return lambda monkeypatch: premises.zero_product_step(dtype)


def _routed_decay(**stepping):
    """The MoE block at ``stepping``; its sites: every decayed parameter (`DECAY_STEP_STATIONARITY`) and the router
    (`RESONANT_BASE_CONSTANTS`)."""
    def read(monkeypatch):
        model = replace(terms._shipped("route"), stepping=Stepping(**stepping))
        decayed = {name for name, rule in model.rules.items() if DECAY_STEP_STATIONARITY in rule.assumes}
        return premise_checks.decay_product(model), decayed | {"routed"}
    return read


def _lamb(lr):
    return lambda monkeypatch: (premise_checks.relative_step_scale(
        shipped(dense_mlp(), MLP, optimizer=LAMB, stepping=Stepping(base_lr=lr))), {"W_in", "W_out"})


def _ademamix(memory):
    optimizer = Chain(AdEMAMix(memory=memory), "ademamix")
    return lambda monkeypatch: (premise_checks.ademamix_slow_moment_bound(
        shipped(dense_mlp(), MLP, optimizer=optimizer, stepping=Stepping(base_betas=(0.9, 0.999)))), {"W_in", "W_out"})


TANGENT_SPHERE = Sphere(MUON, per="row", step="tangent")


def _tangent(fan_in):
    return lambda monkeypatch: (premise_checks.tangent_share(
        shipped(dense_mlp(), {**MLP, "in": fan_in}, optimizer=TANGENT_SPHERE)), {"W_in"} if fan_in == 1 else
        {"W_in", "W_out"})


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


WIDE_VOCAB = {**MOE_BASE, "vocab": 4096}        # P / V = 64 / 4096: a selector's per-token imbalance averages out
INIT_READING = Assumptions(gradient_scale="init", propagation=Propagation(default=None))


def init_routed(top: int) -> ShippedModel:
    """The MoE block at the init reading (where the route states its own descent), k = ``top`` of 4 experts: k = 2
    normalised weights make the two products one-signed (v_e - u = +-w_other (v_1 - v_2), dw_1 = -dw_2); at k = 3 the
    step's shared router change mixes them."""
    return ShippedModel(derive_for(moe_block(), ADAM, INIT_READING), ADAM, {**WIDE_VOCAB, "topk": top}, {},
                        inputs_are_data=True, batch=4)


def _muon(eps):
    stepping = Stepping() if eps is None else Stepping(base_eps=eps)
    return lambda monkeypatch: (premise_checks.saturated_newton_schulz_branch(
        shipped(dense_mlp(), MLP, optimizer=MUON, stepping=stepping)), {"W_in", "W_out"})


def _clipped(d):
    optimizer = Chain(Clipped(Elementwise(power=2, moment="factored"), d), "adafactor")
    return lambda monkeypatch: (premise_checks.clip_inactive(shipped(dense_mlp(), MLP, optimizer=optimizer)),
                                {"W_in", "W_out"})


def _normuon(eps):
    stepping = Stepping() if eps is None else Stepping(base_eps=eps)
    return lambda monkeypatch: (premise_checks.damping_guard(
        shipped(dense_mlp(), MLP, optimizer=NORMUON, stepping=stepping)), {"W_in", "W_out"})


# statistical checks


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


def pooled_graph(overlap: bool = False) -> Graph:
    """Values of one dense input pooled (``overlap``: CSA-style over two blocks) with random logits of another."""
    g = Graph()
    d_in, d, block = g.dim("in"), g.dim("d", width=1), g.dim("block", compression=1)
    h = g.linear(g.input("x", d_in, encoding="dense"), d, "W_in")
    k = g.linear(g.input("y", d_in, encoding="dense"), d, "W_k")
    dims = g.dim("d2", width=1) if overlap else d
    y = g.pool(g.linear(h, dims, "W_v"), g.linear(k, dims, "W_z"), block, "pooled", overlap=overlap, out=(d,))
    g.loss(g.linear(y, g.dim("out"), "W_out"))
    return g


POOLED = {"in": 16, "d": 16, "d2": 32, "block": 4, "out": 8}


def pooled(monkeypatch, factor: float, overlap: bool = False) -> ShippedModel:
    """`pooled_graph` with its logits' map drawn ``factor`` times its rule's init (the derivation predicts the rule's)."""
    model = shipped(pooled_graph(overlap), POOLED, inputs_are_data=True)
    linear = type(of(next(op for op in model.derivation.graph.ops if op.output.name == "W_z")))
    init = linear.init
    monkeypatch.setattr(linear, "init", lambda self, op, shape, scale, ctx:
                        init(self, op, shape, scale, ctx) * (factor if op.param.name == "W_z" else 1.0))
    return model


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


def _routed(monkeypatch):
    return premise_checks.uncorrelated_terms(terms._shipped("route")), {"routed"}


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


def shared_mean_tokens(model):
    """Every token's embedding shifted by one shared random vector (twice the entries' sd): the router reads a common
    mean, which fixes unequal selection probabilities given the selector."""
    embed = model.params["embed__0"]
    shift = torch.randn(embed.shape[0], 1, generator=torch.Generator().manual_seed(1), dtype=embed.dtype)
    embed.add_(shift * embed.std() * 2)


def routed(edit=None) -> ShippedModel:
    return shipped(moe_block(), WIDE_VOCAB, {}, inputs_are_data=True, batch=4, edit=edit)


ROUTED_SITES = {"routed", "W_router", "W_gate", "W_up", "W_down"}
DIVIDED = {"in": 16, "d": 16, "flat": 16, "out": 8}


def paired_act(shift: float) -> ShippedModel:
    """silu on a width-sized linear map's output shifted by ``shift`` (stated: no flip negates it), or relu6 unshifted
    (stated for its Gaussian fourth moment; its input symmetric)."""
    graph = (_divided(lambda g, h: g.act(g.offset(h, "shift", value=shift), "silu", "act")) if shift else
             _act("relu6"))
    return shipped(graph, DIVIDED, inputs_are_data=True)


def copied_blocks(model):
    """Every block's parameters set to the first block's: the blocks write alike."""
    for key, p in model.params.items():
        name, _, layer = key.rpartition("__")
        if layer.isdigit() and int(layer) > 0 and f"{name}__0" in model.params:
            p.copy_(model.params[f"{name}__0"])


def two_block_streams(edit=None) -> ShippedModel:
    return shipped(conformance_graph(eps=0.0), HYPER, {"stream": 2}, inputs_are_data=True, edit=edit)


def _drawn(law):
    model = shipped(dense_mlp(), MLP)
    return lambda monkeypatch: (premise_checks.gaussian_inputs(
        Drawn(model.derivation, ADAM, MLP, inputs_are_data=True, law=law)), {"x"})


def selected(index, taps: bool = False) -> Graph:
    """Dense x -> W_in -> its positions selected by the fixed table ``index`` -> (with ``taps``, a 2-tap short
    convolution) -> W_out."""
    g = Graph()
    width = g.dim("width", width=1)
    picked = g.slice(g.linear(g.input("x", g.dim("feats"), encoding="dense"), width, "W_in"), (width,), "picked",
                     position_index=(1, index))
    g.loss(g.linear(g.shortconv(picked, g.dim("kernel"), "conv") if taps else picked, g.dim("out"), "W_out"))
    return g


SELECTED = {"feats": 8, "width": 16, "out": 8, "kernel": 2}


def opposed_taps(model):
    """Taps (1, -1): the second output position reads its copy less the first's, so the first copy's gradient carries
    the second's negated and the scatter cancels them."""
    for key, p in model.params.items():
        if key.rsplit("__", 1)[0] == "conv":
            p.copy_(torch.tensor([1.0, -1.0], dtype=p.dtype).expand_as(p))


def selection(planted: bool) -> ShippedModel:
    """Planted: [0, 0] read by `opposed_taps`; clean: [0, 2, 0] read position-wise, its copies' gradients from
    independent targets."""
    return (shipped(selected([0, 0], taps=True), SELECTED, inputs_are_data=True, edit=opposed_taps) if planted else
            shipped(selected([0, 2, 0]), SELECTED, inputs_are_data=True))


def sign_reads(vocab: int) -> Graph:
    """Dense x (32 features) -> W1 -> d (64) -> head -> ``vocab``, 64 uses per step: W1 reads Gaussian data."""
    g = Graph()
    features, d = g.dim("features", width=1, base_size=32), g.dim("d", width=1, base_size=64)
    h = g.linear(g.input("x", features, encoding="dense"), d, "W1", base_uses=64)
    g.loss(g.linear(h, g.dim("vocab", base_size=vocab), "head", base_uses=64))
    return g


def sign_read(vocab: int = 50, damping: float = 0.0, edit=None, **kwargs) -> ShippedModel:
    """`sign_reads` under Adam on declared data, W1's step-one law declared at a P_eff and ``damping``
    (`finite_width.declare`), its parameters edited by ``edit`` (`Edited`)."""
    d = fw.declare(derive_for(sign_reads(vocab), ADAM), ADAM, {"W1": declared(40.0, "a test's declared P_eff")},
                   damping=damping)
    return Edited(d, ADAM, inputs_are_data=True, edit=edit or (lambda model: None), **kwargs)


def coupled_head(model):
    """The head at 30 times its init: its saturated softmax over 2 classes makes W1's cotangents a function of its
    inputs, which gives the gradient a mean across examples."""
    model.params["head__0"].mul_(30.0)


def signed(planted: bool) -> ShippedModel:
    """Planted: `coupled_head` at 16 examples; clean: the head at its init over 50 classes."""
    return sign_read(2, edit=coupled_head, batch=16) if planted else sign_read()


def damped(u: float) -> ShippedModel:
    """`sign_read` with eps half the rms of W1's gradient (its rows' variances differ), Var G its mean square's mean
    over `MEAN_SEEDS` seeds no check here reads; u declared: 0.5 matches it."""
    model = sign_read()
    squares = [float(model.step(["W1"], seed)["W1"][0].grad.square().mean())
               for seed in range(1000, 1000 + premise_checks.MEAN_SEEDS)]
    return sign_read(damping=u, stepping=Stepping(base_eps=0.5 * math.sqrt(sum(squares) / len(squares))))


# check function -> (its planted violation, its clean control: monkeypatch -> (its reading, the sites)), whether it
# can refute
PLANTED = {
    # exact reads at init
    norm_eps_dominance: (_norm_eps(1e3), _norm_eps(1e-6), True),
    fixed_norm_group_entries: (_group(1), _group(2), True),
    buffers_coincide: (_buffers(True), _buffers(False), True),
    unreached_parameter: (_side(True), _side(False), True),
    regular_parameter_map: (_map(1.0), _map(None), True),          # f' = 0 at one
    premise_checks.use_positions: (lambda monkeypatch: premises.pairwise_use(4),
                                   lambda monkeypatch: premises.pairwise_use(1), True),
    premise_checks.nonzero_multipliers: (_gain(_zero_first_gain), _gain(None), True),
    premise_checks.bounded_sinkhorn_logits: (_sinkhorn_gates(1.0), _sinkhorn_gates(0.1), True),
    premise_checks.norm_statistic_at_mean: (_zero_stream_rows(True), _zero_stream_rows(False), True),
    premise_checks.bitwise_copies: (_hyper_copies(True), _hyper_copies(False), True),
    premise_checks.norm_ball_inactive: (
        lambda monkeypatch: (premise_checks.norm_ball_inactive(balled_table(1.0)), {"embed"}),
        lambda monkeypatch: (premise_checks.norm_ball_inactive(balled_table(100.0)), {"embed"}), True),
    # gradient reads at init
    dense_gradient_support: (_structural_zero, _dense_support, True),
    block_second_moment: (_dead_block_slice, _dense_blocks, True),
    bounded_radial_share: (_radial(grad._columns_equal), _radial(lambda model: None), True),
    premise_checks.loss_invariant_parameter: (
        lambda monkeypatch: premises.gain_before_norm(100.0, monkeypatch),
        lambda monkeypatch: premises.gain_before_norm(None, monkeypatch), True),
    # the query third planted as dead: its gradient is witnessed nonzero
    loss_invariant_slice: (_invariant_slice(((Fraction(0), Fraction(1, 3)),)), _invariant_slice(None), True),
    loss_reads_all: (_loss_positions(True), _loss_positions(False), True),
    # GELU's mean is below its spread at init (rule B's remainder dominates); sigmoid's is far above it
    premise_checks.centred_remainder: (_mean_law("gelu"), _mean_law("sigmoid"), True),
    # the gradient's rank and spectrum at init
    full_rank_gradient: (_full_rank(spectrum._confined_hidden), _full_rank(lambda model: None), True),
    capped_rank_gradient: (_capped({**spectrum.BRANCH, "in": 8}), _capped(spectrum.BRANCH, batch=1, seq=4), True),
    rank_one_gradient: (_rank_one(2), _rank_one(1), True),
    dense_rank_one_factor: (_rank_one_factor("relu", spectrum.WIDE), _rank_one_factor("tanh", spectrum.NARROW),
                            True),
    orthogonal_linear_branch: (_linear_branch, None, True),     # `NO_CLEAN_CASE`
    row_block_saturation: (_slice(1e-4, 3), _slice(1.0, 10), True),
    # stepped reads
    damping_above_roundoff: (_eigenbasis(torch.float32), _eigenbasis(None), True),
    normal_range: (_stored_range(E4M3, base_lr=1e3), _stored_range(BF16), True),
    # a sphere of one radius per matrix rescales the free rows; decoupled decay is set aside (its own rule's)
    gradient_free_slice: (_detached_slice(Sphere(ADAM)), _detached_slice(ADAM, base_weight_decay=0.1), True),
    premise_checks.exact_zero_products: (_zero_products(torch.float16), _zero_products(None), True),
    # lr wd = 1 exactly at the base build (ratios 1): no stationary decay, and the router's resonance
    premise_checks.decay_product: (_routed_decay(base_lr=0.5, base_weight_decay=2.0),
                                   _routed_decay(base_weight_decay=0.1), True),
    premise_checks.relative_step_scale: (_lamb(2.0), _lamb(1e-3), True),
    premise_checks.ademamix_slow_moment_bound: (_ademamix(1000.0), _ademamix(10.0), True),     # the paper's beta3
    # rows of one entry: every gradient of a row-sphere point is radial, W_in has no tangent part
    premise_checks.tangent_share: (_tangent(1), _tangent(16), True),
    premise_checks.sphere_iterates_on_radius: (_raw_sphere(True), _raw_sphere(False), True),
    premise_checks.router_own_descent: (
        lambda monkeypatch: (premise_checks.router_own_descent(init_routed(3)), {"routed"}),
        lambda monkeypatch: (premise_checks.router_own_descent(init_routed(2)), {"routed"}), True),
    premise_checks.saturated_newton_schulz_branch: (_muon(1e6), _muon(None), True),     # eps dwarfing ||M||_F
    premise_checks.clip_inactive: (_clipped(1.0), _clipped(2.0), True),     # Adafactor's d = 1 binds at step one
    # eps = 1 above NorMuon's sqrt(V) (the row RMS of an orthogonal step, about n^-1/2)
    premise_checks.damping_guard: (_normuon(1.0), _normuon(None), True),
    # statistical checks
    uniform_ids: (_ids(_zipf()), _ids(None), True),
    spread_attention: (_query_init(4.0), _query_init(1.0), True),
    use_sum_noncancellation: (_activation("tanh"), _activation("relu"), False),   # cancelling is partial
    uncorrelated_coordinates: (lambda monkeypatch: uncorrelated.copied_coordinates(), _rotated_coordinates, True),
    uncorrelated_writes: (uncorrelated.aligned_writes, _random_writes, True),
    uncorrelated_copy_gradients: (uncorrelated.tied_copies, _separated_copies, True),
    premise_checks.common_copy_part: (_common_copies(True), _common_copies(False), False),     # not shown: partial
    premise_checks.uncorrelated_terms: (terms.tied_members, _routed, True),
    premise_checks.nonnegative_terms: (nonnegative.cancelling_streams, nonnegative.copied_streams, True),
    premise_checks.term_moments: (moments.alternating_operands, moments.independent_operands, True),
    premise_checks.balanced_exposure: (
        lambda monkeypatch: (premise_checks.balanced_exposure(routed(shared_mean_tokens)), ROUTED_SITES),
        lambda monkeypatch: (premise_checks.balanced_exposure(routed()), ROUTED_SITES), True),
    premise_checks.symmetric_act_input: (
        lambda monkeypatch: (premise_checks.symmetric_act_input(paired_act(-1.0)), {"act"}),
        lambda monkeypatch: (premise_checks.symmetric_act_input(paired_act(0.0)), {"act"}), True),
    premise_checks.writes_across_blocks: (
        lambda monkeypatch: (premise_checks.writes_across_blocks(two_block_streams(copied_blocks)), {"res"}),
        lambda monkeypatch: (premise_checks.writes_across_blocks(two_block_streams()), {"res"}), True),
    premise_checks.gaussian_inputs: (_drawn(anisotropic), _drawn(lambda name, x: x), True),
    premise_checks.selection_noncancellation: (
        lambda monkeypatch: (premise_checks.selection_noncancellation(selection(True)), {"picked"}),
        lambda monkeypatch: (premise_checks.selection_noncancellation(selection(False)), {"picked"}), True),
    premise_checks.cotangent_sign_independence: (
        lambda monkeypatch: (premise_checks.cotangent_sign_independence(signed(True)), {"W1"}),
        lambda monkeypatch: (premise_checks.cotangent_sign_independence(signed(False)), {"W1"}), True),
    premise_checks.declared_damping: (lambda monkeypatch: (premise_checks.declared_damping(damped(1.0)), {"W1"}),
                                      lambda monkeypatch: (premise_checks.declared_damping(damped(0.5)), {"W1"}), True),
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


@pytest.mark.parametrize("check", [c for c, (_, clean, _) in PLANTED.items() if clean is not None],
                         ids=lambda f: f.__name__)
def test_each_check_holds_on_its_clean_control(check, monkeypatch):
    """Every clean site read and held, or (a statistical test's) not rejected: never confirmed by a test."""
    _, clean, _ = PLANTED[check]
    reading, sites = clean(monkeypatch)
    assert sites and sites <= set(reading.margins) and reading.consistent
    assert set(reading.outcomes.values()) == {Outcome.NOT_REJECTED if reading.tested else Outcome.HELD}


# each check binds exactly the sites its derivation states its premises on: per site, the statements carrying its
# `Check`, enumerated where the derivation states them (rules, sums, parameters, statement text or records)


def _by_site(pairs) -> dict[str, set[str]]:
    """Per site of (site, statement) ``pairs``, its statements' names."""
    out: dict[str, set[str]] = {}
    for site, s in pairs:
        out.setdefault(site, set()).add(s.name)
    return out


def _either(*statings):
    """The sites any of ``statings`` gives, each with every statement they give it."""
    def stating(model, check):
        out: dict[str, set[str]] = {}
        for found in statings:
            for site, names in found(model, check).items():
                out.setdefault(site, set()).update(names)
        return out
    return stating


def _by_rules(model, check):
    d = model.derivation
    return _by_site((op.output.name, s) for op in d.graph.ops for s in of(op).stated(op, d.assumptions)
                    if s.check == check)


def _by_sums(model, check):
    d = model.derivation
    pairs = []
    for op in d.graph.ops:
        try:
            sums = of(op).accumulations(op, d) if of(op).sums is Sums.DECLARED else ()
        except UndeclaredSums:
            continue
        pairs += [(op.output.name, s) for acc in sums for s in acc.assumes if s.check == check]
    return _by_site(pairs)


def _on_params(model, check, table="param_stated"):
    return _by_site((p, s) for p, items in getattr(model.derivation, table).items() for s in items if s.check == check)


def _unstepped(model, check):
    return _on_params(model, check, "unstepped")


def _in_rules(model, check):
    return _by_site((p, s) for p, rule in model.rules.items() for s in rule.assumes if s.check == check)


def _upstream(model, check):
    """The norms stating it on the trainable parameters upstream of them (`Primitive.upstream_stated`)."""
    d = model.derivation
    return _by_site((op.output.name, s) for op in d.graph.ops if upstream_params(list(op.inputs)) & d.params.keys()
                    for s in of(op).upstream_stated(op, d, model.optimizer) if s.check == check)


def _derivation_stated(model, check):
    return [s for s in model.derivation.stated if s.check == check]


def _named_in_statement(model, check):
    """The tensors each statement of it names as its sites (its text's prefix, before ": ")."""
    tensors = model.derivation.graph.tensors
    return _by_site((t, s) for s in _derivation_stated(model, check) for t in tensors
                    if re.search(rf"(^|, ){re.escape(t)}( \(|,|$)", s.statement.split(": ")[0]))


def _value_mapped(model, check):
    ops = model.derivation.graph.ops
    return _by_site((op.output.name, s) for s in _derivation_stated(model, check) for op in ops if op.value_mapped)


def _computed_copies(model, check):
    return _by_site((t, s) for s in _derivation_stated(model, check) for t in computed(model.derivation.graph))


def _copy_sites(model, check):
    """The sums over copies the derivation states it at: the site its name carries."""
    return _by_site((s.name[len(COPY_COMMON_PREFIX):], s) for s in _derivation_stated(model, check))


def _rounding_records(model, check):
    noise = rounding_noise(model.derivation, model.optimizer, TrainingScale(), model.stepping.storage)
    return _by_site((p, s) for p, record in noise.items() for s in record.assumes if s.check == check)


def _loss_and_returned(model, check):
    """No derivation states it (liveness's convention, `liveness.LOSS_READS_ALL`): the tensors the loss reads."""
    graph = model.derivation.graph
    return {t.producer.output.name: {LOSS_READS_ALL.name} for t in (*graph.loss_inputs, *graph.return_inputs)
            if t.producer is not None}


def _on_captures(model, check):
    return _by_site((p, s) for p, capture in model.derivation.capture.items() for s in capture.stated
                    if s.check == check)


def _by_first_step(model, check):
    """The ops whose first-step rules state it (`StepConstants.rules_sites`) at the base build."""
    constants = premise_checks.first_step_constants(model)
    return {} if isinstance(constants, str) else _by_site(
        (site, s) for s, sites in constants.rules_sites.items() if s.check == check for site in sites)


def _input_laws(model, check):
    """The dense inputs whose first-step constants state their law under it (`StepConstants.input_stated`); none
    where the first step is refused."""
    constants = premise_checks.first_step_constants(model)
    return {} if isinstance(constants, str) else _by_site(
        (site, s) for site, s in constants.input_stated.items() if s.check == check)


def _on_crossovers(model, check):
    """The reads whose declared first-step crossovers rest on it (`finite_width.declare`)."""
    return _by_site((c.tensor, s) for found in model.derivation.crossovers.values() for c in found for s in c.under
                    if s.check == check)


def reading_sites(d, check: Check) -> dict[str, set[str]]:
    """The ops derivation ``d``'s attainment readings state a premise of ``check`` at (`InitStructure.readings`)."""
    readings = InitStructure(d.graph, *zero_at_init(d.graph, zero_scale_params(d))).readings()
    return _by_site((op.output.name, s) for s, ops in readings.items() if s.check == check and s in d.stated
                    for op in ops)


def _at_readings(model, check):
    return reading_sites(model.derivation, check)


def _readout_zero_products():
    _, optimizer, d, _ = premises._coupled_readout(False)
    return ShippedModel(d, optimizer, premises.READOUT, {}, stepping=Stepping(base_weight_decay=0.1))


def _invariant_gain():
    graph = premises._gain_before_norm(premises.GAIN_PLACEMENTS["direct"])(lambda dim: ())
    return ShippedModel(derive_for(graph, ADAM), ADAM, {"vocab": 8, "d": 16}, {})


def _routed_decayed():
    return replace(terms._shipped("route"), stepping=Stepping(base_weight_decay=0.1))


def _transformer():
    return shipped(M.transformer(), BASE, {}, inputs_are_data=True)


def _deep_modern():
    return shipped(M.deep_transformer(modern=True), BASE, STACK, inputs_are_data=True)


_TERMS = _either(_by_rules, _by_sums)
# premise check -> per case, (a model whose derivation states premises of it, where it states them)
BINDINGS = {
    # exact reads at init
    norm_eps_dominance.check: ((lambda: eps._shipped(eps._norm_mlp("rms", 1e-6), eps.NORM_MLP), _by_rules),),
    fixed_norm_group_entries.check: ((lambda: shipped(exact.undeclared_group_graph("rms"), {"d": 2}, {}),
                                      _upstream),),
    buffers_coincide.check: ((lambda: exact._shipped_buffers(exact.ONES), _named_in_statement),),
    unreached_parameter.check: ((lambda: exact.side_module(reads=False), _unstepped),),
    regular_parameter_map.check: ((lambda: maps.mapped(lambda g: 1 + g, 0.0)[1], _value_mapped),),
    premise_checks.use_positions.check: ((lambda: ShippedModel(derive_for(premises._pairwise_gain(), ADAM), ADAM,
                                                               premises.ATTENTION, {}, seq=1), _on_params),),
    premise_checks.nonzero_multipliers.check: ((lambda: shipped(gained_mlp(), MLP), _by_rules),),
    premise_checks.bounded_sinkhorn_logits.check: (
        (lambda: shipped(M.multi_stream(), MULTI_STREAM, inputs_are_data=True), _by_rules),),
    premise_checks.norm_statistic_at_mean.check: ((_transformer, _by_first_step),),
    premise_checks.bitwise_copies.check: ((hyper_streams, _computed_copies),),
    premise_checks.norm_ball_inactive.check: ((lambda: balled_table(100.0), _named_in_statement),),
    # gradient reads at init
    dense_gradient_support.check: ((lambda: shipped(dense_mlp(), MLP), _on_params),),
    block_second_moment.check: ((lambda: shipped(dense_mlp(), MLP, optimizer=ADAM_MINI), _on_params),),
    bounded_radial_share.check: ((lambda: shipped(dense_mlp(radial=True), MLP), _by_rules),
                                 (lambda: shipped(layer_mlp(), MLP), _by_rules)),
    premise_checks.loss_invariant_parameter.check: ((_invariant_gain, _unstepped),),
    loss_invariant_slice.check: ((lambda: shipped(fused_attention_graph(), FUSED_SIZES), _on_params),),
    loss_reads_all.check: ((lambda: shipped(dense_mlp(), MLP), _loss_and_returned),),
    premise_checks.centred_remainder.check: (
        (lambda: shipped(dense_mlp("sigmoid"), MLP, optimizer=MUON, inputs_are_data=True), _on_captures),),
    # the gradient's rank and spectrum at init
    full_rank_gradient.check: ((lambda: shipped(dense_mlp(), spectrum.NARROW, optimizer=SHAMPOO), _on_params),),
    capped_rank_gradient.check: (
        (lambda: shipped(spectrum._branch(), spectrum.BRANCH, {"stream": 1}, optimizer=spectrum.CAP, batch=1, seq=4),
         _on_params),
        (lambda: shipped(_rank_graph("dense", 16, Mono()), optimizer=Chain(Orthogonal(rank="auto"))), _on_params)),
    rank_one_gradient.check: ((lambda: shipped(dense_mlp(), spectrum.NARROW, optimizer=spectrum.RANK_ONE, batch=1,
                                               seq=1), _on_params),),
    dense_rank_one_factor.check: ((lambda: shipped(dense_mlp("tanh"), spectrum.NARROW,
                                                   optimizer=spectrum.BALANCED_ONE, batch=1, seq=1), _on_params),),
    orthogonal_linear_branch.check: (
        (lambda: shipped(fused_attention_graph(), FUSED_SIZES, optimizer=spectrum.LINEAR), _on_params),),
    row_block_saturation.check: ((spectrum.banded, _on_params),),
    # stepped reads
    damping_above_roundoff.check: ((first_step.soap_mlp, _on_params),),
    normal_range.check: ((lambda: first_step.adam_mlp(BF16)[0], _rounding_records),),
    gradient_free_slice.check: ((lambda: first_step.detached(ADAM, module=False), _on_params),),
    premise_checks.exact_zero_products.check: ((_readout_zero_products, _on_params),),
    premise_checks.decay_product.check: ((_routed_decayed, _either(_in_rules, _by_rules)),),
    premise_checks.relative_step_scale.check: ((lambda: shipped(dense_mlp(), MLP, optimizer=LAMB), _on_params),),
    premise_checks.ademamix_slow_moment_bound.check: (
        (lambda: shipped(dense_mlp(), MLP, optimizer=ADEMAMIX), _on_params),),
    premise_checks.tangent_share.check: ((lambda: shipped(dense_mlp(), MLP, optimizer=TANGENT_SPHERE), _on_params),),
    premise_checks.sphere_iterates_on_radius.check: (
        (lambda: shipped(spectrum._branch(), spectrum.BRANCH, {"stream": 1}, optimizer=RAW_ROW_SPHERE), _on_params),),
    premise_checks.router_own_descent.check: ((lambda: init_routed(2), _by_rules),),
    premise_checks.saturated_newton_schulz_branch.check: (
        (lambda: shipped(dense_mlp(), MLP, optimizer=MUON), _on_params),),
    premise_checks.clip_inactive.check: ((lambda: shipped(dense_mlp(), MLP, optimizer=ADAFACTOR), _on_params),),
    premise_checks.damping_guard.check: ((lambda: shipped(dense_mlp(), MLP, optimizer=NORMUON), _on_params),),
    # statistical checks
    uniform_ids.check: ((_transformer, _by_rules),),
    spread_attention.check: ((_transformer, _by_rules), (lambda: shipped(pooled_graph(), POOLED), _by_rules)),
    use_sum_noncancellation.check: ((lambda: use_sum._shipped("relu"), _on_params),),
    uncorrelated_coordinates.check: ((_deep_modern, _named_in_statement),),
    uncorrelated_writes.check: ((lambda: shipped(M.prenorm_mlp_stack(stream="normalized"), uncorrelated.STACK_BASE,
                                                 STACK, inputs_are_data=True), _by_sums),),
    uncorrelated_copy_gradients.check: (
        (lambda: shipped(uncorrelated._differing_copies(), inputs_are_data=True), _on_params),),
    premise_checks.common_copy_part.check: (
        (lambda: shipped(gated_copies(), GATED_COPIES, inputs_are_data=True), _copy_sites),),
    premise_checks.uncorrelated_terms.check: (
        (lambda: terms._shipped("depth_push"), _TERMS), (lambda: terms._shipped("route"), _TERMS),
        (lambda: terms._shipped("shortconv"), _TERMS), (lambda: terms._shipped("position_reduce"), _TERMS),
        (lambda: shipped(_over_two("mix", "copy_c"), {"vocab": 8, "d": 8, "h": 4, "o": 4, "c": 2, "b": 4, "a": 2}, {},
                         inputs_are_data=True), _TERMS)),
    premise_checks.nonnegative_terms.check: (
        (lambda: shipped(_mix_graph(), nonnegative.MIX_BASE, {}, inputs_are_data=True), _TERMS),),
    premise_checks.term_moments.check: (
        (lambda: shipped(_mix_graph(), nonnegative.MIX_BASE, {}, inputs_are_data=True), _TERMS),),
    premise_checks.balanced_exposure.check: ((routed, _either(_by_rules, _on_params)),),
    premise_checks.symmetric_act_input.check: ((lambda: paired_act(-1.0), _at_readings),),
    premise_checks.writes_across_blocks.check: ((two_block_streams, _either(_by_rules, _by_sums)),),
    premise_checks.gaussian_inputs.check: (
        (lambda: shipped(dense_mlp(), MLP, inputs_are_data=True), _either(_input_laws, _by_rules)),
        (lambda: shipped(gates.graph("head"), gates.BASE, {}, inputs_are_data=True), _either(_input_laws, _by_rules))),
    premise_checks.selection_noncancellation.check: (
        (lambda: selection(False), _by_rules),),
    premise_checks.cotangent_sign_independence.check: ((lambda: signed(False), _on_crossovers),),
    premise_checks.declared_damping.check: ((lambda: sign_read(damping=0.5), _on_crossovers),),
}


def test_every_check_has_a_binding():
    assert set(BINDINGS) == set(premise_checks.CHECKS)


@pytest.mark.parametrize("check, case", [(check, i) for check, cases in BINDINGS.items() for i in range(len(cases))],
                         ids=lambda found: found.name if isinstance(found, Check) else str(found))
def test_each_check_binds_exactly_the_sites_its_premises_are_stated_on(check, case):
    """On a model stating premises of it, the check's reading names, per site, exactly the statements carrying its
    `Check` the derivation states there, each site read, and no other site."""
    make, stating = BINDINGS[check][case]
    model = make()
    sites = stating(model, check)
    reading = premise_checks.CHECKS[check](model)
    assert sites and {site: {s.name for s in items} for site, items in reading.premises.items()} == sites
    assert all(s.check == check for items in reading.premises.values() for s in items)
    assert set(reading.outcomes) == set(sites)


# what a check reads nothing at, or reads only in part, is never a pass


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
    assert {(*key[:2], *key[3:]) for key in tests} == {("one", 0, 0, 1)}
    assert partial == {"one": "8 of 12 pair readings (a seed's block) have a coordinate zero over its sampled rows: "
                              "not read; a pair is tested on the seeds reading it, one no seed reads not at all"}


def test_a_pair_zero_at_one_seed_is_tested_on_the_seeds_reading_it():
    """Correlation +1 at 31 seeds, the second coordinate zero at the 32nd: the pair is refuted on the 31, the unread
    reading reported."""
    x = torch.randn(32, 1, 5, 1, dtype=torch.float64).expand(32, 1, 5, 2).clone()
    x[-1, ..., 1] = 0
    found = [premise_checks._correlations(seed) for seed in x]
    unmeasured = {}
    tests, partial = premise_checks._correlation_tests({("pair", 0): found}, unmeasured)
    ((key, test),) = tests.items()
    assert key[3:] == (0, 1) and test.units == 31 and test.p_value(ERROR_RATE) < ERROR_RATE and not unmeasured
    assert partial == {"pair": "1 of 32 pair readings (a seed's block) have a coordinate zero over its sampled rows: "
                               "not read; a pair is tested on the seeds reading it, one no seed reads not at all"}


def test_the_seed_search_ends_where_no_count_rejects_and_finds_the_least_one_that_does():
    """No seed's bounds betting (upper 0): inconclusive, named, without searching. Mixed bounds search from the most
    favourable seed's, a two-sided test from its larger side (lower -3, upper 1: values at -3); a small upper bound
    needs many seeds, bisected to the least whose p (the betting p of that many seeds there) is below the level."""
    level = ERROR_RATE
    never = premise_checks.mean_test([0.0] * 4, [(-1.0, 0.0)] * 4, [0.5] * 4, 1)
    assert premise_checks._underpowered(never, 0.0, level).endswith("no seed count reaches the level")

    def betting(value, bound, n, sides):
        return premise_checks.mean_test([value] * n, [bound] * n, [0.5] * n, sides).p_value(level)
    for test, value, bound in ((premise_checks.mean_test([0.0, 0.0], [(-1.0, 0.0), (-1.0, 3.0)], [0.5] * 2, 1), 3.0,
                                (-1.0, 3.0)),
                               (premise_checks.mean_test([0.0], [(-3.0, 1.0)], [0.5], 2), -3.0, (-3.0, 1.0)),
                               (premise_checks.mean_test([1e-3] * 4, [(-1.0, 1e-3)] * 4, [0.5] * 4, 1), 1e-3,
                                (-1.0, 1e-3))):
        need = premise_checks._seeds_needed(test, level)
        assert premise_checks._least_p(test, need) == pytest.approx(betting(value, bound, need, test.sides), rel=1e-9)
        assert betting(value, bound, need, test.sides) < level <= betting(value, bound, need - 1, test.sides)
        assert premise_checks._underpowered(test, 0.0, level).endswith("would") and need > test.units


def _flip_graph():
    """x -> h = W x, read by: a contraction with its own expand copy (a copy has no row of its own), a contraction
    with W h's re-projection k (k depends on W: tied), a contraction of h with itself (two slots), a zero matrix's
    output, and a plain one with an independent matrix's output."""
    g = Graph()
    d_in, n, two = g.dim("in"), g.dim("hidden", width=1), g.dim("two")
    x = g.input("x", d_in, encoding="dense")
    h = g.linear(x, n, "W")
    copied = g.expand(h, (n, two), "copied", new=(1,))
    k = g.linear(h, n, "K")
    zero = g.linear(h, n, "Z", zero_init=True)
    other = g.linear(x, n, "V")
    reads = {name: g.contract(a, b, over=(n,), name=name)
             for name, (a, b) in {"tied": (h, k), "self": (h, h), "plain": (h, other), "zero": (zero, other)}.items()}
    c = g.contract(copied, copied, over=(two,), name="c")
    g.loss(g.linear(g.add(g.add(zero, k, "s1"), other, "s2"), d_in, "W_out"))
    return g, n, two, reads, c


def test_a_row_flip_symmetry_is_derived_only_where_the_flip_negates_one_read_entry_alone():
    """Derived: an independent matrix's rows read at one slot, by a reader no other input or parameter of which
    depends on that matrix. Not: a copy, a zero matrix, a reader whose other input depends on the matrix (tied), the
    entry read at two slots, or a module whose traced law is not sign-symmetric."""
    g, n, two, reads, c = _flip_graph()
    ops = {name: t.producer for name, t in reads.items()}
    assert premise_checks.row_flip(ops["plain"], 0, [n], False).startswith("W = W applied, the engine draw")
    assert premise_checks.row_flip(c.producer, 0, [two], False) is None
    assert premise_checks.row_flip(ops["zero"], 0, [n], False) is None
    assert premise_checks.row_flip(ops["tied"], 0, [n], False) is None
    assert premise_checks.row_flip(ops["self"], 0, [n], False) is None
    assert premise_checks.row_flip(ops["plain"], 0, [n], True) is None        # no traced law
    g.params["W"].init_law = "normal"
    assert "its traced 'normal' init" in premise_checks.row_flip(ops["plain"], 0, [n], True)
    g.tie_depth("W")        # one matrix at every layer reaches its own inputs through the earlier ones
    assert premise_checks.row_flip(ops["plain"], 0, [n], False) is None


def test_a_term_flip_is_derived_for_a_matrix_s_slices_and_its_input_s_rows_unless_tied():
    g, n, _, _, _ = _flip_graph()
    k = next(op for op in g.ops if op.param is not None and op.param.name == "K")
    assert premise_checks._term_flip(k, (PARAM, (-1,)), False).startswith("K is linear in K")
    assert premise_checks._term_flip(k, (0, (-1,)), False).startswith("W = W applied")
    assert premise_checks._term_flip(k, (OUTPUT, (-1,)), False) is None
    g.tie_depth("K")
    assert premise_checks._term_flip(k, (PARAM, (-1,)), False) is None


def test_a_derived_term_s_cross_moments_vanish_on_the_executed_draws():
    """K h's terms from K's columns 0 and 1 (K[:, j] h_j), sampled over seeds of the shipped executor: the seeds' mean
    correlation within the two-sided t band at the level."""
    g, *_ = _flip_graph()
    model = shipped(g, {"in": 16, "hidden": 8, "two": 2}, inputs_are_data=True)
    op = next(o for o in model.derivation.graph.ops if o.param is not None and o.param.name == "K")
    assert premise_checks._term_flip(op, (PARAM, (-1,)), False) is not None
    found = []
    for seed in range(200):
        (xs, w, _), *_ = model.executions([op], seed)[op]
        h, w = xs[0].double().reshape(-1, 8), w.double().reshape(8, 8)
        a, b = (torch.outer(h[:, j], w[:, j]).flatten() for j in (0, 1))
        found.append(float(a @ b / (a.norm() * b.norm())))
    band = stats.t.ppf(1 - ERROR_RATE / 2, len(found) - 1) * np.std(found, ddof=1) / math.sqrt(len(found))
    assert abs(np.mean(found)) <= band


def test_a_derived_coordinate_s_cross_moments_vanish_on_the_executed_draws():
    """The plain read's derived coordinates (W x) sampled over seeds of the shipped executor, as K reads them: the
    seeds' mean correlation of two of them within the two-sided t band at the level."""
    g, n, _, reads, _ = _flip_graph()
    assert premise_checks.row_flip(reads["plain"].producer, 0, [n], False) is not None
    model = shipped(g, {"in": 16, "hidden": 8, "two": 2}, inputs_are_data=True)
    op = next(o for o in model.derivation.graph.ops if o.param is not None and o.param.name == "K")
    found = [premise_checks._correlations(runs[0][0][0].double().reshape(1, -1, 8))[0][0, 0, 1]
             for runs in (model.executions([op], seed)[op] for seed in range(200))]
    band = stats.t.ppf(1 - ERROR_RATE / 2, len(found) - 1) * np.std(found, ddof=1) / math.sqrt(len(found))
    assert abs(np.mean(found)) <= band


def test_a_derived_site_holds_with_no_sample_and_others_are_tested(monkeypatch):
    """Where every operand's coordinates carry a row-flip symmetry the site is held exactly and nothing is sampled;
    the copied coordinates, which carry none, are tested and refute."""
    model = shipped(uncorrelated._copied_along_two(), {"vocab": 32, "d": 16, "half": 8, "two": 2}, {},
                    inputs_are_data=True)
    assert uncorrelated_coordinates(model).outcomes == {"scores": Outcome.REFUTED}
    monkeypatch.setattr(premise_checks, "row_flip",
                        lambda op, slot, dims, module: f"{op.inputs[slot].name}: a row flip")
    monkeypatch.setattr(ShippedModel, "executions", lambda *args: pytest.fail("a derived site sampled"))
    found = uncorrelated_coordinates(model)
    assert found.outcomes == {"scores": Outcome.HELD} and not found.margins
    assert set(found.derived["scores"].split("; ")) == {"q: a row flip", "k: a row flip"}


def test_a_value_mapped_op_with_no_layer_read_is_unmeasured(monkeypatch):
    model = maps.mapped(lambda g: 1 + g, 0.0)[1]
    monkeypatch.setattr(type(model), "parameters", lambda self, ops, seed: {op: [] for op in ops})
    found = regular_parameter_map(model)
    assert found.premises and set(found.outcomes.values()) == {Outcome.UNMEASURED} and not found.margins


def _reading_nothing(monkeypatch):
    """Every executed read of either model kind returns nothing: no execution, use, stored copy, layer, buffer or
    returned tensor."""
    def none(self, ops, seed, *args, **kwargs):
        return {op: [] for op in ops}

    def no_pass(self, ops, params, seed, *args, **kwargs):
        return GradientPass({op: [] for op in ops}, {name: [] for name in params})

    def no_copies(self, params, seed, *args, **kwargs):
        return {name: [] for name in params}
    run = UserModule.run
    for kind in (ShippedModel, UserModule):
        for name, read in (("executions", none), ("parameters", none), ("buffers", none), ("gradients", no_pass),
                           ("step", no_copies)):
            monkeypatch.setattr(kind, name, read)
    monkeypatch.setattr(UserModule, "run", lambda self, seed, edit=None: (
        found if isinstance(found := run(self, seed, edit), str) else (found[0], ())))


@pytest.mark.parametrize("check, case", [(check, i) for check, cases in BINDINGS.items() for i in range(len(cases))],
                         ids=lambda found: found.name if isinstance(found, Check) else str(found))
def test_a_check_that_reads_nothing_never_passes(check, case, monkeypatch):
    """Each check on a model stating its premises whose every executed read returns nothing: no site held or not
    rejected (`CheckReading`: margins resting on no observation leave their site unmeasured)."""
    model = BINDINGS[check][case][0]()
    _reading_nothing(monkeypatch)
    reading = premise_checks.CHECKS[check](model)
    assert reading.premises and not {Outcome.HELD, Outcome.NOT_REJECTED} & set(reading.outcomes.values())


def test_margins_resting_on_no_observation_leave_their_site_unmeasured():
    premises = {"norm": (NORM_EPS_DOMINANCE,)}
    found = CheckReading(NORM_EPS_DOMINANCE.check, premises, {"norm": (math.inf,)}, reads={"norm": 0})
    assert found.outcomes == {"norm": Outcome.UNMEASURED}
    assert found.unmeasured == {"norm": "its margins rest on no observation"}
    with pytest.raises(ValueError, match="without the observations they rest on"):
        CheckReading(NORM_EPS_DOMINANCE.check, premises, {"norm": (2.0,)})


def test_a_route_whose_every_position_changes_its_selection_is_unmeasured(monkeypatch):
    def all_changed(op, before, after):
        return torch.zeros(0, 2, dtype=torch.float64), 0
    monkeypatch.setattr(premise_checks, "descent_products", all_changed)
    found = premise_checks.router_own_descent(init_routed(2))
    assert found.outcomes == {"routed": Outcome.UNMEASURED}
    assert found.unmeasured == {"routed": "every sampled position changes its selection over the step: none is read"}


def test_a_sphere_read_over_no_step_is_unmeasured():
    model = shipped(spectrum._branch(), spectrum.BRANCH, {"stream": 1}, optimizer=RAW_ROW_SPHERE)
    found = premise_checks.sphere_iterates_on_radius(model, steps=0)
    assert set(found.outcomes.values()) == {Outcome.UNMEASURED}
    assert set(found.unmeasured.values()) == {"no iterate is read over 0 steps"}


def test_an_unread_copy_keeps_what_a_read_one_refutes():
    def measure(copy):
        return "not read" if copy == "unread" else (0.5, f"{copy} fails")
    assert premise_checks._least(["unread", "read"], measure) == (0.5, "read fails", 1)
    assert premise_checks._least(["read", "unread"], measure) == (0.5, "read fails", 1)
    assert premise_checks._least(["unread", "read"], lambda c: measure(c) if c == "unread" else (2.0, None)) == \
        "not read"
    zero = torch.zeros(2)
    reading = premise_checks._stepped_reading(SteppedOnce([_copy(zero), _copy(zero, torch.ones(2))]),
                                              ZERO_PRODUCTS.check, {"w": (ZERO_PRODUCTS,)},
                                              lambda _, copies: premise_checks._zero_product_margin(copies), seeds=1,
                                              first_seed=0)
    assert reading.outcomes == {"w": Outcome.REFUTED}
    assert reading.failures == {"w": "seed 0: w: its loss gradient is not exactly zero"}


def test_an_unread_seed_keeps_what_the_others_refute(monkeypatch):
    grams, calls = premise_checks._copy_grams, []

    def first_unread(found, op, axes):
        calls.append(op)
        return "not read at this seed" if len(calls) == 1 else grams(found, op, axes)
    monkeypatch.setattr(premise_checks, "_copy_grams", first_unread)
    found = uncorrelated_copy_gradients(uncorrelated.tied_copies_model(monkeypatch))
    assert found.outcomes == {"w": Outcome.REFUTED} and "not read at this seed" in found.unmeasured["w"]


def test_a_mapped_constant_off_the_traced_one_refutes():
    """f(g) = 1 + g, the module's gain 0.5 where the trace recorded 0: f and f' are regular at 0.5, but the derivation
    reads the map at the traced constant."""
    found = regular_parameter_map(maps.mapped(lambda g: 1 + g, 0.5, 0.0)[0])
    assert set(found.outcomes.values()) == {Outcome.REFUTED}
    assert set(found.failures.values()) == {"its entries are 0.5, not the traced constant 0"}


def test_the_forward_reads_run_no_backward(monkeypatch):
    """`use_positions` and the term checks read executed values only: with a backward pass refused, each still reads
    its clean control."""
    def refused(*args, **kwargs):
        raise AssertionError("a forward read ran a backward pass")
    monkeypatch.setattr(torch.Tensor, "backward", refused)
    monkeypatch.setattr(torch.autograd, "backward", refused)
    for clean in (PLANTED[premise_checks.use_positions][1], _routed, nonnegative.copied_streams,
                  moments.independent_operands):
        reading, sites = clean(monkeypatch)
        assert sites <= set(reading.margins) and reading.consistent


# stepped reads: the per-copy margins, and their refutation through `_stepped_reading`


def _copy(after, grad=None, state=None, group=None):
    return Stepped("w", torch.zeros_like(after), after, grad, state or {}, group)


@dataclass(frozen=True)
class SteppedOnce:
    """A model on its user's loss whose every step gives ``copies``."""
    copies: list

    def surrogate(self):
        return None

    def step(self, params, seed, dtype=None):
        return dict.fromkeys(params, self.copies)


def test_a_non_finite_stepped_value_or_state_refutes():
    nan = torch.tensor([1.0, float("nan")])
    zero = torch.zeros(2)
    assert premise_checks._normal_margin([_copy(nan)], BF16) == (0.0, "w: a stepped value is not finite", 1)
    assert premise_checks._zero_product_margin([_copy(zero, zero, {"exp_avg_sq": nan})]) == (
        0.0, "w: its optimizer state is not finite", 1)
    assert premise_checks._zero_product_margin([_copy(zero, zero, {"exp_avg_sq": zero})]) == (math.inf, None, 1)
    for stated, copy, measure, why in (
            (NORMAL_RANGE, _copy(nan), lambda copies: premise_checks._normal_margin(copies, BF16),
             "a stepped value is not finite"),
            (ZERO_PRODUCTS, _copy(zero, zero, {"exp_avg_sq": nan}), premise_checks._zero_product_margin,
             "its optimizer state is not finite")):
        reading = premise_checks._stepped_reading(SteppedOnce([copy]), stated.check, {"w": (stated,)},
                                                  lambda _, copies: measure(copies), seeds=1, first_seed=0)
        assert reading.refuted == ("w",) and reading.outcomes == {"w": Outcome.REFUTED}
        assert reading.failures == {"w": f"seed 0: w: {why}"}


def test_a_tangent_share_at_its_floor_holds():
    """At its floor the share's margin is 1, held with no note (a note at 1 read the site as partial); below it, the
    note says so."""
    grad = torch.ones(2, dtype=torch.float64)

    def share(fraction):
        return _copy(grad, grad, {"tangent_share": fraction * 1e-10, "tangent_rounding": 1e-10})
    assert premise_checks._tangent_margin([share(1.0)]) == (1.0, None, 1)
    margin, why, _ = premise_checks._tangent_margin([share(1.0), share(0.5)])
    assert margin == 0.5 and why.startswith("w: tangent share 5e-11 below its floor")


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
    distinct, note, _ = premise_checks._roundoff_margin([_eigenbasis_copy([3.0, 2.0, 1.0])])
    assert distinct > 1e3 and note is None
    repeated, note, _ = premise_checks._roundoff_margin([_eigenbasis_copy([3.0, 1.0, 1.0])])
    assert repeated > 1e3 and note.startswith("2 of 6 off-diagonal entries lie within unresolved clusters")


def test_the_gradient_free_slice_is_read_on_its_declared_rows():
    """Held where the step leaves the declared rows; refuted where an executed gradient reaches them; a copy no
    gradient reaches is unmeasured, since the graph proves only its slices gradient-free."""
    model = first_step.detached(ADAM, module=False)
    d = model.derivation
    slices = slices_of(d.graph)
    (part, relied), = gradient_free_parts(slices).items()
    name, readers = slices.parts[part].param, [slices.parts[part].reader]
    assert relied is None
    copies = model.step([name], 0, None)[name]
    assert premise_checks._free_slice_margin(d.graph, name, readers, copies) == (math.inf, None, len(copies))
    carried = [c._replace(grad=torch.ones_like(c.before)) for c in copies]
    margin, why, _ = premise_checks._free_slice_margin(d.graph, name, readers, carried)
    assert margin == 0 and why.endswith("rows of its declared gradient-free slices carry an executed gradient")
    unreached = [c._replace(grad=None) for c in copies]
    assert premise_checks._free_slice_margin(d.graph, name, readers, unreached) == (
        f"{copies[0].label}: no gradient reached it, which the graph proves of its gradient-free slices only")


def test_dead_rows_are_located_on_the_out_dims_after_a_repeated_group_dim():
    """A stack whose group dim is its out dim: the dead rows are the out axis's (after the group's), not the first
    axis carrying that dim."""
    g = Graph()
    n, m = g.dim("n"), g.dim("m")
    param = Param("w", (n,), (m,), group_dims=(n,))
    mask = premise_checks._dead_mask(param, ((Fraction(0), Fraction(1, 2)),), (2, 2, 3))
    assert mask[:, 0].all() and not mask[:, 1].any()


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


# each read apart


@pytest.mark.parametrize("planted", [True, False], ids=["constant", "clean"])
def test_bounded_radial_share_reads_a_centred_norms_share_in_span_one_y(planted):
    """`BOUNDED_CENTRED_SHARE` through `bounded_radial_share`: a readout reading every centred entry alike (equal
    W_out columns) makes u constant, in span{1, y}, refuted; a generic readout held."""
    reading = bounded_radial_share(shipped(layer_mlp(), MLP, edit=grad._columns_equal if planted else None))
    assert {s.name for found in reading.premises.values() for s in found} == {BOUNDED_CENTRED_SHARE.name}
    assert reading.outcomes == {"norm": Outcome.REFUTED if planted else Outcome.HELD}


def test_decay_product_reads_stationarity_and_resonance_apart():
    """lr wd > 1 breaks stationarity but is no resonance; no decay given leaves stationarity unmeasured, no
    resonance."""
    model = terms._shipped("route")
    large = premise_checks.decay_product(replace(model, stepping=Stepping(base_weight_decay=1e5))).outcomes
    assert large.pop("routed") is Outcome.HELD and set(large.values()) == {Outcome.REFUTED}
    none = premise_checks.decay_product(model).outcomes
    assert none.pop("routed") is Outcome.HELD and set(none.values()) == {Outcome.UNMEASURED}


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


@pytest.mark.parametrize("overlap", [False, True], ids=["plain", "overlap"])
def test_spread_attention_reads_a_pools_biased_logits_over_its_blocks(overlap, monkeypatch):
    """`SPREAD_POOLING`'s checked part: logits drawn at twice their rule's init refute, the rule's are not rejected."""
    with monkeypatch.context() as patched:
        wide = spread_attention(pooled(patched, 2.0, overlap))
    assert {s.name for found in wide.premises.values() for s in found} == {"spread pooling"}
    assert set(wide.refuted) == {"pooled"}
    assert spread_attention(pooled(monkeypatch, 1.0, overlap)).outcomes == {"pooled": Outcome.NOT_REJECTED}


def test_paired_asymmetry_is_odd_and_reads_a_shift():
    model = paired_act(-1.0)
    op = next(op for op in model.derivation.graph.ops if op.output.name == "act")
    z = torch.randn(64, 16, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    runs = [([z - 1], None, None)]
    flipped = [([1 - z], None, None)]
    assert premise_checks.paired_asymmetry(op, runs) == -premise_checks.paired_asymmetry(op, flipped) < -0.5


@pytest.mark.parametrize("zero_writes", [True, False])
def test_a_first_step_check_leaves_a_parameter_without_a_first_update_unmeasured(zero_writes):
    """A block's up projection behind a zero-initialised writer has a zero gradient at init (`onset`: first update at
    step 2): the first step has no Newton-Schulz input to read, so it is unmeasured, not refuted; a nonzero writer's
    is read and holds."""
    model = shipped(M.readout_into_stack(zero_writes=zero_writes), {"a": 32, "b": 32, "f": 64, "in": 8, "out": 8},
                    {"mid": 2}, optimizer=MUON)
    reading = premise_checks.saturated_newton_schulz_branch(model)
    assert not reading.failures
    if zero_writes:
        assert "mid.up" not in reading.margins
        assert reading.unmeasured["mid.up"] == ("its gradient is structurally zero at init (`onset`: first update at "
                                                "step 2)")
    else:
        assert "mid.up" not in reading.unmeasured and min(reading.margins["mid.up"]) >= 1


def test_a_first_step_read_registers_no_transform():
    """Replaying a group's step records its transform's inputs on a copy of it, not on a minted subclass (every
    `Transform` subclass registers in `calculus._TRANSFORMS`, which the transform registries read)."""
    model = shipped(M.readout_into_stack(zero_writes=False), {"a": 32, "b": 32, "f": 64, "in": 8, "out": 8},
                    {"mid": 2}, optimizer=MUON)
    registered = list(calculus._TRANSFORMS)
    reading = premise_checks.saturated_newton_schulz_branch(model)
    assert reading.margins["mid.up"] and calculus._TRANSFORMS == registered


# rms(g) of W1 is about 0.017 and `negligible_damping` at P_eff 40 about 0.039: eps 1e-12 gives u ~ 6e-11, far below
# it; eps 1e-2 gives u ~ 0.6, past it (the meeting moved by about 0.25 > `ONSET_TOLERANCE` 0.1)
@pytest.mark.parametrize("eps, outcome", [(0.0, Outcome.HELD), (1e-12, Outcome.NOT_REJECTED),
                                          (1e-2, Outcome.REFUTED)])
def test_the_sign_limit_holds_where_eps_moves_the_meeting_less_than_the_onset_tolerance(eps, outcome):
    """u = 0 declares eps negligible: held where eps / rms(g) moves the law's meeting by less than `ONSET_TOLERANCE`
    (a zero eps exactly, derived), refuted where it moves it more."""
    reading = premise_checks.declared_damping(sign_read(stepping=Stepping(base_eps=eps)), seeds=3)
    assert reading.outcomes == {"W1": outcome} and ("W1" in reading.derived) == (eps == 0)


def test_two_dampings_declared_on_one_read_are_unmeasured():
    model = sign_read(damping=0.5)
    d = model.derivation
    first = next(key for key, found in d.crossovers.items() if any(c.damping is not None for c in found))
    crossovers = {**d.crossovers, first: tuple(replace(c, damping=0.25) if c.damping is not None else c
                                               for c in d.crossovers[first])}
    reading = premise_checks.declared_damping(replace(model, derivation=replace(d, crossovers=crossovers)))
    assert reading.unmeasured == {"W1": "its crossovers are declared at dampings [0.25, 0.5]: no one u to read"}


def test_copies_stepping_at_several_eps_are_not_read_at_one_u():
    copies = [copy._replace(group={**copy.group, "eps": eps}) for copy, eps in
              zip(sign_read().step(["W1"], 0)["W1"] * 2, (1e-8, 1e-6))]
    assert premise_checks._mean_square(copies) == "its copies step at several eps [1e-08, 1e-06]: no one u to read"
