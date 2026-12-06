"""`lint`: the engine's derived diagnostics as ranked findings, each naming its parameters, reason, scaling and fix."""
import copy
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import dataclasses
import math
from fractions import Fraction

import pytest
import torch
from torch import nn

from tensor_engine import ADAM, SGD, Chain, Elementwise, Graph, Mono, TrainingScale, derive_for, lint, linting, trace
from tensor_engine.assumptions import EXACT_CANCELLATION, NORM_EPS_NEGLIGIBLE, ONE_SIDED, Coherence
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.claims import HYPER_DEPTH_BOUND, HYPER_DEPTH_SUM_COHERENT, MUL_DELTA, RESIDUAL_DEPTH_BOUND
from tensor_engine.exponents import ONE, mono_max
from tensor_engine.findings import KINDS
from tensor_engine.model_zoo.models import completep_transformer, deep_transformer, gpt, mlp, prenorm_mlp_stack
from tensor_engine.primitives import of
from tensor_engine.primitives.depth_read import attnres_graph
from tensor_engine.primitives.hyper_residual import conformance_graph
from tensor_engine.primitives.route import moe_block
from tensor_engine.rescaling import LAYER, STREAM, gauges
from tensor_engine.roles import blocks
from tensor_engine.rules import _present, aligned_gain
from tensor_engine import effective_positions, finite_width, onset, solve, structural
from tensor_engine.parameterization import parameterize
from tensor_engine.errors import CaseSplitLimitError, DerivationError
from tensor_engine.sde import Undetermined
from tensor_engine.solve import evaluate
import tensor_engine.liveness as live_module
from tensor_engine.liveness import executed
from tests.cached import cache, copied
from tests.patching import patch_depth_coherence
from tests.test_liveness import (FUSED, MARGIN, at_point, built, cancelled, dense, fused_attention_graph,
                                 window_blocks_graph)

pytestmark = pytest.mark.usefixtures("one_thread")


def test_imposed_depth_scaling_conflicts_and_is_lazy():
    """alpha = 1/2 imposed on a deep transformer: stability makes non-laziness infeasible on the depth rays, so the
    blocks do not learn (change L^-1/2 per step) and the softmax reads scores that vanish like L^-1/2; conflicts rank
    above vanishing reads, which rank above lazy tensors."""
    found = lint(deep_transformer(branch_scale=Mono.of(depth=Fraction(-1, 2))), ADAM, sizes={"d_model": 16})
    kinds = [f.kind for f in found]
    assert kinds == sorted(kinds, key=KINDS.index)
    # each ray's canonical minimal conflict (`solve.Infeasible`) names the stated bound (the stream's grown-map change,
    # read coherently over depth); the rows differ by ray
    conflicts = [f for f in found if f.kind == "conflict"]
    assert sorted(f.scaling for f in conflicts) == ["on the rays depth=1", "on the rays depth=1, width=1"]
    assert all("stream stream's grown-map change is O(1) per step" in f.reason for f in conflicts)
    (vanishing,) = [f for f in found if f.kind == "vanishing"]
    assert vanishing.reason == "softmax 'probs' reads its input 'scores' below its own O(1) scale"
    assert vanishing.scaling == "the read is L^(-1/2), vanishing on the ray depth=1"
    (lazy,) = [f for f in found if f.kind == "lazy"]
    assert lazy.scaling == "changes like L^(-1/2) per step" and {"W_up", "W_down", "W_v"} <= set(lazy.params)


def _fading(graph, **kwargs):
    return [f for f in lint(graph, **kwargs) if f.kind == "fading"]


L32 = Mono.of(depth=Fraction(-3, 2))
CLT = "a CLT sum: independent mean-zero writes, claims.RESIDUAL_FORWARD"
BOUND = "a coherent bound given the per-block changes, claims.RESIDUAL_DEPTH_SUMS (2)"
ONE_VECTOR = ("coherent: the writes read as one vector in every block (`Assumptions.depth_tied`: identical writes, or "
              "depth-tied blocks' near-identical ones, stated)")
EPS = f" (resting on: {NORM_EPS_NEGLIGIBLE.name})"
MOVES = linting.SCOPES[STREAM]       # the stream direction's note
DEEP_TRANSFORMER_GAUGES = [         # (parameters, reason); `test_deep_transformer_directions_hold_on_the_executed_model`
    (("W_down", "W_o", "W_v", "embed", "ln_attn"),
     "the loss is invariant to 3 independent rescalings: (1) W_o by c^-1, W_v by c [in each layer]; (2) W_v by c^-1, "
     "ln_attn by c [in each layer]; (3) W_down by c, W_o by c, embed by c" + MOVES + EPS),
    (("W_k",), "the loss is invariant to rescaling W_k by c [in each layer]" + EPS),
    (("W_q",), "the loss is invariant to rescaling W_q by c [in each layer]" + EPS),
    (("W_up", "ln_mlp"), "the loss is invariant to rescaling W_up by c^-1, ln_mlp by c [in each layer]"),
    (("k_norm", "q_norm"), "the loss is invariant to rescaling k_norm by c^-1, q_norm by c [in each layer]"),
    (("ln_f", "unembed"), "the loss is invariant to rescaling ln_f by c, unembed by c^-1")]


@cache
def _deep_fading_derivation(tied):
    return derive_for(deep_transformer(branch_scale=L32, tied_depth=tied), ADAM)


def test_blocks_fading_with_depth():
    """A fixed residual factor L^-3/2 with O(1) branches: the L blocks are L^-1 of the stream at init (CLT) and at most
    L^-1/2 per step (coherent), so they vanish from the trained stream. One finding per residual, naming its branch's
    own parameters; the complete output also holds the graph's gauge directions (`DEEP_TRANSFORMER_GAUGES`). Depth-tied
    blocks add coherently at init too (L^-1/2). Not fitted: the check reads only each stream update's derived scales
    and its primitive's depth sums, no name or axis."""
    derivation = _deep_fading_derivation(False)
    found = lint(derivation.source, sizes={"d_model": 16}, derivation=derivation)
    # beside them, one finding for the coefficients read from upper-bound gradients (`linting.one_sided`)
    one_sided = [f for f in found if f.kind == "one_sided"]
    assert all(set(f.params) <= derivation.unattained_grads[0] for f in one_sided)
    found = [f for f in found if f.kind != "one_sided"]
    assert [(f.kind, f.params) for f in found] == [
        ("fading", ("W_down", "W_up", "ln_mlp")),
        ("fading", ("W_k", "W_o", "W_q", "W_v", "k_norm", "ln_attn", "q_norm")),
        *(("gauge", params) for params, _ in DEEP_TRANSFORMER_GAUGES)]
    assert [f.reason for f in found[2:]] == [reason for _, reason in DEEP_TRANSFORMER_GAUGES]
    attn = found[1]
    assert attn.reason == ("the L blocks of residual 'res_attn' (writing 'W_o') vanish from the trained stream "
                           "'stream'")
    assert attn.scaling == (f"per block L^(-3/2) of the stream at init and L^(-3/2) per step; summed over the L blocks "
                            f"L^-1 at init ({CLT}) and L^(-1/2) per step ({BOUND}): L^(-1/2) of the trained stream, "
                            "vanishing on the ray depth=1")
    assert attn.fix == ("let the engine derive the factor of 'res_attn' (scale=None), or fix one at which each block's "
                        "change is Theta(1/L) of the stream's (the depth budget)")
    derivation = _deep_fading_derivation(True)
    tied = _fading(derivation.source, sizes={"d_model": 16}, derivation=derivation)
    assert [f.params for f in tied] == [f.params for f in found[:2]]
    assert [f.scaling for f in tied] == [
        "per block L^(-3/2) of the stream at init and L^(-3/2) per step; summed over the L blocks L^(-1/2) at init "
        f"({ONE_VECTOR}) and L^(-1/2) per step ({BOUND}): L^(-1/2) of the trained stream, vanishing on the ray "
        "depth=1"] * 2


def test_deep_transformer_directions_hold_on_the_executed_model():
    """The gauge findings of `DEEP_TRANSFORMER_GAUGES`, applied with c = 2 to the executed two-layer model in float64 at a
    generic point and a negligible norm eps (the stated regime): a per-layer direction to layer 0's copy, any other to
    every layer's copy, leaves the output exactly unchanged (powers of two rescale exactly); one parameter of a
    two-parameter direction alone, or the stream-moving direction on layer 0 alone, does not."""
    graph = deep_transformer(branch_scale=L32)
    for op in graph.ops:
        if op.kind == "norm":
            op.attrs.update(eps=1e-30, default_eps=False)
    model, init, inputs = built(graph, 0, sizes={"d_model": 16})
    model.double()
    inputs = {name: x.double() if x.is_floating_point() else x for name, x in inputs.items()}
    inputs.update(at_point(model, init, inputs, 0))

    def copies(name):
        return [p for key, p in model.params.items() if key.rsplit("__", 1)[0] == name]

    def output(vector, first_layer_only, only=None):
        touched = [(p, p.detach().clone(), 2.0 ** k) for name, k in vector.items() if only in (None, name)
                   for p in (copies(name)[:1] if first_layer_only else copies(name))]
        with torch.no_grad():
            for p, _, factor in touched:
                p.mul_(factor)
            (out,), *_ = model(None, inputs=inputs)
            for p, original, _ in touched:
                p.copy_(original)
        return out

    with torch.no_grad():
        (reference,), *_ = model(None, inputs=inputs)
    directions = [(vector, scope) for g in gauges(graph, ADAM) for vector, scope in zip(g.basis, g.scopes)]
    assert len(directions) == 8 and {scope for _, scope in directions} == {None, LAYER, STREAM}
    for vector, scope in directions:
        per_layer = scope == LAYER
        assert torch.equal(output(vector, per_layer), reference), vector
        if scope == STREAM:
            assert not torch.equal(output(vector, True), reference), vector
        for name in vector if len(vector) > 1 else ():
            assert not torch.equal(output(vector, per_layer, only=name), reference), (vector, name)


def test_blocks_fading_with_width():
    """A residual MLP stack at the fixed factor n^-1 L^-1: each write is n^-1 below the derived alpha = 1, so the blocks
    are n^-1 of the trained stream, on the width ray."""
    (found,) = _fading(prenorm_mlp_stack(branch_scale=Mono.of(width=-1, depth=-1)))
    assert found.params == ("W_a", "W_b")
    assert found.reason == "the L blocks of residual 'res' (writing 'W_b') vanish from the trained stream 'stream'"
    assert found.scaling == (f"per block L^-1 n^-1 of the stream at init and L^-1 n^-1 per step; summed over the L "
                             f"blocks L^(-1/2) n^-1 at init ({CLT}) and n^-1 per step ({BOUND}): n^-1 of the trained "
                             "stream, vanishing on the ray width=1")


def test_blocks_fading_in_completep():
    """CompleteP's transformer (biased LayerNorm and linears, squared ReLU) at L^-3/2: each branch's parameters but the
    unstepped key bias, which is redundant (`test_unstepped_invariant_parameter_is_redundant_without_liveness`)."""
    found = _fading(completep_transformer(branch_scale=L32))
    assert [f.params for f in found] == [
        ("W_down", "W_up", "b_down", "b_ln_mlp", "b_up", "ln_mlp"),
        ("W_k", "W_o", "W_q", "W_v", "b_ln_attn", "b_o", "b_q", "b_v", "ln_attn")]
    assert all(f.scaling.endswith("L^(-1/2) of the trained stream, vanishing on the ray depth=1") for f in found)


def test_unstepped_invariant_parameter_is_redundant_without_liveness():
    """Where liveness does not execute the graph, the derivation's unstepped parameters are still named: CompleteP's
    key bias, which the loss ignores whatever its values (softmax over keys), as redundant, and nowhere else."""
    found = lint(completep_transformer(branch_scale=L32))
    assert found[0].kind == "unchecked" and found[0].reason.startswith("liveness:")
    assert [(f.kind, f.reason) for f in found if "b_k" in f.params] == [
        ("redundant", "the derivation does not step it: loss-invariant parameter")]


def test_frozen_writes_fade_without_a_change():
    """A frozen per-block projection of an input at the fixed factor L^-1: independent random writes (the CLT reading
    holds) that never change, L^-1/2 of the stream."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.stream(g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in"), "stream", depth=Mono.of(depth=1))
    h = g.residual(h, g.linear(g.input("c", g.dim("cond"), encoding="dense"), d, "W_c"), "res", scale=Mono.of(depth=-1))
    g.loss(g.linear(g.norm(h, "ln_f"), g.dim("out"), "W_out"))
    g.freeze("W_c")
    (found,) = _fading(g)
    assert found.params == ("W_c",)
    assert found.scaling == (f"per block L^-1 of the stream at init and no change per step; summed over the L blocks "
                             f"L^(-1/2) at init ({CLT}) and no change per step: L^(-1/2) of the trained stream, "
                             "vanishing on the ray depth=1")


@pytest.mark.parametrize("branch_scale", [None, Mono(), Mono.of(depth=Fraction(-1, 2))])
def test_blocks_kept_in_the_trained_stream(branch_scale):
    """Silent where the blocks are a Theta(1) part of the trained stream: the derived L^-1 (the updates sum to
    Theta(1)), a fixed 1 (each branch shrinks to L^-1) and alpha = 1/2 (the init sum is Theta(1))."""
    assert _fading(deep_transformer(branch_scale=branch_scale), sizes={"d_model": 16}) == []


NGPT_INIT = ("not derived: claims.NORMALIZED_RESIDUAL_FORWARD gives the renormalised stream's unit RMS, not the part "
             "of it the blocks' writes hold (each block's renormalisation rescales the earlier writes by a factor no "
             "rule bounds)")


@pytest.mark.parametrize("branch_scale", [None, L32])
def test_normalized_residuals_kept_by_their_change(branch_scale):
    """nGPT's residual: its delta rule sums the blocks' per-step writes (the step's derived scale sigma compensates a
    fixed factor: K + sigma = L^-1 either way), Theta(1) of the unit stream, so the blocks cannot fade whatever the
    underived init sum is: silent."""
    graph = deep_transformer(stream="normalized", branch_scale=branch_scale)
    derivation = derive_for(graph, ADAM)
    for name in ("res_attn", "res_mlp"):
        op = graph.tensors[name].producer
        share = of(op).depth_share(op, derivation)
        sigma = derivation.params[op.param.name].sigma
        assert (share.init, share.init_reading) == (None, NGPT_INIT)
        assert op.factor + sigma == Mono.of(depth=-1)
        assert share.change == op.factor + sigma + derivation.delta[share.writes[0].name] + Mono.of(depth=1) == ONE
    assert [f for f in lint(graph, derivation=derivation, sizes={"d_model": 16})
            if f.kind in ("fading", "unchecked")] == []


def test_a_normalized_residuals_write_is_the_steps_scale_times_the_larger_of_stream_and_branch():
    """One block's write of the nGPT update is a (branch - stream) at the factor: its scale is the factor plus the step's
    plus the larger of the stream's and the branch's (`capture_write_scale`), not the branch's alone."""
    g = Graph()
    d = g.dim("d_model", width=1)
    embedded = g.norm(g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_e"), "embed_norm", gain=False)
    stream = g.stream(embedded, "stream", depth=Mono.of(depth=1))
    branch = g.scale(g.norm(g.linear(stream, d, "W_a"), "bn", gain=False), Mono.of(depth="-1/2"), "damped")
    g.loss(g.linear(g.residual(stream, branch, "res", scale=Mono.of(depth=-1), normalized="step"), g.dim("out"), "W_out"))
    derivation = derive_for(g, ADAM)
    op = g.tensors["res"].producer
    forward = derivation.forward
    assert forward["stream"] == ONE and forward["damped"] == Mono.of(depth="-1/2")
    sigma = derivation.params["step"].sigma
    share = of(op).depth_share(op, derivation)
    assert share.each == op.factor + sigma + ONE != op.factor + sigma + forward["damped"]


def test_normalized_residuals_with_a_vanishing_change_are_unchecked():
    """nGPT's steps frozen at L^-2: the change sum is L^-1 of the unit stream, and without an init sum the engine cannot
    tell whether the blocks fade: reported unchecked, once per residual, naming what is missing."""
    graph = deep_transformer(stream="normalized")
    graph.freeze("step_attn", "step_mlp")
    derivation = derive_for(graph, ADAM, init={"step_attn": Mono.of(depth=-2), "step_mlp": Mono.of(depth=-2)})
    found = [f for f in lint(graph, derivation=derivation, sizes={"d_model": 16}) if f.kind == "unchecked"]
    assert [(f.reason, f.scaling, f.fix) for f in found] == [
        (f"the blocks' share of stream 'stream' at '{name}': the init sum is {NGPT_INIT}",
         f"blocks' share of the stream not checked: summed over the blocks L^-1 per step ({BOUND}): L^-1 of the "
         "trained stream, vanishing on the ray depth=1",
         "none in the model; the engine needs an init depth sum for residual (`Primitive.depth_share`)")
        for name in ("res_attn", "res_mlp")]


@pytest.mark.parametrize("tied", [False, True])
def test_residual_depth_share_is_the_rules_depth_sums(tied):
    """At L^-3/2 imposed, where the init sum sits strictly below the stream: an untied residual's init sum is the gap of
    claims.RESIDUAL_DEPTH_BOUND (L^-1 below the stream), a depth-tied one's the forward rule's coherent sum, and the
    change sum the coherent depth sum of the branch's change."""
    derivation = _deep_fading_derivation(tied)
    graph = derivation.source
    forward, delta, depth = derivation.forward, derivation.delta, Mono.of(depth=1)
    for name in ("res_attn", "res_mlp"):
        op = graph.tensors[name].producer
        share = of(op).depth_share(op, derivation)
        (write,) = share.writes
        stream, branch = forward[share.stream.name], forward[write.name]
        if tied:
            assert share.init == L32 + branch + depth
        else:
            (gap,) = RESIDUAL_DEPTH_BOUND.exponent(factor=L32, depth=depth, branch=branch, stream=stream)
            assert share.init - stream == gap == Mono.of(depth=-1)
        assert share.change == L32 + delta[write.name] + aligned_gain(depth, Coherence.ALIGNED)


def _hyper_tied(scale=None):
    graph = conformance_graph(scale=scale)
    graph.tie_depth(*{op.param.name for op in blocks(graph)["stream"].ops if op.param is not None})
    return graph


def test_hyper_residual_blocks_fading_with_depth():
    """The multi-stream residual at the fixed factor L^-3/2: its writes c b summed over depth as its forward rule bounds
    them (claims.HYPER_DEPTH_BOUND, orthogonal across blocks: L^-1 of the stream) and per step coherently (L^-1/2):
    they fade, naming the write gate's and the branch's parameters (not the mixing's: it writes nothing)."""
    graph = conformance_graph(scale=L32)
    derivation = derive_for(graph, ADAM)
    op = graph.tensors["res"].producer
    share = of(op).depth_share(op, derivation)
    stream, write, branch = (derivation.forward[t.name] for t in (op.inputs[0], *share.writes))
    (gap,) = HYPER_DEPTH_BOUND.exponent(factor=L32, depth=Mono.of(depth=1), write=write, branch=branch, stream=stream)
    assert share.init == gap + stream
    (found,) = [f for f in lint(graph, derivation=derivation) if f.kind == "fading"]
    assert found.params == ("S_post", "S_pre", "W_down", "W_post", "W_pre", "W_up", "ln")
    assert found.reason == ("the L blocks of hyper_residual 'res' (writing 'C', 'W_down') vanish from the trained "
                            "stream 'stream'")
    assert found.scaling == ("per block L^(-3/2) of the stream at init and L^(-3/2) per step; summed over the L blocks "
                             "L^-1 at init (a CLT sum: writes orthogonal across blocks, claims.HYPER_DEPTH_BOUND) and "
                             f"L^(-1/2) per step ({BOUND}): L^(-1/2) of the trained stream, vanishing on the ray depth=1")


@pytest.mark.parametrize("graph", [conformance_graph(), _hyper_tied()], ids=["untied", "tied"])
def test_hyper_residual_blocks_kept_at_the_derived_factor(graph):
    """At the derived factor L^-1 the writes' change sums to Theta(1) of the stream: silent, tied or not."""
    assert [f for f in lint(graph) if f.kind in ("fading", "unchecked")] == []


def test_tied_hyper_residual_blocks_fading_with_depth():
    """Depth-tied blocks at L^-3/2: one vector in every block, the writes sum over depth coherently
    (claims.HYPER_DEPTH_SUM_COHERENT: L^-1/2 of the stream), as their change does: they fade."""
    graph = _hyper_tied(L32)
    derivation = derive_for(graph, ADAM)
    op = graph.tensors["res"].producer
    share = of(op).depth_share(op, derivation)
    stream, write, branch = (derivation.forward[t.name] for t in (op.inputs[0], *share.writes))
    (gap,) = HYPER_DEPTH_SUM_COHERENT.exponent(factor=L32, depth=Mono.of(depth=1), write=write, branch=branch,
                                               stream=stream)
    assert share.init == gap + stream
    (found,) = [f for f in lint(graph, derivation=derivation) if f.kind in ("fading", "unchecked")]
    assert (found.kind, found.params) == ("fading", ("S_post", "S_pre", "W_down", "W_post", "W_pre", "W_up", "ln"))
    assert found.scaling == ("per block L^(-3/2) of the stream at init and L^(-3/2) per step; summed over the L blocks "
                             "L^(-1/2) at init (coherent: the writes read as one vector in every block "
                             "(`Assumptions.depth_tied`), claims.HYPER_DEPTH_SUM_COHERENT) and "
                             f"L^(-1/2) per step ({BOUND}): L^(-1/2) of the trained stream, vanishing on the ray depth=1")


def _expected_share(op, derivation, how):
    """(each, each_change, init, change) of a stream update's blocks from its claims, with the shared channel's depth sum
    read as ``how``, independently of the rules' evaluation: one block's write and its change, then summed over depth."""
    forward, delta = derivation.forward, derivation.delta
    stream, depth = forward[op.inputs[0].name], Mono.of(depth=1)
    gain = aligned_gain(depth, how)
    factor = (Mono() if op.kind == "depth_push" else None if not op.has_factor else
              derivation.factors[op.output.name] if op.factor is None else op.factor)
    if op.kind in ("residual", "depth_push"):     # a push adds its entry to the stack's state as a residual's branch
        branch = op.inputs[1].name
        each_change = factor + delta[branch]
        (gap,) = RESIDUAL_DEPTH_BOUND.exponent(factor=factor, depth=depth, branch=forward[branch], stream=stream)
        return factor + forward[branch], each_change, gap + stream, each_change + gain
    if op.kind == "hyper_residual":
        write, branch = op.inputs[2].name, op.inputs[3].name
        each_change = factor + mono_max(_present(MUL_DELTA, a=forward[write], da=delta[write], b=forward[branch],
                                                 db=delta[branch]))
        (gap,) = HYPER_DEPTH_BOUND.exponent(factor=factor, depth=depth, write=forward[write], branch=forward[branch],
                                            stream=stream)
        return factor + forward[write] + forward[branch], each_change, gap + stream, each_change + gain
    raise ValueError(f"{op.kind}: not a stream update")


@pytest.mark.parametrize("how", ["aligned", "independent"])
@pytest.mark.parametrize("graph, output", [(deep_transformer(), "res_attn"), (conformance_graph(), "res"),
                                           (attnres_graph(), "push")], ids=["residual", "hyper_residual", "depth_push"])
def test_depth_share_follows_the_rules_depth_sums(monkeypatch, graph, output, how):
    """`depth_share` reads the primitive's own rules: reading the blocks' own channel with another depth coherence moves
    its per-step sum with the delta rule's (a hard-coded coherent sum fails the independent reading), and every field
    equals the sums computed from the claims; the per-step sum never exceeds the stream's change the derivation reports."""
    patch_depth_coherence(monkeypatch, shared=how)
    derivation = derive_for(graph, ADAM)
    op = graph.tensors[output].producer
    share = of(op).depth_share(op, derivation)
    assert (share.each, share.each_change, share.init, share.change) == _expected_share(op, derivation, how)
    assert share.change.le(derivation.delta[output])


@pytest.mark.parametrize("branch_scale", [ONE, None])
def test_depth_push_blocks_kept_in_the_stack(branch_scale):
    """AttnRes as Kimi K3 (no multiplier) and with derived sublayer multipliers: the entries are Theta(1) of the
    stack: silent."""
    assert _fading(attnres_graph(branch_scale=branch_scale)) == []


def test_depth_push_blocks_fading_below_the_stack():
    """Every sublayer at a fixed L^-3/2: each pushed entry is L^-3/2 of the stack's scale, the embedding's, at init and
    per step, summed over the L blocks as a residual's branches (L^-1 at init, L^-1/2 per step): the blocks fade, with
    the push's own fix (it has no factor)."""
    (found,) = _fading(attnres_graph(branch_scale=L32))
    assert found.reason == "the L blocks of depth_push 'push' (writing 'sum_mlp1') vanish from the trained stream 'stack'"
    assert found.scaling == (f"per block L^(-3/2) of the stream at init and L^(-3/2) per step; summed over the L "
                             f"blocks L^-1 at init ({CLT}) and L^(-1/2) per step ({BOUND}): L^(-1/2) of the trained "
                             "stream, vanishing on the ray depth=1")
    assert found.fix == ("nothing in depth_push 'push' scales its writes: keep what it writes at the stream's scale "
                         "(let the engine derive the multipliers upstream of it, scale=None)")


def test_fading_at_an_evaluated_free_factor():
    """A free factor evaluated at L^-3/2 (an audited parameterization, `evaluate`): the fix points to derive's value."""
    graph = prenorm_mlp_stack()
    derived = derive_for(graph, ADAM)
    audited = evaluate(graph, derived.scales, derived.assumptions, factors={"res": L32})
    (found,) = [f for f in lint(graph, derivation=audited) if f.kind == "fading"]
    assert found.scaling.endswith("L^(-1/2) of the trained stream, vanishing on the ray depth=1")
    assert found.fix == ("the factor of 'res' is free: use the value derive gives it; at that value the fading is "
                         "structural (something else sets the stream's trained scale)")


def test_dead_slices_are_reported_per_dim():
    """A readout of the second half of a feature concatenation: the first part's map is dead whole, the other live."""
    g = Graph()
    d, wide, half = g.dim("d", width=1), g.dim("wide", width=1), g.dim("half", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in")
    cat = g.concat([g.linear(h, d, "W_a"), g.act(g.linear(h, d, "W_b"), "gelu")], (wide,), "cat")
    g.loss(g.linear(g.slice(cat, (half,), "back", select={0: (0.5, 1.0)}), g.dim("out"), "W_out"))
    found = lint(g, sizes={"wide": 8})
    assert lint(g, sizes={"wide": 8}, derivation=derive_for(g, ADAM)) == found
    (dead,) = [f for f in found if f.kind == "dead"]
    assert dead.params == ("W_a",) and dead.scaling == "an exact zero gradient by structure at the executed sizes"
    assert dead.reason == "never reaches the loss (all of it): reshape 'back'@0 reads only wide [4-7] of 8 of input 0"
    assert dead.fix == "make reshape 'back'@0 read the entries it drops, or remove the part that only feeds them"


def dead_whole(model, derivation) -> set[str]:
    """The parameters `lint` finds dead whole in every layer under the model's Adam derivation."""
    from tensor_engine.parameterization import parameterize
    return linting.dead(model, ADAM, parameterize(derivation, ADAM))[1]


def assert_directions_hold(traced, module, inputs):
    """Every gauge direction lint reports for ``traced``, applied with c = 2 to ``module`` in float64, leaves its output
    exactly unchanged (powers of two rescale exactly); any one parameter of a multi-parameter direction alone does not."""
    whole = dead_whole(traced, derive_for(traced.graph, ADAM))
    found = gauges(traced.graph, ADAM, ignored=whole)
    module = module.double().eval()
    parameters = {traced.engine_name(name): p for name, p in module.named_parameters()}

    def output(vector, only=None):
        original = {name: parameters[name].detach().clone() for name in vector}
        with torch.no_grad():
            for name, k in vector.items():
                if only in (None, name):
                    parameters[name].mul_(2.0 ** k)
            out = module(*inputs)
            for name, value in original.items():
                parameters[name].copy_(value)
        return out

    with torch.no_grad():
        reference = module(*inputs)
    vectors = [vector for g in found for vector in g.basis]
    assert vectors
    for vector in vectors:
        assert torch.equal(output(vector), reference), vector
        for name in vector if len(vector) > 1 else ():
            assert not torch.equal(output(vector, only=name), reference), (vector, name)


class TwoSets(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.txt, self.img = nn.Linear(8, width, bias=False), nn.Linear(8, width, bias=False)
        self.mlp, self.head = nn.Linear(width, width, bias=False), nn.Linear(width, 2, bias=False)

    def forward(self, t, x):
        h = torch.cat([self.txt(t), self.img(x)], 1)
        return self.head(torch.tanh(self.mlp(h))[:, 3:])


def test_traced_module_with_dropped_positions():
    """A traced module mixing two token sets along positions, read out only at the second set's: the first set's own
    projection never reaches the loss (no op mixes positions), the shared ones do. The concat's backward to a part is
    only an upper bound (`elementwise.CONCAT_BACKWARD_SCATTER`), so the image projection's gradient is an upper bound
    its eps is read from. The one gauge direction: the image projection against the shared map (tanh pins the map's
    output, the first set's positions are cut off)."""
    traced = trace(TwoSets, lambda model: (torch.randn(2, 3, 8), torch.randn(2, 4, 8)), widths=(4, 8),
                   layouts={"t": "BTF", "x": "BTF"})
    dead, one_sided, gauge = lint(traced)
    assert dead.kind == "dead" and dead.params == ("txt.weight",)
    assert dead.reason == ("never reaches the loss (all of it): reshape 'getitem'@0 reads only axis 1 [3-6] of 7 "
                           "of input 0")
    assert one_sided.kind == "one_sided" and one_sided.params == ("img.weight",)
    assert one_sided.reason == ("no attained backward path reaches the order of their gradients (cut at concat "
                                "'cat'): the gradient is an upper bound and their eps are read from it")
    assert gauge.kind == "gauge" and gauge.params == ("img.weight", "mlp.weight")
    assert gauge.reason == "the loss is invariant to rescaling img.weight by c, mlp.weight by c^-1"
    assert_directions_hold(traced, TwoSets(8), (torch.randn(2, 3, 8, dtype=torch.float64),
                                                torch.randn(2, 4, 8, dtype=torch.float64)))


def test_undetermined_coefficients():
    """A fixed-memory elementwise optimizer under a skewed stationary response below the sqrt-duration batch regime:
    lr, eps and weight decay are undetermined, one finding per coefficient naming every parameter it affects."""
    training = TrainingScale(stationary_response="skewed", skew_batch_regime="below_sqrt_duration",
                             innovations=None)
    found = [f for f in lint(mlp(biases=False), Chain(Elementwise(memory_class="fixed")), training=training)
             if f.kind == "undetermined"]
    assert {f.reason.split(":")[0] for f in found} == {"lr", "eps", "weight_decay"}
    assert all("W_h1" in f.params for f in found)


def test_detached_parameter_is_dead():
    """A traced module reading a weight only through ``.detach()``: that weight is dead, with the reason."""
    class Detached(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.a, self.b = nn.Linear(8, width, bias=False), nn.Linear(width, 2, bias=False)

        def forward(self, x):
            return nn.functional.linear(torch.tanh(self.a(x)), self.b.weight.detach())

    traced = trace(Detached, lambda model: (torch.randn(2, 8),), widths=(4, 8), layouts={"x": "BF"})
    (dead,) = lint(traced)
    assert dead.params == ("b.weight",) and dead.reason.endswith("uses it detached") and not dead.assumes
    assert dead.fix == "remove the detach at linear 'b.weight'@0, or freeze the parameter"


RESIDUE = ("a step ~lr residue / eps (`exact cancellation`: the update is not linear in the gradient), a full-size one "
           "only where eps is below the residue (~u times the terms)")
CANCELLED = ("harmless to the loss in exact arithmetic; its rounding residue ~u times its terms becomes " + RESIDUE)
UNFUSE = ("none needed; remove it to save its memory and step (a slice of a fused parameter: unfuse it and drop that "
          "slice)")
INVARIANT_SLICE = ("the loss is invariant to every change of it ({}): {} is invariant to its changes", CANCELLED,
                   UNFUSE)
SDPA = "softmax 'scaled_dot_product_attention_probs'@0"


def rounding_bounds(model, inputs: tuple) -> tuple[float, float]:
    """(dead, live) bounds on the change of float64 ``model``'s output (relative to its largest) under a perturbation,
    from E32, the float32 forward error of the same output against float64: one the output is invariant to moves it by
    rounding only, below `cancelled` (E32, a chosen `MARGIN` times the derived float64 scale); one it is not moves it
    above `MARGIN` E32, 2^29 = u32/u64 above the dead bound."""
    single = copy.deepcopy(model).float()
    with torch.no_grad():
        exact = model(*inputs)
        error = ((single(*(x.float() for x in inputs)).double() - exact).abs().max() / exact.abs().max()).item()
    return cancelled(error), MARGIN * error


@pytest.mark.parametrize("bias, key_readout", [(True, False), (False, False), (True, True)])
def test_fused_key_bias_slice_is_redundant(bias, key_readout):
    """The key third of a fused query / key / value bias is redundant (a shift along the keys of the scores), reported
    with its slice, below the gauge; silent without the bias or when the loss also reads the keys (`test_liveness`:
    autograd agrees)."""
    found = lint(fused_attention_graph(bias, key_readout), sizes=FUSED)
    reason, *rest = INVARIANT_SLICE
    redundant = ([("redundant", ("b_qkv",), reason.format("fused [4-7]", "softmax 'probs'@0"), *rest)]
                 if bias and not key_readout else [])
    assert [(f.kind, f.params, f.reason, f.scaling, f.fix) for f in found[1:]] == redundant
    assert [f.assumes for f in found[1:]] == [(EXACT_CANCELLATION,)] * len(redundant)   # an exact softmax shift
    assert [(f.kind, f.params) for f in found[:1]] == [("gauge", ("W_in", "W_qkv"))]


def test_dead_by_structure_and_by_invariance():
    """A fused bias of four parts of which attention reads three: the unread fourth never reaches the loss (dead), the
    key part is only cancelled in it (redundant): two findings, each with its own scaling and fix."""
    found = lint(fused_attention_graph(parts=4), sizes={**FUSED, "fused": 16})
    (dead,) = [f for f in found if f.kind == "dead" and f.params == ("b_qkv",)]
    (redundant,) = [f for f in found if f.kind == "redundant"]
    drops = [f"reshape '{x}_flat'@0 reads only fused [{a}-{a + 3}] of 16 of input 0" for x, a in zip("kqv", (4, 0, 8))]
    masked = "softmax 'probs'@0 reads only axis 1 [1-32] of 33 of input 0"
    assert dead.reason == "never reaches the loss (fused [12-15]): " + "; ".join([*drops, masked])
    assert dead.scaling == "an exact zero gradient by structure at the executed sizes"
    fix = "make {} read the entries it drops, or remove the part that only feeds them"
    assert dead.fix == "; ".join([*(fix.format(d.split(" reads")[0]) for d in drops), fix.format("softmax 'probs'@0")])
    reason, *rest = INVARIANT_SLICE
    assert (redundant.params, redundant.reason, redundant.scaling, redundant.fix) == (
        ("b_qkv",), reason.format("fused [4-7]", "softmax 'probs'@0"), *rest)
    assert [(f.params, f.assumes) for f in found if f.kind in ("dead", "redundant")] == [
        (("W_qkv",), ()), (("b_qkv",), ()), (("b_qkv",), (EXACT_CANCELLATION,))]


class Padded(nn.Module):
    def __init__(self, width, padding_idx):
        super().__init__()
        self.embed = nn.Embedding(8, width, padding_idx=padding_idx)
        self.head = nn.Linear(width, 3, bias=False)

    def forward(self, tokens):
        return self.head(torch.tanh(self.embed(tokens)))


def padded(padding_idx):
    return trace(lambda width: Padded(width, padding_idx), lambda model: (torch.randint(0, 8, (2, 5)),), widths=(4, 8),
                 layouts={"tokens": "BT"})


def test_a_padding_row_is_read_but_gets_no_gradient():
    """`nn.Embedding(padding_idx=2)`: the forward reads row 2 (a pad token's output moves with it) and the backward
    stops it, which the finding says, not "never reaches the loss"; checked against the real op in float64."""
    (dead,) = [f for f in lint(padded(2)) if f.kind == "dead"]
    assert dead.params == ("embed.weight",) and dead.reason.startswith("gets no gradient from the loss (")
    assert "n4 [2]" in dead.reason and dead.reason.endswith("passes them no gradient")
    model, tokens = Padded(4, 2).double(), torch.tensor([[2, 1, 2, 0, 3]])
    model(tokens).sum().backward()
    assert not model.embed.weight.grad[2].any() and model.embed.weight.grad[1].any()
    with torch.no_grad():
        before = model(tokens)
        model.embed.weight[2] += 1.0
        moved = (model(tokens) - before).abs().sum(-1)[0] > 0
    assert moved.tolist() == (tokens[0] == 2).tolist()


def test_no_padding_row_is_not_dead():
    assert [f for f in lint(padded(None)) if f.kind == "dead"] == []


class PaddedAndSliced(nn.Module):
    """An embedding with a padding row whose table is sliced before the lookup: rows 6 and 7 are never read."""

    def __init__(self, width):
        super().__init__()
        self.embed = nn.Embedding(8, width, padding_idx=2)
        self.head = nn.Linear(width, 3, bias=False)

    def forward(self, tokens):
        return self.head(torch.tanh(nn.functional.embedding(tokens, self.embed.weight[:6], padding_idx=2)))


def test_a_stopped_row_and_unread_rows_get_their_own_cuts():
    """One parameter, two causes: the padding row is read and stopped, the sliced-off rows are never read."""
    traced = trace(PaddedAndSliced, lambda model: (torch.randint(0, 6, (2, 5)),), widths=(4, 8),
                   layouts={"tokens": "BT"})
    (dead,) = [f for f in lint(traced) if f.kind == "dead"]
    assert dead.reason.startswith("never reaches the loss or gets no gradient from the loss (n4 [2, 6-7]): ")
    assert "reads n4 [2] of its parameter and passes them no gradient" in dead.reason
    assert "reads only part of its parameter" in dead.reason


def test_a_refused_forward_read_is_not_called_unread(monkeypatch):
    """Where the interpreter refuses the forward, the zero gradient is reported without claiming the entries unread."""
    def refuse(*args):
        raise structural.Refused("test")

    monkeypatch.setattr(structural, "reads", refuse)
    (dead,) = [f for f in lint(padded(2)) if f.kind == "dead"]
    assert dead.reason.startswith("gets no gradient from the loss (n4 [2]): ")
    assert dead.reason.endswith("(whether its forward reads them is unchecked)")
    assert "never reaches" not in dead.reason


def top1_graph():
    """A sigmoid router before normalised top-1 weights: the weights are constant, so the router is never stepped."""
    g = Graph()
    vocab, d, ff = g.dim("vocab"), g.dim("d_model", width=1), g.dim("ff", width=1)
    experts, top = g.dim("experts", base_size=4), g.dim("top", base_size=1)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    x = g.norm(h, "ln")
    scores = g.act(g.linear(x, experts, "router"), "sigmoid", "scores")
    values = g.grouped(g.act(g.grouped(x, experts, ff, "expert_up"), "relu", "hidden"), experts, d, "expert_down")
    routed = g.route(scores, values, experts, top, "routed", normalize=True)
    g.loss(g.linear(g.norm(g.add(h, routed, "res"), "ln_f"), vocab, "head"))
    return g


def test_a_normalised_top1_router_is_dead_not_redundant():
    """The loss is invariant to the router only locally (a finite move re-selects), so the derivation does not step it:
    lint names it dead, from `Derivation.unstepped`, leaves it out of the gauges (no drift to measure), and does not
    call it redundant (liveness's finite invariances never include a local one)."""
    graph = top1_graph()
    found = lint(graph, sizes={"experts": 4, "top": 1})
    (dead,) = [f for f in found if f.kind == "dead"]
    assert dead.params == ("router",) and dead.reason.startswith("the derivation does not step it: loss-invariant")
    assert [f for f in found if f.kind == "redundant"] == []
    assert all("router" not in f.params for f in found if f.kind == "gauge")


def gain_before_norm(eps: float, vector: bool) -> Graph:
    """A learned gain (one entry, or one per feature) between two matrices before an RMSNorm with ``eps``."""
    g = Graph()
    d = g.dim("d", width=1, base_size=8)
    h = g.linear(g.input("x", g.dim("in", base_size=8), encoding="dense"), d, "W_in")
    y = g.linear(g.gain(h, "scale", (d,) if vector else ()), d, "W")
    g.loss(g.linear(g.norm(y, "ln", kind="rms", eps=eps), g.dim("out", base_size=4), "W_out"))
    return g


@pytest.mark.parametrize("eps", [0.0, 1e-5])
@pytest.mark.parametrize("vector", [False, True])
def test_a_gain_before_a_norm_is_never_redundant(vector, eps):
    """A norm is invariant to positive rescalings of its input only: a sign flip of the gain (a finite change) flips its
    output, and with eps > 0 the output bends as the gain goes to 0. No exact invariance to every change, so no
    redundant finding, with liveness or without it (`_unstepped`'s fallback, `onset.invariant_params` finite). The
    scalar is the derivation's unstepped parameter, to be frozen, not removed; the vector is not unstepped."""
    graph = gain_before_norm(eps, vector)
    found = lint(graph)
    assert [f for f in found if f.kind == "redundant"] == []
    unstepped = linting._unstepped(derive_for(graph, ADAM), set(), False)
    assert [(f.kind, f.params) for f in unstepped] == ([] if vector else [("dead", ("scale",))])
    if not vector:
        (dead,) = [f for f in found if "scale" in f.params]
        assert dead.kind == "dead" and dead.fix.startswith("freeze it")
        assert (NORM_EPS_NEGLIGIBLE in dead.assumes) == (eps > 0)
        # eps 0: a positive rescaling is exact, so liveness reads it as local (invariant to sign-keeping changes only)
        assert dead.reason.endswith("is invariant to its small changes only") == (eps == 0)


def test_no_carried_cut_without_a_carried_entry():
    """One fused bias: its key part shifts the scores (exactly invariant), its routing part sits before normalised top-1
    weights (invariant to small changes only), its last part is read out only through a stop-gradient. Carried entries
    are found per entry: none of the invariant ones is carried (the routing part's finite change matters through the
    route already, the last part is not invariant), so though a stop-gradient widens downstream of the bias, no
    carrier is sought: dead by the route's local cut, no ``carried`` cut."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in")
    # the routing part is a fifth of the fused width: its experts grow with it
    heads, head_dim, experts = g.dim("heads", width=1), g.dim("head_dim"), g.dim("experts", base_size=4, width=1)
    fused = g.bias(g.linear(h, g.dim("fused", width=1), "W_fused"), "b_fused")

    def part(i, dims, name):
        return g.slice(fused, dims, name, select={0: (Fraction(i, 5), Fraction(i + 1, 5))})

    q, k, v = (g.reshape(part(i, (d,), f"{x}_flat"), (heads, head_dim), x) for i, x in enumerate("qkv"))
    attended = g.attend(g.softmax(g.contract(q, k, over=head_dim, name="scores"), "probs"), v, "attended")
    routed = g.route(part(3, (experts,), "router"), g.grouped(h, experts, d, "W_experts"), experts,
                     g.dim("top", base_size=1), "routed", normalize=True)
    g.loss(g.linear(g.add(g.reshape(attended, (d,), "merge"), routed, "both"), g.dim("out"), "W_out"))
    g.loss(g.linear(g.stop_gradient(part(4, (d,), "probe_flat"), "probe_in"), g.dim("probe"), "W_probe"))
    found = lint(g, sizes={"fused": 20, "d": 4, "heads": 2, "head_dim": 2, "experts": 4, "top": 1})
    (dead,) = [f for f in found if f.params == ("b_fused",) and f.kind == "dead"]
    assert "route 'routed'@0 is invariant to its small changes only" in dead.reason
    assert "carries" not in dead.reason and "reaches the loss through" not in dead.fix


def detached_key_reads(chains: tuple[int, ...]) -> Graph:
    """`fused_attention_graph` whose keys are also read out by one linear map per chain, through ``chains[c]``
    stop-gradients in series."""
    g = fused_attention_graph()
    for c, depth in enumerate(chains):
        keys = g.tensors["k_flat"]
        for j in range(depth):
            keys = g.stop_gradient(keys, f"k_detached{c}_{j}")
        g.loss(g.linear(keys, g.dims["out"], f"W_read{c}"))
    return g


def carried_by(names) -> str:
    return "; ".join(sorted(f"softmax 'probs'@0 is invariant to its changes, but {name} carries them to the loss with "
                            "no gradient" for name in names))


@pytest.mark.parametrize("chains", [(2,), (1, 1), (2, 2)], ids=["series", "parallel", "parallel series"])
def test_every_read_that_carries_is_named(chains):
    """The fused bias's key slice carried to the loss by detached readouts in series, in parallel, and in parallel
    chains of two (where no single stop-gradient is needed, nor suffices alone): every stop-gradient is named."""
    (dead,) = [f for f in lint(detached_key_reads(chains), sizes=FUSED) if f.params == ("b_qkv",)]
    names = [f"stop_gradient 'k_detached{c}_{j}'@0" for c, depth in enumerate(chains) for j in range(depth)]
    assert (dead.kind, dead.reason) == ("dead", f"gets no gradient from the loss (fused [4-7]): {carried_by(names)}")


UNPROVED = ("gets no gradient from the loss (fused [4-7]): softmax 'probs'@0 is invariant to its changes; whether {} "
            "carries them to the loss with no gradient is unchecked (the interpreter refused it)")
UNPROVED_FIX = ("check whether {} carries a finite change of it to the loss with no gradient (the interpreter refused "
                "it): if it does, freeze it; if not, those entries are redundant")


def test_a_refused_forward_read_is_unproved(monkeypatch):
    """Where the interpreter refuses the stop-gradient's forward, its read still counts (a finite change may reach the
    loss), but it is not called a carrier: unproved, with a fix to check it."""
    varies = live_module._varies

    def refuse(step, entries):
        if step.op.kind == "stop_gradient":
            raise structural.Refused("test")
        return varies(step, entries)

    monkeypatch.setattr(live_module, "_varies", refuse)
    (dead,) = [f for f in lint(detached_key_reads((1,)), sizes=FUSED) if f.params == ("b_qkv",)]
    read = "stop_gradient 'k_detached0_0'@0"
    assert (dead.kind, dead.reason, dead.fix) == ("dead", UNPROVED.format(read), UNPROVED_FIX.format(read))


def test_a_refused_backward_the_change_reaches_is_unproved(monkeypatch):
    """The queries read out again through a slice and a stop-gradient, the interpreter refusing the slice's backward
    wherever an output entry is demanded (as autograd may), so that it demands the whole fused map, key part too, in
    the forward-read sweep only: the key part is carried, but its change never reaches the stop-gradient (the slice
    does not read it), so the refused slice it reaches is named unproved."""
    g = fused_attention_graph()
    fused = g.tensors["q_flat"].producer.inputs[0]
    queries = g.slice(fused, (g.dims["d"],), "q_again", select={0: (Fraction(0), Fraction(1, 3))})
    g.loss(g.linear(g.stop_gradient(queries, "q_detached"), g.dims["out"], "W_read"))
    demand = live_module._demand

    def refuse(step, out):
        if step.op.output.name == "q_again" and out.any():
            return ([torch.ones(shape, dtype=torch.bool) for shape in step.shapes], None, True)
        return demand(step, out)

    monkeypatch.setattr(live_module, "_demand", refuse)
    (dead,) = [f for f in lint(g, sizes=FUSED) if f.params == ("b_qkv",)]
    read = "reshape 'q_again'@0"
    assert (dead.kind, dead.reason, dead.fix) == ("dead", UNPROVED.format(read), UNPROVED_FIX.format(read))


def test_a_change_an_invariance_stops_is_carried_no_further():
    """The keys read out detached, and the attention probabilities too: the key part's change leaves the softmax's
    output unchanged (a shift along the keys), so only the keys' stop-gradient carries it, not the probabilities'."""
    g = detached_key_reads((1,))
    again = g.attend(g.stop_gradient(g.tensors["probs"], "probs_detached"), g.tensors["v"], "attended_detached")
    g.loss(g.linear(g.reshape(again, (g.dims["d"],), "merge_detached"), g.dims["out"], "W_again"))
    (dead,) = [f for f in lint(g, sizes=FUSED) if f.params == ("b_qkv",)]
    carrier = carried_by(["stop_gradient 'k_detached0_0'@0"])
    assert (dead.kind, dead.reason) == ("dead", f"gets no gradient from the loss (fused [4-7]): {carrier}")


def test_a_bias_before_a_top1_route_is_not_redundant():
    """A per-expert bias on the scores of normalised top-1 weights: its gradient is identically zero, but a finite
    change re-selects (`LOCAL`): liveness names it dead by that local cut, to be frozen, never redundant."""
    g = Graph()
    vocab, d, ff = g.dim("vocab"), g.dim("d_model", width=1), g.dim("ff", width=1)
    experts, top = g.dim("experts", base_size=4), g.dim("top", base_size=1)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    x = g.norm(h, "ln")
    scores = g.bias(g.linear(x, experts, "router"), "router_bias", (experts,))
    values = g.grouped(g.act(g.grouped(x, experts, ff, "expert_up"), "relu", "hidden"), experts, d, "expert_down")
    g.loss(g.linear(g.norm(g.add(h, g.route(scores, values, experts, top, "routed", normalize=True), "res"), "ln_f"),
                    vocab, "head"))
    found = lint(g, sizes={"experts": 4, "top": 1})
    assert [f for f in found if f.kind == "redundant"] == []
    (bias,) = [f for f in found if "router_bias" in f.params]
    assert bias.kind == "dead" and bias.reason == ("gets no gradient from the loss (all of it): route 'routed'@0 is "
                                                   "invariant to its small changes only")
    assert bias.fix.startswith("freeze it: a finite change of it changes route 'routed'@0's output")
    assert bias.assumes == (EXACT_CANCELLATION,) and "up to rounding" in bias.scaling


class FusedAttention(nn.Module):
    """timm's attention layout: one fused linear for queries, keys and values, unbound per head (two heads), the keys
    through an identity norm."""

    def __init__(self, width, bias=True):
        super().__init__()
        self.embed = nn.Linear(8, width, bias=False)
        self.qkv = nn.Linear(width, 3 * width, bias=bias)
        self.k_norm = nn.Identity()
        self.head = nn.Linear(width, 2, bias=False)

    def forward(self, x):
        h = self.embed(x)
        b, t, w = h.shape
        q, k, v = self.qkv(h).reshape(b, t, 3, 2, w // 2).permute(2, 0, 3, 1, 4).unbind(0)
        o = nn.functional.scaled_dot_product_attention(q, self.k_norm(k), v)
        return self.head(o.transpose(1, 2).reshape(b, t, w))


@pytest.mark.parametrize("bias", [True, False])
def test_traced_fused_key_bias_slice_is_redundant(bias):
    """The traced fused attention: lint reports the key third of ``qkv.bias`` redundant at the base width 4 (none
    without the bias); on the module itself in float64, perturbing that third leaves the output unchanged up to
    rounding, and perturbing the query or the value third does not (`rounding_bounds`)."""
    traced = trace(lambda width: FusedAttention(width, bias), lambda model: (torch.randn(2, 5, 8),), widths=(4, 8),
                   layouts={"x": "BTF"})
    found = lint(traced)
    reason, *rest = INVARIANT_SLICE
    redundant = [("redundant", ("qkv.bias",), reason.format("n12 [4-7]", SDPA), *rest)] if bias else []
    assert [(f.kind, f.params, f.reason, f.scaling, f.fix) for f in found[len(found) - len(redundant):]] == redundant
    assert [(f.kind, f.params, f.reason) for f in found[:len(found) - len(redundant)]] == [
        ("vanishing", ("qkv.weight",), "attend 'scaled_dot_product_attention' reads its head-specific score part "
                                       "'scaled_dot_product_attention_scores' below its trained scale"),   # 2 heads
        ("gauge", ("embed.weight", "qkv.weight"), "the loss is invariant to rescaling embed.weight by c, qkv.weight by "
                                                  "c^-1"),
        # SDPA's fixed 1/sqrt(head dim) where the derived one is 1/head dim: q and k carry n^(-1/4) each, the head v's
        ("gauge", ("head.weight", *(("qkv.bias",) if bias else ()), "qkv.weight"),
         "fixed multipliers 'scaled_dot_product_attention_scores' = n^(-1/2) (derived n^-1) carried by qkv.weight by "
         f"n^(-1/4), {'qkv.bias by n^(-1/4), ' if bias else ''}head.weight by n^(1/4), rules included")]
    if not bias:
        return
    torch.manual_seed(0)
    model, x = FusedAttention(4).double(), torch.randn(2, 5, 8, dtype=torch.float64)
    original = model.qkv.bias.detach().clone()
    dead, live = rounding_bounds(model, (x,))
    changes = []
    with torch.no_grad():
        reference = model(x)
        for third in range(3):
            model.qkv.bias[4 * third:4 * (third + 1)] += torch.randn(4, dtype=torch.float64)
            changes.append(((model(x) - reference).abs().max() / reference.abs().max()).item())
            model.qkv.bias.copy_(original)
    assert changes[1] < dead and min(changes[0], changes[2]) > live, (changes, dead, live)


class _Losses(nn.Module):
    """An executed `GraphModel`'s loss inputs, flattened, as a function of its graph inputs (for `rounding_bounds`)."""
    def __init__(self, model, names):
        super().__init__()
        self.model, self.names = model, names

    def forward(self, *xs):
        return torch.cat([y.flatten() for y in self.model(None, inputs=dict(zip(self.names, xs)))[0]])


@pytest.mark.parametrize("readout", [False, True], ids=["no key readout", "detached key readout"])
def test_a_finite_change_through_a_stop_gradient_is_not_redundant(readout):
    """The fused bias's key slice, its keys also read out through a stop-gradient: its gradient still cancels in the
    softmax, but a finite change reaches the loss through the detached read, so it is dead (freeze it), never
    redundant; without that read, redundant. Executed: a finite change of the slice moves the loss beyond rounding
    exactly where it is not redundant."""
    graph = fused_attention_graph(key_readout=readout, detached=True)
    found = [(f.kind, f.reason, f.scaling, f.fix) for f in lint(graph, sizes=FUSED) if f.params == ("b_qkv",)]
    if readout:
        carrier = "stop_gradient 'k_detached'@0"
        assert found == [("dead", "gets no gradient from the loss (fused [4-7]): softmax 'probs'@0 is invariant to its "
                          f"changes, but {carrier} carries them to the loss with no gradient",
                          "a zero gradient by a declared invariance (up to rounding) at the executed sizes",
                          f"freeze it: a finite change of it reaches the loss through {carrier}, which passes it no "
                          "gradient (removing it changes the model)")]
    else:
        reason, *rest = INVARIANT_SLICE
        assert found == [("redundant", reason.format("fused [4-7]", "softmax 'probs'@0"), *rest)]
    model, inputs = executed(graph, FUSED)
    losses, xs = _Losses(model, list(inputs)), tuple(inputs.values())
    dead, live = rounding_bounds(losses, xs)
    bias = model.params["b_qkv__0"]
    original = bias.detach().clone()
    changes = []
    with torch.no_grad():
        reference = losses(*xs)
        for seed in range(3):
            bias[4:8] += torch.randn(4, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
            changes.append(((losses(*xs) - reference).abs().max() / reference.abs().max()).item())
            bias.copy_(original)
    assert all(c > live for c in changes) if readout else all(c < dead for c in changes), (changes, dead, live)


def scores_for_keys_and_router() -> Graph:
    """One biased score tensor read twice: as attention's keys (a position-constant bias shift cancels in the softmax)
    and as a normalised top-1 router's scores (it cancels only locally: a finite one re-selects)."""
    g = Graph()
    h, d = dense(g)
    experts, top, ff = g.dim("experts", base_size=4), g.dim("top", base_size=1), g.dim("ff", width=1)
    scores = g.bias(g.linear(h, experts, "W_s"), "b", (experts,))
    probs = g.softmax(g.contract(g.linear(h, experts, "W_q"), scores, over=experts, name="logits"), "probs")
    attended = g.attend(probs, g.linear(h, d, "W_v"), "attended")
    x = g.norm(h, "ln")
    values = g.grouped(g.act(g.grouped(x, experts, ff, "expert_up"), "relu", "hidden"), experts, d, "expert_down")
    routed = g.route(scores, values, experts, top, "routed", normalize=True)
    g.loss(g.linear(g.add(attended, routed, "res"), g.dim("out"), "head"))
    return g


def test_a_meet_with_a_local_invariance_stays_local():
    """Without liveness (`_unstepped`'s fallback), the bias is invariant to every change through attention's keys but
    only to small ones through the router: the meet is local, so the fallback calls it dead (freeze it), never
    redundant. Executed: finite changes of the bias move the loss beyond rounding (the router re-selects)."""
    graph = scores_for_keys_and_router()
    assert "b" in onset.invariant_params(graph) and "b" not in onset.invariant_params(graph, finite=True, every=True)
    (found,) = [f for f in linting._unstepped(derive_for(graph, ADAM), set(), False) if f.params == ("b",)]
    assert found.kind == "dead" and found.fix.startswith("freeze it")
    model, inputs = executed(graph, {"experts": 4, "top": 1})
    losses, xs = _Losses(model, list(inputs)), tuple(inputs.values())
    _, live = rounding_bounds(losses, xs)
    bias = model.params["b__0"]
    original = bias.detach().clone()
    changes = []
    with torch.no_grad():
        reference = losses(*xs)
        for seed in range(3):
            bias += 4 * torch.randn(4, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
            changes.append(((losses(*xs) - reference).abs().max() / reference.abs().max()).item())
            bias.copy_(original)
    assert all(c > live for c in changes), (changes, live)


def test_parameters_the_forward_never_reads():
    """A submodule the forward never calls: its parameters are outside the traced graph, reported from the trace."""
    class Unused(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.fc, self.head, self.spare = (nn.Linear(8, width, bias=False), nn.Linear(width, 2, bias=False),
                                              nn.Linear(width, 3))

        def forward(self, x):
            return self.head(torch.tanh(self.fc(x)))

    traced = trace(Unused, lambda model: (torch.randn(2, 8),), widths=(4, 8), layouts={"x": "BF"})
    assert [(f.kind, f.params) for f in lint(traced)] == [("dead", ("spare.bias",)), ("dead", ("spare.weight",))]


def test_a_tied_head_is_read_under_its_other_name():
    """An output head tied to the embedding is the traced parameter under another name: not reported as never read."""
    class Tied(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.embed, self.head = nn.Embedding(16, width), nn.Linear(width, 16, bias=False)
            self.head.weight = self.embed.weight
            self.spare = nn.Linear(width, 3, bias=False)

        def forward(self, ids):
            return self.head(torch.tanh(self.embed(ids)))

    traced = trace(Tied, lambda model: (torch.randint(0, 16, (2, 5)),), widths=(4, 8), layouts={"ids": "BT"})
    assert traced.unused == ("spare.weight",)
    assert [(f.kind, f.params) for f in lint(traced) if f.kind == "dead"] == [("dead", ("spare.weight",))]


class _Shifted(nn.Module):
    """A map plus a module buffer that grows with the width (``write``: the forward also scales it in place)."""

    def __init__(self, width, write=False):
        super().__init__()
        self.fc, self.head = nn.Linear(8, width, bias=False), nn.Linear(width, 2, bias=False)
        self.register_buffer("shift", torch.ones(width))
        self.write = write

    def forward(self, x):
        y = self.head(torch.tanh(self.fc(x) + self.shift))
        if self.write:
            self.shift.mul_(2.0)
        return y


def _shifted(write=False):
    return trace(lambda width: _Shifted(width, write), lambda model: (torch.randn(2, 8),), widths=(4, 8),
                 layouts={"x": "BF"})


@pytest.mark.parametrize("write", [False, True])
def test_a_loaded_buffer_is_held_at_its_base_value_and_shape_only(write):
    """The trace holds the loaded buffer as built, before any forward wrote it, and its extent (the width's dim): lint
    runs liveness with it at the base sizes and reports it unchecked at a width whose buffer it does not hold."""
    traced = _shifted(write)
    (value, extents), = traced.buffers.values()
    assert torch.equal(value, torch.ones(4)) and extents == (traced.graph.params["fc.weight"].shape[0].name,)
    assert [f.kind for f in lint(traced)] == []
    (unchecked,) = [f for f in lint(traced, sizes={extents[0]: 8})]
    assert unchecked.kind == "unchecked" and unchecked.reason == (
        "liveness: the module buffer 'shift' is held at the trace's base shape (4,), not at its shape (8,) at these "
        "sizes")


DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA"))]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.int64, torch.bool])
def test_liveness_loads_a_held_buffer_on_its_executor_keeping_integer_and_bool_dtypes(device, dtype):
    from tensor_engine.liveness import executed
    traced = _shifted()
    (name, (value, extents)), = traced.buffers.items()
    held = value.to(device, dtype)
    model, _ = executed(traced.graph, traced.base_sizes, buffers={name: (held, extents)})
    loaded = model.fixed_buffer(name, 0)
    assert loaded.device == model._dtype_anchor.device and torch.equal(loaded.cpu(), held.cpu().to(loaded.dtype))
    assert loaded.dtype == (torch.float64 if dtype.is_floating_point else dtype)
    assert loaded.untyped_storage().data_ptr() != held.untyped_storage().data_ptr()


def test_positions_exceed_every_block():
    """Blocks of 16 positions are complete at the default executed length, so no pooled branch looks dead."""
    assert [f for f in lint(window_blocks_graph(), sizes={"d": 16, "block": 16, "half": 2}) if f.kind == "dead"] == []


def test_unexecutable_graph_is_reported():
    """A graph naming a fixed table it does not hold, or whose default executed sizes break a reshape:
    liveness is reported as not run, with where it stopped, not skipped."""
    g = Graph()
    h = g.linear(g.input("tokens", g.dim("vocab")), g.dim("d", width=1), "embed")
    g.loss(g.linear(g.offset(h, "shifted", table="named"), g.dim("out"), "readout"))
    (table,) = [f for f in lint(g) if f.kind == "unchecked"]
    assert "a fixed table (a buffer) is not executed" in table.reason
    alibi = {"d_model": 16, "heads": 2, "head_dim": 8}     # its ALiBi table is sampled from the declared family
    assert not [f for f in lint(completep_transformer(), sizes=alibi) if f.kind == "unchecked"]
    (sizes,) = [f for f in lint(gpt()) if f.kind == "unchecked"]
    assert "after 'attn0'" in sizes.reason and sizes.fix.startswith("pass sizes=")
    assert not [f for f in lint(gpt(), sizes={"ctx": 9, "d_model": 16}) if f.kind == "unchecked"]


def test_a_detached_branch_is_blocked():
    """A map read only through a stop-gradient: the cut names the op that passes no gradient, and the fix that."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_a")
    g.loss(g.linear(g.act(g.stop_gradient(h, "sg"), "gelu"), g.dim("out"), "W_out"))
    (dead,) = lint(g)
    assert dead.reason == ("gets no gradient from the loss (all of it): stop_gradient 'sg'@0 passes no gradient to "
                           "input 0")
    assert dead.fix == "let stop_gradient 'sg'@0 pass a gradient, or give what feeds it an objective of its own"


def test_head_collapse_is_a_diagnostic_vanishing_read():
    """Head dims growing with width at a fixed head count: the head-specific score part's init scale falls below its
    trained scale (`attend`'s diagnostic `RegimeRead`), and lint reports it as such, not as an O(1)-scale failure."""
    from tests.tp_models import attention_graph
    g = attention_graph(scale_heads=False)
    found = lint(g, ADAM, sizes={d: 4 for d in g.dims}, derivation=derive_for(g, ADAM))
    (collapse,) = [f for f in found if f.kind == "vanishing" and "head-specific score part" in f.reason]
    assert collapse.reason == "attend 'attn' reads its head-specific score part 'scores' below its trained scale"
    assert collapse.scaling == "the read is n^(-1/2), vanishing on the ray width=1"
    assert collapse.fix.startswith("a diagnostic, not a failure")


def biased_attention(detached: str):
    """A pre-norm attention layer at a fixed head count with biases on the queries and the keys; ``detached``: which of
    W_q, W_k ("q", "k") are used detached."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim = g.dim("heads"), g.dim("head_dim", width=1)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    a = g.norm(h, "ln")
    q, k = (g.bias(g.linear(a, (heads, head_dim), f"W_{x}"), f"b_{x}") for x in "qk")
    for x, t in zip("qk", (q, k)):
        t.producer.inputs[0].producer.attrs["parameter_detached"] = x in detached
    scores = g.contract(q, k, over=head_dim, name="scores", scale=None, free_axes=("width",))
    o = g.attend(g.softmax(scores, "probs"), g.linear(a, (heads, head_dim), "W_v"), "attn")
    h = g.add(h, g.linear(g.reshape(o, (d,), "merge"), d, "W_o"), "res")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed"))
    return g


@pytest.mark.parametrize("detached, dead, collapse", [
    ("", [], [("W_k", "W_q")]),
    ("q", [("W_q",)], [("W_k",)]),
    ("qk", [("W_k",), ("W_q",)], []),
])
def test_findings_name_the_live_maps_that_scale_a_read(detached, dead, collapse):
    """The head-collapse read of q . k names the maps that scale the scores, walking past the biases added after them
    (`Rescaling.param_summand`), and no parameter dead whole: the key bias is redundant (softmax over keys ignores
    q . b_k), a detached W_q is dead; with both maps detached nothing live scales the read, and the finding is dropped,
    not left empty."""
    found = lint(biased_attention(detached), sizes={"vocab": 4, "d_model": 4, "heads": 2, "head_dim": 2})
    assert [f.params for f in found if f.kind == "dead"] == dead
    assert [f.params for f in found if f.kind == "redundant"] == [("b_k",)]
    reads = [f for f in found if f.kind == "vanishing"]
    assert all("head-specific score part 'scores'" in f.reason for f in reads)
    assert [f.params for f in reads] == collapse


EXPERT_SIZES = {"experts": 8, "top": 3}         # the base sizes liveness executes


def routed_experts_graph(growing_topk: bool, dense_scores: bool = False):
    """3 of 8 experts and a shared expert; N grows along ``experts``, k fixed or growing with it (k/N fixed);
    ``dense_scores``: the router's scores are also read by a dense readout."""
    g = Graph()
    vocab, d, ff = g.dim("vocab"), g.dim("d_model", width=1), g.dim("ff", width=1)
    experts = g.dim("experts", base_size=8, experts=1)
    top = g.dim("top", base_size=3, **({"experts": 1} if growing_topk else {}))
    h = g.linear(g.input("tokens", vocab), d, "embed")
    x = g.norm(h, "ln")
    scores = g.act(g.linear(x, experts, "router"), "sigmoid", "scores")
    values = g.grouped(g.act(g.grouped(x, experts, ff, "expert_up"), "relu", "hidden"), experts, d, "expert_down")
    shared = g.linear(g.act(g.linear(x, ff, "shared_up"), "relu", "shared_h"), d, "shared_down")
    routed = g.add(g.route(scores, values, experts, top, "routed"), shared, "moe")
    if dense_scores:
        routed = g.add(routed, g.linear(scores, d, "score_readout"), "moe_scores")
    g.loss(g.linear(g.norm(g.add(h, routed, "res"), "ln_f"), vocab, "head"), CROSS_ENTROPY)
    return g


def test_experts_growing_with_fixed_topk_are_starved():
    """The exposure E = 3/8 vanishes like experts^-1 when N grows with k fixed: one finding for the parameters whose
    gradient a route selects (`route.refresh_routed_support`): the members' matrices and the router, whose only reader
    is the route (`carried_selections` gives its scores the selection). Not the shared expert, embedding or head, nor
    the router once a dense readout reads its scores too. It reads only `Rule.exposure`, which the route primitive
    derives from the dims, so nothing is fitted to this graph."""
    (starved,) = [f for f in lint(routed_experts_graph(False), sizes=EXPERT_SIZES) if f.kind == "starved"]
    assert starved.params == ("expert_down", "expert_up", "router")
    assert starved.reason == ("their data exposure E = 3/8 at the base sizes falls as experts^-1, and these rules do "
                              "not follow it: without `training=` they hold at fixed batch and tokens, E entering "
                              "only the derived gradient sizes")
    assert starved.scaling == ("each member's batch B*E and tokens D*E vanish on the ray experts=1; lr, eps and "
                               "weight decay keep their fixed-B, D values")
    assert "TrainingScale.noise_dominated('experts', duration_exponent=...)" in starved.fix
    assert [a.name for a in starved.assumes] == ["balanced exposure", "routed member selected every step",
                                                 "spread routing weights"]
    (dense,) = [f for f in lint(routed_experts_graph(False, dense_scores=True), sizes=EXPERT_SIZES)
                if f.kind == "starved"]
    assert dense.params == ("expert_down", "expert_up")


def test_exposure_with_training_is_informational_and_the_rules_follow_it():
    """With ``training`` the schedule reads the exposure: not starved, an informational finding ranked below every
    other kind it can sit beside. The expert / shared-expert lr ratio, with training against without, is exactly the
    rule's exposure scale."""
    training = TrainingScale.noise_dominated("experts", duration_exponent=Fraction(1, 2))
    graph = routed_experts_graph(False)
    found = lint(graph, sizes=EXPERT_SIZES, training=training)
    assert "starved" not in {f.kind for f in found}
    (exposure,) = [f for f in found if f.kind == "exposure"]
    assert exposure.params == ("expert_down", "expert_up", "router")
    assert "falls as experts^-1: fine-grained sparsity" in exposure.reason
    assert "more total tokens" in exposure.fix
    assert found[-1].kind == "exposure"        # below every structural finding
    derivation = derive_for(graph, ADAM)
    plain, scheduled = parameterize(derivation, ADAM), parameterize(derivation, ADAM, training=training)

    def lr_ratio(rules):
        return rules["expert_up"].lr - rules["shared_up"].lr     # exponents add

    assert lr_ratio(scheduled) - lr_ratio(plain) == plain["expert_up"].exposure.scale


def test_exposure_under_an_unresolved_schedule_stays_starved():
    """With ``training`` but no duration exponent the schedule leaves the members' lr and weight decay undetermined:
    their rules do not follow the exposure, so they stay starved (never the informational kind), naming the open
    coefficients; the rules carry exactly those as `Undetermined`."""
    training = TrainingScale.noise_dominated("experts", duration_exponent=None)
    graph = routed_experts_graph(False)
    found = lint(graph, sizes=EXPERT_SIZES, training=training)
    assert "exposure" not in {f.kind for f in found}
    (starved,) = [f for f in found if f.kind == "starved"]
    assert starved.params == ("expert_down", "expert_up", "router")
    assert "`training=` leaves their lr, weight_decay undetermined" in starved.reason
    rules = parameterize(derive_for(graph, ADAM), ADAM, training=training)
    assert {f for f in ("lr", "eps", "weight_decay") if isinstance(getattr(rules["expert_up"], f), Undetermined)} == {
        "lr", "weight_decay"}


def test_a_frozen_routed_parameter_is_not_starved():
    """A frozen member matrix is never updated, so its exposure is irrelevant: only the trainable ones are reported."""
    graph = routed_experts_graph(False)
    graph.freeze("expert_up")
    (starved,) = [f for f in lint(graph, sizes=EXPERT_SIZES) if f.kind == "starved"]
    assert starved.params == ("expert_down", "router")


def test_a_parameter_with_two_exposures_raises():
    """A router tied to a dense use: its uses see different data (`parameter_exposures`), which lint does not swallow."""
    g = Graph()
    vocab, d, ff = g.dim("vocab"), g.dim("d_model", width=1), g.dim("ff", width=1)
    experts = g.dim("experts", base_size=8, experts=1)
    x = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln")
    scores = g.act(g.linear(x, experts, "router"), "sigmoid", "scores")
    values = g.grouped(g.act(g.grouped(x, experts, ff, "expert_up"), "relu", "hidden"), experts, d, "expert_down")
    tied = g.linear(x, experts, "router_dense", shared="router")
    g.loss(g.add(g.route(scores, values, experts, g.dim("top", base_size=3), "routed"), g.linear(tied, d, "readout"),
                 "out"), CROSS_ENTROPY)
    with pytest.raises(DerivationError, match="router: parameter uses have different data exposures"):
        lint(g, sizes=EXPERT_SIZES)


MOE_SIZES = {"experts": 4, "topk": 2}         # `route.MOE_BASE`'s, where liveness executes


@copied
def _moe_derivation(router, normalize):
    return derive_for(moe_block(router, normalize=normalize), ADAM)


@pytest.mark.parametrize("normalize", [True, False])
def test_a_softmax_router_is_starved_only_under_normalised_weights(normalize):
    """Probabilities over all N experts couple every logit through the softmax's normaliser: dx_j = p_j (g_j - <p, g>).
    Normalised weights s_e / sum_selected s are invariant to a common scale of the scores, so <p, g> = 0 and the logits'
    gradient keeps the selection: the router is starved with the experts. Unnormalised weights are not: every logit
    gets gradient at every position, so the router is dense and only the experts are starved."""
    derivation = _moe_derivation("softmax", normalize)
    (starved,) = [f for f in lint(derivation.graph, sizes=MOE_SIZES, derivation=derivation) if f.kind == "starved"]
    assert starved.params == ("W_down", "W_gate", *(("W_router",) if normalize else ()), "W_up")


@pytest.mark.parametrize("router, normalize", [("softmax", True), ("softmax", False), ("sigmoid", False)])
def test_unselected_logits_get_gradient_exactly_where_the_router_is_read_dense(router, normalize):
    """The rule (`route.carried_selections`) against the executed graph in float64: the unselected members' logits get
    a gradient (relative to the selected ones', at every position) exactly where it reads the router dense, a softmax
    under unnormalised weights; a sigmoid's per-member scores and a normalised softmax's keep the selection (rounding)."""
    from tensor_engine.primitives.route import MOE_BASE
    derivation = _moe_derivation(router, normalize)
    dense, leak = unselected_leak(derivation.graph, MOE_BASE, derivation)
    assert dense == (router == "softmax" and not normalize)
    assert (leak.min() > 1e-3) if dense else (leak.max() < 1e-12)


def test_a_softmax_with_another_feature_dim_is_read_dense_under_normalised_weights():
    """A softmax over the experts of (A, experts) logits, normalised over A alone and summed over A into a normalised
    route's scores: the route is invariant to one factor per (position, A) row, not to the `SCALE` (one factor per
    position) the softmax's normaliser would need, so every logit gets a gradient and the router is dense."""
    from tensor_engine.graph import Reduction
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    experts, topk, a = g.dim("experts", base_size=4, experts=1), g.dim("topk", base_size=2), g.dim("A", base_size=3)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    x = g.norm(h, "ln")
    p = g.feature_softmax(g.linear(x, (a, experts), "W_router"), experts, "p")
    n = g.norm(p, "n", gain=False, over=Reduction.of(g, (a,), "n", executed=((2,), 4)))
    scores = g.feature_reduce(n, (a,), (experts,), "scores", "sum", (-2,), False)
    h = g.add(h, g.route(scores, g.grouped(x, experts, d, "W_e"), experts, topk, "routed", normalize=True), "res")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed"))
    dense, leak = unselected_leak(g, {"vocab": 16, "d_model": 16, "experts": 4, "topk": 2, "A": 3}, derive_for(g, ADAM))
    assert dense
    assert leak.min() > 1e-3


def unselected_leak(graph, base, derivation):
    """Whether `route.carried_selections` reads the logits ``W_router`` dense along the experts, and per position the
    largest executed (float64) gradient of the unselected members' logits relative to the selected ones'."""
    from tensor_engine.parameterization import parameterize
    from tensor_engine.primitives.route import DENSE, carried_selections
    from tensor_engine.torch_model import GraphModel, Shape
    dense = carried_selections(graph, graph.dims["experts"])[id(graph.tensors["W_router"])] == DENSE
    torch.manual_seed(0)
    model = GraphModel(graph, derivation, parameterize(derivation, ADAM),
                       Shape(base, dict.fromkeys(graph.scaling_axes, 1.0), {})).double()
    (out,), rec = model(torch.randint(0, base["vocab"], (4, 16)), record=True, retain_grad=True)
    (out * torch.randn_like(out)).sum().backward()
    logits, scores = rec["W_router"][0], rec["scores"][0].detach()
    chosen = torch.zeros_like(scores, dtype=torch.bool).scatter(-1, scores.topk(base["topk"], -1).indices, True)
    chosen = chosen.reshape(*chosen.shape[:2], *[1] * (logits.dim() - 3), -1).expand_as(logits)
    features = tuple(range(2, logits.dim()))
    grad = logits.grad.abs()
    return dense, grad.where(~chosen, 0).amax(features) / grad.where(chosen, 0).amax(features)


@pytest.mark.parametrize("graph", [routed_experts_graph(True), deep_transformer()], ids=["k/N fixed", "dense"])
def test_constant_or_dense_exposure_is_not_starved(graph):
    """k growing with N keeps the exposure a constant 3/8 (an O(1) factor the rules carry, not a starvation), and a
    dense graph has full exposure: neither `starved` nor `exposure`, with or without training."""
    for training in (None, TrainingScale()):
        found = lint(graph, sizes={"d_model": 16, **EXPERT_SIZES}, training=training)
        assert [f for f in found if f.kind in ("starved", "exposure")] == []


class PositionTable(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.cls = nn.Parameter(torch.randn(1, 1, width))
        self.patch = nn.Linear(8, width, bias=False)
        self.pos = nn.Parameter(torch.randn(1, 4, width))
        self.head = nn.Linear(width, 2, bias=False)

    def forward(self, x):
        h = torch.cat([self.cls.expand(x.shape[0], -1, -1), self.patch(x)], 1) + self.pos
        return self.head(h[:, 0])


def test_fixed_position_table_runs_at_its_traced_length():
    """A CLS token and a learned table of 4 positions (CLS + 3 patches), read out at the CLS only: the trace records
    the position counts of the table's ids, so liveness executes at 4 (not an invented length that breaks the add) and
    finds the patch projection dead (the loss reads position 0 alone) and everything else live. The CLS token's
    gradient is an upper bound, as the concat's backward to a part is (`elementwise.CONCAT_BACKWARD_SCATTER`). The one
    gauge direction: the CLS token and the table against the linear head."""
    traced = trace(PositionTable, lambda model: (torch.randn(2, 3, 8),), widths=(4, 8), layouts={"x": "BTF"})
    assert traced.graph.position_extents == {("x", 1): (3, ONE), ("cat_cls_ids", 1): (1, ONE),
                                             ("add_pos_ids", 1): (4, ONE)}
    dead, one_sided, gauge = lint(traced)
    assert dead.kind == "dead" and dead.params == ("patch.weight",)
    assert dead.reason == ("never reaches the loss (all of it): reshape 'getitem_1'@0 reads only axis 1 [0] of 4 of "
                           "input 0")
    assert one_sided.kind == "one_sided" and one_sided.params == ("cls",)
    assert one_sided.reason.startswith("no attained backward path reaches the order of their gradients (cut at concat "
                                       "'cat')")
    assert gauge.kind == "gauge" and gauge.params == ("cls", "head.weight", "pos")
    assert gauge.reason == "the loss is invariant to rescaling cls by c, head.weight by c^-1, pos by c"
    assert_directions_hold(traced, PositionTable(8), (torch.randn(2, 3, 8, dtype=torch.float64),))


def test_a_stated_order_selection_is_a_finding_naming_its_parameters():
    """A relu-separated tie no rescaling or automorphism relates is reported as a selection on U and W; the symmetric
    tie (an automorphism) is not a finding."""
    from tests.test_op_order import pair
    (found,) = [f for f in lint(pair("contract", coupled=True, relu=True), ADAM) if f.kind == "selection"]
    assert found.params == ("U", "W") and found.reason.startswith("order selection: U, W: ")
    assert [a.name for a in found.assumes] == ["order selection"]
    symmetric = lint(pair("contract", coupled=True), ADAM)
    assert not [f for f in symmetric if f.kind == "selection" or any(
        a.name in (solve.ORDER_SELECTION, solve.ORDER_UNCHECKED, solve.SYMMETRIC_POINT) for a in f.assumes)]


def test_an_order_the_probe_cannot_check_is_an_unchecked_finding(monkeypatch):
    """A probe that raises `OrderUnchecked` leaves the tie stated unchecked: reported on U and W."""
    from tests.test_op_order import pair
    real = solve._solve_axis

    def budgeted(*args, **kwargs):
        if solve.probing.get():
            raise CaseSplitLimitError("the case split over the desiderata's alternatives is too large")
        return real(*args, **kwargs)

    monkeypatch.setattr(solve, "_solve_axis", budgeted)
    (found,) = [f for f in lint(pair("contract"), ADAM) if f.kind == "unchecked"]
    assert found.params == ("U", "W") and "order choice unchecked: U, W: " in found.reason
    assert "case split" in found.reason


class ReluMlp(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.a, self.b = nn.Linear(8, width), nn.Linear(width, 4)

    def forward(self, x):
        return self.b(torch.relu(self.a(x)))


@cache
def _mlp_trace(batch):
    return trace(ReluMlp, lambda model: (torch.randn(batch, 8),), widths=(8, 16), layouts={"x": "BF"})


def _finite_width(*args, **kwargs):
    return [f for f in lint(*args, **kwargs) if f.kind == "finite_width"]


def test_a_sign_read_before_its_coherence_crossover_is_reported_at_the_target():
    """Batch 256: the hard crossover of `b.weight`'s sign update sits at fan-in pi P / 2 = 402, 50.3x the base fan-in 8.
    `a.weight`'s fan-in is fixed along width, so it has none; `scale=` places the target (the base is before it either
    way); SGD has no sign read."""
    (read,) = _finite_width(_mlp_trace(256), scale={"width": 64})
    assert read.params == ("b.weight",)
    assert "from fan-in ~402.1 (50.3x the base width, at most: P_eff <= 256)" in read.reason
    assert "fan-in 8 at the base and 64 at the target (width 8x the base): the base and the target may lie before it" \
        in read.reason
    assert "the hard count only bounds it" in read.fix
    assert _finite_width(_mlp_trace(256)) == []
    assert _finite_width(_mlp_trace(256), SGD, scale={"width": 64}) == []


def test_a_target_past_the_crossover_leaves_only_the_base_possibly_before_it_and_a_small_batch_is_silent():
    assert _finite_width(_mlp_trace(4), scale={"width": 64}) == []
    (read,) = _finite_width(_mlp_trace(256), scale={"width": 8 * 50.3 * 2})
    assert read.reason.endswith("the base may lie before it") and "50.3x" in read.reason


class JointMlp(nn.Module):
    def __init__(self, wa, wc):
        super().__init__()
        self.a, self.b = nn.Linear(8, wa * wc), nn.Linear(wa * wc, 4)

    def forward(self, x):
        return self.b(torch.relu(self.a(x)))


@cache
def _joint_trace():
    return trace(JointMlp, lambda model: (torch.randn(256, 8),), widths=None,
                 axes={"wa": (4, 8), "wc": (4, 8)}, layouts={"x": "BF"})


def test_a_fan_in_over_two_axes_is_read_at_the_joint_target():
    """Fan-in wa * wc, base 16, meeting 402: each axis 8x alone reaches 128 (before it), both reach 1024 (past it,
    only the base may lie before it); both 2x reach 64 (before it); one finding per read, not per axis."""
    (past,) = _finite_width(_joint_trace(), scale={"wa": 32, "wc": 32})
    assert past.reason.endswith("fan-in 16 at the base and 1024 at the target (wa 8x, wc 8x the base): "
                                "the base may lie before it")
    (before,) = _finite_width(_joint_trace(), scale={"wa": 8, "wc": 8})
    assert before.reason.endswith("fan-in 16 at the base and 64 at the target (wa 2x, wc 2x the base): "
                                  "the base and the target may lie before it")


@pytest.mark.parametrize("where", ["base", "others"])
def test_a_meeting_whose_count_moves_along_another_scaled_axis_leaves_the_target_at_most_possible(where):
    """The meeting scales with P_eff, bounded by the uses count: where a count it is located from moves along another
    axis of the target (here positions, planted on the recorded crossover, as a fixed count or as one of its others),
    the meeting is placed at the base only, so a target past it on width alone is no longer cleared. Its fan-in moving
    is read at the target (`test_a_fan_in_over_two_axes_is_read_at_the_joint_target`)."""
    traced = _mlp_trace(256)
    derivation = derive_for(traced.graph, ADAM)
    moves = Mono.of(positions=1)

    def moved(c):
        if where == "others":
            return dataclasses.replace(c, others=c.others + tuple(dataclasses.replace(b, size=moves) for b in c.base
                                                                  if b.input == "positions"))
        return dataclasses.replace(c, base=tuple(dataclasses.replace(b, size=moves) if b.input == "positions" else b
                                                 for b in c.base))

    planted = dataclasses.replace(derivation, crossovers={k: tuple(map(moved, cs))
                                                          for k, cs in derivation.crossovers.items()})
    (width_only,) = linting._finite_width(traced.graph, planted, {"width": 100})
    assert width_only.reason.endswith("the base may lie before it")
    (joint,) = linting._finite_width(traced.graph, planted, {"width": 100, "positions": 4})
    assert joint.reason.endswith("the base and the target may lie before it (its counts move along positions too: "
                                 "the meeting is placed at the base only)")


class SeqMlp(nn.Module):
    def __init__(self, width, seq):
        super().__init__()
        self.seq, self.a, self.b = seq, nn.Linear(8, width), nn.Linear(width, 4)

    def forward(self, x):
        return self.b(torch.relu(self.a(x)))


@cache
def _seq_trace():
    return trace(SeqMlp, lambda model: (torch.randn(16, model.seq, 8),), widths=None,
                 axes={"width": (8, 16), "seq": (16, 32)}, layouts={"x": "BTF"}, objective=CROSS_ENTROPY)


def test_an_omitted_axis_is_read_at_its_base():
    """Scaling only the use-count axis (seq: the uses per step, so P_eff's bound) reads width at its base: the width
    crossover is reported exactly as with width given at its base, the target only possibly before the meeting
    (its count moves along seq); a target at seq's base is the width-only one."""
    traced = _seq_trace()
    (seq_only,) = _finite_width(traced, scale={"seq": 64})
    assert seq_only == _finite_width(traced, scale={"seq": 64, "width": 8})[0]
    assert seq_only.reason.endswith("fan-in 8 at the base and 8 at the target (width 1x the base): the base and the "
                                    "target may lie before it (its counts move along seq too: the meeting is placed "
                                    "at the base only)")
    assert _finite_width(traced, scale={"seq": 16, "width": 8}) == _finite_width(traced, scale={"width": 8})


def test_a_law_read_at_another_build_leaves_an_end_unplaced():
    """A law counted at twice the base sequence (`finite_width.counted`: its uses, so its meeting, are that build's)
    places only ends at that build: a target far past its meeting on width alone, still at the base sequence, is not
    cleared and the base is not surely before it (both may be: unplaced); a target at the law's sequence is cleared,
    the base stays unplaced; the same counts read at the base place both ends."""
    traced = _seq_trace()
    d = derive_for(traced.graph, ADAM)
    seq, width = traced.bases["seq"], traced.bases["width"]

    def declared(ratios):
        found = finite_width.declare(d, ADAM, finite_width.counted(d, ratios), damping=0.0)
        (meeting,) = {c.crossover for cs in found.crossovers.values() for c in cs
                      if c.span is not None and c.axis == "width" and c.crossover is not None}
        return found, meeting
    held, meeting = declared({"seq": 2})
    far = width * 4 * math.ceil(meeting)       # a width well past the meeting read at twice the sequence
    assert {c.held for cs in held.crossovers.values() for c in cs if c.span is not None} == {(("seq", 2.0),)}
    (off,) = _finite_width(traced, derivation=held, scale={"width": far})
    assert off.reason.endswith("the base and the target may lie before it (its meeting was read at seq 2x, not at "
                               "the base or the target's build: unplaced there)")
    (on,) = _finite_width(traced, derivation=held, scale={"width": far, "seq": 2 * seq})
    assert on.reason.endswith("the base may lie before it (its meeting was read at seq 2x, not at the base's build: "
                              "unplaced there)")
    at_base, low = declared({})
    assert low < meeting
    (placed,) = _finite_width(traced, derivation=at_base, scale={"width": far})
    assert placed.reason.endswith("the base lies before it")


def test_a_declared_input_law_places_the_crossover_and_says_it_is_conditional():
    traced = _mlp_trace(256)
    declared = finite_width.declare(derive_for(traced.graph, ADAM), ADAM, effective_positions.declared(256, "iid"),
                                    damping=0.0)
    found = _finite_width(traced, derivation=declared, scale={"width": 64})
    assert [f.params for f in found] == [("b.weight",)]
    assert "a conditional step-one prediction" in found[0].scaling
    assert "first-step sign action law" in {a.name for a in found[0].assumes}
    assert "the hard count only bounds it" not in found[0].fix
    assert found[0].reason.endswith("(width 8x the base): the base and the target lie before it")      # exact: surely


def test_scale_on_a_graph_is_refused():
    with pytest.raises(ValueError, match="scale= needs a trace's axis bases"):
        lint(mlp(), scale={"width": 64})


def _readout(zero: bool):
    g = Graph()
    h = g.act(g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("h", width=1), "W"), "relu", name="a")
    g.loss(g.linear(h, g.dim("out"), "W_out", zero_init=zero))
    return g


@pytest.mark.parametrize("optimizer, coefficients", [(ADAM, "eps"), (SGD, "lr, weight_decay")])
def test_a_gradient_reached_only_through_a_zero_init_weight_is_one_sided(optimizer, coefficients):
    """W's gradient reaches the loss only through W_out, exactly zero at init: an upper bound (`unattained_grads`);
    the coefficients read from it are the optimizer's (`gradient_coefficients`)."""
    (found,) = [f for f in lint(_readout(True), optimizer) if f.kind == "one_sided"]
    assert found.params == ("W",) and f"their {coefficients} are read" in found.reason
    assert "(cut at linear 'W_out')" in found.reason
    assert [a.name for a in found.assumes] == [ONE_SIDED]
    assert not [f for f in lint(_readout(False), optimizer) if f.kind == "one_sided"]


def _limit_run(virtual: int):
    import torch
    from tensor_engine import parameterize
    from tensor_engine.tp.program import LimitModel
    from tests.tp_models import dense_tanh_mlp
    g = dense_tanh_mlp()
    d = derive_for(g, ADAM)
    x = torch.randn(4, 1, 8, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    tokens, targets = torch.tensor([[0], [3], [5], [6]]), torch.tensor([[1], [2], [4], [7]])
    run = LimitModel(g, d, parameterize(d, ADAM), ADAM, {"in": 8, "hidden": 16, "out": 8}, base_lr=0.02,
                     virtual=virtual, sample=64).train(tokens, targets, 3, inputs={"x": x})
    return g, d, run


def test_a_saturated_limit_basis_is_reported_with_the_virtual_count_that_clears_it():
    """At 1 particle per base unit W_h1's bases (16 particles) fill within the run; the record's clearing `virtual`
    (its particles, as the executor rounds them, exceed the columns the run could span) clears them, which executes the
    fix; the finding names the rows the run refused."""
    from tensor_engine.tp.program import SATURATED
    g, d, run = _limit_run(1)
    found = [f for f in lint(g, derivation=d, limit=run) if f.kind == "rank_saturation"]
    assert found and {f.params for f in found} == {("W_h1",)}
    assert {(s.rank, s.particles) for s in run.rank_saturated.values()} == {(16, 16)}
    need = max(s.clearing for s in run.rank_saturated.values())
    for s in run.rank_saturated.values():
        (f,) = [f for f in found if f"{s.basis} basis of {s.matrix} ({s.side})" in f.reason]
        assert f"virtual >= {s.clearing}" in f.fix and s.bound < 16 * s.clearing
        rows = [k for k, r in run.refused.items() if f"{s.matrix}: {SATURATED}" in r]
        assert rows and f"{len(rows)} rows" in f.scaling
    g, d, cleared = _limit_run(need)
    assert not cleared.rank_saturated
    assert not [f for f in lint(g, derivation=d, limit=cleared) if f.kind == "rank_saturation"]
    assert not [f for f in lint(g, derivation=d) if f.kind == "rank_saturation"]


def test_a_run_that_stopped_early_is_given_no_clearing_virtual_count():
    """A run that left the bounded-map regime offered the basis fewer columns than a full rerun would."""
    g, d, run = _limit_run(1)
    stopped = dataclasses.replace(run, saturated=2, saturation="stopped")
    fixes = {f.fix for f in lint(g, derivation=d, limit=stopped) if f.kind == "rank_saturation"}
    assert fixes == {"increase virtual"}


def test_a_limit_run_of_another_graph_is_refused():
    g, d, run = _limit_run(1)
    with pytest.raises(ValueError, match="limit run is of another graph"):
        lint(mlp(2, "relu"), limit=run)


def test_an_init_override_to_zero_is_read_like_a_zero_init_weight():
    g = _readout(False)
    overridden, flagged = derive_for(g, ADAM, init={"W_out": "zero"}), derive_for(_readout(True), ADAM)
    assert overridden.unattained_grads[0] == flagged.unattained_grads[0] == {"W"}
    assert overridden.unattained_cuts == flagged.unattained_cuts
    assert [f.kind for f in lint(g, ADAM, derivation=overridden) if f.kind == "one_sided"] == ["one_sided"]


class Scalars(nn.Module):
    """A linear map, then ``mid`` of the width, then a read-out."""

    def __init__(self, width, mid):
        super().__init__()
        self.fc = nn.Linear(8, width, bias=False)
        self.mid = mid(width)
        self.head = nn.Linear(width, 4, bias=False)

    def forward(self, x):
        return self.head(self.mid(self.fc(x)))


class Act(nn.Module):
    def __init__(self, slope):
        super().__init__()
        self.slope = slope

    def forward(self, h):
        return nn.functional.leaky_relu(h, self.slope)


class Scaled(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.width = width

    def forward(self, h):
        return h * self.width ** 0.5


class Resized(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.width = width

    def forward(self, h):
        return h.reshape(-1, 2, self.width // 2).reshape(-1, self.width)


class TwoAxes(nn.Module):
    """Two independent axes: ``mid`` of the second."""

    def __init__(self, a, b, mid):
        super().__init__()
        self.fc = nn.Linear(8, a, bias=False)
        self.fc2 = nn.Linear(a, b, bias=False)
        self.mid = mid(b)
        self.head = nn.Linear(b, 4, bias=False)

    def forward(self, x):
        return self.head(self.mid(self.fc2(self.fc(x))))


def _unscaled(mid):
    traced = trace(lambda width: Scalars(width, mid), lambda model: (torch.randn(2, 8),), widths=(4, 8),
                   layouts={"x": "BF"})
    return traced, [f for f in lint(traced) if f.kind == "size_scalar"]


@pytest.mark.parametrize("mid, where, law, params", [
    (lambda w: nn.LayerNorm(w, eps=1.0 / w), "mid.eps", "width^-1", ("mid.weight",)),
    # a slope off leaky_relu's default 0.01 at the base: at the default the base build selects no option
    (lambda w: Act(0.02 * w / 4), "leaky_relu negative_slope", "width^1", ("fc.weight",)),
    (lambda w: nn.LeakyReLU(0.02 * w / 4), "mid negative_slope", "width^1", ("fc.weight",)),
    # an integer scalar equal to the width at every build is no extent: no shape consumes it
    (lambda w: nn.LayerNorm(w, eps=w), "mid.eps", "width^1", ("mid.weight",))])
def test_size_dependent_forward_scalar_is_flagged(mid, where, law, params):
    """A scalar the forward changes with the width that a rule reads off the base build alone is recorded with its
    power law, and linted as the derivation of a different function."""
    traced, (finding,) = _unscaled(mid)
    (record,) = traced.unscaled
    assert record.where == where and dict(record.law.exponents) == {"width": Fraction(law.split("^")[1])}
    assert finding.params == params
    assert f"a power law {law}, but the graph holds {record.law.values[0]!r} at every size" in finding.reason
    assert "the derivation holds the base value while the forward (and setup's target check) follows the law" \
        in finding.scaling


def test_a_scalar_of_a_second_axis_is_flagged_by_its_axis():
    """The kind covers every scaling axis: the law names the axis the number follows."""
    traced = trace(lambda a, b: TwoAxes(a, b, lambda n: nn.LayerNorm(n, eps=1.0 / n)),
                   lambda model: (torch.randn(2, 8),), None, {"x": "BF"}, axes={"a": (4, 8), "b": (4, 8)})
    (record,) = traced.unscaled
    assert record.where == "mid.eps" and dict(record.law.exponents) == {"b": Fraction(-1)}
    (finding,) = [f for f in lint(traced) if f.kind == "size_scalar"]
    assert finding.params == ("mid.weight",) and "a power law b^-1" in finding.reason


@pytest.mark.parametrize("mid", [lambda w: nn.LayerNorm(w, eps=1e-5), lambda w: Act(0.01), lambda w: Scaled(w),
                                 lambda w: Resized(w), lambda w: nn.Identity()])
def test_fixed_scalars_carried_scales_and_extents_are_not_flagged(mid):
    """A constant eps or slope, a width multiplier the trace reads in every build, and the width-sized extents
    (normalized shape, reshape sizes) are not unscaled."""
    traced, found = _unscaled(mid)
    assert not traced.unscaled and not found


class Repeated(nn.Module):
    """A fixed four-feature stem repeated ``width`` times per feature, then a read-out of the 4 * width copies."""

    def __init__(self, width, keyword):
        super().__init__()
        self.width, self.keyword = width, keyword
        self.stem = nn.Linear(8, 4, bias=False)
        self.head = nn.Linear(4 * width, 4, bias=False)

    def forward(self, x):
        h = self.stem(x)
        h = h.repeat_interleave(repeats=self.width, dim=-1) if self.keyword else h.repeat_interleave(self.width, -1)
        return self.head(h)


@pytest.mark.parametrize("keyword", [False, True])
def test_a_repeat_count_the_lowering_carries_is_not_flagged(keyword):
    """repeat_interleave's count moves with the width, but its lowering carries it into the graph (the copies' size in
    every build), so the graph does not hold its base value."""
    traced = trace(lambda width: Repeated(width, keyword), lambda model: (torch.randn(2, 8),), widths=(4, 8),
                   layouts={"x": "BF"})
    assert not traced.unscaled and not [f for f in lint(traced) if f.kind == "size_scalar"]


class NamedReshape(nn.Module):
    """A width-dependent LayerNorm eps whose module is named like the tensor method beside it."""

    def __init__(self, width):
        super().__init__()
        self.width = width
        self.fc = nn.Linear(8, width, bias=False)
        self.reshape = nn.LayerNorm(width, eps=1.0 / width)
        self.head = nn.Linear(width, 4, bias=False)

    def forward(self, x):
        return self.head(self.reshape(self.fc(x).reshape(-1, self.width)))


def test_a_setting_is_read_by_its_module_call_only():
    """A module setting belongs to its module's call sites: a shape op that the trace names like the module (here
    ``reshape``) does not make it an extent."""
    traced = trace(NamedReshape, lambda model: (torch.randn(2, 8),), widths=(4, 8), layouts={"x": "BF"})
    assert any(n.op == "call_method" and n.name == "reshape" for n in traced.forward.probes.gms[0].graph.nodes)
    (record,) = traced.unscaled
    assert record.where == "reshape.eps"
    (finding,) = [f for f in lint(traced) if f.kind == "size_scalar"]
    assert finding.params == ("reshape.weight",)


class DetachedNorm(nn.Module):
    """A width-dependent eps on detached features read by a live head."""

    def __init__(self, width):
        super().__init__()
        self.stem = nn.Linear(8, width, bias=False)
        self.norm = nn.LayerNorm(width, eps=width, elementwise_affine=False)
        self.head = nn.Linear(width, 4, bias=False)

    def forward(self, x):
        return self.head(self.norm(self.stem(x).detach()))


def test_a_size_scalar_is_kept_when_its_parameters_are_dead():
    """The eps changes the features the live head reads, so its finding stays when the parameter it names (the
    detached stem) is dead."""
    traced = trace(DetachedNorm, lambda model: (torch.randn(2, 8),), widths=(4, 8), layouts={"x": "BF"})
    found = lint(traced)
    assert ("dead", ("stem.weight",)) in [(f.kind, f.params) for f in found]
    (finding,) = [f for f in found if f.kind == "size_scalar"]
    assert finding.params == () and "norm.eps = 4, 8" in finding.reason
