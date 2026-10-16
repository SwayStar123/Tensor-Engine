"""The frontier replicas (DeepSeek-V4, DeepSeek-V4.1-Flash, Kimi K3; `experiments/models/`) trace through the frontend
along width, depth and experts and derive with no issues under every optimizer, and the rules the findings quote
(docs/findings.md, 2026-10-03 "Frontier architectures") hold.

"""
import functools

import pytest
import torch
import torch.nn.functional as torch_f

from tensor_engine import Mono, derive_for
from tensor_engine.exponents import ray_label
from tensor_engine import torch_ops
from tensor_engine.frontend import trace
from tensor_engine.geometry import PRESETS
from tensor_engine.parameterize import parameterize

from experiments.frontier_rules import OPTIMIZERS
from experiments.models.frontier import REPLICAS
from experiments.models import deepseek, kimi

F = Mono.of


@functools.cache
def traced(model):
    rep = REPLICAS[model]
    torch.manual_seed(0)
    return trace(lambda **kw: rep.build(**kw), lambda m: (torch.randint(0, 256, (2, rep.seq)),), None, {"idx": "BT"},
                 axes=rep.trace_axes)


@functools.cache
def rules(model, optimizer):
    opt = OPTIMIZERS[optimizer]
    d = derive_for(traced(model).graph, opt)
    gauge = PRESETS["hyperp"].gauge if optimizer == "hyperp" else PRESETS["mup"].gauge
    return d, parameterize(d, opt, gauge)


@pytest.mark.parametrize("model", sorted(set(REPLICAS) - {"kimi_kda"}))
def test_moe_replica_runs_and_traces_along_each_axis(model):
    rep = REPLICAS[model]
    net = rep.build(**rep.defaults)
    y = net(torch.randint(0, 256, (2, rep.seq)))
    assert y.shape == (2, rep.seq, 256) and torch.isfinite(y).all()
    t = traced(model)
    assert set(t.bases) == {"width", "experts", "granularity"} and set(t.stacks.values()) == {"depth"}
    assert {op.kind for op in t.graph.ops} >= {"route", "grouped"}


def test_the_delta_rule_only_replica_runs_and_traces():
    """`kimi_kda` (K3's delta-rule layers alone, the class-C diagnostic of `docs/findings_log.md`) has no experts and no routing."""
    rep = REPLICAS["kimi_kda"]
    y = rep.build(**rep.defaults)(torch.randint(0, 256, (2, rep.seq)))
    assert y.shape == (2, rep.seq, 256) and torch.isfinite(y).all()
    t = traced("kimi_kda")
    assert set(rep.trace_axes) == {"width", "depth"}
    assert set(t.bases) == {"width"} and set(t.stacks.values()) == {"depth"}
    assert {op.kind for op in t.graph.ops} >= {"grouped", "delta_rule"} and "route" not in {op.kind for op in t.graph.ops}


@pytest.mark.parametrize("model", sorted(REPLICAS))
def test_every_advertised_replica_axis_changes_the_model(model):
    rep = REPLICAS[model]
    baseline = {name: tuple(param.shape) for name, param in rep.build(**rep.defaults).named_parameters()}
    for axis, values in rep.trace_axes.items():
        changed_value = next(value for value in values if value != rep.defaults[axis])
        sizes = {**rep.defaults, axis: changed_value}
        changed = {name: tuple(param.shape) for name, param in rep.build(**sizes).named_parameters()}
        assert changed != baseline, f"{model} axis {axis} does not change its parameter structure"


# every replica under Adam and Muon; HyperP and each model's own published optimizer assignment where it applies (all
# combinations: `python -m experiments.frontier_rules`)
CASES = [(m, o) for m in sorted(REPLICAS) for o in ("adam", "muon")] + [
    ("deepseek_v4", "hyperp"), ("kimi_k3", "hyperp"), ("kimi_k3", "moonlight"), ("deepseek_v41", "deepseek_v41")]


# Under orthogonalised updates the routers' joint rule is not returned (evaluated at it, the residual streams do
# not settle: findings 2026-10-12): each router keeps its per-axis product, named in `joint_optimality_unchecked`, at
# which its input vanishes in training where width and the experts grow together (a degenerate read, reported).
ROUTER_DEGENERATE = {("deepseek_v4", "muon"), ("deepseek_v41", "muon"), ("kimi_k3", "muon"), ("kimi_k3_residual", "muon"),
                     ("deepseek_v4", "hyperp"), ("kimi_k3", "hyperp"), ("kimi_k3", "moonlight"),
                     ("deepseek_v41", "deepseek_v41")}


_ROUTER_RAY = "experts=1, width=1"
_ROUTER_SCALE = "max(experts^(-1/2) granularity^(-1/2), n^(-1/2))"

# The degenerate reads of each case, in issue order: (kind, op, input, ray, read scale). mHC's mixing logits (the
# Sinkhorn's input) vanish with depth in training under every optimizer (findings 2026-10-15), the routers' scores under
# orthogonalised updates (`ROUTER_DEGENERATE`). The engine's issues at HEAD (the `derived` rows of
# tests/golden/propagation_preregistered.json; the HyperP, Moonlight and DeepSeek-V4.1 rows it lacks derived once).
KNOWN_ISSUES = {
    ("deepseek_v4", "adam"): [
        ("sinkhorn", "sinkhorn", "blocks.0.csa.hc.base_res", "depth=1", "L^(-1/2)"),
        ("sinkhorn", "sinkhorn_1", "blocks.0.moe1.hc.base_res", "depth=1", "L^(-1/2)"),
        ("sinkhorn", "sinkhorn_2", "blocks.0.hca.hc.base_res", "depth=1", "L^(-1/2)"),
        ("sinkhorn", "sinkhorn_3", "blocks.0.moe2.hc.base_res", "depth=1", "L^(-1/2)"),
    ],
    ("deepseek_v4", "muon"): [
        ("sinkhorn", "sinkhorn", "blocks.0.csa.hc.base_res", "depth=1", "L^(-1/2)"),
        ("sinkhorn", "sinkhorn_1", "blocks.0.moe1.hc.base_res", "depth=1", "L^(-1/2)"),
        ("act", "sqrt_softplus", "blocks.0.moe1.body.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
        ("sinkhorn", "sinkhorn_2", "blocks.0.hca.hc.base_res", "depth=1", "L^(-1/2)"),
        ("sinkhorn", "sinkhorn_3", "blocks.0.moe2.hc.base_res", "depth=1", "L^(-1/2)"),
        ("act", "sqrt_softplus_1", "blocks.0.moe2.body.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
    ],
    ("deepseek_v41", "adam"): [
        ("sinkhorn", "sinkhorn", "enc.0.attn.hc.base_res", "depth=1", "L^(-1/2)"),
        ("sinkhorn", "sinkhorn_1", "enc.0.moe.hc.base_res", "depth=1", "L^(-1/2)"),
        ("sinkhorn", "sinkhorn_2", "dec.0.attn.hc.base_res", "depth=1", "L^-1"),
        ("sinkhorn", "sinkhorn_3", "dec.0.moe.hc.base_res", "depth=1", "L^-1"),
    ],
    ("deepseek_v41", "muon"): [
        ("sinkhorn", "sinkhorn", "enc.0.attn.hc.base_res", "depth=1", "L^(-1/2)"),
        ("sinkhorn", "sinkhorn_1", "enc.0.moe.hc.base_res", "depth=1", "L^(-1/2)"),
        ("act", "sqrt_softplus", "enc.0.moe.body.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
        ("sinkhorn", "sinkhorn_2", "dec.0.attn.hc.base_res", "depth=1", "L^-1"),
        ("sinkhorn", "sinkhorn_3", "dec.0.moe.hc.base_res", "depth=1", "L^-1"),
        ("act", "sqrt_softplus_1", "dec.0.moe.body.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
    ],
    ("kimi_k3", "muon"): [
        ("act", "sigmoid_2", "blocks.0.layers.0.moe.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
        ("act", "sigmoid_8", "blocks.0.layers.1.moe.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
        ("act", "sigmoid_14", "blocks.0.layers.2.moe.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
        ("act", "sigmoid_19", "blocks.0.layers.3.moe.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
    ],
    ("kimi_k3_residual", "muon"): [
        ("act", "sigmoid_2", "blocks.0.layers.0.moe.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
        ("act", "sigmoid_8", "blocks.0.layers.1.moe.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
        ("act", "sigmoid_14", "blocks.0.layers.2.moe.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
        ("act", "sigmoid_19", "blocks.0.layers.3.moe.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
    ],
    ("deepseek_v4", "hyperp"): [
        ("sinkhorn", "sinkhorn", "blocks.0.csa.hc.base_res", "depth=1", "L^(-1/2)"),
        ("sinkhorn", "sinkhorn_1", "blocks.0.moe1.hc.base_res", "depth=1", "L^(-1/2)"),
        ("act", "sqrt_softplus", "blocks.0.moe1.body.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
        ("sinkhorn", "sinkhorn_2", "blocks.0.hca.hc.base_res", "depth=1", "L^(-1/2)"),
        ("sinkhorn", "sinkhorn_3", "blocks.0.moe2.hc.base_res", "depth=1", "L^(-1/2)"),
        ("act", "sqrt_softplus_1", "blocks.0.moe2.body.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
    ],
    ("kimi_k3", "hyperp"): [
        ("act", "sigmoid_2", "blocks.0.layers.0.moe.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
        ("act", "sigmoid_8", "blocks.0.layers.1.moe.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
        ("act", "sigmoid_14", "blocks.0.layers.2.moe.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
        ("act", "sigmoid_19", "blocks.0.layers.3.moe.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
    ],
    ("kimi_k3", "moonlight"): [
        ("act", "sigmoid_2", "blocks.0.layers.0.moe.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
        ("act", "sigmoid_8", "blocks.0.layers.1.moe.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
        ("act", "sigmoid_14", "blocks.0.layers.2.moe.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
        ("act", "sigmoid_19", "blocks.0.layers.3.moe.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
    ],
    ("deepseek_v41", "deepseek_v41"): [
        ("sinkhorn", "sinkhorn", "enc.0.attn.hc.base_res", "depth=1", "L^(-1/2)"),
        ("sinkhorn", "sinkhorn_1", "enc.0.moe.hc.base_res", "depth=1", "L^(-1/2)"),
        ("act", "sqrt_softplus", "enc.0.moe.body.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
        ("sinkhorn", "sinkhorn_2", "dec.0.attn.hc.base_res", "depth=1", "L^-1"),
        ("sinkhorn", "sinkhorn_3", "dec.0.moe.hc.base_res", "depth=1", "L^-1"),
        ("act", "sqrt_softplus_1", "dec.0.moe.body.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
    ],
}


def _issue(kind, op, tensor, ray, scale):
    return (f"degenerate: {kind} {op} reads its input {tensor} below its own O(1) scale on the ray {ray}: the read "
            f"(trained: init scale or change) {scale} vanishes there")


@pytest.mark.parametrize("model,optimizer", CASES)
def test_replica_issues_are_exactly_the_known_degenerate_reads(model, optimizer):
    d, r = rules(model, optimizer)
    known = KNOWN_ISSUES.get((model, optimizer), [])
    vanishing = sorted((read.op, read.tensor, ray_label(ray)) for read, ray in d.regimes().items()
                       if isinstance(ray, dict))
    assert vanishing == sorted((op, tensor, ray) for _, op, tensor, ray, _ in known)
    assert d.issues == [_issue(*row) for row in known]
    if (model, optimizer) in ROUTER_DEGENERATE:
        routers = {name for name in d.params if ".router." in name}
        kept = {note.split(":")[0] for note in d.joint_optimality_unchecked if "coupled-rule evaluation failed" in note
                and note.endswith("per-axis product kept, joint optimality is not checked")}
        assert kept == {f"mu[{name}]" for name in routers}
    names = {t_name for t_name in (traced(model).engine_name(n) for n, _ in REPLICAS[model].build(
        **REPLICAS[model].defaults).named_parameters())}
    assert set(r) == names


def test_k3_norms_on_vanishing_inputs_carry_the_eps_note():
    """K3's vanishing norm inputs report every dominant-epsilon axis."""
    d, _ = rules("kimi_k3_residual", "adam")
    notes = sorted((i.split()[0], i.split(" along ", 1)[1].split(" (stated ", 1)[0]) for i in d.assumed)
    expected = sorted([
        ("blocks.0.layers.3.mixer.kv_norm.weight", "width"), ("rms_norm", "width"), ("rms_norm_1", "width"),
        ("rms_norm_2", "width"), *((f"normalize{s}", "width") for s in ("", "_1", "_2", "_3", "_4", "_5")),
        *((f"blocks.0.layers.{k}.moe.norm.weight", "granularity") for k in range(4))])
    assert d.issues == [] and notes == expected


def test_expert_eps_carries_the_exposure():
    """Each expert sees k / N of the tokens: Adam's eps for the expert stacks goes as (k / N)^1/2 along experts, the
    shared expert's does not (no special case: the route primitive's sparse values gradient)."""
    _, r = rules("deepseek_v4", "adam")
    assert r["blocks.0.moe1.body.w_down"].eps.get("experts") == F(experts="-1/2").get("experts")
    assert r["blocks.0.moe1.body.shared_down.weight"].eps.get("experts") == 0


def test_muon_gradients_do_not_grow_with_the_experts():
    """The router's grown backward over a routed output sums the active rows only (also for Muon's flat structure):
    the stream's gradient is the same along experts under Adam and Muon."""
    da, _ = rules("deepseek_v4", "adam")
    dm, _ = rules("deepseek_v4", "muon")
    for name, g in da.grad.items():
        assert dm.grad[name].get("experts") == g.get("experts"), name


def test_mhc_mixing_gate_and_out_projections_carry_depth():
    """DeepSeek's mHC has no depth multiplier; the engine moves L^-1 into the branch out-projections and L^-1/2 into
    the Sinkhorn mixing's gate and static bias."""
    _, r = rules("deepseek_v4", "adam")
    assert r["blocks.0.csa.body.out.wo_b.weight"].init_std.get("depth") == -1
    assert r["blocks.0.csa.hc.alpha_res"].init_std.get("depth") == F(depth="-1/2").get("depth")
    assert r["blocks.0.csa.hc.base_res"].lr.get("depth") == F(depth="-1/2").get("depth")


def test_rms_matched_muon_does_not_transfer_across_width_on_its_own():
    """Moonlight / Kimi / DeepSeek's update-RMS matching (gamma sqrt(max(n, m)) NS(M)) pins the update's entries, so
    the engine's maximal-update lr for a hidden matrix goes as n^-1/2 (published: one width-independent lr)."""
    _, r = rules("kimi_k3", "moonlight")
    assert r["blocks.0.layers.0.moe.shared.0.w1.weight"].lr.get("width") == F(width="-1/2").get("width")
    _, r = rules("deepseek_v41", "deepseek_v41")
    assert r["enc.0.attn.body.wq_a.weight"].lr.get("width") == F(width="-1/2").get("width")


def test_attnres_rules_carry_no_depth_factor_in_lr():
    _, r = rules("kimi_k3", "muon")
    assert all(rule.lr is None or rule.lr.get("depth") == 0 for rule in r.values())
    _, r = rules("kimi_k3_residual", "muon")
    assert r["blocks.0.layers.0.mixer.o_proj.weight"].lr.get("depth") == -1


def test_replica_granularity_trades_expert_width_for_count_and_keeps_exposure():
    model = REPLICAS["deepseek_v4"].build(width=64, depth=1, experts=4, granularity=2)
    moe = model.blocks[0].moe1.body
    assert moe.w_gate.shape == (8, 16, 64)
    assert moe.shared_gate.weight.shape == (32, 64)
    assert moe.shared_up.weight.shape == (32, 64)
    assert moe.shared_down.weight.shape == (64, 32)
    assert moe.k == 4
    graph = traced("deepseek_v4").graph
    route_op = next(op for op in graph.ops if op.kind == "route")
    assert route_op.inputs[0].dims[-1].size.get("granularity") == 1
    for name in ("shared_gate.weight", "shared_up.weight", "shared_down.weight"):
        param = graph.params[f"blocks.0.moe1.body.{name}"]
        assert all(dim.size.get("granularity") == 0 for dim in param.out_dims + param.in_dims)


@pytest.mark.parametrize("moe", [deepseek.MoE, kimi.LatentMoE], ids=["DeepSeek-MoE", "Kimi-LatentMoE"])
@pytest.mark.parametrize("granularity", [0, True, 1.5, 3, 64])
def test_replica_moe_rejects_invalid_granularity(moe, granularity):
    with pytest.raises(ValueError, match="granularity"):
        moe(64, 4, granularity=granularity)


def test_rope_scaled_positions_and_inverse_match_reference():
    x = torch.arange(1, 25, dtype=torch.float64).view(1, 6, 2, 2)
    positions = 3 * torch.arange(6, dtype=x.dtype)
    angles = positions[None, :, None]
    expected = torch.stack((x[..., 0] * angles.cos() - x[..., 1] * angles.sin(),
                            x[..., 0] * angles.sin() + x[..., 1] * angles.cos()), dim=-1)
    rotated = torch_ops.rope(x, lead=1, position_scale=3)
    torch.testing.assert_close(rotated, expected, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(torch_ops.rope(rotated, lead=1, inverse=True, position_scale=3), x,
                               rtol=1e-12, atol=1e-12)


def test_deepseek_attention_partial_rope_logits_and_output_match_reference(monkeypatch):
    torch.manual_seed(4)
    attn = deepseek.CompressedAttention(32, ratio=2, topk=None).double()
    x = torch.randn(1, 8, 32, dtype=torch.float64)
    captured = {}
    original_sink = deepseek.sink_softmax

    def capture_sink(logits, sink):
        captured["logits"] = logits
        return original_sink(logits, sink)

    monkeypatch.setattr(deepseek, "sink_softmax", capture_sink)
    handle = attn.out.register_forward_pre_hook(lambda _module, args: captured.setdefault("output", args[0]))
    actual = attn(x)
    handle.remove()

    def reference_rope(z, scale=1, inverse=False):
        positions = scale * torch.arange(z.shape[1], dtype=z.dtype)
        angles = positions.view(1, -1, *([1] * (z.dim() - 3)), 1)
        a, b = z[..., :1], z[..., 1:]
        sign = -1 if inverse else 1
        return torch.cat((a * angles.cos() - sign * b * angles.sin(),
                          sign * a * angles.sin() + b * angles.cos()), dim=-1)

    B, T = x.shape[:2]
    qr = attn.q_norm(attn.wq_a(x))
    q_raw = torch_f.rms_norm(attn.wq_b(qr).view(B, T, attn.heads, deepseek.HEAD_DIM),
                             (deepseek.HEAD_DIM,))
    q = torch.cat((q_raw[..., :-deepseek.ROTARY_DIM], reference_rope(q_raw[..., -deepseek.ROTARY_DIM:])),
                  dim=-1).transpose(1, 2)
    kv_raw = attn.kv_norm(attn.wkv(x))
    kv = torch.cat((kv_raw[..., :-deepseek.ROTARY_DIM], reference_rope(kv_raw[..., -deepseek.ROTARY_DIM:])), dim=-1)
    compressed_raw = attn.c_norm(deepseek.pool(attn.wkv_c(x), attn.wgate_c(x), 2))
    compressed = torch.cat((compressed_raw[..., :-deepseek.ROTARY_DIM],
                            reference_rope(compressed_raw[..., -deepseek.ROTARY_DIM:], scale=2)), dim=-1)
    near = deepseek.keymask(q @ kv[:, None].transpose(-1, -2) * deepseek.HEAD_DIM ** -0.5,
                            "window", count=deepseek.WINDOW)
    far = deepseek.keymask(q @ compressed[:, None].transpose(-1, -2) * deepseek.HEAD_DIM ** -0.5,
                           "blocks", block=2)
    logits = torch.cat((near, far), dim=-1)
    probs = original_sink(logits, attn.sink)
    mixed = (probs @ torch.cat((kv, compressed), dim=1)[:, None]).transpose(1, 2)
    expected_output = torch.cat((mixed[..., :-deepseek.ROTARY_DIM],
                                 reference_rope(mixed[..., -deepseek.ROTARY_DIM:], inverse=True)), dim=-1)
    torch.testing.assert_close(captured["logits"], logits)
    torch.testing.assert_close(captured["output"], expected_output.reshape(B, T, -1))
    torch.testing.assert_close(actual, attn.out(expected_output.reshape(B, T, -1)))


def test_deepseek_attention_traces_partial_rope_on_every_kv_path_and_output():
    graph = traced("deepseek_v4").graph
    consumers = {}
    for index, op in enumerate(graph.ops):
        for value in op.inputs:
            consumers.setdefault(id(value), []).append(index)

    def descendants(tensor):
        found, pending = set(), [id(tensor)]
        while pending:
            for index in consumers.get(pending.pop(), ()):
                if index not in found:
                    found.add(index)
                    pending.append(id(graph.ops[index].output))
        return found

    for prefix, ratio in (("blocks.0.csa.body", 4), ("blocks.0.hca.body", 16)):
        q_projection_index = next(i for i, op in enumerate(graph.ops) if op.param is not None
                                  and op.param.name == f"{prefix}.wq_b.weight")
        k_projection_index = next(i for i, op in enumerate(graph.ops) if op.param is not None
                                  and op.param.name == f"{prefix}.wkv.weight")
        compressed_projection_index = next(i for i, op in enumerate(graph.ops) if op.param is not None
                                           and op.param.name == f"{prefix}.wkv_c.weight")
        q_projection, k_projection = graph.ops[q_projection_index], graph.ops[k_projection_index]
        q_rope_index = next(i for i in sorted(descendants(q_projection.output))
                            if graph.ops[i].kind == "rope" and not graph.ops[i].attrs.get("inverse"))
        k_rope_index = next(i for i in sorted(descendants(k_projection.output))
                            if graph.ops[i].kind == "rope" and not graph.ops[i].attrs.get("inverse"))
        compressed_rope_index = next(i for i in sorted(descendants(graph.ops[compressed_projection_index].output))
                                     if graph.ops[i].kind == "rope" and not graph.ops[i].attrs.get("inverse"))
        assert q_projection_index < q_rope_index < k_projection_index < k_rope_index
        q_rope, k_rope = graph.ops[q_rope_index], graph.ops[k_rope_index]
        rotary_dim = f"f{deepseek.ROTARY_DIM}"
        assert q_rope.output.dims[-1].name == rotary_dim
        assert k_rope.output.dims[-1].name == rotary_dim
        assert graph.ops[compressed_rope_index].output.dims[-1].name == rotary_dim
        assert graph.ops[compressed_rope_index].attrs["position_scale"] == ratio
        attend = next(graph.ops[i] for i in sorted(descendants(q_rope.output) & descendants(k_rope.output))
                      if graph.ops[i].kind == "attend")
        inverse = next(graph.ops[i] for i in sorted(descendants(attend.output))
                       if graph.ops[i].kind == "rope" and graph.ops[i].attrs.get("inverse"))
        assert inverse.output.dims[-1].name == rotary_dim
        output_index = next(i for i, op in enumerate(graph.ops) if op.param is not None
                            and op.param.name == f"{prefix}.out.wo_b.weight")
        assert output_index in descendants(inverse.output)

    v41 = traced("deepseek_v41").graph
    v41_consumers = {}
    for index, op in enumerate(v41.ops):
        for value in op.inputs:
            v41_consumers.setdefault(id(value), []).append(index)

    def v41_descendants(tensor):
        found, pending = set(), [id(tensor)]
        while pending:
            for index in v41_consumers.get(pending.pop(), ()):
                if index not in found:
                    found.add(index)
                    pending.append(id(v41.ops[index].output))
        return found

    projection = next(op for op in v41.ops if op.param is not None and op.param.name == "wkv_global.weight")
    global_rope = next(v41.ops[i] for i in v41_descendants(projection.output)
                       if v41.ops[i].kind == "rope" and not v41.ops[i].attrs.get("inverse"))
    assert global_rope.output.dims[-1].name == f"f{deepseek.ROTARY_DIM}"
    decoder_projection = next(op for op in v41.ops if op.param is not None
                              and op.param.name == "dec.0.attn.body.out.wo_b.weight")
    assert v41.ops.index(global_rope) < v41.ops.index(decoder_projection)


@pytest.mark.parametrize("model, prefix", [("deepseek_v4", "blocks.0.csa.hc"), ("deepseek_v41", "enc.0.attn.hc")])
def test_mhc_replicas_first_block_read_and_mixing_gates_are_null_by_copy_symmetry(model, prefix):
    """The replicas' first mHC reads n identical copies of the embedding: its read gate (alpha_pre, base_pre) and mixing gate
    (alpha_res, base_res) are invisible to the loss (`onset.first_block_null`); the shared projection `fn` is not (it also
    makes the write gate), and no other block's gates are. The class-A rows of `docs/findings_log.md`."""
    from tensor_engine.onset import first_block_null
    null = first_block_null(traced(model).graph)
    assert null == {f"{prefix}.{name}" for name in ("alpha_pre", "base_pre", "alpha_res", "base_res")}
