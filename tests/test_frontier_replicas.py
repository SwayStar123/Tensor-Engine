"""The frontier replicas (DeepSeek-V4, DeepSeek-V4.1-Flash, Kimi K3; `experiments/models/`) trace through the frontend
along width, depth and experts and derive with no issues under every optimizer, and the rules the findings quote
(docs/findings.md, 2026-10-03 "Frontier architectures") hold.

"""
import copy
import functools
from fractions import Fraction

import pytest
import torch
import torch.nn.functional as torch_f
import torch.nn as nn

from tensor_engine import ADAM, Exposure, Graph, Mono, TrainingScale, derive_for, export_rules
from tensor_engine.exponents import ray_label
from tensor_engine import torch_ops
from tensor_engine.frontend import trace
from tensor_engine.geometry import PRESETS
from tensor_engine.parameterize import parameterize
from tensor_engine.primitives import of
from tensor_engine.roles import parameter_roles
from tensor_engine.sde import schedule
from tensor_engine.model_zoo.torch_models import GPT, Llama

from experiments.frontier_rules import OPTIMIZERS, cases
from experiments.models.frontier import REPLICAS, synthetic_v4_hash_table
from experiments.models import deepseek, kimi
from tests.references import KIMI_K2_MLA_QK_CLIP

F = Mono.of


class _RoleReplica(nn.Module):
    """A small pre-norm Llama-style SwiGLU path whose labels can all be changed."""

    def __init__(self, width, labels=("tokens", "norm", "gate", "up", "down", "head"), gated=True):
        super().__init__()
        self.labels, self.gated = labels, gated
        self.parts = nn.ModuleDict(dict(zip(labels, (
            nn.Embedding(32, width), nn.RMSNorm(width), nn.Linear(width, width, bias=False),
            nn.Linear(width, width, bias=False), nn.Linear(width, width, bias=False),
            nn.Linear(width, 32, bias=False)))))

    def forward(self, idx):
        tokens, norm, gate, up, down, head = (self.parts[label] for label in self.labels)
        x = tokens(idx)
        h = norm(x)
        branch = torch_f.silu(gate(h)) * up(h) if self.gated else torch_f.silu(gate(h)) + up(h)
        return head(x + down(branch))


def _role_replica(labels=("tokens", "norm", "gate", "up", "down", "head"), gated=True):
    traced_model = trace(lambda width: _RoleReplica(width, labels, gated),
                         lambda model: (torch.randint(0, 32, (2, 4)),), None, {"idx": "BT"},
                         axes={"width": (16, 32)})
    return traced_model, parameter_roles(traced_model.graph)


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


def test_dense_llama_rules_have_unit_data_exposure():
    traced_llama = trace(Llama, lambda model: (torch.randint(0, 64, (2, 32)),), (32, 64), {"idx": "BT"})
    rendered = parameterize(derive_for(traced_llama.graph, ADAM), ADAM)
    for name, rule in rendered.items():
        assert rule.exposure == Exposure(), name


def test_deepseek_v41_rules_export_the_exposure_the_clocks_use():
    derivation = rules("deepseek_v41", "adam")[0]
    training = TrainingScale(axis_ranges=(("batch", 1, 1), ("tokens", 1, 1), ("experts", 1, 4)),
                             mean_noise_ratio=0.5)
    plain = parameterize(derivation, ADAM)
    rendered = parameterize(derivation, ADAM, training=training)
    routed = Exposure(Mono.of(experts=-1), Fraction(1, 2))
    routed_names = {f"{block}.0.moe.body.{leaf}" for block in ("enc", "dec")
                    for leaf in ("router.weight", "w_gate", "w_up", "w_down")}
    assert routed_names == {name for name, rule in rendered.items() if rule.exposure != Exposure()}
    for name, rule in rendered.items():
        assert rule.exposure == (routed if name in routed_names else Exposure()), name
        unit = schedule(ADAM.rule_data_for(derivation.params[name].param, derivation.params[name].geometry),
                        training, exposure=Exposure())
        assert rule.eps - plain[name].eps == unit.eps + (Mono.of(experts="1/2") if name in routed_names else Mono()), name
        assert rule.lr - plain[name].lr == unit.lr, name  # Adam lr ~ sqrt(B/D) is degree 0 under B,D -> B+e, D+e


def test_deepseek_v41_topk_changes_the_exported_exposure_constant():
    def build(width, depth, experts, granularity):
        model = deepseek.DeepSeekV41(width, depth, experts, granularity)
        for module in model.modules():
            if isinstance(module, deepseek.MoE):
                module.k = granularity
        return model

    replica = REPLICAS["deepseek_v41"]
    top_one = trace(build, lambda model: (torch.randint(0, 256, (2, replica.seq)),), None, {"idx": "BT"},
                    axes=replica.trace_axes)
    derivation = derive_for(top_one.graph, ADAM)
    rendered = parameterize(derivation, ADAM)
    data = export_rules(derivation, rendered, optimizer=ADAM, base_sizes=top_one.bases)
    name = "enc.0.moe.body.w_gate"
    assert rendered[name].exposure == Exposure(Mono.of(experts=-1), Fraction(1, 4))
    assert data["parameters"][name]["exposure"] == {
        "scale": {"kind": "mono", "exponents": {"experts": "-1"}},
        "constant": {"numerator": 1, "denominator": 4},
    }
    assert rules("deepseek_v41", "adam")[1][name].exposure.constant == Fraction(1, 2)


@pytest.mark.parametrize("model", sorted(set(REPLICAS) - {"kimi_kda"}))
def test_moe_replica_runs_and_traces_along_each_axis(model):
    rep = REPLICAS[model]
    net = rep.build(**rep.defaults)
    y = net(torch.randint(0, 256, (2, rep.seq)))
    assert y.shape == (2, rep.seq, 256) and torch.isfinite(y).all()
    t = traced(model)
    stack_axes = set(rep.trace_axes) - {"width", "experts", "granularity"}
    assert set(t.bases) == {"width", "experts", "granularity"} | stack_axes and set(t.stacks.values()) == stack_axes
    assert {op.kind for op in t.graph.ops} >= {"route", "grouped"}


def test_deepseek_v4_hash_boundary_and_score_routing_state():
    model = REPLICAS["deepseek_v4"].build(width=64, suffix_depth=4, experts=4, granularity=1)
    selections = [model.hash_block_a.moe1.body.configuration, model.hash_block_a.moe2.body.configuration,
                  model.hash_block_b.moe1.body.configuration, model.hash_block_b.moe2.body.configuration,
                  *(moe.body.configuration for block in model.blocks for moe in (block.moe1, block.moe2))]
    assert all(type(configuration) is deepseek.HashRouting for configuration in selections[:3])
    assert all(type(configuration) is deepseek.AuxFreeBias for configuration in selections[3:])
    table = selections[0].table
    assert all(torch.equal(configuration.table, table) for configuration in selections[:3])
    routes = [op for op in traced("deepseek_v4").graph.ops if op.kind == "route"]
    assert [op.attrs["selection"] for op in routes] == ["hash", "hash", "hash", "aux_free", "aux_free", "aux_free"]
    assert all(op.attrs["buffer"].endswith("configuration.table") for op in routes[:3])


def test_deepseek_v4_declared_suffix_depth_scales_only_the_suffix():
    shallow = REPLICAS["deepseek_v4"].build(width=64, suffix_depth=1, experts=4, granularity=1)
    deep = REPLICAS["deepseek_v4"].build(width=64, suffix_depth=4, experts=4, granularity=1)
    assert len(deep.blocks) == 4 * len(shallow.blocks)
    assert all(isinstance(block, deepseek.V4Block) for block in (*shallow.blocks, *deep.blocks))
    assert type(shallow.hash_block_a.moe1.body.configuration) is deepseek.HashRouting
    assert type(deep.hash_block_b.moe2.body.configuration) is deepseek.AuxFreeBias


@pytest.mark.parametrize("experts, granularity", [(4, 1), (8, 2)])
def test_synthetic_v4_hash_table_is_balanced(experts, granularity):
    table = synthetic_v4_hash_table(experts, granularity)
    count, top = experts * granularity, 2 * granularity
    assert table.shape == (256, top)
    assert torch.all((0 <= table) & (table < count))
    assert all(row.unique().numel() == top for row in table)
    expected = torch.full((count,), table.numel() // count)
    assert torch.equal(torch.bincount(table.flatten(), minlength=count), expected)


def test_the_delta_rule_only_replica_runs_and_traces():
    """`kimi_kda` (K3's delta-rule layers alone, the class-C diagnostic of `docs/findings_log.md`) has no experts and no routing."""
    rep = REPLICAS["kimi_kda"]
    y = rep.build(**rep.defaults)(torch.randint(0, 256, (2, rep.seq)))
    assert y.shape == (2, rep.seq, 256) and torch.isfinite(y).all()
    t = traced("kimi_kda")
    assert set(rep.trace_axes) == {"width", "depth"}
    assert set(t.bases) == {"width", "depth"} and set(t.stacks.values()) == {"depth"}
    assert {op.kind for op in t.graph.ops} >= {"grouped", "delta_rule"} and "route" not in {op.kind for op in t.graph.ops}


def test_kimi_k2_mla_qk_clip_follows_the_decoupled_split():
    """The shipped optimizer clips a full MLA logit through its additive NoPE/RoPE structure."""
    from tensor_engine.frontend import _build_check_graph
    from tensor_engine.score_clip import ScoreClip, clip_plan
    from tensor_engine.torch_optim import EngineOptimizer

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
    optimizer = EngineOptimizer([{"params": list(model.parameters()), "lr": 0.0, "direction": "sgd"}],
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
CASES = cases()


# Under orthogonalised updates the routers' joint rule is not returned (evaluated at it, the residual streams do
# not settle: findings 2026-10-12): each router keeps its per-axis product, named in `joint_optimality_unchecked`, at
# which its input vanishes in training where width and the experts grow together (a degenerate read, reported).
ROUTER_DEGENERATE = {("deepseek_v4", "muon"), ("deepseek_v41", "muon"), ("kimi_k3", "muon"), ("kimi_k3_residual", "muon"),
                     ("deepseek_v4", "hyperp"), ("kimi_k3", "hyperp"), ("kimi_k3", "moonlight"),
                     ("deepseek_v41", "deepseek_v41")}


_ROUTER_RAY = "experts=1, width=1"
_ROUTER_SCALE = "max(experts^(-1/2) granularity^(-1/2), n^(-1/2))"

# The degenerate reads of each case, in issue order: (kind, op, input, ray, read scale): the routers' scores under
# orthogonalised updates (`ROUTER_DEGENERATE`). mHC's Sinkhorn reads are unknown, not vanishing (findings 2026-10-16).
KNOWN_ISSUES = {
    ("deepseek_v4", "muon"): [
        ("act", "sqrt_softplus", "blocks.0.moe1.body.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
        ("act", "sqrt_softplus_1", "blocks.0.moe2.body.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
    ],
    ("deepseek_v41", "muon"): [
        ("act", "sqrt_softplus", "enc.0.moe.body.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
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
        ("act", "sqrt_softplus", "blocks.0.moe1.body.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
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
        ("act", "sqrt_softplus", "enc.0.moe.body.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
        ("act", "sqrt_softplus_1", "dec.0.moe.body.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
    ],
}


_V4_SINKHORN = [("sinkhorn", "blocks.0.csa.hc.base_res"), ("sinkhorn_1", "blocks.0.moe1.hc.base_res"),
                ("sinkhorn_2", "blocks.0.hca.hc.base_res"), ("sinkhorn_3", "blocks.0.moe2.hc.base_res")]
_V41_SINKHORN = [("sinkhorn", "enc.0.attn.hc.base_res"), ("sinkhorn_1", "enc.0.moe.hc.base_res"),
                 ("sinkhorn_2", "dec.0.attn.hc.base_res"), ("sinkhorn_3", "dec.0.moe.hc.base_res")]
# mHC's Sinkhorn reads (op, parameter) per model; the models without mHC have none.
SINKHORN_READS = {"deepseek_v4": _V4_SINKHORN, "deepseek_v41": _V41_SINKHORN}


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


def test_rms_matched_muon_does_not_transfer_across_width_on_its_own():
    """Moonlight / Kimi / DeepSeek's update-RMS matching (gamma sqrt(max(n, m)) NS(M)) pins the update's entries, so
    the engine's maximal-update lr for a hidden matrix goes as n^-1/2 (published: one width-independent lr)."""
    _, r = rules("kimi_k3", "moonlight")
    assert r["blocks.0.layers.0.moe.shared.0.w1.weight"].lr.get("width") == F(width="-1/2").get("width")


def test_attnres_rules_carry_no_depth_factor_in_lr():
    _, r = rules("kimi_k3", "muon")
    assert all(rule.lr is None or rule.lr.get("depth") == 0 for rule in r.values())
    _, r = rules("kimi_k3_residual", "muon")
    assert r["blocks.0.layers.0.mixer.o_proj.weight"].lr.get("depth") == -1


def test_replica_granularity_trades_expert_width_for_count_and_keeps_exposure():
    model = REPLICAS["deepseek_v4"].build(width=64, suffix_depth=1, experts=4, granularity=2)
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
    q_raw = torch_f.rms_norm(attn.wq_b(qr).view(B, T, attn.heads, attn.dims.head_dim),
                             (attn.dims.head_dim,))
    q = torch.cat((q_raw[..., :-attn.dims.rotary_dim], reference_rope(q_raw[..., -attn.dims.rotary_dim:])),
                  dim=-1).transpose(1, 2)
    kv_raw = attn.kv_norm(attn.wkv(x))
    kv = torch.cat((kv_raw[..., :-attn.dims.rotary_dim], reference_rope(kv_raw[..., -attn.dims.rotary_dim:])), dim=-1)
    compressed_raw = attn.c_norm(deepseek.pool(attn.wkv_c(x), attn.wgate_c(x), 2))
    compressed = torch.cat((compressed_raw[..., :-attn.dims.rotary_dim],
                            reference_rope(compressed_raw[..., -attn.dims.rotary_dim:], scale=2)), dim=-1)
    near = deepseek.keymask(q @ kv[:, None].transpose(-1, -2) * attn.dims.head_dim ** -0.5,
                            "window", count=attn.dims.window)
    far = deepseek.keymask(q @ compressed[:, None].transpose(-1, -2) * attn.dims.head_dim ** -0.5,
                           "blocks", block=2)
    logits = torch.cat((near, far), dim=-1)
    probs = original_sink(logits, attn.sink)
    mixed = (probs @ torch.cat((kv, compressed), dim=1)[:, None]).transpose(1, 2)
    expected_output = torch.cat((mixed[..., :-attn.dims.rotary_dim],
                                 reference_rope(mixed[..., -attn.dims.rotary_dim:], inverse=True)), dim=-1)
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
        rotary_dim = f"f{deepseek.Dims().rotary_dim}"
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
    assert global_rope.output.dims[-1].name == f"f{deepseek.Dims().rotary_dim}"
    decoder_projection = next(op for op in v41.ops if op.param is not None
                              and op.param.name == "dec.0.attn.body.out.wo_b.weight")
    assert v41.ops.index(global_rope) < v41.ops.index(decoder_projection)


@pytest.mark.parametrize("model, prefix", [("deepseek_v4", "hash_block_a.csa.hc"), ("deepseek_v41", "enc.0.attn.hc")])
def test_mhc_replicas_first_block_read_and_mixing_gates_are_null_by_copy_symmetry(model, prefix):
    """The replicas' first mHC reads identical embedding copies, so its read gate is invisible to the loss. Its
    positive-epsilon mixing lacks the exact fixed sum that would make the mixing gate invisible."""
    from tensor_engine.onset import first_block_null
    null = first_block_null(traced(model).graph)
    assert null == {f"{prefix}.{name}" for name in ("alpha_pre", "base_pre")}


@pytest.mark.parametrize("model,optimizer", CASES)
def test_sinkhorn_reads_are_unknown_not_vanishing_or_nondegenerate(model, optimizer):
    d, _ = rules(model, optimizer)
    sinkhorn = sorted((read.op, read.tensor, verdict) for read, verdict in d.regimes().items() if read.kind == "sinkhorn")
    assert sinkhorn == sorted((op, tensor, "unknown") for op, tensor in SINKHORN_READS.get(model, []))


STREAM = "stream:ancestors:-;outputs:1:write:"


def _llama():
    return trace(lambda width: Llama(width, block_size=8),
                 lambda model: (torch.randint(0, 64, (2, 8)),), None, {"idx": "BT"},
                 axes={"width": (32, 64)})


def _key(*, side, fan_in, fan_out, tail, paths=("",)):
    return ("position:hidden", f"side:{side}", f"fan_in:{fan_in}", f"fan_out:{fan_out}", "vector:false",
            "group:const", *(f"{STREAM}{tail}:{path}" for path in paths))


def test_llama_and_v41_corresponding_parameter_groups_have_the_same_structural_roles():
    llama = _llama()
    llama_roles = parameter_roles(llama.graph)
    v41_roles = parameter_roles(traced("deepseek_v41").graph)
    block = "blocks.0."
    assert llama_roles[block + "wq.weight"].role_key == _key(
        side="in", fan_in="s^1", fan_out="s^1", tail="attend[0]", paths=("contract[0]/attend[0]",))
    assert llama_roles[block + "wk.weight"].role_key == _key(
        side="in", fan_in="s^1", fan_out="const", tail="attend[0]", paths=("contract[1]/attend[0]",))
    assert llama_roles[block + "wv.weight"].role_key == _key(
        side="in", fan_in="s^1", fan_out="const", tail="attend[0]", paths=("attend[1]",))
    assert llama_roles[block + "wo.weight"].role_key == _key(side="out", fan_in="s^1", fan_out="s^1", tail="attend[0]")
    assert llama_roles[block + "w1.weight"].role_key == _key(
        side="in", fan_in="s^1", fan_out="s^1", tail="mul[0]", paths=("act[0]=silu/mul[0]",))
    assert llama_roles[block + "w3.weight"].role_key == _key(
        side="in", fan_in="s^1", fan_out="s^1", tail="mul[0]", paths=("mul[1]",))
    assert llama_roles[block + "w2.weight"].role_key == _key(side="out", fan_in="s^1", fan_out="s^1", tail="mul[0]")
    assert llama_roles["tok.weight"].role_key == (
        "position:input", "side:out", "fan_in:const", "fan_out:s^1", "vector:false", "group:const",
        "input:one_hot", "starts:ancestors:-;outputs:1")
    assert llama_roles["out.weight"].role_key == (
        "position:output", "side:in", "fan_in:s^1", "fan_out:const", "vector:false", "group:const", "output:")

    moe = "enc.0.moe.body."
    attn = "enc.0.attn.body."
    pairs = (
        ("tok.weight", "embed.weight"),
        (block + "w1.weight", moe + "shared_gate.weight"),
        (block + "w3.weight", moe + "shared_up.weight"),
        (block + "w2.weight", moe + "shared_down.weight"),
        (block + "wo.weight", attn + "out.wo_b.weight"),
        ("out.weight", "head.weight"),
    )
    for llama_name, v41_name in pairs:
        assert llama_roles[llama_name].role_key == v41_roles[v41_name].role_key, (llama_name, v41_name)
    # the factorised MLA groups correspond structurally but not by key: exact path sets
    assert v41_roles[attn + "out.wo_a"].role_key[6:] == v41_roles[attn + "out.wo_b.weight"].role_key[6:]
    assert v41_roles[attn + "out.wo_a"].role_key[:6] != v41_roles[attn + "out.wo_b.weight"].role_key[:6]
    assert v41_roles[attn + "wq_b.weight"].role_key[6:] == tuple(
        f"{STREAM}attend[0]:{path}" for path in ("contract[0]/attend[0]", "contract[0]/keymask[0]/attend[0]"))
    assert v41_roles[attn + "wkv.weight"].role_key[6:] == tuple(
        f"{STREAM}attend[0]:{path}" for path in ("attend[1]", "contract[1]/attend[0]"))


def test_non_corresponding_parameter_groups_have_different_roles():
    llama = parameter_roles(_llama().graph)
    v41 = parameter_roles(traced("deepseek_v41").graph)
    block, attn, moe = "blocks.0.", "enc.0.attn.body.", "enc.0.moe.body."
    for roles, names in ((llama, [block + n + ".weight" for n in ("wq", "wk", "wv", "wo", "w1", "w2", "w3")]),
                         (v41, [attn + "wq_b.weight", attn + "wkv.weight", attn + "out.wo_b.weight",
                                moe + "shared_gate.weight", moe + "shared_up.weight",
                                moe + "shared_down.weight"])):
        keys = [roles[name].role_key for name in names]
        assert len(set(keys)) == len(keys)
    assert llama[block + "wo.weight"].role_key != v41[moe + "shared_down.weight"].role_key
    assert llama[block + "w2.weight"].role_key != v41[attn + "out.wo_b.weight"].role_key
    assert llama["tok.weight"].role_key != llama["out.weight"].role_key


def test_gpt_token_and_position_embeddings_and_attention_output_have_different_roles():
    gpt = trace(lambda width: GPT(width, n_layer=1, block_size=8),
                lambda model: (torch.randint(0, 64, (2, 8)),), None, {"idx": "BT"}, axes={"width": (32, 64)})
    roles = parameter_roles(gpt.graph)
    assert roles["wte.weight"].role_key[6:] == ("input:one_hot", "starts:ancestors:-;outputs:1")
    assert roles["wpe.weight"].role_key[6:] == ("input:position_index", "starts:ancestors:-;outputs:1")
    assert roles["h.0.c_proj.weight"].role_key[6:] == (f"{STREAM}attend[0]:",)
    assert roles["h.0.c_out.weight"].role_key[6:] == (f"{STREAM}act[0]=gelu:",)
    assert roles["h.0.c_proj.weight"].role_key[:6] == roles["h.0.c_out.weight"].role_key[:6]


def test_gates_are_transitive_along_the_path_to_the_stream_and_respect_frozen_factors():
    llama = _llama()
    roles = parameter_roles(llama.graph)
    block = "blocks.0."
    assert roles[block + "w3.weight"].gates == (block + "w1.weight",)
    assert roles[block + "wv.weight"].gates == (block + "wk.weight", block + "wq.weight")
    assert roles[block + "wo.weight"].gates == ()
    v41 = parameter_roles(traced("deepseek_v41").graph)
    base_post = "enc.0.moe.hc.base_post"
    assert v41["enc.0.moe.body.shared_up.weight"].gates == ("enc.0.moe.body.shared_gate.weight", base_post)
    assert v41["enc.0.moe.body.shared_down.weight"].gates == (base_post,)
    assert v41["enc.0.moe.body.w_down"].gates == ("enc.0.moe.body.router.weight", base_post)
    assert v41["enc.0.attn.body.out.wo_a"].gates == v41["enc.0.attn.body.out.wo_b.weight"].gates == (
        "enc.0.attn.hc.base_post",)
    assert "enc.0.attn.hc.base_post" in v41["enc.0.attn.body.wq_a.weight"].gates

    fixed_attention = copy.deepcopy(llama.graph)
    attend = next(op for op in fixed_attention.ops if op.kind == "attend")
    probabilities = fixed_attention.input("fixed_attention", attend.inputs[0].dims, encoding="dense")
    attend.inputs = (probabilities, attend.inputs[1])
    assert parameter_roles(fixed_attention)[block + "wv.weight"].gates == ()
    frozen_value = copy.deepcopy(llama.graph)
    frozen_value.freeze(block + "wv.weight")
    assert parameter_roles(frozen_value)[block + "wv.weight"].gates == (block + "wk.weight", block + "wq.weight")
    llama.graph.freeze(block + "wq.weight")
    assert parameter_roles(llama.graph)[block + "wv.weight"].gates == (block + "wk.weight",)
    llama.graph.freeze(block + "wk.weight")
    assert parameter_roles(llama.graph)[block + "wv.weight"].gates == ()


def test_structural_roles_ignore_module_names_axis_spelling_and_output_order_and_gate_mutation_changes_the_marker():
    original_trace, original = _role_replica()
    renamed_trace, renamed = _role_replica(("a", "b", "c", "d", "e", "f"))
    original_names = tuple(original_trace.graph.params)
    renamed_names = tuple(renamed_trace.graph.params)
    assert all(left != right for left, right in zip(original_names, renamed_names))
    rename = dict(zip(original_names, renamed_names))
    for left, right in zip(original_names, renamed_names):
        assert original[left].role_key == renamed[right].role_key
        assert tuple(rename[name] for name in original[left].gates) == renamed[right].gates

    _, additive = _role_replica(gated=False)
    up = "parts.up.weight"
    assert original[up].gates == ("parts.gate.weight",)
    assert additive[up].gates == ()
    assert original["parts.down.weight"].role_key != additive["parts.down.weight"].role_key

    spelled = trace(lambda size: _RoleReplica(size), lambda model: (torch.randint(0, 32, (2, 4)),), None,
                    {"idx": "BT"}, axes={"size": (16, 32)})
    for name, role in parameter_roles(spelled.graph).items():
        assert role.role_key == original[name].role_key


def test_frontier_role_mutations_ignore_llama_parameter_names_and_remove_a_v41_gate():
    llama = _llama()
    renamed = copy.deepcopy(llama.graph)
    mapping = {name: f"p{index}" for index, name in enumerate(renamed.params)}
    renamed.params = {mapping[name]: param for name, param in renamed.params.items()}
    for old, param in zip(mapping, renamed.params.values()):
        param.name = mapping[old]
    before, after = parameter_roles(llama.graph), parameter_roles(renamed)
    for old, new in mapping.items():
        assert before[old].role_key == after[new].role_key
        assert {mapping[name] for name in before[old].gates} == set(after[new].gates)

    v41 = copy.deepcopy(traced("deepseek_v41").graph)
    target = "enc.0.moe.body.shared_up.weight"
    assert parameter_roles(v41)[target].gates[0] == "enc.0.moe.body.shared_gate.weight"
    gate = next(op for op in v41.ops if op.kind == "mul" and op.inputs[1].producer is not None
                and op.inputs[1].producer.param is not None
                and op.inputs[1].producer.param.name == target)
    gate.kind = "add"        # `of(op)` reads the kind on every call; nothing caches on the op
    assert "enc.0.moe.body.shared_gate.weight" not in parameter_roles(v41)[target].gates


def _stream_role_graph(*, prefix=False, last_act="relu"):
    graph = Graph()
    width = graph.dim("hidden", width=1)
    if prefix:
        unrelated = graph.input("unrelated_input", width, encoding="dense")
        unrelated = graph.stream(unrelated, "unrelated_stream", Mono.of(depth=1))
        unrelated_branch = graph.linear(unrelated, width, "unrelated_parameter")
        graph.residual(unrelated, unrelated_branch, "unrelated_write")
    x = graph.input("input", width, encoding="dense")
    stream = graph.stream(x, "stream", Mono.of(depth=1))
    branch = graph.linear(stream, width, "target")
    for index, fn in enumerate(("relu", "silu", "relu", last_act)):
        branch = graph.act(branch, fn, name=f"act_{index}")
    output = graph.residual(stream, branch, "write")
    graph.return_inputs = [output]
    return graph


def test_structural_role_paths_have_no_depth_cutoff_and_unrelated_writes_do_not_renumber():
    baseline = parameter_roles(_stream_role_graph())["target"].role_key
    assert baseline == parameter_roles(_stream_role_graph(prefix=True))["target"].role_key
    changed_fourth_step = parameter_roles(_stream_role_graph(last_act="silu"))["target"].role_key
    assert changed_fourth_step != baseline
    assert any(path.endswith("act[0]=relu/act[0]=silu/act[0]=relu/act[0]=relu")
               for path in baseline[6:])


def test_structural_role_cycle_is_an_explicit_error():
    graph = Graph()
    width = graph.dim("hidden", width=1)
    x = graph.input("input", width, encoding="dense")
    value = graph.linear(x, width, "target")
    product = graph.mul(value, value, "product")
    activated = graph.act(product, "relu", "activated")
    product.producer.inputs = (value, activated)
    graph.return_inputs = []
    with pytest.raises(ValueError, match="structural role cycle.*product"):
        parameter_roles(graph)


def test_v41_block_groups_are_equal_by_design_or_distinct():
    roles = parameter_roles(traced("deepseek_v41").graph)
    classes = {}
    for name, role in roles.items():
        if name.startswith("enc.0."):
            classes.setdefault(role.role_key, []).append(name.removeprefix("enc.0."))
    expected = [
        ["attn.hc.fn.weight"], ["moe.hc.fn.weight"],
        ["attn.hc.alpha_pre", "attn.hc.base_pre"], ["moe.hc.alpha_pre", "moe.hc.base_pre"],
        ["attn.hc.alpha_post", "attn.hc.base_post", "moe.hc.alpha_post", "moe.hc.base_post"],
        ["attn.hc.alpha_res", "attn.hc.base_res", "moe.hc.alpha_res", "moe.hc.base_res"],
        ["attn.norm.weight"], ["moe.norm.weight"],
        *([f"attn.body.{name}"] for name in (
            "wq_a.weight", "q_norm.weight", "wq_b.weight", "wkv.weight", "kv_norm.weight", "wkv_c.weight",
            "wgate_c.weight", "c_norm.weight", "indexer.wq.weight", "indexer.wk.weight", "indexer.weights.weight",
            "sink", "out.wo_a", "out.wo_b.weight")),
        *([f"moe.body.{name}"] for name in (
            "router.weight", "w_gate", "w_up", "w_down", "shared_gate.weight", "shared_up.weight",
            "shared_down.weight")),
    ]
    assert sorted(sorted(group) for group in classes.values()) == sorted(sorted(group) for group in expected)


class _LayerScale(nn.Module):
    """``x + g * b(silu(a(norm(x))))`` with a per-feature trainable (or frozen) scale g."""

    def __init__(self, width, scaled=True, trainable=True):
        super().__init__()
        self.tokens, self.norm = nn.Embedding(32, width), nn.RMSNorm(width)
        self.a, self.b = nn.Linear(width, width, bias=False), nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, 32, bias=False)
        self.scaled = scaled
        self.g = nn.Parameter(torch.ones(width), requires_grad=trainable)

    def forward(self, idx):
        x = self.tokens(idx)
        branch = self.b(torch_f.silu(self.a(self.norm(x))))
        return self.head(x + (branch * self.g if self.scaled else branch))


def _layer_scale_roles(**kwargs):
    model = trace(lambda width: _LayerScale(width, **kwargs), lambda m: (torch.randint(0, 32, (2, 4)),), None,
                  {"idx": "BT"}, axes={"width": (16, 32)})
    return parameter_roles(model.graph)


def test_a_trainable_scale_on_the_branch_is_a_gate_of_the_groups_behind_it():
    scaled = _layer_scale_roles()
    assert scaled["b.weight"].gates == ("g",)
    assert scaled["a.weight"].gates == ("g",)
    assert scaled["g"].gates == ()
    assert _layer_scale_roles(scaled=False)["b.weight"].gates == ()
    assert _layer_scale_roles(trainable=False)["b.weight"].gates == ()


def test_stream_axes_are_told_from_other_axes_but_other_axes_are_not_told_apart():
    def roles(other):
        graph = Graph()
        width = graph.dim("hidden", width=1)
        slots = graph.dim("slots", **{other: 1})
        stream = graph.stream(graph.input("x", width, encoding="dense"), "stream", Mono.of(depth=1))
        extra = graph.linear(graph.input("y", slots, encoding="dense"), width, "from_slots")
        write = graph.residual(stream, graph.add(graph.linear(stream, width, "from_width"), extra, "sum"), "write")
        graph.return_inputs = [write]
        return parameter_roles(graph)

    heads, experts = roles("heads"), roles("experts")
    assert heads["from_width"].role_key[2] == "fan_in:s^1"
    assert heads["from_slots"].role_key[2] == "fan_in:o^1"
    assert heads["from_slots"].role_key == experts["from_slots"].role_key


class _InnerNorm(nn.Module):
    """``x + b(norm(a(x)))``, a q_norm-style norm between two projections, with or without its learned weight."""

    def __init__(self, width, affine=True, trainable=True):
        super().__init__()
        self.tokens, self.norm = nn.Embedding(32, width), nn.RMSNorm(width, elementwise_affine=affine)
        self.a, self.b = nn.Linear(width, width, bias=False), nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, 32, bias=False)
        if affine:
            self.norm.weight.requires_grad = trainable

    def forward(self, idx):
        x = self.tokens(idx)
        return self.head(x + self.b(self.norm(self.a(x))))


def _inner_norm_roles(**kwargs):
    model = trace(lambda width: _InnerNorm(width, **kwargs), lambda m: (torch.randint(0, 32, (2, 4)),), None,
                  {"idx": "BT"}, axes={"width": (16, 32)})
    return parameter_roles(model.graph)


def test_a_norms_learned_weight_is_a_gate_like_a_gain_and_a_bare_or_frozen_norm_is_not():
    assert _inner_norm_roles()["a.weight"].gates == ("norm.weight",)
    assert _inner_norm_roles()["norm.weight"].gates == ()
    assert _inner_norm_roles(affine=False)["a.weight"].gates == ()
    assert _inner_norm_roles(trainable=False)["a.weight"].gates == ()


def test_a_normalised_residuals_step_is_a_gate_and_an_unnormalised_residual_has_none():
    from tests.test_primitives import _stream_graph
    assert parameter_roles(_stream_graph(normalized=True))["W_block"].gates == ("step",)
    assert parameter_roles(_stream_graph(normalized=False))["W_block"].gates == ()


@pytest.mark.parametrize("model, prefix", [("deepseek_v4", "blocks.0.csa.hc"), ("deepseek_v41", "enc.0.attn.hc")])
def test_mhc_replicas_first_block_mixing_logits_are_not_copy_symmetric(model, prefix):
    """The mixing logits are a random per-copy linear of the flattened copies, so they are not permutation-symmetric
    (exact only in the copy flow `copies.exact_axes`) and the exact-zero response of symmetric logits does not apply: the
    first block's mixing gates stay outside `first_block_null` and receive the contracting copy-defect gradient
    (docs/research/spectral_view.md 1.5)."""
    from tensor_engine import copies
    graph = traced(model).graph
    first = next(op for op in graph.ops if op.kind == "sinkhorn" and op.inputs[0].name.startswith(prefix))
    assert copies.exact_axes(graph)[first.inputs[0].name] == frozenset()
    assert first.attrs["eps"] > 0


def test_hyper_connection_logits_of_identical_copies_are_symmetric_only_without_the_random_projection():
    torch.manual_seed(0)
    n, d = 4, 8
    copies_ = torch.randn(1, 3, 1, d, dtype=torch.float64).expand(1, 3, n, d)
    connection = deepseek.HyperConnection(n, d).double()
    swap = [1, 0, 2, 3]

    def logits():
        mixes = connection.fn(torch_f.rms_norm(copies_.flatten(-2), (n * d,)))
        res = mixes[..., 2 * n:].reshape(1, 3, n, n) * connection.alpha_res + connection.base_res
        return res, res[..., swap, :][..., swap]

    res, swapped = logits()
    assert (res - swapped).abs().max().item() > 1e-4
    connection.fn.weight.data.zero_()
    res, swapped = logits()
    assert torch.equal(res, swapped)


def test_hyper_connection_first_block_mixing_gradient_contracts_per_iteration():
    """The response of identical copies' column sums to the replica's logits falls geometrically in K (eps C rho^(K-1)),
    far above fp64 round-off at K = 1..3. At the executed K = 20 it is below fp64 resolution (the gradient there is
    round-off, not the defect), so only the small-K sweep is asserted."""
    torch.manual_seed(1)
    n, d = 4, 8
    copies_ = torch.randn(2, 3, 1, d, dtype=torch.float64).expand(2, 3, n, d)
    connection = deepseek.HyperConnection(n, d).double()
    upstream = torch.randn(2, 3, n, d, dtype=torch.float64)
    mixes = connection.fn(torch_f.rms_norm(copies_.flatten(-2), (n * d,)))
    res = mixes[..., 2 * n:].reshape(2, 3, n, n) * connection.alpha_res + connection.base_res
    response = []
    for iters in (1, 2, 3):
        connection.base_res.grad = None
        (torch_ops.mix_streams(torch_ops.sinkhorn(res, iters, 1e-6), copies_) * upstream).sum().backward(retain_graph=True)
        response.append(connection.base_res.grad.abs().max().item())
    assert response[0] > 1e-8 and all(later < 1e-2 * earlier for earlier, later in zip(response, response[1:]))
    assert response[-1] > 1e-18
