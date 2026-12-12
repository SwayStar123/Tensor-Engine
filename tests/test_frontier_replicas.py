"""The frontier replicas (DeepSeek-V4, DeepSeek-V4.1-Flash, Kimi K3; `experiments/models/`) trace through the frontend
along width, depth and experts and derive with no issues under every optimizer, and the rules the findings quote
(docs/findings.md, 2026-10-03 "Frontier architectures") hold. This file holds the cheap checks, the delta-rule-only
replica and the role / gate structure on small models; the frontier derivations are split over
`test_frontier_replicas_<model>_<optimizers>.py` (see `tests/frontier_replicas_shared.py`)."""

import importlib
from collections import Counter
from pathlib import Path

import pytest
import torch
import torch.nn.functional as torch_f
import torch.nn as nn

from tensor_engine import ADAM, SGD, Assumptions, Exposure, Graph, Mono, derive_for
from tensor_engine import torch_ops
from tensor_engine.frontend import trace
from tensor_engine.parameterization import parameterize
from tensor_engine.primitives import of
from tensor_engine.roles import parameter_roles
from tensor_engine.model_zoo.torch_models import GPT, Llama

from experiments.models.frontier import REPLICAS
from experiments.models import deepseek, kimi
from tests.references import KIMI_K2_MLA_QK_CLIP
from tests import frontier_replicas_shared as shared
from tests.frontier_replicas_shared import STREAM, registry, traced
from tests.propagation_prereg_shared import FRONTIER_KEYS


shared.define_tests(globals())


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


def test_dense_llama_rules_have_unit_data_exposure():
    traced_llama = trace(Llama, lambda model: (torch.randint(0, 64, (2, 32)),), (32, 64), {"idx": "BT"})
    rendered = parameterize(derive_for(traced_llama.graph, ADAM), ADAM)
    for name, rule in rendered.items():
        assert rule.exposure == Exposure(), name


def test_the_delta_rule_only_replica_runs_and_traces(replica_tier):
    """`kimi_kda` (K3's delta-rule layers alone, the class-C diagnostic of `docs/findings_log.md`) has no experts and no routing."""
    rep = registry(replica_tier)["kimi_kda"]
    y = rep.build(**rep.defaults)(torch.randint(0, 256, (2, rep.seq)))
    assert y.shape == (2, rep.seq, 256) and torch.isfinite(y).all()
    t = traced("kimi_kda", replica_tier)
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


@pytest.mark.parametrize("model", sorted(REPLICAS))
def test_every_advertised_replica_axis_changes_the_model(model, replica_tier):
    rep = registry(replica_tier)[model]
    baseline = {name: tuple(param.shape) for name, param in rep.build(**rep.defaults).named_parameters()}
    for axis, values in rep.trace_axes.items():
        changed_value = next(value for value in values if value != rep.defaults[axis])
        sizes = {**rep.defaults, axis: changed_value}
        changed = {name: tuple(param.shape) for name, param in rep.build(**sizes).named_parameters()}
        assert changed != baseline, f"{model} axis {axis} does not change its parameter structure"


@pytest.mark.parametrize("model", sorted(REPLICAS))
def test_every_replica_is_causal(model, replica_tier):
    """A token changed at position t leaves every logit before t unchanged (float64, several t)."""
    rep = registry(replica_tier)[model]
    torch.manual_seed(0)
    net = rep.build(**rep.defaults).double().eval()
    vocab = net.head.out_features
    idx = torch.randint(0, vocab, (2, rep.seq))
    with torch.no_grad():
        logits = net(idx)
        for t in (1, rep.seq // 3, rep.seq // 2, rep.seq - 1):
            changed = idx.clone()
            changed[:, t] = (idx[:, t] + 1) % vocab
            torch.testing.assert_close(net(changed)[:, :t], logits[:, :t], rtol=0, atol=1e-12, msg=f"{model} t={t}")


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


def test_gpt_token_and_position_embeddings_and_attention_output_have_different_roles():
    gpt = trace(lambda width: GPT(width, n_layer=1, block_size=8),
                lambda model: (torch.randint(0, 64, (2, 8)),), None, {"idx": "BT"}, axes={"width": (32, 64)})
    roles = parameter_roles(gpt.graph)
    assert roles["wte.weight"].role_key[6:] == ("input:one_hot", "starts:ancestors:-;outputs:1")
    assert roles["wpe.weight"].role_key[6:] == ("input:position_index", "starts:ancestors:-;outputs:1")
    assert roles["h.0.c_proj.weight"].role_key[6:] == (f"{STREAM}attend[0]:",)
    assert roles["h.0.c_out.weight"].role_key[6:] == (f"{STREAM}act[0]=gelu:",)
    assert roles["h.0.c_proj.weight"].role_key[:6] == roles["h.0.c_out.weight"].role_key[:6]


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


def test_shards_and_shard_files_are_the_same_set():
    """No shard is orphaned (a value without a file), no file selects nothing (a file that is no shard value), and
    over the shard files the parametrisations of each `define_tests` test are exactly its source of truth."""
    files = {path.stem.removeprefix("test_frontier_replicas_") for path in Path(__file__).parent.glob(
        "test_frontier_replicas_*.py")}
    assert files == set(shared.SHARDS.values())
    expected = {
        "test_replica_issues_are_exactly_the_known_degenerate_reads": shared.CASES,
        "test_known_reads_name_the_full_replicas_ops": sorted({model for model, _ in shared.CASES}),
        "test_sinkhorn_reads_are_unknown_not_vanishing_or_nondegenerate": shared.CASES,
        "test_derived_predictions_are_frozen": FRONTIER_KEYS,
        "test_shared_parameters_have_the_frozen_full_predictions": FRONTIER_KEYS,
        "test_every_layers_indexer_is_live_through_its_own_objective": shared.INDEXED,
        "test_moe_replica_runs_and_traces_along_each_axis": sorted(set(REPLICAS) - {"kimi_kda"}),
        "test_liveness_matches_the_replica_modules_gradients": sorted(REPLICAS),
        "test_mhc_replicas_first_block_read_and_mixing_gates_are_null_by_copy_symmetry": shared.MHC_PAIRS,
        "test_mhc_replicas_first_block_mixing_logits_are_not_copy_symmetric": shared.MHC_PAIRS,
    }
    ran = {test: Counter() for test in expected}
    for path in Path(__file__).parent.glob("test_frontier_replicas*.py"):
        module = importlib.import_module(f"tests.{path.stem}")
        for test in ran:
            for mark in getattr(getattr(module, test, None), "pytestmark", []):
                if mark.name == "parametrize":
                    ran[test].update(p.values if len(p.values) > 1 else p.values[0] for p in mark.args[1])
    assert ran == {test: Counter(values) for test, values in expected.items()}


@pytest.mark.parametrize("model", sorted(m for m in REPLICAS if m.startswith("deepseek")))
def test_deepseek_pools_gate_their_derivative_on_several_slots(model, replica_tier):
    """Each compression pool's reading is conditional (a block of several slots), whatever the loss's read of its
    output proves: here none is certain (the keys it joins are certainly read, but at no position placed in its
    part)."""
    from tensor_engine.claims import attainment, compression
    from tensor_engine.index_maps import reads
    from tensor_engine.onset import zero_at_init
    graph = traced(model, replica_tier).graph
    init = attainment.InitStructure(graph, *zero_at_init(graph), Assumptions())
    pools = [op for op in graph.ops if op.kind == "pool"]
    found = reads(graph)[0]
    assert pools
    for op in pools:
        assert not found[op.output].some, op.output.name
        for key in compression.READINGS:
            how, detail = compression.ATTAINS_ENTRIES[key].split(": ", 1)
            assert attainment.gated(key, (how, detail), lambda: init.met(op))[0] == "conditional", (op.output.name, key)
