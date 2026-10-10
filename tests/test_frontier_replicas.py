"""Frontier replicas trace, derive with exactly the recorded issues, and match the cited rules.

DeepSeek-V4.1-Flash, DeepSeek, DeepSeek-V4, V4.1-Flash, Kimi K3 attributions are unchecked; paper sources absent.
"""
import functools

import pytest
import torch

from tensor_engine import Mono, derive_for
from tensor_engine.frontend import trace
from tensor_engine.geometry import PRESETS
from tensor_engine.parameterize import parameterize

from experiments.frontier_rules import OPTIMIZERS
from experiments.models.frontier import REPLICAS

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
def test_replica_runs_and_traces_along_width_depth_and_experts(model):
    rep = REPLICAS[model]
    net = rep.build(**rep.defaults)
    y = net(torch.randint(0, 256, (2, rep.seq)))
    assert y.shape == (2, rep.seq, 256) and torch.isfinite(y).all()
    t = traced(model)
    assert set(t.bases) == {"width", "experts"} and set(t.stacks.values()) == {"depth"}
    assert {op.kind for op in t.graph.ops} >= {"route", "grouped"}


def test_the_delta_rule_only_replica_runs_and_traces():
    """`kimi_kda` (K3's delta-rule layers alone, the class-C diagnostic of `docs/findings_log.md`) has no experts and no routing."""
    rep = REPLICAS["kimi_kda"]
    y = rep.build(**rep.defaults)(torch.randint(0, 256, (2, rep.seq)))
    assert y.shape == (2, rep.seq, 256) and torch.isfinite(y).all()
    t = traced("kimi_kda")
    assert set(t.bases) == {"width", "experts"} and set(t.stacks.values()) == {"depth"}
    assert {op.kind for op in t.graph.ops} >= {"grouped", "delta_rule"} and "route" not in {op.kind for op in t.graph.ops}


# every replica under Adam and Muon; HyperP and each model's own published optimizer assignment where it applies (all
# combinations: `python -m experiments.frontier_rules`)
CASES = [(m, o) for m in sorted(REPLICAS) for o in ("adam", "muon")] + [
    ("deepseek_v4", "hyperp"), ("kimi_k3", "hyperp"), ("kimi_k3", "moonlight"), ("deepseek_v41", "deepseek_v41")]

KIMI_K3_ISSUES = [
    "degenerate: input blocks.0.layers.0.mixer.q_conv of act silu vanishes along width (exponent -1/2); its rule assumes Theta(1) input",
    "degenerate: input blocks.0.layers.0.mixer.k_conv of act silu_1 vanishes along width (exponent -1/2); its rule assumes Theta(1) input",
    "degenerate: input blocks.0.layers.0.mixer.v_conv of act silu_2 vanishes along width (exponent -1/2); its rule assumes Theta(1) input",
    "degenerate: input blocks.0.layers.0.moe.router.weight of act sigmoid_2 vanishes along width (exponent -1/2); its rule assumes Theta(1) input",
    "degenerate: input blocks.0.layers.1.mixer.q_conv of act silu_3 vanishes along width (exponent -1/2); its rule assumes Theta(1) input",
    "degenerate: input blocks.0.layers.1.mixer.k_conv of act silu_4 vanishes along width (exponent -1/2); its rule assumes Theta(1) input",
    "degenerate: input blocks.0.layers.1.mixer.v_conv of act silu_5 vanishes along width (exponent -1/2); its rule assumes Theta(1) input",
    "degenerate: input blocks.0.layers.1.moe.router.weight of act sigmoid_8 vanishes along width (exponent -1/2); its rule assumes Theta(1) input",
    "degenerate: input blocks.0.layers.2.mixer.q_conv of act silu_6 vanishes along width (exponent -1/2); its rule assumes Theta(1) input",
    "degenerate: input blocks.0.layers.2.mixer.k_conv of act silu_7 vanishes along width (exponent -1/2); its rule assumes Theta(1) input",
    "degenerate: input blocks.0.layers.2.mixer.v_conv of act silu_8 vanishes along width (exponent -1/2); its rule assumes Theta(1) input",
    "degenerate: input blocks.0.layers.2.moe.router.weight of act sigmoid_14 vanishes along width (exponent -1/2); its rule assumes Theta(1) input",
    "degenerate: input scaled_dot_product_attention_scores of softmax scaled_dot_product_attention_probs vanishes along width (exponent -1/2); its rule assumes Theta(1) input",
    "degenerate: input blocks.0.layers.3.moe.router.weight of act sigmoid_19 vanishes along width (exponent -1/2); its rule assumes Theta(1) input",
]

EXPECTED_ISSUES = {
    "kimi_k3": KIMI_K3_ISSUES,
    "kimi_k3_residual": KIMI_K3_ISSUES,
    "deepseek_v4": [
        "degenerate: input blocks.0.csa.hc.base_res of sinkhorn sinkhorn vanishes along depth (exponent -1/2); its rule assumes Theta(1) input",
        "degenerate: input blocks.0.moe1.hc.base_res of sinkhorn sinkhorn_1 vanishes along depth (exponent -1/2); its rule assumes Theta(1) input",
        "degenerate: input blocks.0.moe1.body.router.weight of act sqrt_softplus vanishes along width (exponent -1/2); its rule assumes Theta(1) input",
        "degenerate: input blocks.0.hca.hc.base_res of sinkhorn sinkhorn_2 vanishes along depth (exponent -1/2); its rule assumes Theta(1) input",
        "degenerate: input blocks.0.moe2.hc.base_res of sinkhorn sinkhorn_3 vanishes along depth (exponent -1/2); its rule assumes Theta(1) input",
        "degenerate: input blocks.0.moe2.body.router.weight of act sqrt_softplus_1 vanishes along width (exponent -1/2); its rule assumes Theta(1) input",
    ],
    "deepseek_v41": [
        "degenerate: input enc.0.attn.hc.base_res of sinkhorn sinkhorn vanishes along depth (exponent -1/2); its rule assumes Theta(1) input",
        "degenerate: input enc.0.attn.body.wgate_c.weight of pool pool vanishes along width (exponent -1/2); its rule assumes Theta(1) input",
        "degenerate: input enc.0.moe.hc.base_res of sinkhorn sinkhorn_1 vanishes along depth (exponent -1/2); its rule assumes Theta(1) input",
        "degenerate: input enc.0.moe.body.router.weight of act sqrt_softplus vanishes along width (exponent -1/2); its rule assumes Theta(1) input",
        "degenerate: input dec.0.attn.hc.base_res of sinkhorn sinkhorn_2 vanishes along depth (exponent -1); its rule assumes Theta(1) input",
        "degenerate: input dec.0.moe.hc.base_res of sinkhorn sinkhorn_3 vanishes along depth (exponent -1); its rule assumes Theta(1) input",
        "degenerate: input dec.0.moe.body.router.weight of act sqrt_softplus_1 vanishes along width (exponent -1/2); its rule assumes Theta(1) input",
    ],
}


@pytest.mark.parametrize("model,optimizer", CASES)
def test_replica_derives_with_only_verified_issues(model, optimizer):
    d, r = rules(model, optimizer)
    assert d.issues == EXPECTED_ISSUES.get(model, [])
    names = {t_name for t_name in (traced(model).engine_name(n) for n, _ in REPLICAS[model].build(
        **REPLICAS[model].defaults).named_parameters())}
    assert set(r) == names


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


@pytest.mark.parametrize("model, prefix", [("deepseek_v4", "blocks.0.csa.hc"), ("deepseek_v41", "enc.0.attn.hc")])
def test_mhc_replicas_first_block_read_and_mixing_gates_are_null_by_copy_symmetry(model, prefix):
    """The replicas' first mHC reads n identical copies of the embedding: its read gate (alpha_pre, base_pre) and mixing gate
    (alpha_res, base_res) are invisible to the loss (`onset.first_block_null`); the shared projection `fn` is not (it also
    makes the write gate), and no other block's gates are. The class-A rows of `docs/findings_log.md`."""
    from tensor_engine.onset import first_block_null
    null = first_block_null(traced(model).graph)
    assert null == {f"{prefix}.{name}" for name in ("alpha_pre", "base_pre", "alpha_res", "base_res")}
