"""The frontier replicas (DeepSeek-V4, DeepSeek-V4.1-Flash, Kimi K3; `experiments/models/`) trace through the frontend
along width, depth and experts and derive with no issues under every optimizer, and the rules the findings quote
(docs/findings.md, 2026-10-03 "Frontier architectures") hold.

"""
import functools

import pytest
import torch

from tensor_engine import Mono, derive_for
from tensor_engine import torch_ops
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


@pytest.mark.parametrize("model,optimizer", CASES)
def test_replica_derives_without_issues(model, optimizer):
    d, r = rules(model, optimizer)
    assert d.issues == []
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


def test_rope_inverse_round_trip():
    x = torch.randn(2, 7, 3, 8, dtype=torch.float64)
    rotated = torch_ops.rope(x, lead=1)
    torch.testing.assert_close(torch_ops.rope(rotated, lead=1, inverse=True), x, rtol=1e-12, atol=1e-12)


def test_deepseek_attention_traces_qk_rope_and_inverse_before_output_projection():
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

    for prefix in ("blocks.0.csa.body", "blocks.0.hca.body"):
        q_projection_index = next(i for i, op in enumerate(graph.ops) if op.param is not None
                                  and op.param.name == f"{prefix}.wq_b.weight")
        k_projection_index = next(i for i, op in enumerate(graph.ops) if op.param is not None
                                  and op.param.name == f"{prefix}.wkv.weight")
        q_projection, k_projection = graph.ops[q_projection_index], graph.ops[k_projection_index]
        q_rope_index = next(i for i in sorted(descendants(q_projection.output))
                            if graph.ops[i].kind == "rope" and not graph.ops[i].attrs.get("inverse"))
        k_rope_index = next(i for i in sorted(descendants(k_projection.output))
                            if graph.ops[i].kind == "rope" and not graph.ops[i].attrs.get("inverse"))
        assert q_projection_index < q_rope_index < k_projection_index < k_rope_index
        q_rope, k_rope = graph.ops[q_rope_index], graph.ops[k_rope_index]
        attend = next(graph.ops[i] for i in sorted(descendants(q_rope.output) & descendants(k_rope.output))
                      if graph.ops[i].kind == "attend")
        inverse = next(op for op in graph.ops if op.kind == "rope" and op.attrs.get("inverse")
                       and op.inputs == (attend.output,))
        output_index = next(i for i, op in enumerate(graph.ops) if op.param is not None
                            and op.param.name == f"{prefix}.out.wo_b.weight")
        assert output_index in descendants(inverse.output)


@pytest.mark.parametrize("model, prefix", [("deepseek_v4", "blocks.0.csa.hc"), ("deepseek_v41", "enc.0.attn.hc")])
def test_mhc_replicas_first_block_read_and_mixing_gates_are_null_by_copy_symmetry(model, prefix):
    """The replicas' first mHC reads n identical copies of the embedding: its read gate (alpha_pre, base_pre) and mixing gate
    (alpha_res, base_res) are invisible to the loss (`onset.first_block_null`); the shared projection `fn` is not (it also
    makes the write gate), and no other block's gates are. The class-A rows of `docs/findings_log.md`."""
    from tensor_engine.onset import first_block_null
    null = first_block_null(traced(model).graph)
    assert null == {f"{prefix}.{name}" for name in ("alpha_pre", "base_pre", "alpha_res", "base_res")}
