"""DeepSeek-V4.1-Flash replica: the Adam derivation, its exported exposure and its structural roles (see
`test_frontier_replicas.py`)."""
import copy
from fractions import Fraction

import pytest
import torch

from tensor_engine import ADAM, Exposure, Mono, TrainingScale, derive_for, export_rules
from tensor_engine.frontend import trace
from tensor_engine.parameterize import parameterize
from tensor_engine.roles import parameter_roles
from tensor_engine.sde import schedule

from experiments.models.frontier import REPLICAS
from experiments.models import deepseek
from tests import frontier_replicas_shared as shared
from tests.frontier_replicas_shared import STREAM, _key, _llama, rules, traced


PAIRS = [("deepseek_v41", "adam")]


@pytest.mark.parametrize("model,optimizer", PAIRS)
def test_replica_issues_are_exactly_the_known_degenerate_reads(model, optimizer):
    shared.check_replica_issues(model, optimizer)


@pytest.mark.parametrize("model,optimizer", PAIRS)
def test_sinkhorn_reads_are_unknown_not_vanishing_or_nondegenerate(model, optimizer):
    shared.check_sinkhorn_reads(model, optimizer)


@pytest.mark.parametrize("model", ["deepseek_v41"])
def test_moe_replica_runs_and_traces_along_each_axis(model):
    shared.check_moe_replica_runs_and_traces_along_each_axis(model)


@pytest.mark.parametrize("model", ["deepseek_v41"])
def test_liveness_matches_the_replica_modules_gradients(model):
    shared.check_liveness_matches_the_replica_modules_gradients(model)


@pytest.mark.parametrize("model, prefix", [("deepseek_v41", "enc.0.attn.hc")])
def test_mhc_replicas_first_block_read_and_mixing_gates_are_null_by_copy_symmetry(model, prefix):
    shared.check_mhc_first_block_gates_are_null(model, prefix)


@pytest.mark.parametrize("model, prefix", [("deepseek_v41", "enc.0.attn.hc")])
def test_mhc_replicas_first_block_mixing_logits_are_not_copy_symmetric(model, prefix):
    shared.check_mhc_first_block_logits_are_not_copy_symmetric(model, prefix)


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
