"""DeepSeek-V4.1-Flash replica: the Adam derivation, its exported exposure and its structural roles (see
`test_frontier_replicas.py`)."""
import copy
import math
import re
from fractions import Fraction

import pytest
import torch

from tensor_engine import ADAM, DerivationError, Exposure, Mono, TrainingScale, derive_for, export_rules
from tensor_engine.frontend import trace
from tensor_engine.parameterization import parameterize
from tensor_engine.primitives.act import GAUSSIAN_INPUT
from tensor_engine.primitives.attend import Attend
from tensor_engine.primitives.mix import STREAM_MOMENTS
from tensor_engine.primitives.norm import FIXED_GROUP_AT_MEAN, SHARED_GROUP_AT_MEAN
from tensor_engine.primitives.route import TYPICAL_ROUTE_WEIGHTS
from tensor_engine.primitives.sinkhorn import SINKHORN_QUADRATURE
from tensor_engine.roles import parameter_roles
from tensor_engine.sde import schedule
from tensor_engine.torch_model import GraphModel
from tensor_engine.model_zoo.torch_models import Llama

from experiments.models import deepseek
from experiments.models.frontier import loaded_buffers
from tests import bands
from tests import frontier_replicas_shared as shared
from tests.frontier_replicas_shared import STREAM, registry, rules, traced
from tests.test_init_along import floored_fixed_group


shared.define_tests(globals())


INITS, SEQUENCES = 48, 8
FIXED = 1e-6        # a normalised tensor's mean square is one number at every init: its norm's eps (1.2e-7) over it


@shared.reading("deepseek_v41", "adam")
def test_deepseek_v41_init_moments_derive_up_to_its_topk_keymasks_and_shared_kv_attends(replica_tier, monkeypatch):
    """Init moments along fixed axes (todo O20). Refused, the first in graph order: each top-k keymask (its selector
    reads the scores' keys) and each attend (its values are the scores' keys). Carried (`Primitive.carries_along`):
    every mix, the reads of the mHC streams and the indexers' head sums (their weights a fresh linear's output, distinct
    draws along the heads: `Context.distinct`). With the keymasks read as their rules read them, any uncarried mix
    waived, and each attend's output replaced by its executed mean square (over inits of their own), every other
    tensor's prediction but the probabilities' (no unit-scale RMS: NaN), each read's among them, meets the executed
    inits within its sampling band (the stand-ins' own sampling error not added to it); the pass states the stream
    moments, the mixed streams' norm statistic at its mean, the Sinkhorn quadrature and the Gaussian activation
    input, and exactly where the graph has them a floored fixed-size norm group and a route."""
    d, r = rules("deepseek_v41", "adam", replica_tier)
    t = traced("deepseek_v41", replica_tier)
    rep = registry(replica_tier)["deepseek_v41"]
    graph = t.graph
    model = t._engine_model(dict(t.bases), r, d)
    attends = {op.output.name for op in graph.ops if op.kind == "attend"}
    topk = {op.output.name for op in graph.ops if op.kind == "keymask" and op.attrs["mode"] == "topk"}
    assert set(model.unpredicted) == attends | topk
    assert all("keymask reads" in model.unpredicted[name] for name in topk)
    first = next(op.output.name for op in graph.ops if op.output.name in model.unpredicted)
    with pytest.raises(DerivationError, match=re.escape(model.unpredicted[first])):
        model.predicted_rms(rep.seq)
    carried = {name for name, records in model.correlated.items() if any(c.along is not None for c in records)}
    assert carried == {op.output.name for op in graph.ops if op.kind == "mix"}
    refusal, uncarried = GraphModel._along_refusal, set()

    def waived(self, op, xs):
        if refusal(self, op, xs):
            uncarried.add(op.output.name)
    monkeypatch.setattr(GraphModel, "_along_refusal", waived)
    buffers = loaded_buffers(t, rep.build(**rep.defaults))
    executed, stand_in = {}, {}
    for seed in range(2 * INITS):
        torch.manual_seed(seed)
        engine = t._engine_model(dict(t.bases), r, d)
        for (name, _), storage in engine._fixed_buffer_names.items():
            setattr(engine, storage, buffers[name][0].double())
        with torch.no_grad():
            _, recorded = engine(torch.randint(0, 256, (SEQUENCES, rep.seq)), record=True)
        for name, layers in recorded.items():
            visible = layers[0][torch.isfinite(layers[0])]
            (executed if seed < INITS else stand_in).setdefault(name, []).append(visible.pow(2).mean().item())
    rule = Attend.predict
    monkeypatch.setattr(Attend, "predict", lambda self, op, xs, ctx: (
        math.sqrt(sum(stand_in[op.output.name]) / INITS), rule(self, op, xs, ctx)[1]))
    for name in attends | topk:
        del model.unpredicted[name]
    predicted = model.predicted_rms(rep.seq)
    reads = [op for op in graph.ops if op.kind == "mix"]
    assert uncarried == {op.output.name for op in reads
                         if not model.ctx.distinct(op.inputs[0], range(len(op.attrs["over"])))} < carried
    assert set(model.init_stated) == {STREAM_MOMENTS, SHARED_GROUP_AT_MEAN, SINKHORN_QUADRATURE, GAUSSIAN_INPUT} | (
        {FIXED_GROUP_AT_MEAN} if floored_fixed_group(graph, predicted) else set()) | (
        {TYPICAL_ROUTE_WEIGHTS} if any(op.kind == "route" for op in graph.ops) else set())
    probabilities = {name for name, layers in predicted.items() if math.isnan(layers[0])}
    assert probabilities == {op.output.name for op in graph.ops if op.kind in ("softmax", "sink_softmax")}
    assert predicted.keys() == executed.keys()
    compared = {name: draws for name, draws in executed.items() if name not in attends | probabilities}
    assert carried <= compared.keys()
    for name, draws in compared.items():
        ms = predicted[name][0] ** 2
        if ms == 0:
            assert not any(draws), name
        else:
            band = bands.mean_rel(draws, ms, tests=len(compared))
            assert abs(sum(draws) / len(draws) / ms - 1) <= band + FIXED, (name, sum(draws) / len(draws) / ms, band)


def _llama():
    return trace(lambda width: Llama(width, block_size=8),
                 lambda model: (torch.randint(0, 64, (2, 8)),), None, {"idx": "BT"},
                 axes={"width": (32, 64)})


def _key(*, side, fan_in, fan_out, tail, paths=("",)):
    return ("position:hidden", f"side:{side}", f"fan_in:{fan_in}", f"fan_out:{fan_out}", "vector:false",
            "group:const", *(f"{STREAM}{tail}:{path}" for path in paths))


@shared.reading("deepseek_v41", "adam")
def test_deepseek_v41_rules_export_the_exposure_the_clocks_use(replica_tier):
    derivation = rules("deepseek_v41", "adam", replica_tier)[0]
    training = TrainingScale(Mono.of(tokens="-1/2"),      # each parameter's family at its own tokens D E
                             axis_ranges=(("batch", 1, 1), ("tokens", 1, 1), ("experts", 1, 4)), mean_noise_ratio=0.5,
                             duration_exponent=Fraction(-1, 2))      # the matched horizon (asserted, `sde`)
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


@shared.reading("deepseek_v41", "adam")
def test_deepseek_v41_topk_changes_the_exported_exposure_constant(replica_tier):
    """At reference k = 1 (k = granularity) the renormalised top-1 gate is identically 1 wherever granularity stays at
    its reference: the routers' gradient vanishes on those rays only, no single power law, refused
    (`solve._check_gradient_free_rays`). At k = 3 granularity the exposure constant is the reference k / N."""
    def build(per_granularity):
        def model(width, depth, experts, granularity):
            built = deepseek.DeepSeekV41(width, depth, experts, granularity)
            for module in built.modules():
                if isinstance(module, deepseek.MoE):
                    module.k = per_granularity * granularity
            return built
        return model

    replica = registry(replica_tier)["deepseek_v41"]

    def traced_k(per_granularity):
        return trace(build(per_granularity), lambda model: (torch.randint(0, 256, (2, replica.seq)),), None,
                     {"idx": "BT"}, axes=replica.trace_axes)

    top_one = traced_k(1).graph
    routers = sorted(name for name in top_one.params if ".router." in name)
    with pytest.raises(DerivationError, match=re.escape(f"parameters {routers} get an identically zero gradient")):
        derive_for(top_one, ADAM)
    top_three = traced_k(3)
    derivation = derive_for(top_three.graph, ADAM)
    rendered = parameterize(derivation, ADAM)
    data = export_rules(derivation, rendered, optimizer=ADAM, base_sizes=top_three.bases)
    base = next(m for m in build(3)(**top_three.bases).modules() if isinstance(m, deepseek.MoE))
    constant = Fraction(base.k, base.router.out_features)      # the reference share k / N each expert sees
    name = "enc.0.moe.body.w_gate"
    assert rendered[name].exposure == Exposure(Mono.of(experts=-1), constant)
    assert data["parameters"][name]["exposure"] == {
        "scale": {"kind": "mono", "exponents": {"experts": "-1"}},
        "constant": {"numerator": constant.numerator, "denominator": constant.denominator},
    }
    default = next(m for m in replica.build(**traced("deepseek_v41", replica_tier).bases).modules()
                   if isinstance(m, deepseek.MoE))
    assert rules("deepseek_v41", "adam", replica_tier)[1][name].exposure.constant == Fraction(
        default.k, default.router.out_features) != constant


def test_llama_and_v41_corresponding_parameter_groups_have_the_same_structural_roles(replica_tier):
    llama = _llama()
    llama_roles = parameter_roles(llama.graph)
    v41_roles = parameter_roles(traced("deepseek_v41", replica_tier).graph)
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


def test_non_corresponding_parameter_groups_have_different_roles(replica_tier):
    llama = parameter_roles(_llama().graph)
    v41 = parameter_roles(traced("deepseek_v41", replica_tier).graph)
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


def test_gates_are_transitive_along_the_path_to_the_stream_and_respect_frozen_factors(replica_tier):
    llama = _llama()
    roles = parameter_roles(llama.graph)
    block = "blocks.0."
    assert roles[block + "w3.weight"].gates == (block + "w1.weight",)
    assert roles[block + "wv.weight"].gates == (block + "wk.weight", block + "wq.weight")
    assert roles[block + "wo.weight"].gates == ()
    v41 = parameter_roles(traced("deepseek_v41", replica_tier).graph)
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


def test_frontier_role_mutations_ignore_llama_parameter_names_and_remove_a_v41_gate(replica_tier):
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

    v41 = traced("deepseek_v41", replica_tier).graph
    target = "enc.0.moe.body.shared_up.weight"
    assert parameter_roles(v41)[target].gates[0] == "enc.0.moe.body.shared_gate.weight"
    gate = next(op for op in v41.ops if op.kind == "mul" and op.inputs[1].producer is not None
                and op.inputs[1].producer.param is not None
                and op.inputs[1].producer.param.name == target)
    gate.kind = "add"        # `of(op)` reads the kind on every call; nothing caches on the op
    assert "enc.0.moe.body.shared_gate.weight" not in parameter_roles(v41)[target].gates


def test_v41_block_groups_are_equal_by_design_or_distinct(replica_tier):
    roles = parameter_roles(traced("deepseek_v41", replica_tier).graph)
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
