"""One param-group builder (`torch_bridge.param_groups`) for engine graphs and traced nn.Modules alike."""
import copy
import dataclasses
import enum
import functools
import json
import sys
import threading
import types
from unittest import mock
from fractions import Fraction

import pytest
import torch
import torch.nn.functional as F

from tensor_engine import (ADAM, MUON, SGD, Mono, Sphere, TrainingScale, calculus, derive, derive_for, export_rules,
                           load_rules, parameterize, solve)
from tensor_engine.calculus import MemoryClocks
from tensor_engine.errors import DerivationError
from tensor_engine.frontend import trace
from tensor_engine.sde import B, D, Undetermined
from tensor_engine.geometry import PRESETS
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.torch_bridge import param_groups, stream_sides
from tensor_engine.torch_optim import EngineOptimizer

from tensor_engine.model_zoo.models import deep_transformer, mlp
from tensor_engine.model_zoo.torch_models import GPT, Llama, MLP
from tests.cached import copied

MATCHED_SCALE = TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2))    # the matched horizon

TOKENS = lambda m: (torch.randint(0, 64, (2, 16)),)  # noqa: E731
ROW_SPHERE = Sphere(ADAM, per="row", step="raw")     # engine nGPT optimizer interpretation on a prenorm model


@copied
def traced_gpt(optimizer):
    """The trace and rules of one optimizer, built once."""
    t = trace(lambda w: GPT(w, n_layer=1), TOKENS, (32, 64), {"idx": "BT"}, stacks={"h": "depth"})
    d = derive_for(t.graph, optimizer)
    assert d.issues == []
    return t, parameterize(d, optimizer)


def radii(groups):
    out = {}
    for g in groups:
        if g["sphere"]:
            p = g["params"][0]
            out[g["name"]] = EngineOptimizer._norms(p.detach().view(p.shape[:g["out_ndim"]].numel(), -1),
                                                    g["per"], g["side"]).clone()
    return out


@pytest.mark.parametrize("optimizer", [PRESETS["hyperp"].optimizer, ROW_SPHERE], ids=["hyperp", "row_sphere"])
def test_traced_module_trains_with_engine_optimizer_on_the_sphere(optimizer):
    t, rules = traced_gpt(optimizer)
    torch.manual_seed(0)
    model = GPT(64, n_layer=2)
    t.init_(model, rules, {"width": 64, "depth": 2})
    groups = t.param_groups(model, rules, {"width": 64, "depth": 2}, 1e-2, 1e-8, optimizer=optimizer,
                            base_betas=(0.9, 0.99), reference=t.bases)
    assert {g["name"] for g in groups} == {name for name, _ in model.named_parameters()}
    assert any(g["sphere"] for g in groups)
    start = radii(groups)
    opt = EngineOptimizer(groups)
    tokens = torch.randint(0, 64, (4, 16))
    losses = []
    for _ in range(8):
        logits = model(tokens)
        loss = F.cross_entropy(logits[:, :-1].flatten(0, 1), tokens[:, 1:].flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]
    for name, r in radii(groups).items():
        assert torch.allclose(r, start[name], rtol=1e-4), name


def frozen_gpt(width, n_layer):
    """GPT with every block's attention and MLP input projections frozen (a LoRA base)."""
    model = GPT(width, n_layer=n_layer)
    for name, p in model.named_parameters():
        p.requires_grad_(not name.endswith((".c_attn.weight", ".c_fc.weight")))
    return model


def test_frozen_parameters_get_no_group():
    """A frozen weight (requires_grad=False, e.g. a LoRA base) is not optimised: no group, so EngineOptimizer never
    sees it. (Traced frozen as set up: setup refuses a target trained with another frozen set.)"""
    optimizer = PRESETS["hyperp"].optimizer
    t = trace(lambda w: frozen_gpt(w, 1), TOKENS, (32, 64), {"idx": "BT"}, stacks={"h": "depth"})
    rules = parameterize(derive_for(t.graph, optimizer), optimizer)
    model = frozen_gpt(64, 2)
    frozen = {name for name, p in model.named_parameters() if not p.requires_grad}
    assert frozen == {"h.0.c_attn.weight", "h.0.c_fc.weight", "h.1.c_attn.weight", "h.1.c_fc.weight"}
    groups = t.param_groups(model, rules, {"width": 64, "depth": 2}, 1e-2, 1e-8, optimizer=optimizer,
                            base_betas=(0.9, 0.99), reference=t.bases)
    assert {g["name"] for g in groups} == {n for n, _ in model.named_parameters()} - frozen
    opt = EngineOptimizer(groups)
    optimised = [p for g in opt.param_groups for p in g["params"]]
    assert any(g["sphere"] for g in opt.param_groups) and all(p.requires_grad for p in optimised)


def test_embedding_stored_transposed_keeps_each_token_vector_on_the_sphere():
    """nn.Embedding stores (vocab, d) while the engine's weight is (d, vocab): a per-row sphere on the
    stream side (fan-out vectors, engine nGPT interpretation) must normalise each token's d-vector, i.e. torch rows."""
    t, rules = traced_gpt(ROW_SPHERE)
    assert "wte.weight" in t.transposed and "h.0.c_fc.weight" not in t.transposed
    model = GPT(64, n_layer=2)
    groups = {g["name"]: g for g in t.param_groups(model, rules, {"width": 64, "depth": 2}, 1e-2, 1e-8,
                                                   optimizer=ROW_SPHERE, base_betas=(0.9, 0.99), reference=t.bases)}
    wte = groups["wte.weight"]
    assert (wte["side"], wte["out_ndim"]) == ("in", 1)          # rows of the (vocab, d) storage
    assert groups["h.0.c_out.weight"]["side"] == "out"           # writes the stream: fan-out vectors


# Engine nGPT interpretation of the sides: the residual-stream vectors are the fan-in of weights that read the stream (q / k / v,
# up / gate, head) and the fan-out of weights that write it (embeddings, attention output, down)
GPT_SIDES = {"wte.weight": "out", "wpe.weight": "out", "h.0.c_attn.weight": "in", "h.0.c_proj.weight": "out",
             "h.0.c_fc.weight": "in", "h.0.c_out.weight": "out", "lm_head.weight": "in"}
LLAMA_SIDES = {"tok.weight": "out", "blocks.0.wq.weight": "in", "blocks.0.wk.weight": "in",
               "blocks.0.wv.weight": "in", "blocks.0.wo.weight": "out", "blocks.0.w1.weight": "in",
               "blocks.0.w3.weight": "in", "blocks.0.w2.weight": "out", "out.weight": "in"}


def _trace(model, stacks):
    """A traced GPT or Llama: one representative block with ``stacks``, else two plain blocks."""
    stack = {"gpt": "h", "llama": "blocks"}[model]
    cls = {"gpt": GPT, "llama": Llama}[model]
    n_layer = 1 if stacks else 2
    t = trace(lambda w: cls(w, n_layer=n_layer), lambda m: (torch.randint(0, 64, (2, 32)),), (32, 64),
              {"idx": "BT"}, stacks={stack: "depth"} if stacks else None,
              check=model != "llama")  # RoPE tables are erased and feature slices retain no indices.
    return t, n_layer


@pytest.mark.parametrize("stacks", [True, False], ids=["stacks", "plain"])
@pytest.mark.parametrize("model", ["gpt", "llama"])
def test_traced_stream_sides_are_ngpts(model, stacks):
    """The side is read from the graph's structure (which side of a weight connects to the residual stream),
    not from dim names: a traced d -> d weight has the same dim on both sides, and without ``stacks``
    there is no declared stream at all, only adds."""
    t, n_layer = _trace(model, stacks)
    expected = GPT_SIDES if model == "gpt" else LLAMA_SIDES
    sides = stream_sides(t.graph)
    for block in range(n_layer):
        for name, side in expected.items():
            assert sides[name.replace(".0.", f".{block}.")] == side, name


def test_hand_built_stream_sides_are_ngpts():
    expected = {"embed": "out", "W_q": "in", "W_k": "in", "W_v": "in", "W_o": "out", "W_up": "in", "W_down": "out",
                "unembed": "in"}
    for stream in ("prenorm", "normalized"):
        assert stream_sides(deep_transformer(stream=stream)) == expected
    # tied: both uses (embedding writes, transposed head reads) put the stream on the weight's fan-out
    tied = stream_sides(deep_transformer(tied=True))
    assert tied["embed"] == "out" and "unembed" not in tied
    # no residual stream: every weight falls back to its fan-in vectors
    assert set(stream_sides(mlp()).values()) == {"in"}


# the torch dim holding each weight's stream vectors: torch stores nn.Linear as (fan-out, fan-in) and
# nn.Embedding as (vocab, d), so stream vectors are rows (norm over dim 1) except for writers' columns
GPT_STREAM_NORM_DIM = {"wte.weight": 1, "wpe.weight": 1, "c_attn.weight": 1, "c_proj.weight": 0, "c_fc.weight": 1,
                       "c_out.weight": 0, "lm_head.weight": 1}


@pytest.mark.parametrize("stacks", [True, False], ids=["stacks", "plain"])
def test_per_row_sphere_keeps_each_stream_vector_norm(stacks):
    t, _ = _trace("gpt", stacks)
    d = derive_for(t.graph, ROW_SPHERE)
    assert d.issues == []
    rules = parameterize(d, ROW_SPHERE)
    torch.manual_seed(0)
    model = GPT(64, n_layer=2, block_size=32)
    depths = {"depth": 2} if stacks else {}
    t.init_(model, rules, {"width": 64, **depths})
    groups = t.param_groups(model, rules, {"width": 64, **depths}, 1e-2, 1e-8, optimizer=ROW_SPHERE,
                            base_betas=(0.9, 0.99), reference=t.bases)
    params = dict(model.named_parameters())
    stream_dim = {name: dim for name in params for suffix, dim in GPT_STREAM_NORM_DIM.items()
                  if name.endswith(suffix)}
    assert {g["name"] for g in groups if g["sphere"]} == set(stream_dim)
    start = {name: params[name].detach().norm(dim=dim) for name, dim in stream_dim.items()}
    across = params["h.0.c_proj.weight"].detach().norm(dim=1)
    opt = EngineOptimizer(groups)
    tokens = torch.randint(0, 64, (4, 32))
    losses = []
    for _ in range(8):
        logits = model(tokens)
        loss = F.cross_entropy(logits[:, :-1].flatten(0, 1), tokens[:, 1:].flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]
    for name, dim in stream_dim.items():
        assert torch.allclose(params[name].detach().norm(dim=dim), start[name], rtol=1e-4), name
    # the square c_proj's other vectors (its rows, along the attention output) are not held fixed
    assert not torch.allclose(params["h.0.c_proj.weight"].detach().norm(dim=1), across, rtol=1e-4)


def test_graph_model_groups_are_the_bridge_groups():
    from tensor_engine.torch_model import GraphModel, Shape, param_groups as model_groups
    geometry = PRESETS["ngpt"]
    graph = deep_transformer(stream=geometry.stream)
    d = derive_for(graph, geometry.optimizer, init_independent_of=("depth",))
    rules = parameterize(d, geometry.optimizer, geometry.gauge)
    base = {"vocab": 32, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32}
    model = GraphModel(graph, d, rules, Shape(base, {"width": 2.0, "depth": 2.0}, {"stream": 2}))
    direct = param_groups(model.params, rules, model.shape.ratios, 1e-2, 1e-8, optimizer=geometry.optimizer,
                          graph=graph, engine_name=lambda key: key.rsplit("__", 1)[0], base_betas=(0.9, 0.99))
    assert model_groups(model, 1e-2, 1e-8, optimizer=geometry.optimizer, base_betas=(0.9, 0.99)) == direct
    with pytest.raises(ValueError):
        param_groups(model.params, rules, model.shape.ratios, 1e-2, optimizer=geometry.optimizer,
                     engine_name=lambda key: key.rsplit("__", 1)[0], base_betas=(0.9, 0.99))


def test_extra_leading_size_one_stored_dims_are_not_rows():
    """A (1, positions, d) table added directly (traced as an embedding of position ids, stored transposed):
    the optimizer's matrix view is (positions, d), not (1, positions * d)."""
    import torch
    from torch import nn

    from tensor_engine.calculus import MUON
    from tensor_engine.frontend import trace

    class Table(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.inp = nn.Linear(16, width)
            self.pos = nn.Parameter(torch.randn(1, 8, width) * 0.02)
            self.head = nn.Linear(width, 10)

        def forward(self, x):
            return self.head(self.inp(x) + self.pos)

    t = trace(Table, lambda m: (torch.randn(2, 8, 16),), (32, 64), {"x": "BTF"})
    rules = parameterize(derive_for(t.graph, MUON), MUON)
    model = Table(32)
    groups = {g["name"]: g for g in t.param_groups(model, rules, {"width": 32}, 1e-3, 1e-8, optimizer=MUON,
                                                   base_betas=(0.9, 0.99), reference=t.bases)}
    g = groups["pos"]
    p = g["params"][0]
    assert g["out_ndim"] == 2 and p.shape[:g["out_ndim"]].numel() == 8          # rows: the 8 positions


def test_weight_decay_rules_reach_the_groups_and_the_engine_optimizer():
    """``base_weight_decay`` x the rule's `Rule.weight_decay` per group (0 without it); a sphere's rule has none,
    so EngineOptimizer (which refuses decay on a sphere) takes the groups."""
    t, rules = traced_gpt(ADAM)
    model = GPT(64, n_layer=2)
    ratios = t.ratios({"width": 64, "depth": 2})
    groups = t.param_groups(model, rules, {"width": 64, "depth": 2}, 1e-2, 1e-8, optimizer=ADAM, base_weight_decay=0.1,
                            base_betas=(0.9, 0.99), reference=t.bases)
    for g in groups:
        assert g["weight_decay"] == 0.1 * rules[t.engine_name(g["name"])].weight_decay.value(ratios), g["name"]
    assert len({g["weight_decay"] for g in groups}) > 1                       # the rules differ between parameters
    free = EngineOptimizer(groups)
    assert [g["weight_decay"] for g in free.param_groups] == [g["weight_decay"] for g in groups]

    hyperp = PRESETS["hyperp"].optimizer
    t, rules = traced_gpt(hyperp)
    groups = t.param_groups(model, rules, {"width": 64, "depth": 2}, 1e-2, 1e-8, optimizer=hyperp,
                            base_weight_decay=0.1, base_betas=(0.9, 0.99), reference=t.bases)
    assert all(g["weight_decay"] == 0.0 for g in groups if g["sphere"])
    assert any(g["weight_decay"] > 0 for g in groups if not g["sphere"])
    EngineOptimizer(groups)


def test_no_base_weight_decay_is_no_decay_not_the_optimizers_default():
    """AdamW's own default (0.01) must not stand in for the rule: without ``base_weight_decay`` every group says 0."""
    t, rules = traced_gpt(ADAM)
    groups = t.param_groups(GPT(64, n_layer=2), rules, {"width": 64, "depth": 2}, 1e-2, 1e-8, optimizer=ADAM, base_betas=(0.9, 0.99),
                            reference=t.bases)
    assert all(g["weight_decay"] == 0.0 for g in groups)
    assert all(g["weight_decay"] == 0.0 for g in torch.optim.AdamW(groups).param_groups)


def test_base_eps_is_required_where_the_rule_scales_eps():
    """Adam-like rules scale eps: without ``base_eps`` the optimizer's own default would apply unscaled, so it raises.
    A rule without eps (SGD) needs none and its groups carry none."""
    t, rules = traced_gpt(ADAM)
    model = GPT(64, n_layer=2)
    with pytest.raises(ValueError, match="rule scales eps.*pass base_eps"):
        t.param_groups(model, rules, {"width": 64, "depth": 2}, 1e-2, optimizer=ADAM, base_betas=(0.9, 0.99), reference=t.bases)
    t = trace(MLP, lambda m: (torch.randn(2, 32),), (32, 64), {"x": "BF"})
    sgd = parameterize(derive_for(t.graph, SGD), SGD)
    assert all(rule.eps is None for rule in sgd.values())
    groups = t.param_groups(MLP(64), sgd, {"width": 64}, 1e-2, optimizer=SGD, base_betas=(0.9, 0.99), reference=t.bases)
    assert groups and all("eps" not in g for g in groups)


def test_absolute_batch_and_duration_targets_apply_sde_factors():
    base = {"batch": 8, "tokens": 1_000}
    t = trace(MLP, lambda m: (torch.randn(2, 32),), (32, 64), {"x": "BF"}, scale_bases=base, objective=CROSS_ENTROPY)
    rules = parameterize(derive_for(t.graph, ADAM), ADAM, training=MATCHED_SCALE)
    model = MLP(64)
    scale = {"width": 64, "batch": 32, "tokens": 8_000}
    ratios = {"width": 2, "batch": 4, "tokens": 8}
    groups = t.param_groups(model, rules, scale, base_lr=0.2, base_eps=1e-6, base_weight_decay=0.3,
                            optimizer=ADAM, base_betas=(0.9, 0.99), reference=t.bases)
    for group in groups:
        rule = rules[t.engine_name(group["name"])]
        assert group["lr"] == pytest.approx(0.2 * rule.lr.value(ratios))
        assert group["eps"] == pytest.approx(1e-6 * rule.eps.value(ratios))
        assert group["weight_decay"] == pytest.approx(0.3 * rule.weight_decay.value(ratios))


def test_target_scale_rejects_missing_and_unknown_axes():
    t = trace(MLP, lambda m: (torch.randn(2, 32),), (32, 64), {"x": "BF"},
              scale_bases={"batch": 8, "tokens": 1_000}, objective=CROSS_ENTROPY)
    rules = parameterize(derive_for(t.graph, ADAM), ADAM, training=MATCHED_SCALE)
    model = MLP(64)
    with pytest.raises(ValueError, match="missing scaling axis 'tokens'"):
        t.param_groups(model, rules, {"width": 64, "batch": 32}, base_lr=0.2, base_eps=1e-6, optimizer=ADAM, base_betas=(0.9, 0.99),
                       reference=t.bases)
    with pytest.raises(ValueError, match="unknown scaling axis 'epochs'"):
        t.param_groups(model, rules, {"width": 64, "batch": 32, "tokens": 8_000, "epochs": 2},
                       base_lr=0.2, base_eps=1e-6, optimizer=ADAM, base_betas=(0.9, 0.99), reference=t.bases)


def test_scale_bases_cannot_replace_a_traced_stack_base():
    with pytest.raises(ValueError, match="scaling axis 'depth' already has a base value"):
        trace(lambda w: GPT(w, n_layer=1), TOKENS, (32, 64), {"idx": "BT"},
              stacks={"h": "depth"}, scale_bases={"depth": 8})


@pytest.mark.parametrize("coefficient", ["eps", "weight_decay"])
def test_an_undetermined_coefficient_is_refused_whatever_base_values_are_given(coefficient):
    """Without base_eps or base_weight_decay, an undetermined eps or decay is refused as undetermined, never asked for
    a base value or rendered as no decay."""
    rule = parameterize(derive_for(mlp(), ADAM), ADAM)["W_h1"]
    rules = {"W_h1": dataclasses.replace(rule, **{coefficient: Undetermined("planted")})}
    with pytest.raises(DerivationError, match=f"W_h1: {coefficient} is undetermined: planted"):
        param_groups({"W_h1": torch.nn.Parameter(torch.ones(2, 2))}, rules, {"width": 1.0}, 1e-2,
                     optimizer=ADAM, graph=mlp(), base_betas=(0.9, 0.99))


def _mlp_groups(derived_for_optimizer, **kwargs):
    t = trace(MLP, lambda m: (torch.randn(2, 32),), (32, 64), {"x": "BF"})
    rules = parameterize(derive_for(t.graph, derived_for_optimizer), derived_for_optimizer)
    return t.param_groups(MLP(64), rules, {"width": 64}, 1e-2, 1e-8, base_betas=(0.9, 0.99), reference=t.bases, **kwargs)


def test_param_groups_require_the_optimizer_they_are_derived_for():
    with pytest.raises(TypeError, match="optimizer"):
        _mlp_groups(ADAM)
    with pytest.raises(TypeError, match="optimizer"):
        param_groups({}, {}, {}, 1e-2, base_betas=(0.9, 0.99))


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=lambda o: o.name)
def test_every_group_carries_a_snapshot_of_its_descriptor(optimizer):
    """The groups run a copy taken when they are built: changing the descriptor after reaches none of them."""
    groups = _mlp_groups(optimizer, optimizer=optimizer)
    assert groups and all(g["optimizer"] == optimizer and g["optimizer"] is not optimizer for g in groups)
    assert len({id(g["optimizer"]) for g in groups}) == 1


def test_engine_optimizer_refuses_groups_without_a_descriptor_or_derived_for_different_optimizers():
    adam, sgd = _mlp_groups(ADAM, optimizer=ADAM), _mlp_groups(SGD, optimizer=SGD)
    bare = {k: v for k, v in adam[0].items() if k != "optimizer"}
    with pytest.raises(ValueError, match="carries no 'optimizer' descriptor"):
        EngineOptimizer([bare])
    with pytest.raises(ValueError, match="derived for sgd but group .* for adam"):
        EngineOptimizer([adam[0], sgd[1]])
    optimizer = EngineOptimizer([adam[0]])
    with pytest.raises(ValueError, match="carries no 'optimizer' descriptor"):
        optimizer.add_param_group(bare)
    with pytest.raises(ValueError, match="derived for sgd but group .* for adam"):
        optimizer.add_param_group(sgd[1])
    optimizer.add_param_group(adam[1])
    assert len(optimizer.param_groups) == 2


def _muon(name, **settings):
    out = MUON.with_settings(**settings)
    out.name = name
    return out


def _renamed(optimizer, name):
    out = copy.deepcopy(optimizer)
    out.name = name
    return out


def test_rules_carry_the_contract_derive_for_recorded():
    d = derive_for(mlp(), SGD)
    rules = parameterize(d, SGD)
    assert set(d.contract) == {name for name, rule in rules.items() if rule.lr is not None}
    assert all(rules[name].contract == contract and contract.optimizer == "sgd" for name, contract in d.contract.items())
    assert derive(mlp()).contract is None
    assert all(rule.contract is None for rule in parameterize(derive(mlp()), SGD).values())


def test_parameterize_refuses_a_derivation_for_another_optimizer():
    """What a derivation read of its optimizer (update structures, eps sizes, its contract: `parameterization.refusal`)
    is refused for one setting it otherwise."""
    with pytest.raises(ValueError, match="derived for adam, which reads its structures otherwise than muon: derive it "
                                         "again with derive_for\\(graph, muon\\)"):
        parameterize(derive_for(mlp(), ADAM), MUON)
    with pytest.raises(ValueError, match="its eps are sized for sgd, not adam"):
        parameterize(derive_for(mlp(), SGD), ADAM)


@pytest.mark.parametrize("other, was, now", [
    (_muon("muon_polar", orthogonaliser="exact_polar"), "orthogonaliser=.*NEWTON_SCHULZ", "orthogonaliser=.*EXACT_POLAR"),
    (_muon("muon_heavy", form="heavy_ball"), "form=.*NESTEROV", "form=.*HEAVY_BALL"),
    (_muon("muon", momentum=0.9), "momentum=0.95", "momentum=0.9")], ids=["exact_polar", "heavy_ball", "same_name"])
def test_parameterize_refuses_a_muon_variant(other, was, now):
    """Read alike by `structure_mismatch` (its four structure reads), a variant's capture data and premises differ: its
    orthogonaliser's proof and spectrum (exact polar vs the quintic), its momentum form, or its momentum under the
    same name."""
    d = derive_for(mlp(), MUON)
    assert solve.structure_mismatch(d, other) is None
    same = " \\(another descriptor of that name, or one changed since\\)" if other.name == "muon" else ""
    with pytest.raises(ValueError, match=f"the derivation was derived for muon{same}, whose transform: .*{was}.* is "
                                         f"{other.name}'s transform: .*{now}.*: derive again with "
                                         f"parameterize\\(derive_for\\(graph, {other.name}\\), {other.name}\\)"):
        parameterize(d, other)


class Chain(calculus.Chain):    # the engine's class name, defined elsewhere (no bare `Chain(` in this module means the engine's)
    def eps(self, r, alpha):
        return super().eps(r, alpha) - Mono.of(width=1)


class Shifted(calculus.Chain):
    """A descriptor whose lr reads a field of its own."""
    def __init__(self, shift: int):
        super().__init__(ADAM.transform, "shifted")
        self.shift = shift

    def lr(self, r, alpha):
        return super().lr(r, alpha) - Mono.of(width=self.shift)


class PeakSized(calculus.Chain):
    def sized_by_peak(self, param, geometry):
        return True


@pytest.mark.parametrize("hooked, hook", [(Chain(ADAM.transform, "adam"), "eps"),
                                          (PeakSized(ADAM.transform, "adam"), "sized_by_peak")],
                         ids=["same_qualname", "unlisted_hook"])
def test_parameterize_refuses_a_descriptor_whose_methods_are_defined_elsewhere(hooked, hook):
    """Where each method is defined is part of the contract: a subclass of the engine's class name in another module, and
    an override of any hook, not only lr / eps / weight decay."""
    with pytest.raises(ValueError, match=f"derived for adam \\(another descriptor of that name, or one changed since\\), "
                                         f"whose {hook}: tensor_engine\\.calculus\\.\\w+\\.{hook} is adam's {hook}: "
                                         f"{__name__}\\.\\w+\\.{hook}"):
        parameterize(derive_for(mlp(), ADAM), hooked)


def test_parameterize_refuses_a_transform_of_the_engines_name_defined_elsewhere():
    with mock.patch.object(calculus, "_TRANSFORMS", list(calculus._TRANSFORMS)):    # registered for this test only
        @dataclasses.dataclass(frozen=True)
        class Elementwise(calculus.Elementwise):    # the engine's transform name, defined elsewhere
            def entry(self, g, fi, fo):
                return super().entry(g, fi, fo) + Mono.of(width=1)
    with pytest.raises(ValueError, match="derived for adam \\(another descriptor of that name, or one changed since\\), "
                                         "whose transform: .*tensor_engine\\.calculus\\.Elementwise\\(.* is adam's transform: "
                                         f".*{__name__}\\..*Elementwise\\("):
        parameterize(derive_for(mlp(), ADAM), calculus.Chain(Elementwise(), "adam"))


def _factory_lr(shift: int):
    """A descriptor class from one factory: its lr shifted by a width power it captures (one qualified name for all)."""
    class Shifting(calculus.Chain):
        def lr(self, r, alpha):
            return super().lr(r, alpha) - Mono.of(width=shift)
    return Shifting(ADAM.transform, "factory")


def _partial_lr(shift: int):
    """As `_factory_lr`, the shift a `functools.partial`'s argument."""
    class Partial(calculus.Chain):
        offset = staticmethod(functools.partial(Fraction, shift))

        def lr(self, r, alpha):
            return super().lr(r, alpha) - Mono.of(width=self.offset())
    return Partial(ADAM.transform, "partial")


class RulesField(calculus.Chain):
    """A descriptor (not an `Assignment`) whose overridden lr reads its own field named ``rules``."""
    def __init__(self, rules: int):
        super().__init__(ADAM.transform, "rules")
        self.rules = rules

    def lr(self, r, alpha):
        return super().lr(r, alpha) - Mono.of(width=self.rules)


@pytest.mark.parametrize("build", [_factory_lr, _partial_lr, RulesField], ids=["closure", "partial", "rules_field"])
def test_a_rule_input_a_name_does_not_show_is_part_of_the_contract(build):
    """Callables of one qualified name differ by what they capture (a closure, a partial's arguments), and a field
    named ``rules`` is skipped on an `Assignment` only: each shift changes the derived lr and is refused."""
    graph = mlp()
    zero, one = build(0), build(1)
    assert parameterize(derive_for(graph, zero), zero)["W_h1"].lr != parameterize(derive_for(graph, one), one)["W_h1"].lr
    with pytest.raises(ValueError, match="whose .* is .*'s "):
        parameterize(derive_for(graph, zero), one)


def _shifted_manifold(shift: int):
    """A sphere from one factory whose step entry an override shifts by a captured width power: fields and qualified
    name alike for every shift, so only the manifold's methods tell them apart."""
    @dataclasses.dataclass(frozen=True)
    class Shifted(calculus.Manifold):
        def step_entry(self, r, alpha, inner):
            return super().step_entry(r, alpha, inner) - Mono.of(width=shift)
    with mock.patch.object(calculus, "_TRANSFORMS", list(calculus._TRANSFORMS)):
        return calculus.Assignment([(lambda param, geometry: True, ADAM, Shifted("matrix", "normalized"))],
                                   f"shifted{shift}")


def test_a_manifolds_methods_are_part_of_the_contract():
    zero, one = _shifted_manifold(0), _shifted_manifold(1)
    d = derive_for(mlp(), zero)
    r = d.params["W_h1"]
    recorded, asked = (calculus.update_contract(o, r.param, r.geometry).update for o in (zero, one))
    assert [a.split(":")[0] for a, b in zip(recorded, asked) if a != b] == ["manifold hooks"]
    with pytest.raises(ValueError, match="whose manifold hooks: .* is shifted1's manifold hooks"):
        parameterize(d, one)


def _lambda_lr(shift):
    """One factory class whose lr reads a captured function: lambdas of one qualified name, different bodies."""
    class Reading(calculus.Chain):
        def lr(self, r, alpha):
            return super().lr(r, alpha) - Mono.of(width=shift())
    return Reading(ADAM.transform, "lambda")


class Config:
    def __init__(self, shift):
        self.value = shift

    def shift(self):
        return self.value


def _bound_lr(shift):
    """As `_lambda_lr`, the function a method bound to a config holding the shift."""
    return _lambda_lr(Config(shift).shift)


SHIFT = 0


class Global(calculus.Chain):
    """A descriptor whose lr reads a module global."""
    def lr(self, r, alpha):
        return super().lr(r, alpha) - Mono.of(width=SHIFT)


class Holder:
    shift = 0


class OtherClass(calculus.Chain):
    """A descriptor whose lr reads another class's attribute."""
    def lr(self, r, alpha):
        return super().lr(r, alpha) - Mono.of(width=Holder.shift)


@pytest.mark.parametrize("kind", ["lambda", "bound", "global", "class"])
def test_what_a_user_function_reads_is_part_of_the_contract(kind, monkeypatch):
    """Lambdas of one qualified name (their code), a bound method (its object), a module global and another class's
    attribute: each changes the derived lr, and each change is refused."""
    graph = mlp()
    if kind in ("lambda", "bound"):
        zero, one = ((_lambda_lr(lambda: 0), _lambda_lr(lambda: 1)) if kind == "lambda"
                     else (_bound_lr(0), _bound_lr(1)))
        d_zero = derive_for(graph, zero)
        lr_zero = parameterize(d_zero, zero)["W_h1"].lr
    else:       # one descriptor; the global or class attribute changes after its derivation
        zero = one = Global(ADAM.transform, "global") if kind == "global" else OtherClass(ADAM.transform, "class")
        d_zero = derive_for(graph, zero)
        lr_zero = parameterize(d_zero, zero)["W_h1"].lr
        monkeypatch.setattr(*((sys.modules[__name__], "SHIFT") if kind == "global" else (Holder, "shift")), 1)
    assert lr_zero != parameterize(derive_for(graph, one), one)["W_h1"].lr
    with pytest.raises(ValueError, match="whose .* is .*'s "):
        parameterize(d_zero, one)


CONFIG = types.ModuleType("contract_config")     # a user module whose attribute a descriptor's lr reads
CONFIG.SHIFT = 0


def _inner_shift():
    return SHIFT


def _outer_shift():
    return _inner_shift()       # the shift two globals deep


@functools.lru_cache(maxsize=None)
def _cached_shift(key):
    return SHIFT + key - key


class Step(enum.Enum):
    ONE = 1

    def shift(self):
        return SHIFT


class Reads(calculus.Chain):
    """A descriptor whose lr reads ``read()``: a module attribute, a helper's global, a cached function, an enum's
    method."""
    read = None

    def lr(self, r, alpha):
        return super().lr(r, alpha) - Mono.of(width=type(self).read())


@pytest.mark.parametrize("read, patch", [
    (lambda: CONFIG.SHIFT, (CONFIG, "SHIFT")), (_outer_shift, None), (lambda: _cached_shift(0), None),
    (lambda: Step.ONE.shift(), None)], ids=["module_attribute", "two_globals_deep", "lru_cache", "enum_method"])
def test_what_a_user_function_reads_through_globals_is_part_of_the_contract(read, patch, monkeypatch):
    """Each reading changes after the derivation (the shift a module attribute, else the global ``SHIFT``): the lr
    the derivation renders moves, and executing its rules under the changed descriptor is refused."""
    monkeypatch.setitem(sys.modules, "contract_config", CONFIG)
    reads = type("Reads", (Reads,), {"read": staticmethod(read)})(ADAM.transform, "reads")
    graph = mlp()
    d = derive_for(graph, reads)
    lr = parameterize(d, reads)["W_h1"].lr
    _cached_shift.cache_clear()
    monkeypatch.setattr(*(patch or (sys.modules[__name__], "SHIFT")), 1)
    assert lr != parameterize(derive_for(graph, reads), reads)["W_h1"].lr
    with pytest.raises(ValueError, match="whose .* is reads's "):
        parameterize(d, reads)


def test_a_user_functions_digest_ignores_where_its_code_sits():
    """The same body compiled at another file and line digests alike; another body does not."""
    first, moved, other = (types.FunctionType(compile(source, name, "exec").co_consts[0], {})
                           for source, name in (("def f():\n    return 1\n", "a.py"),
                                                ("\n\n\ndef f():\n    return 1\n", "b.py"),
                                                ("def f():\n    return 2\n", "a.py")))
    assert calculus._digest(first) == calculus._digest(moved) != calculus._digest(other)


def test_an_auto_rank_is_no_rank_its_reading_happened_to_give():
    """Muon with its rank read off the counts (rank="auto") and Muon pinned to the resolved value read differently
    (`Optimizer.rank_reading`): the derivation's premises differ, so the contracts do."""
    t = _mlp_trace()
    auto = _muon("muon_auto", rank="auto")
    d = derive_for(t.graph, auto)
    name = next(n for n, r in d.params.items() if r.mu is not None and auto.rank_reading(r.param, r.geometry))
    r = d.params[name]
    pinned = _muon("muon_pinned", rank=auto.transform_for(r.param, r.geometry).rank)
    assert pinned.rank_reading(r.param, r.geometry) != auto.rank_reading(r.param, r.geometry)
    with pytest.raises(ValueError, match="whose rank reading: .* is muon_pinned's rank reading"):
        parameterize(d, pinned)


class BiaslessMLP(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.inp, self.out = torch.nn.Linear(32, width, bias=False), torch.nn.Linear(width, 10, bias=False)

    def forward(self, x):
        return self.out(torch.relu(self.inp(x)))


def test_a_vector_rule_no_parameter_runs_is_no_part_of_the_contract():
    """A biasless, matrix-only MLP: a descriptor changing only the vector rule renders and executes Adam's
    derivation (the engine's own descriptor reads only each parameter's resolved transform)."""
    t = trace(BiaslessMLP, lambda m: (torch.randn(2, 32),), (32, 64), {"x": "BF"})
    assert all(p.is_matrix for p in t.graph.params.values())
    vectors = copy.deepcopy(ADAM)
    vectors.name, vectors.vectors = "adam_sgd_vectors", SGD.transform.vectors()
    assert vectors.vectors != ADAM.vectors
    d = derive_for(t.graph, ADAM)
    assert parameterize(d, vectors) == parameterize(d, ADAM)
    groups = t.param_groups(BiaslessMLP(64), parameterize(d, ADAM), {"width": 64}, 1e-2, 1e-8, optimizer=vectors,
                            base_betas=(0.9, 0.99), reference=t.bases)
    assert {g["name"] for g in groups} == {"inp.weight", "out.weight"}


class Shift(int):
    """A user number whose own state its repr does not show."""


class Values:
    """A user object with a `tolist` and other state."""
    def __init__(self, hidden):
        self.hidden = hidden

    def tolist(self):
        return [1]


@pytest.mark.parametrize("build", [lambda h: setattr(shift := Shift(1), "hidden", h) or shift, Values],
                         ids=["number_subclass", "tolist"])
def test_a_user_objects_hidden_state_is_part_of_the_contract(build):
    """A user number subclass or a user object with `tolist` is described by its state too, not only by its repr or
    its list."""
    r = derive_for(mlp(), ADAM).params["W_h1"]
    contracts = []
    for hidden in (0, 1):
        held = copy.deepcopy(ADAM)
        held.extra = build(hidden)
        contracts.append(calculus.update_contract(held, r.param, r.geometry).update)
    assert contracts[0] != contracts[1]


def test_descriptor_state_the_contract_cannot_record_is_refused():
    opaque = copy.deepcopy(ADAM)
    opaque.extra = threading.Lock()     # no fields, no repr of its state
    with pytest.raises(calculus.Unrecordable, match="cannot record a _thread.lock held by the descriptor"):
        derive_for(mlp(), opaque)


def test_param_groups_refuse_a_descriptor_field_changed_after_render():
    """A field only an overridden hook reads (not the transform's) is part of the descriptor's contract."""
    t = _mlp_trace()
    shifted = Shifted(0)
    rules = parameterize(derive_for(t.graph, shifted), shifted)
    _groups(t, rules, shifted)
    shifted.shift = 1
    with pytest.raises(ValueError, match="whose descriptor: .*shift=0.* is shifted's descriptor: .*shift=1"):
        _groups(t, rules, shifted)


@pytest.mark.parametrize("equal", [_renamed(ADAM, "adam_copy"),
                                   calculus.Chain(ADAM.transform, "adam_clocked", memory_clocks=MemoryClocks(B - D, B - D))],
                         ids=["renamed", "declared_horizon_clocks"])
def test_an_equal_contract_under_another_name_renders_and_executes(equal):
    """A copy under another name, and Adam declaring its slow memory's own clocks (both on the horizon B/D), are Adam's
    contract: rendered and executed alike."""
    t = _mlp_trace()
    d = derive_for(t.graph, ADAM)
    assert parameterize(d, equal) == parameterize(d, ADAM)
    rules = parameterize(d, ADAM)
    assert _groups(t, rules, equal) == _groups(t, rules, ADAM)


def _mlp_trace():
    return trace(MLP, lambda m: (torch.randn(2, 32),), (32, 64), {"x": "BF"})


def _groups(t, rules, optimizer):
    torch.manual_seed(0)
    groups = t.param_groups(MLP(64), rules, {"width": 64}, 1e-2, 1e-8, optimizer=optimizer, base_betas=(0.9, 0.99),
                            reference=t.bases)
    return [{k: v for k, v in g.items() if k not in ("params", "optimizer")} for g in groups]


def test_param_groups_refuse_rules_rendered_for_another_optimizer():
    t = _mlp_trace()
    rules = parameterize(derive_for(t.graph, SGD), SGD)
    with pytest.raises(ValueError, match="derived for sgd, whose transform: .*Identity\\(.* is adam's "
                                         "transform: .*Elementwise\\(.*: derive again with "
                                         "parameterize\\(derive_for\\(graph, adam\\), adam\\)"):
        _groups(t, rules, ADAM)


def test_param_groups_refuse_a_descriptor_changed_after_render():
    """The contract is recorded as the derivation read it: the same descriptor object, changed since, is another."""
    t = _mlp_trace()
    mutable = _renamed(ADAM, "mutable")
    rules = parameterize(derive_for(t.graph, mutable), mutable)
    _groups(t, rules, mutable)
    mutable.transform = MUON.transform
    with pytest.raises(ValueError, match="derived for mutable \\(another descriptor of that name, or one changed "
                                         "since\\), whose transform: .*Elementwise.* is mutable's transform: .*Orthogonal"):
        _groups(t, rules, mutable)


def test_param_groups_refuse_a_method_overridden_on_the_instance_after_render():
    t = _mlp_trace()
    overridden = _renamed(ADAM, "overridden")
    rules = parameterize(derive_for(t.graph, overridden), overridden)
    overridden.lr = types.MethodType(lambda self, r, alpha: calculus.Optimizer.lr(self, r, alpha) - Mono.of(width=1),
                                     overridden)
    with pytest.raises(ValueError, match="whose lr: tensor_engine\\.calculus\\.Optimizer\\.lr is overridden's lr: "
                                         f"{__name__}\\..*<lambda>"):
        _groups(t, rules, overridden)


def test_param_groups_refuse_rules_without_a_contract():
    """derive() without an optimizer records no contract: its rules render for display, never execute."""
    t = _mlp_trace()
    with pytest.raises(ValueError, match="records no optimizer contract \\(rendered from derive\\(\\) without an "
                                         "optimizer, or loaded from data without one\\).*derive again with "
                                         "parameterize\\(derive_for\\(graph, muon\\), muon\\)"):
        _groups(t, parameterize(derive(t.graph), MUON), MUON)


def _loaded(t, optimizer, contract=True):
    d = derive_for(t.graph, optimizer)
    data = json.loads(json.dumps(export_rules(d, parameterize(d, optimizer), optimizer=optimizer,
                                              base_sizes={"width": 32})))
    if not contract:
        for parameter in data["parameters"].values():
            parameter["contract"] = None
    return load_rules(data).rules


def test_loaded_rules_execute_under_their_contract_only():
    t = _mlp_trace()
    assert _groups(t, _loaded(t, SGD), SGD) == _groups(t, parameterize(derive_for(t.graph, SGD), SGD), SGD)
    with pytest.raises(ValueError, match="derived for sgd, whose transform: .* is adam's transform"):
        _groups(t, _loaded(t, SGD), ADAM)
    with pytest.raises(ValueError, match="records no optimizer contract"):
        _groups(t, _loaded(t, SGD, contract=False), SGD)
