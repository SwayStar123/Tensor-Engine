"""Geometry presets: unit scaling, HyperP, nGPT and their synthesis, each derived by the engine."""
import pytest
import torch

from tensor_engine import Mono, derive_for, parameterize
from tensor_engine.calculus import Chain, Orthogonal
from tensor_engine.capture import GRADIENT_MEAN_SHARE, Law, input_laws
from tensor_engine.geometry import PRESETS
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.torch_optim import EngineOptimizer

from tensor_engine.model_zoo.models import deep_transformer

HIDDEN = ["W_q", "W_k", "W_v", "W_o", "W_up", "W_down"]


def derived(preset: str):
    geometry = PRESETS[preset]
    graph = deep_transformer(stream=geometry.stream)
    d = derive_for(graph, geometry.optimizer, init_independent_of=("depth",))
    return graph, d, parameterize(d, geometry.optimizer, geometry.gauge)


@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_every_preset_derives_cleanly(preset):
    _, d, rules = derived(preset)
    assert d.issues == [] and d.lazy() == {}
    assert set(rules) >= set(HIDDEN)


def test_normalized_stream_derives_ngpt_step_as_residual_multiplier():
    """nGPT's eigen learning rate is the branch multiplier of a unit-RMS stream: the engine gives it
    init ~ 1/L (nGPT hand-sets alpha ~ 1/n_layers), free although inits are fixed across depth."""
    _, d, rules = derived("ngpt")
    for step in ("step_attn", "step_mlp"):
        assert d.params[step].sigma == Mono.of(depth=-1)


def test_normalized_stream_capture_uses_derived_steps_and_reports_obligations():
    graph = deep_transformer(stream=PRESETS["ngpt"].stream)
    d = derive_for(graph, Chain(Orthogonal(rank="one"), "rank_one"), init_independent_of=("depth",))
    laws = input_laws(graph, {name: d.trained(name) for name in graph.tensors}, d.evaluated_factors,
                      {name: p.sigma for name, p in d.params.items()})
    assert laws["res_attn"] is Law.FRAME
    assert laws["res_mlp"] is Law.FRAME
    assert d.capture["W_o"].law is Law.MEAN
    assert d.capture["W_o"].population.stated == (GRADIENT_MEAN_SHARE,)


def test_normalized_stream_capture_uses_accumulated_not_initial_step_scale():
    """Capture concerns the trained learned-step value, so an accumulated leading step changes the joined law."""
    from copy import deepcopy
    from dataclasses import replace

    from tensor_engine.capture import _trained_param_scales

    graph = deep_transformer(stream=PRESETS["ngpt"].stream)
    d = derive_for(graph, Chain(Orthogonal(rank="one"), "rank_one"), init_independent_of=("depth",))
    name = "step_attn"
    init = d.params[name].sigma
    accumulated = Mono.of(depth=1)
    assert init == Mono.of(depth=-1)
    trained = deepcopy(d)
    trained.scales[name] = replace(trained.scales[name], grown=accumulated)
    init_scales = {name: p.sigma for name, p in d.params.items() if p.sigma is not None}
    trained_scales = _trained_param_scales(trained)
    assert trained_scales[name] == accumulated
    laws_at_init = input_laws(graph, d.forward, d.evaluated_factors, init_scales)
    laws_after_training = input_laws(graph, d.forward, d.evaluated_factors, trained_scales)
    assert laws_at_init["res_attn"] is Law.FRAME
    assert laws_after_training["res_attn"] is Law.UNKNOWN


def test_hyperp_mixes_structures_per_parameter():
    """HyperP: MuonH (flat updates) for hidden matrices, AdamH (sign-like) for the head, the token
    embedding off the sphere with plain Adam (so it keeps an eps and a weight decay)."""
    _, d, rules = derived("hyperp")
    assert all(d.params[w].structure == "flat" for w in HIDDEN)
    assert d.params["unembed"].structure == "sign"
    # relative steps are width-independent; the damping inside each direction (Muon's ||G||, Adam's
    # sqrt(v)) still needs an eps, which tracks the stored gradient: width-independent here
    assert all(rules[w].lr.get("width") == 0 and rules[w].eps.get("width") == 0 for w in HIDDEN + ["unembed"])
    assert rules["embed"].eps is not None and rules["embed"].weight_decay is not None


def test_unit_gauge_keeps_stored_weights_at_unit_scale():
    _, _, rules = derived("unit")
    assert all(rules[w].init_std == Mono() for w in HIDDEN + ["embed", "unembed"])
    assert rules["W_up"].multiplier == Mono.of(width="-1/2")


@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_every_preset_trains_and_keeps_its_spheres(preset):
    geometry = PRESETS[preset]
    graph, d, rules = derived(preset)
    base = {"vocab": 32, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32}
    torch.manual_seed(0)
    model = GraphModel(graph, d, rules, Shape(base, {"width": 2.0, "depth": 1.0}, {"stream": 2}), unit=geometry.unit)
    groups = param_groups(model, 1e-2, 1e-8, optimizer=geometry.optimizer)
    opt = EngineOptimizer(groups)
    tokens = torch.randint(0, 32, (2, 8))
    radii = {}
    for g in groups:
        if g["sphere"]:
            p = g["params"][0]
            m = p.detach().view(p.shape[:g["out_ndim"]].numel(), -1)
            radii[g["name"]] = EngineOptimizer._norms(m, g["per"], g["side"]).clone()
    losses = []
    for _ in range(5):
        (logits,), _ = model(tokens)
        loss = loss_fn([logits], tokens)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert all(torch.isfinite(torch.tensor(losses))) and losses[-1] < losses[0]
    for g in groups:
        if g["name"] in radii:
            p = g["params"][0]
            m = p.detach().view(p.shape[:g["out_ndim"]].numel(), -1)
            assert torch.allclose(EngineOptimizer._norms(m, g["per"], g["side"]), radii[g["name"]], rtol=1e-4)
    expects_spheres = any(geometry.optimizer.manifold_for(r.param, r.geometry) is not None for r in d.params.values())
    assert bool(radii) == expects_spheres
