"""One param-group builder (`torch_bridge.param_groups`) for engine graphs and traced nn.Modules alike."""
import json
from collections import defaultdict
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from tensor_engine import ADAM, SGD, Sphere, TrainingScale, derive_for, export_rules, load_rules, parameterize
from tensor_engine.calculus import MUON, Assignment, BaseHyperparameters
from tensor_engine.param_geometry import is_matrix, is_vector
from tensor_engine.frontend import trace
from tensor_engine.geometry import PRESETS
from tensor_engine.torch_bridge import param_groups, stream_sides
from tensor_engine.torch_optim import EngineOptimizer

from tensor_engine.model_zoo.models import deep_transformer, mlp
from tensor_engine.model_zoo.torch_models import GPT, Llama, MLP
from tests.cached import copied

TOKENS = lambda m: (torch.randint(0, 64, (2, 16)),)  # noqa: E731


def at_base(optimizer):
    """``optimizer`` at the base betas and eps the groups here render."""
    return optimizer.with_base((0.9, 0.99), 1e-8)


ROW_SPHERE = at_base(Sphere(ADAM, per="row", step="raw"))     # engine nGPT optimizer interpretation on a prenorm model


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
    optimizer = at_base(optimizer)
    t, rules = traced_gpt(optimizer)
    torch.manual_seed(0)
    model = GPT(64, n_layer=2)
    t.init_(model, rules, {"width": 64, "depth": 2})
    groups = t.param_groups(model, rules, {"width": 64, "depth": 2}, 1e-2, optimizer=optimizer)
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


def test_frozen_parameters_get_no_group():
    """A frozen weight (requires_grad=False, e.g. a LoRA base) is not optimised: no group, so EngineOptimizer never
    sees it."""
    optimizer = at_base(PRESETS["hyperp"].optimizer)
    t, rules = traced_gpt(optimizer)
    model = GPT(64, n_layer=2)
    frozen = {"h.0.c_attn.weight", "h.1.c_fc.weight"}
    for name, p in model.named_parameters():
        p.requires_grad_(name not in frozen)
    groups = t.param_groups(model, rules, {"width": 64, "depth": 2}, 1e-2, optimizer=optimizer)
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
    groups = {g["name"]: g for g in t.param_groups(model, rules, {"width": 64, "depth": 2}, 1e-2,
                                                   optimizer=ROW_SPHERE)}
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
    groups = t.param_groups(model, rules, {"width": 64, **depths}, 1e-2, optimizer=ROW_SPHERE)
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
    optimizer = at_base(geometry.optimizer)
    d = derive_for(graph, optimizer, init_independent_of=("depth",))
    rules = parameterize(d, optimizer, geometry.gauge)
    base = {"vocab": 32, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32}
    model = GraphModel(graph, d, rules, Shape(base, {"width": 2.0, "depth": 2.0}, {"stream": 2}))
    direct = param_groups(model.params, rules, model.shape.ratios, 1e-2, optimizer=optimizer,
                          graph=graph, engine_name=lambda key: key.rsplit("__", 1)[0])
    assert model_groups(model, 1e-2, optimizer=optimizer) == direct
    with pytest.raises(ValueError):
        param_groups(model.params, rules, model.shape.ratios, 1e-2, optimizer=optimizer,
                     engine_name=lambda key: key.rsplit("__", 1)[0])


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

    from tensor_engine import derive, parameterize
    t = trace(Table, lambda m: (torch.randn(2, 8, 16),), (32, 64), {"x": "BTF"})
    muon = at_base(MUON)
    rules = parameterize(derive(t.graph), muon)
    model = Table(32)
    groups = {g["name"]: g for g in t.param_groups(model, rules, {"width": 32}, 1e-3, optimizer=muon)}
    g = groups["pos"]
    p = g["params"][0]
    assert g["out_ndim"] == 2 and p.shape[:g["out_ndim"]].numel() == 8          # rows: the 8 positions


def test_weight_decay_rules_reach_the_groups_and_the_engine_optimizer():
    """``base_weight_decay`` x the rule's `Rule.weight_decay` per group (0 without it); a sphere's rule has none,
    so EngineOptimizer (which refuses decay on a sphere) takes the groups."""
    adam = at_base(ADAM)
    t, rules = traced_gpt(adam)
    model = GPT(64, n_layer=2)
    ratios = t.ratios({"width": 64, "depth": 2})
    groups = t.param_groups(model, rules, {"width": 64, "depth": 2}, 1e-2, optimizer=adam, base_weight_decay=0.1)
    for g in groups:
        assert g["weight_decay"] == 0.1 * rules[t.engine_name(g["name"])].weight_decay.value(ratios), g["name"]
    assert len({g["weight_decay"] for g in groups}) > 1                       # the rules differ between parameters
    free = EngineOptimizer(groups)
    assert [g["weight_decay"] for g in free.param_groups] == [g["weight_decay"] for g in groups]

    hyperp = at_base(PRESETS["hyperp"].optimizer)
    t, rules = traced_gpt(hyperp)
    groups = t.param_groups(model, rules, {"width": 64, "depth": 2}, 1e-2, optimizer=hyperp,
                            base_weight_decay=0.1)
    assert all(g["weight_decay"] == 0.0 for g in groups if g["sphere"])
    assert any(g["weight_decay"] > 0 for g in groups if not g["sphere"])
    EngineOptimizer(groups)


def test_no_base_weight_decay_is_no_decay_not_the_optimizers_default():
    """AdamW's own default (0.01) must not stand in for the rule: without ``base_weight_decay`` every group says 0."""
    t, rules = traced_gpt(at_base(ADAM))
    groups = t.param_groups(GPT(64, n_layer=2), rules, {"width": 64, "depth": 2}, 1e-2)
    assert all(g["weight_decay"] == 0.0 for g in groups)
    assert all(g["weight_decay"] == 0.0 for g in torch.optim.AdamW(groups).param_groups)


def test_groups_render_the_rules_recorded_base_and_an_undamped_step_reads_no_eps():
    """The betas and eps of a group are its rule's recorded base (`Rule.base`) scaled by the rule's clocks and eps
    exponent; a rule without eps (SGD) renders none."""
    base = ADAM.with_base((0.8, 0.95), 3e-9)
    t = trace(MLP, lambda m: (torch.randn(2, 32),), (32, 64), {"x": "BF"})
    rules = parameterize(derive_for(t.graph, base), base)
    ratios = t.ratios({"width": 64})
    groups = t.param_groups(MLP(64), rules, {"width": 64}, 1e-2, optimizer=base)
    for group in groups:
        rule = rules[t.engine_name(group["name"])]
        assert rule.base == base.base
        assert group["eps"] == pytest.approx(3e-9 * rule.eps.value(ratios), rel=1e-12)
        assert group["betas"] == pytest.approx((1 - 0.2 * rule.one_minus_beta1.value(ratios),
                                                1 - 0.05 * rule.one_minus_beta2.value(ratios)), rel=1e-12)
    sgd = parameterize(derive_for(t.graph, SGD), SGD)
    assert all(rule.eps is None for rule in sgd.values())
    groups = t.param_groups(MLP(64), sgd, {"width": 64}, 1e-2)
    assert groups and all("eps" not in g for g in groups)


def test_a_rules_recorded_base_round_trips_through_export_and_load():
    base = ADAM.with_base((0.8, 0.95), 3e-9)
    t = trace(MLP, lambda m: (torch.randn(2, 32),), (32, 64), {"x": "BF"})
    d = derive_for(t.graph, base)
    rules = parameterize(d, base)
    assert {rule.base for rule in rules.values()} == {base.base}
    loaded = load_rules(json.loads(json.dumps(export_rules(d, rules, optimizer=base, base_sizes=t.bases))))
    assert {name: rule.base for name, rule in loaded.rules.items()} == {name: rule.base for name, rule in rules.items()}
    model = MLP(64)
    assert t.param_groups(model, loaded.rules, {"width": 64}, 1e-2) == t.param_groups(model, rules, {"width": 64}, 1e-2)


def test_an_optimizer_with_another_base_than_the_rules_is_refused():
    t, rules = traced_gpt(ADAM)
    other = ADAM.with_base(ADAM.base.betas, ADAM.base.eps * 10)
    with pytest.raises(ValueError, match="the optimizer declares base .* the rule was derived at"):
        t.param_groups(GPT(64, n_layer=2), rules, {"width": 64, "depth": 2}, 1e-2, optimizer=other)


def test_a_stepped_rule_without_a_recorded_base_is_refused():
    t, rules = traced_gpt(ADAM)
    baseless = {name: replace(rule, base=None) for name, rule in rules.items()}
    with pytest.raises(ValueError, match="records no base betas and eps"):
        t.param_groups(GPT(64, n_layer=2), baseless, {"width": 64, "depth": 2}, 1e-2)


def test_optimizers_assigned_together_must_share_one_base():
    moved = MUON.with_base(MUON.base.betas, MUON.base.eps * 10)
    rules = [(is_vector, ADAM, None), (is_matrix, moved, None)]
    with pytest.raises(ValueError, match="declare different bases"):
        Assignment(rules, "mixed")
    with pytest.raises(ValueError, match="declare different bases"):
        Sphere(ADAM, edge=moved)
    agreed = Assignment([(is_vector, ADAM, None), (is_matrix, MUON, None)], "mixed").with_base((0.8, 0.95), 1e-9)
    assert agreed.base == BaseHyperparameters((0.8, 0.95), 1e-9)
    assert Sphere(ADAM, edge=MUON).with_base((0.8, 0.95), 1e-9).base == BaseHyperparameters((0.8, 0.95), 1e-9)


def test_absolute_batch_and_duration_targets_apply_sde_factors():
    base = {"batch": 8, "tokens": 1_000}
    t = trace(MLP, lambda m: (torch.randn(2, 32),), (32, 64), {"x": "BF"}, scale_bases=base)
    adam = ADAM.with_base(ADAM.base.betas, 1e-6)
    rules = parameterize(derive_for(t.graph, adam), adam, training=TrainingScale.weak_force())
    model = MLP(64)
    scale = {"width": 64, "batch": 32, "tokens": 8_000}
    ratios = {"width": 2, "batch": 4, "tokens": 8}
    groups = t.param_groups(model, rules, scale, base_lr=0.2, base_weight_decay=0.3)
    for group in groups:
        rule = rules[t.engine_name(group["name"])]
        assert group["lr"] == pytest.approx(0.2 * rule.lr.value(ratios))
        assert group["eps"] == pytest.approx(1e-6 * rule.eps.value(ratios))
        assert group["weight_decay"] == pytest.approx(0.3 * rule.weight_decay.value(ratios))


def test_target_scale_rejects_missing_and_unknown_axes():
    t = trace(MLP, lambda m: (torch.randn(2, 32),), (32, 64), {"x": "BF"},
              scale_bases={"batch": 8, "tokens": 1_000})
    rules = parameterize(derive_for(t.graph, ADAM), ADAM, training=TrainingScale.weak_force())
    model = MLP(64)
    with pytest.raises(ValueError, match="missing scaling axis 'tokens'"):
        t.param_groups(model, rules, {"width": 64, "batch": 32}, base_lr=0.2)
    with pytest.raises(ValueError, match="unknown scaling axis 'epochs'"):
        t.param_groups(model, rules, {"width": 64, "batch": 32, "tokens": 8_000, "epochs": 2},
                       base_lr=0.2)


def test_scale_bases_cannot_replace_a_traced_stack_base():
    with pytest.raises(ValueError, match="scaling axis 'depth' already has a base value"):
        trace(lambda w: GPT(w, n_layer=1), TOKENS, (32, 64), {"idx": "BT"},
              stacks={"h": "depth"}, scale_bases={"depth": 8})


def test_a_measurement_eps_re_decides_the_moving_beta_record_and_refuses_other_betas():
    """`validate._at_measurement_eps` moves trained Adam rules to the measurement eps with their `adam_clock_bound`
    record re-decided there, so they still render; rules derived at other betas are refused."""
    from tensor_engine.sde import clock_bound_record
    from tensor_engine.validate import _at_measurement_eps
    graph = mlp(depth=1, biases=False)
    rules = parameterize(derive_for(graph, ADAM), ADAM, training=TrainingScale.weak_force())
    assert all(clock_bound_record(ADAM.base.betas, ADAM.base.eps) in r.decided for r in rules.values())
    moved, optimizer = _at_measurement_eps(rules, ADAM, 1e-5)
    assert optimizer.base == BaseHyperparameters(ADAM.base.betas, 1e-5)
    for rule in moved.values():
        assert rule.base == optimizer.base and clock_bound_record(ADAM.base.betas, 1e-5) in rule.decided
    params = {name: torch.zeros(1, requires_grad=True) for name in moved}
    ratios = defaultdict(lambda: 1.0)       # every size at its base: each eps is the base times its rule's constant
    groups = param_groups(params, moved, ratios, 1e-3, optimizer=optimizer, graph=graph)
    assert all(group["eps"] == 1e-5 * moved[group["name"]].eps.value(ratios) for group in groups)
    with pytest.raises(ValueError, match="betas other than"):
        _at_measurement_eps(rules, ADAM.with_base((0.9, 0.999), 1e-12), 1e-5)
