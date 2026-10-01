"""One param-group builder (`torch_bridge.param_groups`) for engine graphs and traced nn.Modules alike."""
import pytest
import torch
import torch.nn.functional as F

from tensor_engine import ADAM, Sphere, derive_for, parameterize
from tensor_engine.frontend import trace
from tensor_engine.geometry import PRESETS
from tensor_engine.torch_bridge import param_groups
from tensor_engine.torch_optim import EngineOptimizer

from .models import deep_transformer
from .torch_models import GPT

TOKENS = lambda m: (torch.randint(0, 64, (2, 16)),)  # noqa: E731
ROW_SPHERE = Sphere(ADAM, per="row", step="raw")     # nGPT's optimizer on a prenorm model


def traced_gpt(optimizer):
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
    t.init_(model, rules, 64, depths={"depth": 2})
    groups = t.param_groups(model, rules, 64, 1e-2, 1e-8, depths={"depth": 2}, optimizer=optimizer)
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


def test_embedding_stored_transposed_keeps_each_token_vector_on_the_sphere():
    """nn.Embedding stores (vocab, d) while the engine's weight is (d, vocab): a per-row sphere on the
    stream side (fan-out vectors, nGPT) must normalise each token's d-vector, i.e. torch rows."""
    t, rules = traced_gpt(ROW_SPHERE)
    assert "wte.weight" in t.transposed and "h.0.c_fc.weight" not in t.transposed
    model = GPT(64, n_layer=2)
    groups = {g["name"]: g for g in t.param_groups(model, rules, 64, 1e-2, depths={"depth": 2}, optimizer=ROW_SPHERE)}
    wte = groups["wte.weight"]
    assert (wte["side"], wte["out_ndim"]) == ("in", 1)          # rows of the (vocab, d) storage
    assert groups["h.0.c_out.weight"]["side"] == "out"           # writes the stream: fan-out vectors


def test_graph_model_groups_are_the_bridge_groups():
    from tensor_engine.torch_model import GraphModel, Shape, param_groups as model_groups
    geometry = PRESETS["ngpt"]
    graph = deep_transformer(stream=geometry.stream)
    d = derive_for(graph, geometry.optimizer, init_independent_of=("depth",))
    rules = parameterize(d, geometry.optimizer, geometry.gauge)
    base = {"vocab": 32, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32}
    model = GraphModel(graph, d, rules, Shape(base, {"width": 2.0, "depth": 2.0}, {"stream": 2}))
    direct = param_groups(model.params, rules, model.shape.ratios, 1e-2, 1e-8, optimizer=geometry.optimizer,
                          graph=graph, engine_name=lambda key: key.rsplit("__", 1)[0])
    assert model_groups(model, 1e-2, 1e-8, optimizer=geometry.optimizer) == direct
    with pytest.raises(ValueError):
        param_groups(model.params, rules, model.shape.ratios, 1e-2, optimizer=geometry.optimizer,
                     engine_name=lambda key: key.rsplit("__", 1)[0])
