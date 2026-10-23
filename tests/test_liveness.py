"""Index-level liveness (`liveness`) against autograd: at a generic point (every parameter random, random inputs, a
random linear functional of a random subset of the roots' entries), an index is predicted demanded iff its gradient is
nonzero, and a parameter copy predicted live iff its gradient is."""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import pytest
import torch

from tensor_engine import roles
from tensor_engine.liveness import liveness
from tensor_engine.model_zoo import models
from tensor_engine.parameterize import Rule
from tensor_engine.exponents import ONE
from tensor_engine.primitives.base import lead_shape
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.validate import _draw_inputs

BATCH, SEQ = 2, 5


def generic_model(graph, size: int = 4, depth: int = 2, seed: int = 0):
    """A float64 `GraphModel` of ``graph`` at a generic point: every dim ``size``, each stream ``depth`` blocks, every
    parameter drawn from a standard normal (zero-initialised ones included) and free multipliers 1."""
    rules = {name: Rule(name, "check", ONE, ONE, ONE if p.trainable else None, ONE if p.trainable else None,
                        plain_step=True) for name, p in graph.params.items()}
    shape = Shape({d: size for d in graph.dims}, dict.fromkeys(graph.scaling_axes, 1.0), {s: depth for s in roles.blocks(graph)})
    torch.manual_seed(seed)
    model = GraphModel(graph, None, rules, shape).double()
    model.factors = {op.output.name: 1.0 for op in graph.free_scales}
    with torch.no_grad():
        for p in model.params.values():
            p.normal_()
    return model, _draw_inputs(graph, shape, BATCH, SEQ)


def autograd_support(model, inputs, roots, seed: int):
    """Per (tensor, layer): which non-feature indices have a nonzero gradient of a random functional of ``roots``'
    demanded entries; per parameter copy: whether its gradient is nonzero."""
    model.tape = []
    model(None, inputs=inputs)
    tape, model.tape = model.tape, None
    gen = torch.Generator().manual_seed(seed)
    loss = 0
    for op, layer, xs, out in tape:
        if out.requires_grad:
            out.retain_grad()
    for name, mask in roots.items():
        out = [out for op, _, _, out in tape if op.output.name == name][-1]
        lead = lead_shape(graph_tensor(model, name), out.shape)
        weights = torch.randn(out.shape, generator=gen, dtype=out.dtype)
        keep = mask.reshape(*lead, *[1] * (out.dim() - len(lead)))
        loss = loss + (out * weights * keep).sum()
    loss.backward()
    support = {}
    for op, layer, xs, out in tape:
        lead = lead_shape(op.output, out.shape)
        grad = torch.zeros(out.shape, dtype=out.dtype) if out.grad is None else out.grad
        nonzero = grad.reshape(*lead, -1).ne(0).any(-1) if grad.numel() else torch.zeros(lead, dtype=torch.bool)
        key = (op.output.name, layer)
        support[key] = nonzero if key not in support else support[key] | nonzero
    params = {k: p.grad is not None and bool(p.grad.ne(0).any()) for k, p in model.params.items() if p.requires_grad}
    return support, params


def graph_tensor(model, name):
    return model.graph.tensors[name]


def random_roots(model, inputs, seed: int):
    """Each loss / returned tensor demanded at a random nonempty subset of its non-feature indices."""
    model.tape = []
    with torch.no_grad():
        model(None, inputs=inputs)
    tape, model.tape = model.tape, None
    gen = torch.Generator().manual_seed(seed)
    roots = {}
    for t in {t for t in (*model.graph.loss_inputs, *model.graph.return_inputs) if t.producer is not None}:
        out = [out for op, _, _, out in tape if op.output is t][-1]
        lead = lead_shape(t, out.shape)
        mask = torch.rand(lead, generator=gen) < 0.5
        mask.view(-1)[torch.randint(mask.numel(), (1,), generator=gen)] = True
        roots[t.name] = mask
    return roots


def assert_exact(graph, seed: int = 0, exact: bool = True, **kwargs):
    """Predicted-dead entries and parameter copies have exactly zero gradient; with ``exact`` (every op analytic, so
    no Jacobian entry vanishes on a set of positive measure), predicted-live ones have a nonzero one."""
    model, inputs = generic_model(graph, seed=seed, **kwargs)
    roots = random_roots(model, inputs, seed)
    live = liveness(model, inputs=inputs, roots=roots)
    support, params = autograd_support(model, inputs, roots, seed)
    for key, grad in support.items():
        predicted = live.tensors[key]
        assert torch.equal(predicted, grad) if exact else not (grad & ~predicted).any(), (key, predicted, grad)
    for key, nonzero in params.items():
        assert nonzero <= live.params[key] and (live.params[key] == nonzero or not exact),             (key, live.params[key], nonzero, live.reasons.get(key))
    return live


GRAPHS = {      # name -> (graph, every op analytic)
    "mlp_gelu": (lambda: models.mlp(act="gelu"), True),
    "mlp_relu": (lambda: models.mlp(), False),
}


@pytest.mark.parametrize("name", sorted(GRAPHS))
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_demand_matches_autograd(name, seed):
    build, exact = GRAPHS[name]
    assert_exact(build(), seed, exact)
