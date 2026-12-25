"""The kill test's arms (data): models, constraints, shapes and the training task."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from tensor_engine import derive_for, parameterize, lipschitz as L
from tensor_engine.calculus import Assignment, Manifold, SpectralBall, Stiefel
from tensor_engine.dual import DUAL
from tensor_engine.model_zoo.models import deep_transformer, prenorm_mlp_stack
from tensor_engine.param_geometry import is_matrix, is_vector
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.torch_optim import EngineOptimizer

WIDTHS = (64, 128, 256, 512, 1024, 2048)        # d_model
SEEDS = (0, 1, 2)
HORIZON = 200                                   # the steps the bound is frozen for
STEPS = {2048: 25}                              # measured steps per width (default HORIZON): 2048 costs ~25 s a step
COMMON = 25                                     # the window every width is measured over
LR, EPS, BETAS = 0.02, 1e-12, (0.9, 0.99)
BATCH, PROBE, SEQ = 32, 64, 16

# every matrix on its constraint with raw norm-dual steps, every vector unconstrained with norm-dual steps
CONSTRAINTS = {"stiefel": Stiefel(step="raw"), "ball": SpectralBall(), "sphere": Manifold(step="raw")}
MODELS = {
    "mlp": (lambda: prenorm_mlp_stack(stream="normalized"), {"in": 16, "d_model": 64, "d_ff": 128, "out": 8}),
    "tf": (lambda: deep_transformer(stream="normalized", scale_heads=False),
           {"vocab": 64, "d_model": 64, "heads": 4, "head_dim": 16, "d_ff": 128}),
    "tf_heads": (lambda: deep_transformer(stream="normalized", scale_heads=True),
                 {"vocab": 64, "d_model": 64, "heads": 4, "head_dim": 16, "d_ff": 128}),
}


def optimizer_of(constraint: str) -> Assignment:
    return Assignment([(is_vector, DUAL, None), (is_matrix, DUAL, CONSTRAINTS[constraint])], f"dual_{constraint}")


@dataclass
class Built:
    model: GraphModel
    optimizer: EngineOptimizer
    certificate: L.Certificate
    derivation: object
    dense: str | None       # the dense input's name (None: token input)


def build(name: str, constraint: str, width: int, seed: int) -> Built:
    """One block at ``width`` (float32), its `EngineOptimizer` and its certificate."""
    make, base = MODELS[name]
    graph, descriptor = make(), optimizer_of(constraint)
    d = derive_for(graph, descriptor)
    torch.manual_seed(seed)
    model = GraphModel(graph, d, parameterize(d, descriptor),
                       Shape(base, {"width": width / base["d_model"], "depth": 1.0}, {"stream": 1}))
    optimizer = EngineOptimizer(param_groups(model, LR, EPS, optimizer=descriptor, base_betas=BETAS))
    dense = [t.name for t in graph.tensors.values() if t.producer is None and t.encoding == "dense"]
    seq = 1 if dense else SEQ
    return Built(model, optimizer, L.certify(model, seq), d, dense[0] if dense else None)


def data(built: Built, seed: int):
    """(train x, train targets, probe x): a fixed random classification set and held-out probes. Dense inputs are
    (n, 1, in) standard normal; token inputs (n, SEQ) uniform ids with next-token targets."""
    gen = torch.Generator().manual_seed(1000 + seed)
    model = built.model
    if built.dense:
        size = model.shape.size(model.graph, model.graph.tensors[built.dense].dims[0].name)
        (out,) = model.graph.loss_inputs
        x = torch.randn(256 + PROBE, 1, size, generator=gen)
        y = torch.randint(model.shape.size(model.graph, out.dims[0].name), (256, 1), generator=gen)
        return x[:256], y, x[256:]
    tokens = torch.randint(model.shape.size(model.graph, "vocab"), (256 + PROBE, SEQ + 1), generator=gen)
    return tokens[:256, :-1], tokens[:256, 1:], tokens[256:, :-1]


def inputs(built: Built, x: torch.Tensor) -> dict[str, torch.Tensor]:
    """``x`` as `GraphModel.forward`'s ``inputs``: the dense input, or the tokens one-hot."""
    if built.dense:
        return {built.dense: x}
    vocab = built.model.shape.size(built.model.graph, "vocab")
    return {"tokens": torch.nn.functional.one_hot(x, vocab).float()}


def forward(built: Built, x: torch.Tensor) -> torch.Tensor:
    (y,), _ = built.model(None, inputs=inputs(built, x))
    return y


def train_step(built: Built, x: torch.Tensor, y: torch.Tensor, step: int) -> float:
    """Step ``step`` (from 0) on its batch of the fixed set."""
    rows = torch.arange(step * BATCH, (step + 1) * BATCH) % len(x)
    loss = loss_fn([forward(built, x[rows])], y[rows])
    built.optimizer.zero_grad()
    loss.backward()
    built.optimizer.step()
    return loss.item()
