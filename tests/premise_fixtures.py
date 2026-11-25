"""What the premise-check tests (`tensor_engine.premise_checks`) share: the executed model a check reads and the
planted graphs several of them build."""
from dataclasses import dataclass
from typing import Callable

import torch
from torch import nn

from tensor_engine import ADAM, derive_for
from tensor_engine.graph import Graph
from tensor_engine.premise_checks import ALTERNATIVE
from tensor_engine.validate import CheckReading, Outcome, ShippedModel
from tests.test_liveness import FUSED

MLP = {"in": 16, "hidden": 32, "out": 8}
FUSED_SIZES = {"in": 8, "d": 4, "out": 4, **FUSED}


class FeatureReadout(nn.Module):
    """16 -> width -> 8 through tanh, returning its features: no loss, so a check reads a surrogate's backward."""
    def __init__(self, width):
        super().__init__()
        self.up, self.down = nn.Linear(16, width, bias=False), nn.Linear(width, 8, bias=False)

    def forward(self, x):
        return self.down(torch.tanh(self.up(x)))


@dataclass(frozen=True)
class Edited(ShippedModel):
    """The shipped model with ``edit`` applied to each seed's parameters before its pass."""
    edit: Callable = lambda model: None

    def _taped(self, seed, run, dtype=None):
        def edited(model, inputs):
            with torch.no_grad():
                self.edit(model)
            run(model, inputs)
        return super()._taped(seed, edited, dtype)


@dataclass(frozen=True)
class Drawn(ShippedModel):
    """The shipped model with each seed's drawn inputs mapped by ``law`` (input name, value) -> value: data of another
    law than the drawn one."""
    law: Callable = lambda name, x: x

    def _built(self, seed, dtype=None):
        built = super()._built(seed, dtype)
        if isinstance(built, str):
            return built
        model, inputs = built
        return model, {name: self.law(name, x) for name, x in inputs.items()}


def anisotropic(name, x):
    """Half the features (the first, at least one) at `premise_checks.ALTERNATIVE` times their variance."""
    x = x.clone()
    x[..., :max(x.shape[-1] // 2, 1)] *= ALTERNATIVE ** 0.5
    return x


def shipped(graph: Graph, base=None, depth=None, *, optimizer=ADAM, init_independent_of: tuple[str, ...] = (),
            edit: Callable | None = None, **kwargs) -> ShippedModel:
    """``graph`` derived for ``optimizer`` and executed at the base build ``base`` / ``depth`` (`ShippedModel`'s other
    fields in ``kwargs``); with ``edit``, as `Edited`."""
    d = derive_for(graph, optimizer, init_independent_of=init_independent_of)
    if edit is None:
        return ShippedModel(d, optimizer, base, depth, **kwargs)
    return Edited(d, optimizer, base, depth, edit=edit, **kwargs)


def dense_mlp(act: str = "tanh", radial: bool = False) -> Graph:
    """Dense x -> W_in -> act (or an RMS norm with ``radial``, then its square) -> W_out."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.linear(g.input("x", d_in, encoding="dense"), n, "W_in")
    h = g.mul(y := g.norm(h, "norm"), y, "square") if radial else g.act(h, act, name="h")
    g.loss(g.linear(h, d_out, "W_out"))
    return g


def trial_refuted(reading: CheckReading, sites) -> bool:
    """Whether a statistical check's calibration trial ``reading`` refuted; it must read exactly ``sites``, each to its
    test's outcome: a trial that reads nothing fails here, never counting as a non-rejection."""
    assert set(reading.premises) == set(sites) and sites
    assert set(reading.outcomes.values()) <= {Outcome.NOT_REJECTED, Outcome.REFUTED}, dict(reading.unmeasured)
    return bool(reading.refuted)
