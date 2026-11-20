"""The Sinkhorn-balanced step's action, measured through the shipped path (`GraphModel`, `param_groups`,
`EngineOptimizer`, float64): one step of one matrix alone, and the width slope of what it moves on the training batch.
A readout under a fixed vocab (512, above the widths 32 .. 128): its per-class logit change (the target's change less
the mean over classes), V4.1-Flash's head; a hidden matrix below its uses (512, above the widths 32 .. 256): its
output's RMS change. Each is predicted by the shipped reading (a normalised sum over positions,
`update_norms.BALANCED_POSITION_SUM`) and by the mutant it replaced (Muon's flat spectrum at the rank the counts
read, `calculus.read_rank`), each at the lr it derives and through the lr ratio at the other's; the decisions
(`accepts`, calibrated on seed replicas) take the shipped prediction against the mutant's at both lrs."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from tensor_engine import Graph, derive_for, parameterize
from tensor_engine.assumptions import Structure
from tensor_engine.calculus import ADAM, Assignment, Chain, read_rank
from tensor_engine.exponents import ONE
from tensor_engine.param_geometry import is_matrix, is_vector
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.tp.nulltest import ALPHA
from tensor_engine.update_norms import Balanced
from tests.test_rank_regime_measured import accepts, replica_rate

BATCH, SEQ, IN, BASE_WIDTH, SEEDS = 8, 64, 8, 32, 6
CASES = {"head": (512, (32, 64, 128)), "W_h": (16, (32, 64, 128, 256))}     # measured: (fixed out, widths)
FAMILY = 2 * len(CASES)         # two lrs per case
OPTIMIZER = Assignment([(is_vector, ADAM, None), (is_matrix, Chain(Balanced()), None)], "balanced")


def _flat_mutant(monkeypatch) -> None:
    """`Balanced` read as before: Muon's flat spectrum, capped at the rank the counts read (none where "full")."""
    def resolved(self, geometry):
        rank = read_rank(geometry, self).rank
        out = Balanced(momentum=self.momentum, tau=self.tau, iterations=self.iterations, side=self.side)
        object.__setattr__(out, "rank", rank)
        return out
    monkeypatch.setattr(Balanced, "resolved", resolved)
    monkeypatch.setattr(Balanced, "structure", property(lambda self: Structure.FLAT))
    monkeypatch.setattr(Balanced, "cap", property(
        lambda self: None if self.rank == "full" else ONE if self.rank == "one" else self.rank))


def _graph(out: int) -> Graph:
    g = Graph(uses=ONE)
    n = g.dim("d", width=1, base_size=BASE_WIDTH)
    x = g.input("x", g.dim("in", base_size=IN), encoding="dense")
    h = g.act(g.linear(x, n, "W_in", base_uses=BATCH * SEQ), "tanh", name="h0")
    h = g.act(g.linear(h, n, "W_h", base_uses=BATCH * SEQ), "tanh", name="h1")
    g.loss(g.linear(h, g.dim("out", base_size=out), "head", base_uses=BATCH * SEQ))
    return g


def _moved(param: str, before, after, targets) -> float:
    """The per-class change (the readout) or the RMS change (else) of ``param``'s output."""
    delta = after - before
    if param == "head":
        return (delta.gather(-1, targets[..., None])[..., 0] - delta.mean(-1)).mean().item()
    return delta.square().mean().sqrt().item()


def _change(param: str, out: int, d, rules, width: int, seed: int) -> float:
    base = {"in": IN, "d": BASE_WIDTH, "out": out}
    torch.manual_seed(seed)
    model = GraphModel(_graph(out), d, rules, Shape(base, {"width": width / BASE_WIDTH}, {})).double()
    stepped = [g for g in param_groups(model, 1e-2, 1e-12, optimizer=OPTIMIZER, base_betas=(0.9, 0.99))
               if g["name"].startswith(f"{param}__")]
    gen = torch.Generator().manual_seed(1000 + seed)
    inputs = {"x": torch.randn(BATCH, SEQ, IN, generator=gen, dtype=torch.float64)}
    targets = torch.randint(0, out, (BATCH, SEQ), generator=gen)
    (logits,), before = model(None, record=True, inputs=inputs)
    loss_fn([logits], targets).backward(inputs=[p for g in stepped for p in g["params"]])
    EngineOptimizer(stepped).step()
    with torch.no_grad():
        _, after = model(None, record=True, inputs=inputs)
    return _moved(param, before[param][0].detach(), after[param][0], targets)


def _derived(out: int):
    d = derive_for(_graph(out), OPTIMIZER)
    return d, parameterize(d, OPTIMIZER)


@pytest.mark.parametrize("param", CASES)
def test_the_balanced_steps_action_follows_the_position_sum_reading(param, monkeypatch):
    out, widths = CASES[param]
    shipped = _derived(out)
    with monkeypatch.context() as patch:
        _flat_mutant(patch)
        mutant = _derived(out)
    lr, lr_m = (float(rules[param].lr.get("width")) for _, rules in (shipped, mutant))
    assert lr != lr_m, "the mutant must misread the lr"
    delta, delta_m = (float(d.delta[param].get("width")) for d, _ in (shipped, mutant))
    for at, shift in ((shipped, 0.0), (mutant, lr_m - lr)):        # measured at each lr, against both predictions
        logs = np.log([[_change(param, out, *at, w, s) for w in widths] for s in range(SEEDS)])
        slopes = np.polyfit(np.log(widths), logs.T, 1)[0]
        expected, other = delta + shift, delta_m + shift - (lr_m - lr)
        assert accepts(slopes, expected, other, FAMILY), (slopes, expected, other)
        assert replica_rate(slopes, expected, expected, other, FAMILY) <= ALPHA / FAMILY       # false alarm
        assert replica_rate(slopes, other, expected, other, FAMILY) <= ALPHA / FAMILY          # miss
