"""The Sinkhorn-balanced step's action, measured through the shipped path (`GraphModel`, `param_groups`,
`EngineOptimizer`, float64): one step of one matrix alone from a zero state, and the width slope of what it moves on the
training batch, against the shipped reading (`update_norms.BALANCED_POSITION_SUM`) and the mutant it replaced (Muon's
flat spectrum at the rank the counts read at the base build), each at its own lr and through the lr ratio at the other's
(`accepts`, calibrated on seed replicas). Cases: V4.1-Flash's readout under a fixed vocab (512, above the widths), its
per-class logit change (the target's less the mean over classes) against the coherent gain (its RMS change is
pre-asymptotic there: the other classes' incoherent part); a hidden matrix below its uses (512) on correlated inputs
(tanh of 8 features), its output's RMS change against the derived change. Control: Muon on that hidden case follows its
flat reading, so the difference is the step's own: Balanced keeps the gradient's spectrum, Muon flattens it. On inputs
spanning the fan-in it is pre-asymptotic below the uses, as Adam's step is (n^0.63, n^0.59 per unit lr)."""
from __future__ import annotations

from dataclasses import replace

from collections import namedtuple

import numpy as np
import pytest
import torch

from tensor_engine import Graph, derive_for, parameterize
from tensor_engine.assumptions import ExactRank, Structure
from tensor_engine.calculus import ADAM, MUON, Assignment, Chain, read_rank
from tensor_engine.exponents import ONE, mono_max
from tensor_engine.param_geometry import is_matrix, is_vector, param_geometry
from tensor_engine.rules import update_gains
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.tp.nulltest import ALPHA
from tensor_engine.update_norms import Balanced
from tests.test_rank_regime_measured import accepts, replica_rate

BATCH, SEQ, BASE_WIDTH, SEEDS = 8, 64, 32, 6
Case = namedtuple("Case", "param out inputs widths per_class")
CASES = {"readout": Case("head", 512, 8, (32, 64, 128), True),
         "hidden": Case("W_h", 16, 8, (32, 64, 128, 256), False)}
FAMILY = 2 * len(CASES) + 2         # two lrs per case, and the control's two decisions
BALANCED = Assignment([(is_vector, ADAM, None), (is_matrix, Chain(Balanced()), None)], "balanced")


def _flat_mutant(monkeypatch) -> None:
    """`Balanced` read as before: Muon's flat spectrum, capped at the rank the counts read at the base build (the term
    smallest there, with its exponents; none where it is the fans' min), as `read_rank` read it then."""
    def resolved(self, geometry):
        out = Balanced(momentum=self.momentum, tau=self.tau, iterations=self.iterations, side=self.side)
        chosen = min(read_rank(geometry, self).terms, key=lambda count: count.base)
        fan = chosen.input in ("fan_in", "fan_out") and chosen.size == geometry.read_fan_in.min(geometry.fan_out)
        object.__setattr__(out, "rank", "full" if fan else ExactRank.reading(chosen.size))
        return out
    monkeypatch.setattr(Balanced, "resolved", resolved)
    monkeypatch.setattr(Balanced, "structure", property(lambda self: Structure.FLAT))
    monkeypatch.setattr(Balanced, "cap", property(
        lambda self: None if self.rank == "full" else ONE if self.rank == "one" else self.rank))


def _graph(case: Case) -> Graph:
    g = Graph(uses=ONE)
    n = g.dim("d", width=1, base_size=BASE_WIDTH)
    x = g.input("x", g.dim("in", base_size=case.inputs), encoding="dense")
    h = g.act(g.linear(x, n, "W_in", base_uses=BATCH * SEQ), "tanh", name="h0")
    h = g.act(g.linear(h, n, "W_h", base_uses=BATCH * SEQ), "tanh", name="h1")
    g.loss(g.linear(h, g.dim("out", base_size=case.out), "head", base_uses=BATCH * SEQ))
    return g


def _derived(case: Case, optimizer):
    """(derivation, rules, the width exponent of the measured statistic at the derived lr)."""
    graph = _graph(case)
    d = derive_for(graph, optimizer)
    rules = parameterize(d, optimizer)
    if not case.per_class:
        return d, rules, float(d.delta[case.param].get("width"))
    p, geometry = d.params[case.param], param_geometry(graph)[case.param]
    gains = update_gains(geometry.read_fan_in, geometry.fan_out, p.structure, graph.positions,
                         dict(d.assumptions.update_ranks).get(case.param), part="coherent")
    entry = optimizer.transform_for(graph.params[case.param], geometry).entry(ONE, geometry.read_fan_in,
                                                                              geometry.fan_out)
    return d, rules, float((rules[case.param].lr + entry + mono_max(gains)).get("width"))


def _moved(case: Case, d, rules, optimizer, width: int, seed: int) -> float:
    base = {"in": case.inputs, "d": BASE_WIDTH, "out": case.out}
    torch.manual_seed(seed)
    model = GraphModel(_graph(case), d, rules, Shape(base, {"width": width / BASE_WIDTH}, {})).double()
    stepped = [g for g in param_groups(model, 1e-2, 1e-12, optimizer=optimizer, base_betas=(0.9, 0.99))
               if g["name"].startswith(f"{case.param}__")]
    gen = torch.Generator().manual_seed(1000 + seed)
    inputs = {"x": torch.randn(BATCH, SEQ, case.inputs, generator=gen, dtype=torch.float64)}
    targets = torch.randint(0, case.out, (BATCH, SEQ), generator=gen)
    (logits,), before = model(None, record=True, inputs=inputs)
    loss_fn([logits], targets).backward(inputs=[p for g in stepped for p in g["params"]])
    EngineOptimizer(stepped).step()
    with torch.no_grad():
        _, after = model(None, record=True, inputs=inputs)
    delta = after[case.param][0] - before[case.param][0].detach()
    if case.per_class:
        return (delta.gather(-1, targets[..., None])[..., 0] - delta.mean(-1)).mean().item()
    return delta.square().mean().sqrt().item()


def _slopes(case: Case, d, rules, optimizer) -> np.ndarray:
    logs = np.log([[_moved(case, d, rules, optimizer, w, s) for w in case.widths] for s in range(SEEDS)])
    return np.polyfit(np.log(case.widths), logs.T, 1)[0]


def _decide(slopes, expected, other) -> None:
    assert accepts(slopes, expected, other, FAMILY), (slopes, expected, other)
    assert replica_rate(slopes, expected, expected, other, FAMILY) <= ALPHA / FAMILY       # false alarm
    assert replica_rate(slopes, other, expected, other, FAMILY) <= ALPHA / FAMILY          # miss


@pytest.mark.parametrize("name", CASES)
def test_the_balanced_steps_action_follows_the_position_sum_reading(name, monkeypatch):
    case = CASES[name]
    d, rules, predicted = _derived(case, BALANCED)
    with monkeypatch.context() as patch:
        _flat_mutant(patch)
        dm, rules_m, predicted_m = _derived(case, BALANCED)
    # the planted fault: the mutant's coefficients executed by the real step, whose contract they are given
    rules_m = {name: replace(rule, contract=rules[name].contract) for name, rule in rules_m.items()}
    lr, lr_m = (float(r[case.param].lr.get("width")) for r in (rules, rules_m))
    assert lr != lr_m, "the mutant must misread the lr"
    for at, shift in (((d, rules), 0.0), ((dm, rules_m), lr_m - lr)):     # measured at each lr, both predictions
        _decide(_slopes(case, *at, BALANCED), predicted + shift, predicted_m + shift - (lr_m - lr))


def test_muon_on_the_hidden_case_follows_its_flat_reading():
    """Control: on the same graph and data Muon's measured slope is its own derived change, not the change a
    position-sum reading of its step would give (its sign gain over its flat gain), so the inputs span its rank."""
    case = CASES["hidden"]
    d, rules, predicted = _derived(case, MUON)
    geometry = param_geometry(_graph(case))[case.param]
    fi, fo, rank = geometry.read_fan_in, geometry.fan_out, dict(d.assumptions.update_ranks).get(case.param)
    sign, flat = (mono_max(update_gains(fi, fo, how, rank=r)).get("width")
                  for how, r in ((Structure.SIGN, None), (Structure.FLAT, rank)))
    assert sign != flat
    _decide(_slopes(case, d, rules, MUON), predicted, predicted + float(sign - flat))
