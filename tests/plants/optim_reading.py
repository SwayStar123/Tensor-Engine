"""Planted faults of the optimizer reader's refusals (`optim_trace`, `step_law`, `stock_reading`)."""
from __future__ import annotations

from unittest import mock

import torch

from tensor_engine import optim_trace, step_law, stock_reading
from tensor_engine.defn import term
from tensor_engine.errors import FrontendError
from tests.handwritten_optimizers import (BufferInClass, BufferOnParameter, CoupledLARS, GlobalAccumulator, GroupCounter,
                                          GroupTrust, NormBranch, StaleView)
from tests.plants import Plant, guards

_LR = 0.1


class _Written(torch.optim.Optimizer):
    """A hand-written step: ``update(p, g, state, group)`` on each parameter."""

    def __init__(self, update, **defaults):
        super().__init__([torch.nn.Parameter(torch.zeros(optim_trace.PROBE))], {"lr": _LR, **defaults})
        self.update = update

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                self.update(p, p.grad, self.state[p], group)


def _sgd(p, g, state, group):
    p.sub_(group["lr"] * g)


def _stock(cls, **settings):
    return cls([torch.nn.Parameter(torch.zeros(optim_trace.PROBE))], lr=_LR, **settings)


def _handwritten(cls, **settings):
    return cls([torch.nn.Parameter(torch.zeros(optim_trace.PROBE))], **settings)


def _traced(optimizer):
    return optim_trace.trace(optimizer, optimizer.param_groups[0])


def _read(optimizer):
    return stock_reading._read(optimizer, optimizer.param_groups[0], optim_trace.PROBE)


def _grouped(optimizer):
    return stock_reading.read_group(optimizer, optimizer.param_groups[0])


def _noted(p, g, state, group):
    state["note"] = "text"
    _sgd(p, g, state, group)


def _floated(p, g, state, group):
    p.sub_(float(group["lr"]) * g)


def _left_torch(p, g, state, group):
    p.sub_(group["lr"] * torch.from_numpy(g.numpy()))


def _counted(p, g, state, group):
    p.sub_(group["lr"] / (p.shape[0] * p.shape[1]) * g)


def _overdecayed(p, g, state, group):
    p.mul_(1 - group["lr"] * group["lr"] * group["weight_decay"])
    _sgd(p, g, state, group)


def _by_shape(p, g, state, group):
    """SGD on a wide matrix, heavy ball on a tall one."""
    if p.shape[0] > p.shape[1]:
        g = state["buffer"] = g.clone() if "buffer" not in state else 0.9 * state["buffer"] + g
    _sgd(p, g, state, group)


def _per_row(p, g, state, group):
    p.sub_(group["lr"] * int(p.shape[0]) * g)


def _law(optimizer):
    return step_law.read(_traced(optimizer))


def _two_counters(p, g, state, group):
    if not state:
        state.update(a=torch.zeros(()), b=torch.zeros(()))
    state["a"] += 1
    state["b"] += 1
    p.sub_(group["lr"] * state["a"] / state["b"] * g)


def _late_entry(p, g, state, group):
    """A second state entry created at the second step."""
    if "early" in state:
        state["late"] = torch.zeros(())
    state["early"] = torch.zeros(())
    _sgd(p, g, state, group)


def _parameter_scaled(p, g, state, group):
    p.sub_(group["lr"] * p.abs() * g)


def _counted_from_one(p, g, state, group):
    if not state:
        state["k"] = torch.ones(())
    state["k"] += 1
    p.sub_(group["lr"] / state["k"] * g)


def _warm_started(p, g, state, group):
    """A schedule s = k whose first value is 2 k."""
    scale = 1 if state else 2
    if not state:
        state["k"] = torch.zeros(())
    state["k"] += 1
    state["s"] = scale * state["k"]
    p.sub_(group["lr"] * state["s"] * g)


def _lr_squared(p, g, state, group):
    p.sub_(group["lr"] * group["lr"] * g)


def _doubled_first(p, g, state, group):
    p.sub_(group["lr"] * (1 if state else 2) * g)
    state["seen"] = torch.zeros(())


def _scheduled():
    optimizer = _stock(torch.optim.SGD)
    torch.optim.lr_scheduler.ConstantLR(optimizer)
    return optimizer


def _hooked():
    optimizer = _stock(torch.optim.SGD)
    optimizer.param_groups[0]["params"][0].register_hook(torch.sign)
    return optimizer


def _as_number(read):
    """``read`` of a traced setting under the step's shadow."""
    shadow = optim_trace._Shadow([])
    traced = shadow.bind(torch.tensor(_LR), torch.tensor(_LR), "lr")
    with shadow:
        return read(traced)


def _assigned(traced):
    traced.data = torch.zeros(())
    return traced


def _foreach(p, g, state, group):
    _sgd(p, g, state, group)
    torch._foreach_mul_([p], 0.5)


def _normal_without_core():
    with mock.patch.object(step_law.core, "available", lambda: False):
        return step_law.normal([step_law.leaf(0)])


def _power_of_sum(squarings):
    out = step_law.leaf(0) + step_law.leaf(1) + step_law.leaf(2) + step_law.leaf(3)
    for _ in range(squarings):
        out = out * out
    return step_law.normal([out])


PLANTS = {
    "tensor_engine.optim_trace:trace": guards(_traced, (_Written(_sgd),), [
        (_stock(torch.optim.LBFGS),), (_Written(_noted),), (_handwritten(NormBranch, max_norm=1.0),),
        (_handwritten(BufferOnParameter),), (_handwritten(BufferInClass),), (_handwritten(GlobalAccumulator),)],
        FrontendError),
    "tensor_engine.optim_trace:_probing": guards(_traced, (_Written(_sgd),), [(_handwritten(GroupCounter),)],
                                                 FrontendError),
    "tensor_engine.optim_trace:_alone": guards(_traced, (_Written(_sgd),), [(_handwritten(GroupTrust),)],
                                               FrontendError),
    "tensor_engine.optim_trace:_Shadow.__torch_function__": guards(_as_number, (torch.neg,), [(float,), (_assigned,)],
                                                                   FrontendError),
    "tensor_engine.optim_trace:_lower": guards(_traced, (_Written(_sgd),), [
        (_Written(_floated),), (_Written(_left_torch),)], FrontendError),
    "tensor_engine.optim_trace:_pure": guards(_traced, (_Written(_sgd),), [
        (_Written(_counted),), (_stock(torch.optim.Rprop),), (_handwritten(StaleView),), (_Written(_foreach),)],
        FrontendError),
    "tensor_engine.step_law:from_term": Plant(
        lambda: step_law.from_term(term.Fac(), {}), lambda: step_law.from_term(term.Input((), 0), {}),
        raises=FrontendError),
    "tensor_engine.step_law:read": tuple(
        Plant(lambda fault=fault: _law(fault()), lambda: _law(_Written(_sgd)), raises=FrontendError, core=True)
        for fault in (
            lambda: _Written(_sgd, lr=0.0), lambda: _Written(_two_counters), lambda: _Written(_late_entry),
            lambda: _Written(_parameter_scaled), lambda: _Written(_counted_from_one), lambda: _Written(_warm_started),
            lambda: _Written(_lr_squared), lambda: _Written(_doubled_first))),
    "tensor_engine.step_law:normal": (
        Plant(_normal_without_core, lambda: _power_of_sum(1), raises=FrontendError, core=True),
        Plant(lambda: _power_of_sum(8), lambda: _power_of_sum(1), raises=FrontendError, core=True)),
    "tensor_engine.stock_reading:_read": tuple(
        Plant(lambda fault=fault: _read(fault), lambda: _read(_stock(torch.optim.SGD)), raises=ValueError, core=True)
        for fault in (
            _stock(torch.optim.Adamax), _Written(_overdecayed, weight_decay=0.1), _Written(_sgd, lr=-_LR))),
    "tensor_engine.stock_reading:read_group": tuple(
        Plant(lambda fault=fault: _grouped(fault), lambda: _grouped(_stock(torch.optim.SGD)), raises=ValueError,
              core=True)
        for fault in (
            _scheduled(), _hooked(), _stock(torch.optim.LBFGS), _Written(_by_shape), _Written(_per_row),
            _handwritten(CoupledLARS)))
    + (Plant(lambda: stock_reading.read_group(_stock(torch.optim.SGD), _stock(torch.optim.SGD).param_groups[0]),
             lambda: _grouped(_stock(torch.optim.SGD)), raises=ValueError, core=True),),
}
