"""Opt-in observation of the regime executed by damped elementwise parameter groups."""
from __future__ import annotations

import math
from dataclasses import dataclass

from tensor_engine.calculus import Elementwise


def observable_damping(transform):
    return isinstance(transform, Elementwise) and transform.damped and transform.power == 1


def damping_ratio(group, states):
    transform = group["transform"]
    name = group.get("name", "<unnamed>")
    if not observable_damping(transform):
        raise ValueError(f"parameter group {name!r}: damping ratio needs a damped first-power elementwise transform")
    if any("v" not in state or "v_beta_product" not in state for state in states):
        raise RuntimeError(f"parameter group {name!r}: damping observation needs executed moment states")
    corrected = sum((state["v"].double() / (1 - state["v_beta_product"])).sum().item() for state in states)
    entries = sum(state["v"].numel() for state in states)
    ratio = math.sqrt(corrected / entries) / group["eps"] if group["eps"] else math.inf
    return ratio, entries


@dataclass(frozen=True)
class DampingObservation:
    status: str
    ratio: float | None = None
    entries: int = 0


class DampingObserver:
    """Constant-space sink for the latest statistic from each optimizer group."""

    def __init__(self):
        self.latest = {}

    def observe(self, group, states):
        if "name" not in group:
            raise RuntimeError("damping observation needs a name for every parameter group")
        if not states:
            observed = DampingObservation("inactive")
        elif not observable_damping(group["transform"]):
            observed = DampingObservation("not_observable")
        else:
            ratio, entries = damping_ratio(group, states)
            observed = DampingObservation("observed", ratio, entries)
        self.latest[id(group)] = observed

    def __call__(self, optimizer, args, kwargs):
        for group in optimizer.param_groups:
            states = []
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                state = optimizer.state[parameter]
                states.extend(state.get("members", (state,)))
            self.observe(group, states)
