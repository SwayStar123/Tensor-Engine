"""Opt-in observation of the damping regime executed by Adam parameter groups."""
from __future__ import annotations

import math

from tensor_engine.calculus import Elementwise


def damping_ratio(group, states):
    transform = group["transform"]
    if not isinstance(transform, Elementwise) or not transform.damped or transform.power != 1:
        return None
    name = group.get("name", "<unnamed>")
    if not states:
        return None
    if any("v" not in state or "v_beta_product" not in state for state in states):
        raise RuntimeError(f"Adam parameter group {name!r}: damping observation needs executed moment states")
    corrected = sum((state["v"].double() / (1 - state["v_beta_product"])).sum().item() for state in states)
    entries = sum(state["v"].numel() for state in states)
    ratio = math.sqrt(corrected / entries) / group["eps"] if group["eps"] else math.inf
    return ratio, entries


class DampingObserver:
    """Constant-space sink for the latest statistic from each optimizer group."""

    def __init__(self):
        self.latest = {}

    def observe(self, group, states):
        if "name" not in group:
            raise RuntimeError("damping observation needs a name for every parameter group")
        name = group["name"]
        observed = damping_ratio(group, states)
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


class DampingHistory(DampingObserver):
    """Per-run named damping observations for an experiment result."""

    def __init__(self):
        super().__init__()
        self.history = {}

    def observe(self, group, states):
        name = group.get("name")
        if name is None:
            raise RuntimeError("damping observation needs a name for every parameter group")
        if name in self.history and id(group) not in self.latest:
            raise RuntimeError(f"damping observation needs unique group names; repeated {name!r}")
        super().observe(group, states)
        observed = self.latest[id(group)]
        if observed is None:
            self.history.setdefault(name, []).append({"ratio": None, "regime": "inactive"})
        else:
            ratio, _ = observed
            self.history.setdefault(name, []).append({
                "ratio": ratio,
                "regime": "epsilon" if ratio < 1 else "gradient" if ratio > 1 else "boundary",
            })
