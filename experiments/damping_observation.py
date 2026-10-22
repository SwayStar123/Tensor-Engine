"""Opt-in observation of the damping regime executed by Adam parameter groups."""
from __future__ import annotations

import math

from tensor_engine.calculus import Elementwise


def damping_ratio(group, states):
    """Return the entry-weighted ``sqrt(mean(v_hat)) / eps`` for one executed group."""
    transform = group["transform"]
    if not isinstance(transform, Elementwise) or not transform.damped or transform.power != 1:
        return None
    name = group.get("name", "<unnamed>")
    if not states or any("v" not in state or "v_beta_product" not in state for state in states):
        raise RuntimeError(f"Adam parameter group {name!r}: damping observation needs executed moment states")
    corrected = sum((state["v"].double() / (1 - state["v_beta_product"])).sum().item() for state in states)
    entries = sum(state["v"].numel() for state in states)
    ratio = math.sqrt(corrected / entries) / group["eps"] if group["eps"] else math.inf
    return ratio, entries


class DampingObserver:
    """Constant-space sink for the latest statistic from each optimizer group."""

    def __init__(self):
        self.latest = {}

    def __call__(self, group, states):
        if "name" not in group:
            raise RuntimeError("damping observation needs a name for every parameter group")
        name = group["name"]
        observed = damping_ratio(group, states)
        self.latest[id(group)] = observed


class DampingHistory(DampingObserver):
    """Per-run named damping observations for an experiment result."""

    def __init__(self):
        super().__init__()
        self.history = {}

    def __call__(self, group, states):
        name = group.get("name")
        if name is None:
            raise RuntimeError("damping observation needs a name for every parameter group")
        if name in self.history and id(group) not in self.latest:
            raise RuntimeError(f"damping observation needs unique group names; repeated {name!r}")
        super().__call__(group, states)
        observed = self.latest[id(group)]
        if observed is not None:
            ratio, _ = observed
            self.history.setdefault(name, []).append({
                "ratio": ratio,
                "regime": "epsilon" if ratio < 1 else "gradient" if ratio > 1 else "boundary",
            })
