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
    eps = group["eps"]
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError(f"parameter group {name!r}: damping observation needs finite positive epsilon, got {eps}")
    corrected = sum((state["v"].double() / (1 - state["v_beta_product"])).sum().item() for state in states)
    entries = sum(state["v"].numel() for state in states)
    ratio = math.sqrt(corrected / entries) / eps
    return ratio, entries


@dataclass(frozen=True)
class DampingObservation:
    status: str
    ratio: float | None = None
    entries: int = 0

    @property
    def classification(self):
        if self.status != "observed":
            return "NOT_EVALUATED"
        if self.ratio < 1:
            return "epsilon_dominant"
        if self.ratio > 1:
            return "gradient_dominant"
        return "boundary"


class DampingObserver:
    """Stores each group's latest observation; runners must copy it after every step."""

    def __init__(self):
        self.latest = {}

    def observe(self, group, states):
        if "name" not in group:
            raise RuntimeError("damping observation needs a name for every parameter group")
        if not states:
            observed = DampingObservation("inactive")
        elif not observable_damping(group["transform"]):
            observed = DampingObservation("not_observable")
        elif group["eps"] == 0:
            if any("v" not in state or "v_beta_product" not in state for state in states):
                raise RuntimeError(f"parameter group {group['name']!r}: damping observation needs executed moment states")
            observed = DampingObservation("not_evaluated", entries=sum(state["v"].numel() for state in states))
        else:
            ratio, entries = damping_ratio(group, states)
            observed = DampingObservation("observed", ratio, entries)
        self.latest[group["name"]] = observed

    def sample(self, optimizer, step=None):
        self.latest = {}
        for group in optimizer.param_groups:
            if group.get("name") in self.latest:
                raise RuntimeError(f"duplicate damping parameter group name {group['name']!r}")
            states = []
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                state = optimizer.state[parameter]
                states.extend(state.get("members", (state,)))
            self.observe(group, states)
        return dict(self.latest)

    def __call__(self, optimizer, args, kwargs):
        self.sample(optimizer)


def validate_damping_history(history, expected_groups, steps):
    """Reject an incomplete or non-observed group-by-step history."""
    if len(history) != steps:
        raise RuntimeError(f"damping history has {len(history)} steps; expected {steps}")
    expected = set(expected_groups)
    if len(expected) != len(expected_groups):
        raise RuntimeError("damping history expected group names are not unique")
    for step, observations in enumerate(history, 1):
        actual = set(observations)
        if actual != expected:
            missing = sorted(expected - actual)
            extra = sorted(actual - expected)
            raise RuntimeError(f"damping history step {step}: missing groups {missing}; extra groups {extra}")
        for name, observation in observations.items():
            if observation.status != "observed":
                raise RuntimeError(f"damping history step {step}, parameter group {name!r}: {observation.status}")
            if observation.ratio is None or not math.isfinite(observation.ratio):
                raise RuntimeError(f"damping history step {step}, parameter group {name!r}: non-finite ratio")
            if observation.ratio < 0:
                raise RuntimeError(f"damping history step {step}, parameter group {name!r}: negative ratio")
            if type(observation.entries) is not int or observation.entries <= 0:
                raise RuntimeError(f"damping history step {step}, parameter group {name!r}: "
                                   f"entries {observation.entries!r} is not a positive integer")


def damping_history_json(history):
    """Serialize every record with its explicit status, so unobserved states stay distinguishable."""
    return [{name: {"status": observation.status, "ratio": observation.ratio, "entries": observation.entries,
                    "classification": observation.classification}
             for name, observation in step.items()} for step in history]
