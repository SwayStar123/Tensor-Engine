"""Planted faults of the feature softmax's own change audit (`tests/softmax_change_audit.py`): the derived law with
the self term dropped, and a measured step not following its gradient."""
from __future__ import annotations

from unittest import mock

import torch

from tensor_engine import ADAM
from tensor_engine.primitives import feature_softmax
from tests import softmax_change_audit as audit
from tests.plants import Plant

_OWN_STEP = audit._own_step


def _independent_gradient(rng, p):
    """The logits' gradient drawn independent of the weights p (the self term dropped): i.i.d. N(0, 1), centred."""
    g = rng.standard_normal(p.shape)
    return g - g.mean(-1, keepdims=True)


def _without_self_term():
    """`own_change_misses` under Adam, its derived law's logits' gradient independent of p (draws recomputed)."""
    feature_softmax.change_draws.cache_clear()
    try:
        with mock.patch.object(feature_softmax, "_logit_gradient", _independent_gradient):
            return audit.own_change_misses(ADAM)
    finally:
        feature_softmax.change_draws.cache_clear()


def _unfollowed_step(groups, name):
    """The step of ``name``'s groups on their gradients replaced by fresh noise: a step not following its gradient."""
    for group in groups:
        if group["name"].rsplit("__", 1)[0] == name:
            for p in group["params"]:
                p.grad = torch.randn_like(p.grad)
    _OWN_STEP(groups, name)


def _patched_step():
    """`own_change_misses` under Adam, the measured weight stepped by `_unfollowed_step`."""
    with mock.patch.object(audit, "_own_step", _unfollowed_step):
        return audit.own_change_misses(ADAM)


PLANTS = {
    "tests.softmax_change_audit:own_change_misses": (
        Plant(_without_self_term, lambda: audit.own_change_misses(ADAM), slow=True),
        Plant(_patched_step, lambda: audit.own_change_misses(ADAM), slow=True)),
}
