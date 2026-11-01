"""Torch optimizer plumbing for calculus transforms.

Transform execution lives on each ``calculus.Transform`` subclass. This module provides
the by-name entry point and state-dict handling used by ``torch_optim``.
"""
from __future__ import annotations

import torch

from .calculus import executed_transforms, transform_named
from .newton_schulz import NEWTON_SCHULZ, NEWTON_SCHULZ_STEPS, orthogonalise  # noqa: F401

KINDS = tuple(t.name for t in executed_transforms())


# ----- optimizers ---------------------------------------------------------------------------------------------

class TransformGroups:
    """Keeps param groups' transforms (objects) out of `state_dict`, so it is plain data, and puts them back on
    `load_state_dict` (a loaded state keeps this optimizer's transforms, as for any other construction setting)."""

    def state_dict(self):
        state = super().state_dict()
        for group in state["param_groups"]:
            group.pop("transform", None)
        return state

    def load_state_dict(self, state_dict):
        transforms = [group.get("transform") for group in self.param_groups]
        super().load_state_dict(state_dict)
        for group, transform in zip(self.param_groups, transforms):
            if transform is not None:
                group["transform"] = transform


def chain_direction(kind: str, g: torch.Tensor, state: dict, t: int, betas, eps: float, momentum: float = 0.95,
                    e_left: float = 0.25, e_right: float = 0.25, every: int = 10,
                    weight: torch.Tensor | None = None) -> torch.Tensor:
    """The update direction (per unit lr) of the transform named ``kind`` for matrix gradient g of the matrix
    ``weight`` at step t, updating ``state``; the keyword settings apply to the transforms that have them
    (`calculus.with_settings`)."""
    transform = transform_named(kind, momentum=momentum, e_left=e_left, e_right=e_right, every=every)
    return transform.execute(g, state, t, betas, eps, weight=weight)
