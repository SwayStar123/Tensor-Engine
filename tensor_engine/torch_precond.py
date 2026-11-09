"""Torch optimizer plumbing for calculus transforms.

Transform execution lives on each ``calculus.Transform`` subclass. This module keeps transforms out of
``torch_optim`` state dictionaries.
"""
from __future__ import annotations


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
