"""Typed scale comparisons used by primitive nondegeneracy reads."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .graph import Tensor


class ScaleComponent(Enum):
    INITIAL = "init"
    TRAINED = "trained"


@dataclass(frozen=True)
class ScaleComparison:
    """The ratio of two scale components of a tensor."""
    tensor: Tensor
    numerator: ScaleComponent
    denominator: ScaleComponent

    def _component(self, derivation, component: ScaleComponent):
        if component is ScaleComponent.INITIAL:
            return derivation.forward[self.tensor.name]
        if component is ScaleComponent.TRAINED:
            return derivation.trained(self.tensor.name)
        raise ValueError(f"unsupported scale component {component!r}")

    def scale(self, derivation):
        return self._component(derivation, self.numerator) - self._component(derivation, self.denominator)

    def attained_scale(self, derivation, forward_attained: bool):
        return self.scale(derivation) if forward_attained else None

    @property
    def reference_label(self):
        return f"its {self.denominator.value} scale"

    @property
    def alternatives_label(self):
        return f"{self.numerator.value} / {self.denominator.value}"
