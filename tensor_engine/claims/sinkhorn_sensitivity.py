"""Executed Sinkhorn column-sum sensitivity (`Proofs/SinkhornSensitivity/`): the copy defect is eps C rho^(K-1).

Lean: statement generated into `formal/TensorEngine/Generated/SinkhornSensitivity.lean`; proof in
`formal/TensorEngine/Proofs/SinkhornSensitivity.lean`."""
from __future__ import annotations

import math
from typing import NamedTuple

from .core import Claim, claim_exports

AREA = "SinkhornSensitivity"
LEAN_IMPORTS = (
    "TensorEngine.Ops.Sinkhorn",
    "TensorEngine.OpsReal",
    "TensorEngine.Proofs.SinkhornSensitivity.Constants",
)
# H_osc (p19 (8)), the eps-dependent constant, the gap's positivity and the floor bridge
EXTRA_THEOREMS: tuple[str, ...] = tuple(f"SinkhornSensitivity.{t}" for t in (
    "sinkhorn_divisor_osc_summable", "sinkhorn_initial_divisor_osc", "sinkhorn_column_sensitivity",
    "sinkGap_general", "sinkGap_ge", "sinkC1_le_bar", "sinkhorn_rows_floor", "sinkhorn_column_value",
    "sinkhorn_log_sensitivity"))


class Constants(NamedTuple):
    """`Constants.lean`'s R, tau, D, floor, gap, q for logit bound H and eps."""
    R: float
    tau: float
    D: float
    floor: float
    gap: float
    q: float


def constants(eps: float, H: float) -> Constants:
    R = math.exp(2 * H)
    tau = (R - 1) / (R + 1)
    D = math.log(R) + max(-math.log(1 - eps), math.log(1 + eps * R))
    floor = (1 - eps) * math.exp(-D)
    gap = (floor / (floor + eps)) ** 2 * (1 - tau)
    return Constants(R, tau, D, floor, gap, 1 - gap)


def _second_derivative_constants(gap: float) -> tuple[float, float, float]:
    """sinkSecondSpan, sinkSecondForce, sinkV for a gap (`Iterates2.lean`; the bars use the gap lower bound)."""
    span = 4 + 8 / gap
    force = 2 + span ** 2 / 4
    return span, force, 4 * force / gap


def column_prefactor(eps: float, H: float) -> float:
    """`sinkC1 eps H` of `Main.lean`: |d/ds column sum| <= eps C1 (1 - gap(eps, H + 1) / 2)^(K - 1)."""
    c, wide = constants(eps, H), constants(eps, H + 1)
    _, force, V = _second_derivative_constants(wide.gap)
    M = V + 2 * force
    return max(2 * c.R, (2 * wide.D + M / 2) / ((c.floor + eps) * (1 - wide.gap / 2)))


def uniform_rate(H: float) -> float:
    """rho = 1 - 1 / (sinkR (H + 1) + 1)^5 of `UniformMain.lean`."""
    return 1 - 1 / (math.exp(2 * (H + 1)) + 1) ** 5


def uniform_prefactor(H: float) -> float:
    """`sinkC1Bar H` of `UniformMain.lean`, the eps <= 1/2 constant independent of n and K."""
    R, wide = math.exp(2 * H), math.exp(2 * (H + 1))
    _, force, V = _second_derivative_constants(2 / (wide + 1) ** 5)
    return max(2 * R, (2 * math.log(wide * (wide + 2)) + (V + 2 * force) / 2) * (4 * R * (R + 2)))


_LOG_AND_VALUE = """
(∀ (n : ℕ) (ε H : ℝ) (K : ℕ) (Z E : Fin n → Fin n → ℝ) (i j : Fin n),
  1 ≤ n → 0 < ε → ε < 1 → 1 ≤ K → (∀ a b, |Z a b| ≤ H) → (∀ a b, |E a b| ≤ 1) →
  ∃ d : ℝ, HasDerivAt (fun s : ℝ => Real.log (Ops.sinkhorn K ε (fun a b => Z a b + s * E a b) i j)) d 0 ∧
    |d| ≤ 2 + 8 / SinkhornSensitivity.sinkGap ε H) ∧
(∀ (n : ℕ) (ε H : ℝ) (K : ℕ) (Z : Fin n → Fin n → ℝ) (j : Fin n),
  1 ≤ n → 0 < ε → ε < 1 → 2 ≤ K → (∀ a b, |Z a b| ≤ H) →
  |∑ i, Ops.sinkhorn K ε Z i j - (1 - ε)| ≤
    ε * SinkhornSensitivity.sinkD ε H / (SinkhornSensitivity.sinkFloor ε H + ε) *
      SinkhornSensitivity.sinkQ ε H ^ (K - 2))"""

_SENSITIVITY = """
(∀ H : ℝ, 0 ≤ H → ∃ C : ℝ, 0 ≤ C ∧
  ∀ (n : ℕ) (ε : ℝ) (K : ℕ) (Z E : Fin n → Fin n → ℝ) (j : Fin n),
    1 ≤ n → 0 < ε → ε ≤ 1 / 2 → 1 ≤ K → (∀ a b, |Z a b| ≤ H) → (∀ a b, |E a b| ≤ 1) →
    ∃ d : ℝ, HasDerivAt (fun s : ℝ => ∑ i, Ops.sinkhorn K ε (fun a b => Z a b + s * E a b) i j) d 0 ∧
      |d| ≤ ε * C * (1 - 1 / (SinkhornSensitivity.sinkR (H + 1) + 1) ^ 5) ^ (K - 1))"""

SINKHORN_COLUMN_SENSITIVITY = Claim(
    name="sinkhorn_column_sensitivity",
    used_by="the sinkhorn primitive's copy-defect assumptions (`sinkhorn._copy_defect`)",
    statement=("The executed Sinkhorn (`torch_ops.sinkhorn`, the Lean `Ops.sinkhorn`) on logits |Z_ij| <= H, "
               "directions |E_ij| <= 1 and 0 < eps < 1, for any n >= 1 and K >= 1 iterations. Log-sensitivity: "
               "s -> log sinkhorn(Z + sE)_ij is differentiable at 0 with |derivative| <= 2 + 8 / delta, delta = "
               "`sinkGap eps H`. Column sums (K >= 2): |sum_i sinkhorn(Z)_ij - (1 - eps)| <= eps D / (h + eps) "
               "q^(K-2), so the limiting column sums are 1 - eps (defect eps), with D, h, q = 1 - delta of "
               "`Constants.lean` (`constants`). Column-sum sensitivity: for every H, with C = `sinkC1Bar H` "
               "(`Constants.lean`, explicit, independent of n and K) and rho = 1 - 1 / (exp(2 (H + 1)) + 1)^5 < 1, "
               "for every eps <= 1/2: |d/ds sum_i sinkhorn(Z + sE)_ij| <= eps C rho^(K-1) at s = 0 (the sharper "
               "eps-dependent form is `sinkhorn_column_sensitivity`, for all 0 < eps < 1). The rate is at H + 1 for "
               "logits bounded by H (an artefact of the interpolation route), C and rho are eps-uniform only for "
               "eps <= 1/2, and all statements are over the reals: float rounding is not covered. The log-"
               "oscillations of the row and column normalisation divisors sum over the rounds to at most 2 (1 + q) D "
               "/ delta (`sinkhorn_divisor_osc_summable`); the initial column divisor oscillates by at most 2H "
               "(`sinkhorn_initial_divisor_osc`)."),
    terms=(),
    lean_identity=_LOG_AND_VALUE + " ∧" + _SENSITIVITY,
    facts={"column_sum_sensitivity": _SENSITIVITY},
)

CLAIMS = (SINKHORN_COLUMN_SENSITIVITY,)

__all__ = claim_exports(globals())
