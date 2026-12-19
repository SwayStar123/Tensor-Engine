"""Executed Sinkhorn column-sum sensitivity (`Proofs/SinkhornSensitivity/`): the copy defect is eps C rho^(K-1).

Lean: statement generated into `formal/TensorEngine/Generated/SinkhornSensitivity.lean`; proof in
`formal/TensorEngine/Proofs/SinkhornSensitivity.lean`."""
from __future__ import annotations

from .core import Bounds, Claim, claim_exports
from ..assumptions import BOUNDED_LOGITS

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


_LOG_AND_VALUE = """
(∀ (n : ℕ) (ε H : ℝ) (K : ℕ) (Z E : Fin n → Fin n → ℝ) (i j : Fin n),
  ∀ (hr_at_least_one_term : 1 ≤ n), 0 < ε → ∀ (hp_bounded_sinkhorn_logits : ε < 1), ∀ (hf_sinkhorn_iterations : 1 ≤ K),
    ∀ (hp_bounded_sinkhorn_logits : (∀ a b, |Z a b| ≤ H)), ∀ (hd_unit_perturbation : (∀ a b, |E a b| ≤ 1)),
  ∃ d : ℝ, HasDerivAt (fun s : ℝ => Real.log (Ops.sinkhorn K ε (fun a b => Z a b + s * E a b) i j)) d 0 ∧
    |d| ≤ 2 + 8 / SinkhornSensitivity.sinkGap ε H) ∧
(∀ (n : ℕ) (ε H : ℝ) (K : ℕ) (Z : Fin n → Fin n → ℝ) (j : Fin n),
  ∀ (hr_at_least_one_term : 1 ≤ n), 0 < ε → ∀ (hp_bounded_sinkhorn_logits : ε < 1), 2 ≤ K →
    ∀ (hp_bounded_sinkhorn_logits : (∀ a b, |Z a b| ≤ H)),
  |∑ i, Ops.sinkhorn K ε Z i j - (1 - ε)| ≤
    ε * SinkhornSensitivity.sinkD ε H / (SinkhornSensitivity.sinkFloor ε H + ε) *
      SinkhornSensitivity.sinkQ ε H ^ (K - 2))"""

_SENSITIVITY = """
(∀ (n : ℕ) (ε H : ℝ) (K : ℕ) (Z E : Fin n → Fin n → ℝ) (j : Fin n),
  ∀ (hr_at_least_one_term : 1 ≤ n), 0 < ε → ∀ (hp_bounded_sinkhorn_logits : ε ≤ 1 / 2),
    ∀ (hf_sinkhorn_iterations : 1 ≤ K), ∀ (hp_bounded_sinkhorn_logits : (∀ a b, |Z a b| ≤ H)),
    ∀ (hd_unit_perturbation : (∀ a b, |E a b| ≤ 1)),
  ∃ d : ℝ, HasDerivAt (fun s : ℝ => ∑ i, Ops.sinkhorn K ε (fun a b => Z a b + s * E a b) i j) d 0 ∧
    |d| ≤ ε * SinkhornSensitivity.sinkC1Bar H * (1 - 1 / (SinkhornSensitivity.sinkR (H + 1) + 1) ^ 5) ^ (K - 1))"""

SINKHORN_COLUMN_SENSITIVITY = Claim(
    name="sinkhorn_column_sensitivity",
    bounds=Bounds.UPPER,
    used_by="the sinkhorn primitive's copy-defect assumptions (`sinkhorn._copy_defect`)",
    statement=("Executed Sinkhorn (`torch_ops.sinkhorn`, Lean `Ops.sinkhorn`), n >= 1, K iterations, logits |Z| <= H, "
               "directions |E| <= 1, over the reals (float rounding not covered). For 0 < eps < 1: the "
               "log-entries have derivative <= 2 + 8 / delta (K >= 1), and the column sums are within eps D / (h + "
               "eps) q^(K-2) of 1 - eps (K >= 2), delta = 1 - q the gap, D, h of `Constants.lean`. For eps <= 1/2, "
               "|d/ds sum_i sinkhorn(Z + sE)_ij| <= eps C rho^(K-1) with C = `sinkC1Bar H` independent of n and K "
               "(a bound on the l1 norm of the column sum's logit gradient, not per entry), and rho = 1 - 1 / "
               "(exp(2 (H + 1)) + 1)^5 (the rate is at H + 1, an artefact of the interpolation route; the "
               "eps-dependent form is `sinkhorn_column_sensitivity`, all 0 < eps < 1)."),
    terms=(),
    lean_identity=_LOG_AND_VALUE + " ∧" + _SENSITIVITY,
    facts={"column_sum_sensitivity": _SENSITIVITY},
    rests=(BOUNDED_LOGITS,),
)

CLAIMS = (SINKHORN_COLUMN_SENSITIVITY,)

__all__ = claim_exports(globals())
