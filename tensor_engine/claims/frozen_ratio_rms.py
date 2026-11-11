"""The frozen-filter step RMS of Adam's ratio readout behind `sde.FILTERED_RMS` (pro answer P47 items 1 and 6, reconciled
in `pro_answers_compare/P47.md`; no all-mesh tail bound). Lean: statements in `Generated/FrozenRatioRms.lean`, proofs in
`Proofs/FrozenRatioRms.lean`."""
from __future__ import annotations

from .core import Claim, PROBABILITY, claim_exports

AREA = "FrozenRatioRms"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Probability.Distributions.Gaussian.Real", "TensorEngine.OpsReal.Updates")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")

FROZEN_RATIO_RMS = Claim(
    name="frozen_ratio_rms",
    discharges=("filtered step RMS",),
    used_by=("sde.schedule, `sde._ratio_rms_proved`: discharges `filtered step RMS` for Adam's executed step "
             "m / (sqrt v + eps) (both moments bias-corrected EMAs, base eps > 0, base betas 0 <= b1, b1^2 < b2 < 1 "
             "with b2's clock moving; b1 < b2 implies b1^2 < b2 for b1 >= 0), iid Gaussian innovations at a frozen "
             "parameter, constant betas"),
    statement=("Lean: g_k = r + sigma xi_k, xi_k iid N(0, 1), eps > 0, 2 max(1/n, 1 - b2) <= 3/128, executed "
               "Ops.adamUpdate: A/(8 (s + e)^2) <= E step^2 <= (4 + 15 M0) A/(s + e)^2, A = E m^2 of the first moment, "
               "M0 = 2 (1 - b1^2)/(b2 - b1^2). Also the abstract sandwich and the weight algebra. Witnesses: iid N(0, 1) "
               "at (n, b1, b2) = (200, 0.9, 0.999), r = sigma = 1, E m^2 and E step^2 > 0; a +-1 space with K p < 1."),
    terms=(),
    lean_identity="""
(∀ {n : ℕ} {b1 b2 : ℝ}, 0 ≤ b1 → b1 ^ 2 < b2 → b2 < 1 →
  (∑ k : Fin n, Ops.emaWeights b1 n k ^ 2 / Ops.emaWeights b2 n k) * ∑ k : Fin n, Ops.emaWeights b2 n k ^ 2 ≤
    2 * (1 - b1 ^ 2) / (b2 - b1 ^ 2) * ∑ k : Fin n, Ops.emaWeights b1 n k ^ 2) ∧
(""" + PROBABILITY + """
  (m v : Ω → ℝ) (s e W p K : ℝ), Measurable m → Measurable v → Integrable (fun ω => m ω ^ 2) →
  Integrable (fun ω => m ω ^ 4) → 0 < s → 0 < e → 0 ≤ p → 0 ≤ K → (∀ ω, 0 ≤ v ω) →
  (∀ ω, m ω ^ 2 ≤ W ^ 2 * v ω) → volume {ω | 3 / 4 * s ^ 2 < |v ω - s ^ 2|} ≤ ENNReal.ofReal p →
  ∫ ω, m ω ^ 4 ≤ K * (∫ ω, m ω ^ 2) ^ 2 →
  (1 - Real.sqrt (K * p)) * (∫ ω, m ω ^ 2) / (2 * s + e) ^ 2 ≤ ∫ ω, (m ω / (Real.sqrt (v ω) + e)) ^ 2 ∧
  ∫ ω, (m ω / (Real.sqrt (v ω) + e)) ^ 2 ≤ (∫ ω, m ω ^ 2) / (s / 2 + e) ^ 2 +
    min (W ^ 2 * p) (Real.sqrt (K * p) * (∫ ω, m ω ^ 2) / e ^ 2)) ∧
(""" + PROBABILITY + """
  (n : ℕ) (ξ : Fin n → Ω → ℝ) (b1 b2 e r σ : ℝ) (g : Ω → ℕ → ℝ),
  1 ≤ n → (∀ k, Measurable (ξ k)) → iIndepFun ξ → (∀ k, HasLaw (ξ k) (gaussianReal 0 1) volume) →
  0 ≤ b1 → b1 ^ 2 < b2 → b2 < 1 → 0 < e → 0 < r ^ 2 + σ ^ 2 → 2 * max (1 / (n : ℝ)) (1 - b2) ≤ 3 / 128 →
  (∀ ω (k : Fin n), g ω (k + 1) = r + σ * ξ k ω) →
  (r ^ 2 + σ ^ 2 * ∑ k, Ops.emaWeights b1 n k ^ 2) / (8 * (Real.sqrt (r ^ 2 + σ ^ 2) + e) ^ 2) ≤
    ∫ ω, Ops.adamUpdate b1 b2 e (g ω) n ^ 2 ∧
  ∫ ω, Ops.adamUpdate b1 b2 e (g ω) n ^ 2 ≤
    (4 + 15 * (2 * (1 - b1 ^ 2) / (b2 - b1 ^ 2))) * (r ^ 2 + σ ^ 2 * ∑ k, Ops.emaWeights b1 n k ^ 2) /
      (Real.sqrt (r ^ 2 + σ ^ 2) + e) ^ 2) ∧
(∀ h κ : ℝ, 0 < h → h ≤ 1 → 0 ≤ κ → κ < 1 →
  2 * (1 - (1 - h) ^ 2) / ((1 - κ * h) - (1 - h) ^ 2) ≤ 2 / (1 - κ)) ∧
(∃ (Ω : Type) (_ : MeasureSpace Ω) (_ : IsProbabilityMeasure (volume : Measure Ω)) (m v : Ω → ℝ) (s e W p K : ℝ),
  Measurable m ∧ Measurable v ∧ Integrable (fun ω => m ω ^ 2) ∧ Integrable (fun ω => m ω ^ 4) ∧ 0 < s ∧ 0 < e ∧
  0 ≤ p ∧ 0 ≤ K ∧ (∀ ω, 0 ≤ v ω) ∧ (∀ ω, m ω ^ 2 ≤ W ^ 2 * v ω) ∧
  volume {ω | 3 / 4 * s ^ 2 < |v ω - s ^ 2|} ≤ ENNReal.ofReal p ∧ ∫ ω, m ω ^ 4 ≤ K * (∫ ω, m ω ^ 2) ^ 2 ∧
  K * p < 1 ∧ 0 < ∫ ω, m ω ^ 2 ∧ ∃ ω ω', v ω ≠ v ω') ∧
∃ (Ω : Type) (_ : MeasureSpace Ω) (_ : IsProbabilityMeasure (volume : Measure Ω)) (ξ : Fin 200 → Ω → ℝ)
  (b1 b2 e r σ : ℝ) (g : Ω → ℕ → ℝ),
  (∀ k, Measurable (ξ k)) ∧ iIndepFun ξ ∧ (∀ k, HasLaw (ξ k) (gaussianReal 0 1) volume) ∧
  0 ≤ b1 ∧ b1 ^ 2 < b2 ∧ b2 < 1 ∧ 0 < e ∧ 0 < r ^ 2 + σ ^ 2 ∧ 0 < σ ∧ 2 * max (1 / (200 : ℝ)) (1 - b2) ≤ 3 / 128 ∧
  (∀ ω (k : Fin 200), g ω (k + 1) = r + σ * ξ k ω) ∧
  0 < ∫ ω, (∑ k : Fin 200, Ops.emaWeights b1 200 k * (r + σ * ξ k ω)) ^ 2 ∧
  Integrable (fun ω => Ops.adamUpdate b1 b2 e (g ω) 200 ^ 2) ∧ 0 < ∫ ω, Ops.adamUpdate b1 b2 e (g ω) 200 ^ 2
""",
)

CLAIMS = (FROZEN_RATIO_RMS,)
EXTRA_THEOREMS: tuple[str, ...] = ()
__all__ = claim_exports(globals())
