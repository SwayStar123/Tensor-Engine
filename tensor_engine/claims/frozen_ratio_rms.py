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
             "with b2's clock moving) under iid Gaussian innovations at a frozen parameter"),
    statement=("Lean. (1) Abstract sandwich: m, v >= 0 random with m^2 <= W^2 v, P(|v - s^2| > 3/4 s^2) <= p, "
               "E m^4 <= K (E m^2)^2 give, for u = m / (sqrt v + e), (1 - sqrt(K p)) E m^2 / (2 s + e)^2 <= E u^2 <= "
               "E m^2 / (s/2 + e)^2 + min(W^2 p, sqrt(K p) E m^2 / e^2). (2) EMA weights a = emaWeights b1 n, c = "
               "emaWeights b2 n, 0 <= b1, b1^2 < b2 < 1: (sum a^2/c)(sum c^2) <= M0 sum a^2, M0 = 2 (1 - b1^2)/(b2 - "
               "b1^2) (one clock b1 = 1 - h, b2 = 1 - kappa h, kappa < 1, h <= 1: M0 <= 2/(1 - kappa); b1 fixed, b2 "
               "-> 1: M0 -> 2). (3) The executed Ops.adamUpdate at step n under gradients r + sigma xi_k, xi_k iid "
               "N(0, 1), eps > 0, 2 max(1/n, 1 - b2) <= 3/128: with A = r^2 + sigma^2 sum a^2 (the first moment's "
               "E m^2, `sde_frozen_filter_moments`) and s^2 = r^2 + sigma^2, A / (8 (s + e)^2) <= E step^2 <= (4 + "
               "15 M0) A / (s + e)^2. Frozen parameter and Gaussian innovations only; the moving-parameter limit is "
               "not covered."),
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
∃ (n : ℕ) (b1 b2 : ℝ), 1 ≤ n ∧ 0 ≤ b1 ∧ b1 ^ 2 < b2 ∧ b2 < 1 ∧ 2 * max (1 / (n : ℝ)) (1 - b2) ≤ 3 / 128
""",
)

CLAIMS = (FROZEN_RATIO_RMS,)
EXTRA_THEOREMS: tuple[str, ...] = ()
__all__ = claim_exports(globals())
