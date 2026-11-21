import TensorEngine.Proofs.VardimPL.Truncation
import TensorEngine.Proofs.VardimRate.BalancedProfile
import TensorEngine.Proofs.VardimRate.BalancedProjection

noncomputable section

namespace TensorEngine.VardimRate

open VardimReal

variable {C : Type} [DecidableEq C] (S : Spec C) {T p pψ : ℕ} {L Lψ R : ℝ}
    {ψ : (Fin T → ℝ) → ℝ}

/-- One projected seed supplies every instruction, including repeated and transposed uses. -/
def projectedWeights (n : C → ℕ) (R : ℝ) (W : WIdx S n → ℝ) : WIdx S n → ℝ :=
  WithLp.ofLp (spectralProjection S n R (WithLp.toLp 2 W))

/-- The statistic in P72 (31) clips the arguments of both the program and the test. -/
def localizedAverage (n : C → ℕ) (R B : ℝ) (c : C) (ψ : (Fin T → ℝ) → ℝ)
    (W : WIdx S n → ℝ) : ℝ :=
  executedAverage (S.clipped B) n c (clipTest B ψ) (projectedWeights S n R W)

/-- P72 (28) inspects the coordinates of the original execution. -/
def localizationEvent (n : C → ℕ) (R B : ℝ) (T : ℕ) : Set (WIdx S n → ℝ) :=
  operatorEvent S n (Kstar R ((S.M : ℝ) + 1)) ∩
    {W | ∀ k : Fin T, ∀ i : Fin (n (S.outputClass k)), |outVec S n W k i| ≤ B}

/-- On P72's good event the localized and original class averages coincide, pathwise. -/
theorem localizedAverage_eq_on (P : PLProgram S T L p) (n : C → ℕ) (c : C) (R : ℝ)
    {B : ℝ} (hB : 0 ≤ B) :
    Set.EqOn (localizedAverage S n R B c ψ) (executedAverage S n c ψ)
      (localizationEvent S n R B T) := by
  sorry

/-- Unnormalized Euclidean form of P72 (30), with a common polynomial envelope for the prefix. -/
theorem projected_clipped_vector_lipschitz (P : PLProgram S T L p) (hR : 1 ≤ R) :
    ∃ H : ℝ, 0 ≤ H ∧ ∀ (n : C → ℕ) (N : ℕ), Balanced n R N → ∀ B : ℝ, 1 ≤ B →
      ∀ (k : Fin T) (W W' : WIdx S n → ℝ),
        ‖outVec (S.clipped B) n (projectedWeights S n R W) k -
          outVec (S.clipped B) n (projectedWeights S n R W') k‖ ≤
          H * B ^ (p * T) * Real.sqrt (∑ i, (W i - W' i) ^ 2) := by
  sorry

/-- Averaging the clipped test gains the inverse square root of its class width in P72 (31). -/
theorem localizedAverage_lipschitz (P : PLProgram S T L p) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
    (hR : 1 ≤ R) (c : C) :
    ∃ H : ℝ, 0 ≤ H ∧ ∀ (n : C → ℕ) (N : ℕ), Balanced n R N → ∀ B : ℝ, 1 ≤ B →
      ∀ W W', |localizedAverage S n R B c ψ W - localizedAverage S n R B c ψ W'| ≤
        (H * B ^ (p * T + pψ) / Real.sqrt N) * Real.sqrt (∑ i, (W i - W' i) ^ 2) := by
  sorry

/-- P72 (35) bounds the localized test even on seeds outside the good event. -/
theorem localizedAverage_abs_le (hψ : Limits.PseudoLipschitz ψ Lψ pψ) :
    ∃ D : ℝ, 0 ≤ D ∧ ∀ (n : C → ℕ) (c : C) (R B : ℝ), 1 ≤ B → ∀ W,
      |localizedAverage S n R B c ψ W| ≤ D * B ^ (pψ + 1) := by
  sorry

end TensorEngine.VardimRate
