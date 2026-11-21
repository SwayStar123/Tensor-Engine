import TensorEngine.Proofs.ProgramsAS.Block
import TensorEngine.Proofs.VardimRate.BalancedConcentration

open MeasureTheory

noncomputable section

namespace TensorEngine.VardimRate

open VardimReal

variable {C : Type} [Fintype C] [DecidableEq C] (S : Spec C)
    {T p pψ : ℕ} {L Lψ : ℝ} {ψ : (Fin T → ℝ) → ℝ}

/-- P72 Lemma 13 (41) transfers the square-block rate along one fixed integer ray to TP3 [A:356-364]. -/
theorem commensurate_average_invSq (P : PLProgram S T L p) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
    (c : C) (q : C → ℕ) (hq : ∀ a, 0 < q a) {t : ℝ} (ht : 0 < t) :
    Rate.InvSqRate fun ℓ =>
      let n := fun a => ℓ * q a
      law S n {W | t ≤ |executedAverage S n c ψ W - S.realLimit (fun a => (q a : ℝ)) c ψ|} := by
  sorry

/-- P72 Lemma 13 (42) uses the same ray-specific tail constant to bound the error of the mean. -/
theorem commensurate_average_mean_bound (P : PLProgram S T L p) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
    (c : C) (q : C → ℕ) (hq : ∀ a, 0 < q a) :
    let f := S.realLimit (fun a => (q a : ℝ)) c ψ
    ∃ V : ℝ, 0 ≤ V ∧ ∀ t : ℝ, 0 < t → ∃ K : ℝ, 0 ≤ K ∧ ∀ ℓ : ℕ, 1 ≤ ℓ →
      let n := fun a => ℓ * q a
      let A := executedAverage S n c ψ
      (∫ W, (A W) ^ 2 ∂law S n) ≤ V ∧
        law S n {W | t ≤ |A W - f|} ≤ ENNReal.ofReal (K / (ℓ : ℝ) ^ 2) ∧
        |(∫ W, A W ∂law S n) - f| ≤ t + 2 * Real.sqrt (V * K) / ℓ := by
  sorry

end TensorEngine.VardimRate
