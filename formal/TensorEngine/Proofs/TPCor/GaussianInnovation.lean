import TensorEngine.Proofs.Programs.General.BPLikeDefs
import TensorEngine.Proofs.Programs.Kernel
import TensorEngine.Proofs.Programs.Measurable.Master

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.TPCor

open Programs
open Programs.Measurable (limLaw popGram retained resStar stepRow)

variable {m : ℕ} (mat : ℕ → Fin m) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  (φ : (j : ℕ) → (Fin j → ℝ) → ℝ)

abbrev choleskyLaw (j : ℕ) : Measure (Fin j → ℝ) :=
  (stdPi j).map (mv (limStage (cls mat tr) σ φ j))

/-- The regression residual must be orthogonal only to the retained opposite-class answers (P76 (2.3)). -/
def OppositeOrthogonal (j : ℕ) : Prop :=
  let γ := choleskyLaw mat tr σ φ j
  ∀ t ∈ retained mat tr σ φ γ (oppClass mat tr j),
    (∫ u, eg u t * resStar mat tr σ φ γ u ∂γ) = 0

/-- One singular-or-nonsingular regression step of [L:466,F:179-189] on the retained population basis. -/
theorem gaussian_innovation_step (hm : ∀ j, Measurable (φ j)) (j : ℕ)
    (h₂ : ∀ t ≤ j, MemLp (inp σ φ j t) 2 (choleskyLaw mat tr σ φ j)) :
    let γ := choleskyLaw mat tr σ φ j
    let γ' := choleskyLaw mat tr σ φ (j + 1)
    (∀ t : Fin (j + 1), (∫ u, u (Fin.last j) * u t ∂γ') =
      if cls mat tr j = cls mat tr t then popGram σ φ γ j t else 0) ∧
    (OppositeOrthogonal mat tr σ φ j → (γ.prod (gaussianReal 0 1)).map (stepRow mat tr σ φ γ) = γ') := by
  sorry

theorem regression_law_eq_cholesky (hm : ∀ j, Measurable (φ j)) (k : ℕ)
    (h₂ : ∀ j < k, ∀ t ≤ j, MemLp (inp σ φ j t) 2 (choleskyLaw mat tr σ φ j))
    (ho : ∀ j < k, OppositeOrthogonal mat tr σ φ j) :
    limLaw mat tr σ φ k = choleskyLaw mat tr σ φ k := by
  induction k with
  | zero =>
    have e : mv (limStage (cls mat tr) σ φ 0) =
        fun _ : Fin 0 → ℝ => (Fin.elim0 : Fin 0 → ℝ) := funext fun _ => Subsingleton.elim _ _
    simp [limLaw, choleskyLaw, e, Measure.map_const]
  | succ k ih =>
    have hk := ih (fun j hj => h₂ j (Nat.lt_succ_of_lt hj))
      (fun j hj => ho j (Nat.lt_succ_of_lt hj))
    rw [limLaw, hk]
    exact (gaussian_innovation_step mat tr σ φ hm k (h₂ k k.lt_succ_self)).2 (ho k k.lt_succ_self)

/-- Simultaneous readout sign reversal makes each opposite output times the new residual odd [F:157-165]. -/
theorem opposite_orthogonal_of_parity (hm : ∀ j, Measurable (φ j))
    {k : ℕ} (hφ : ∀ j ≤ k, Programs.Measurable.PolyBounded (φ j)) (rd : Fin m → Bool)
    (hb : BPLike mat tr φ rd (k + 1)) : OppositeOrthogonal mat tr σ φ k := by
  sorry

end TensorEngine.TPCor
