/- The reference array of the block step (task 41): the limit Gram matrix `gramLim` of the block inputs is positive
   semidefinite (a Gram matrix of the inputs as functions of the prefix limit Gaussian), hence is the Gram matrix of
   a finite array `Xs`, the weights of a Gaussian `rowS Xs g` with that covariance. -/
import Mathlib.Analysis.InnerProductSpace.Positive
import TensorEngine.Proofs.Programs.Univ.Layered.Step

open MeasureTheory Matrix

noncomputable section

namespace TensorEngine.Programs.Univ

open Limits (PseudoLipschitz)

variable {M : ℕ} {mat : ℕ → Fin M} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {K0 B : ℕ}

lemma integrable_inpFn_mul (hφ : ∀ k, ∃ L p, PseudoLipschitz (φ k) L p) (a d : Fin B) :
    Integrable (fun ξ => inpFn σ φ K0 a (mv (limStage mat σ φ K0) ξ) * inpFn σ φ K0 d (mv (limStage mat σ φ K0) ξ))
      (stdPi K0) := by
  obtain ⟨La, pa, ha⟩ := pl_inpFn (σ := σ) hφ K0 a
  obtain ⟨Ld, pd, hd⟩ := pl_inpFn (σ := σ) hφ K0 d
  exact (memLp_two_of_pl (Programs.PseudoLipschitz.comp_mv (Programs.PseudoLipschitz.mul' ha hd)
    (limStage mat σ φ K0))).integrable one_le_two

lemma gramLim_psd (hφ : ∀ k, ∃ L p, PseudoLipschitz (φ k) L p) :
    (Matrix.of (gramLim mat σ φ K0 B)).PosSemidef := by
  refine Matrix.PosSemidef.of_dotProduct_mulVec_nonneg ?_ fun x => ?_
  · ext a d
    simp [Matrix.conjTranspose_apply, gramLim, mul_comm]
  · set u : Fin B → (Fin K0 → ℝ) → ℝ := fun a ξ => inpFn σ φ K0 a (mv (limStage mat σ φ K0) ξ)
    have hint : ∀ a d, Integrable (fun ξ => u a ξ * u d ξ) (stdPi K0) := fun a d => integrable_inpFn_mul hφ a d
    have : star x ⬝ᵥ (Matrix.of (gramLim mat σ φ K0 B)) *ᵥ x = ∫ ξ, (∑ a, x a * u a ξ) ^ 2 ∂stdPi K0 := by
      simp only [dotProduct, Matrix.mulVec, star_trivial, Matrix.of_apply, gramLim]
      change ∑ a, x a * ∑ d, (∫ ξ, u a ξ * u d ξ ∂stdPi K0) * x d = _
      have : ∀ ξ, (∑ a, x a * u a ξ) ^ 2 = ∑ a, ∑ d, x a * x d * (u a ξ * u d ξ) := fun ξ => by
        rw [sq, Finset.sum_mul_sum]
        refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun d _ => by ring
      simp_rw [this]
      rw [integral_finsetSum _ fun a _ => integrable_finsetSum _ fun d _ => (hint a d).const_mul _]
      refine Finset.sum_congr rfl fun a _ => ?_
      rw [integral_finsetSum _ fun d _ => (hint a d).const_mul _, Finset.mul_sum]
      refine Finset.sum_congr rfl fun d _ => ?_
      rw [integral_const_mul]
      ring
    rw [this]
    exact integral_nonneg fun ξ => sq_nonneg _

/-- A finite array whose Gram matrix is `gramLim`. -/
lemma exists_ref (hφ : ∀ k, ∃ L p, PseudoLipschitz (φ k) L p) :
    ∃ (n' : ℕ) (Xs : Fin n' → Fin B → ℝ), ∀ a d, gram Xs a d = gramLim mat σ φ K0 B a d := by
  obtain ⟨n', v, hv⟩ :=
    Matrix.posSemidef_iff_eq_sum_vecMulVec.1 (gramLim_psd (mat := mat) (σ := σ) (K0 := K0) (B := B) hφ)
  refine ⟨n', v, fun a d => ?_⟩
  have := congrFun (congrFun hv a) d
  simpa [gram, Matrix.sum_apply, Matrix.vecMulVec_apply] using this.symm

end TensorEngine.Programs.Univ
