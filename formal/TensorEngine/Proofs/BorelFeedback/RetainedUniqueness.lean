-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.PopulationRetained

open Finset MeasureTheory
open scoped Matrix

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (gramMat popGram isUnit_det_gramMat_retained)

variable {M L K k : ℕ} {P : Program M L}

/-- The retained population Gram is invertible, so representations in retained inputs are unique. -/
lemma retained_coefficients_unique (h : Standing P K) (hk : k < K) (a b : ℕ → ℝ)
    (hEq : ∀ᵐ u ∂(P.pop k).law,
      (∑ j ∈ P.same k, a j * inp 1 P.freeze k j u) = ∑ j ∈ P.same k, b j * inp 1 P.freeze k j u) :
    ∀ j ∈ P.same k, a j = b j := by
  let S := P.same k
  let D := gramMat (popGram 1 P.freeze (P.pop k).law) S
  let c (j : S) := a j - b j
  have hu : ∀ᵐ u ∂(P.pop k).law, ∑ j ∈ S, (a j-b j)*inp 1 P.freeze k j u = 0 := by
    filter_upwards [hEq] with u hu
    simp only [sub_mul,Finset.sum_sub_distrib, S]
    exact sub_eq_zero.2 hu
  have hL := memLp_population_inp h k hk
  have hD : IsUnit D.det := isUnit_det_gramMat_retained hL subset_rfl
  have hker : D *ᵥ c = 0 := by
    funext i
    change (∑ j : S, popGram 1 P.freeze (P.pop k).law i.val j.val * (a j.val-b j.val)) = 0
    rw [Finset.sum_coe_sort S (fun j => popGram 1 P.freeze (P.pop k).law i.val j * (a j-b j))]
    let f (j : ℕ) (u : Row k) := (a j-b j)*(inp 1 P.freeze k i.val u * inp 1 P.freeze k j u)
    have hi (j : ℕ) (_ : j ∈ S) : Integrable (f j) (P.pop k).law :=
      ((hL i.val).integrable_mul (hL j)).const_mul _
    have hf (j : ℕ) :
        popGram 1 P.freeze (P.pop k).law i.val j * (a j-b j) = ∫ u, f j u ∂(P.pop k).law := by
      rw [integral_const_mul]
      simp only [popGram,mul_comm]
    simp_rw [hf]
    rw [← integral_finset_sum _ hi]
    refine (integral_congr_ae (g := fun _ => 0) ?_).trans (by simp)
    filter_upwards [hu] with u hu
    calc
      (∑ j ∈ S, f j u) = inp 1 P.freeze k i.val u * ∑ j ∈ S, (a j-b j)*inp 1 P.freeze k j u := by
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun _ _ => by dsimp [f]; ring
      _ = 0 := by rw [hu,mul_zero]
  have hC := congrArg (fun z => D⁻¹ *ᵥ z) hker
  rw [Matrix.mulVec_mulVec, Matrix.nonsing_inv_mul _ hD, Matrix.one_mulVec, Matrix.mulVec_zero] at hC
  intro j hj
  exact sub_eq_zero.1 (congrFun hC ⟨j,hj⟩)

end TensorEngine.BorelFeedback
