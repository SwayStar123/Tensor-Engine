import TensorEngine.Proofs.ZeroPivot.ExecPopGram

open Finset MeasureTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

variable {M L K : ℕ} {P : Program M L}

/-- The population second moments of earlier coordinates. -/
def popGramEntry (P : Program M L) (K a b : ℕ) : ℝ :=
  ∫ u, eg u a * eg u b ∂(P.pop K).law

lemma measurable_eg' (k a : ℕ) : Measurable fun u : Row k => eg u a := by
  unfold eg
  split_ifs with h
  · exact measurable_pi_apply _
  · exact measurable_const

lemma integrable_eg_mul (h : Standing P K) (a b : ℕ) :
    Integrable (fun u : Row K => eg u a * eg u b) (P.pop K).law := by
  obtain ⟨-, hpoly⟩ := probability_moments_pop h K le_rfl
  refine hpoly.integrable ((measurable_eg' K a).mul (measurable_eg' K b)).aestronglyMeasurable
    ⟨1, 2, fun u => ?_⟩
  rw [abs_mul, one_mul, sq]
  exact mul_le_mul ((abs_eg_le_norm' u a).trans (by linarith)) ((abs_eg_le_norm' u b).trans (by linarith))
    (abs_nonneg _) (by positivity)

lemma integral_combo_sq (h : Standing P K) (S : Finset ℕ) (v : ℕ → ℝ) :
    ∫ u, combo S v u ^ 2 ∂(P.pop K).law =
      ∑ a ∈ S, ∑ b ∈ S, v a * v b * popGramEntry P K a b := by
  have hexp (u : Row K) : combo S v u ^ 2 = ∑ a ∈ S, ∑ b ∈ S, v a * v b * (eg u a * eg u b) := by
    unfold combo
    rw [sq, Finset.sum_mul_sum]
    exact Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => by ring
  simp_rw [hexp]
  rw [integral_finset_sum _ fun a _ => integrable_finset_sum _ fun b _ =>
    (integrable_eg_mul h a b).const_mul _]
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [integral_finset_sum _ fun b _ => (integrable_eg_mul h a b).const_mul _]
  exact Finset.sum_congr rfl fun b _ => integral_const_mul _ _

end TensorEngine.BorelFeedback
