import TensorEngine.Proofs.ZeroPivot.ExecPopGram

open Finset MeasureTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

variable {M L K : ℕ} {P : Program M L}

/-- The population second moments of earlier coordinates. -/
def popGramEntry (P : Program M L) (K a b : ℕ) : ℝ :=
  ∫ u, eg u a * eg u b ∂(P.pop K).law

lemma integral_combo_sq (h : Standing P K) (S : Finset ℕ) (v : ℕ → ℝ) :
    ∫ u, combo S v u ^ 2 ∂(P.pop K).law =
      ∑ a ∈ S, ∑ b ∈ S, v a * v b * popGramEntry P K a b := by
  obtain ⟨-, hpoly⟩ := probability_moments_pop h K le_rfl
  have hint (a b : ℕ) : Integrable (fun u : Row K => eg u a * eg u b) (P.pop K).law := by
    refine hpoly.integrable (((measurable_combo {a} (fun _ => 1) K).mul
      (measurable_combo {b} (fun _ => 1) K)).congr ?_ |>.aestronglyMeasurable) ⟨1, 2, fun u => ?_⟩
    sorry
  sorry

end TensorEngine.BorelFeedback
