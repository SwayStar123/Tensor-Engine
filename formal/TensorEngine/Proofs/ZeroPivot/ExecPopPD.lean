import TensorEngine.Proofs.GramFloor
import TensorEngine.Proofs.ZeroPivot.ExecPopGram

open Finset MeasureTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (abs_eg_le measurable_eg)

variable {M L K : ℕ} {P : Program M L}

/-- The population second moments of earlier coordinates. -/
def popGramEntry (P : Program M L) (K a b : ℕ) : ℝ :=
  ∫ u, eg u a * eg u b ∂(P.pop K).law

lemma integrable_eg_mul (h : Standing P K) (a b : ℕ) :
    Integrable (fun u : Row K => eg u a * eg u b) (P.pop K).law := by
  obtain ⟨-, hpoly⟩ := probability_moments_pop h K le_rfl
  refine hpoly.integrable ((measurable_eg K a).mul (measurable_eg K b)).aestronglyMeasurable
    ⟨1, 2, fun u => ?_⟩
  rw [abs_mul, one_mul, sq]
  exact mul_le_mul ((abs_eg_le u a).trans (by linarith)) ((abs_eg_le u b).trans (by linarith))
    (abs_nonneg _) (by positivity)

lemma integral_combo_sq (h : Standing P K) (S : Finset ℕ) (v : ℕ → ℝ) :
    ∫ u, combo S v u ^ 2 ∂(P.pop K).law =
      ∑ a ∈ S, ∑ b ∈ S, v a * v b * popGramEntry P K a b :=
  integral_sq_sum (F := fun a u => eg u a) (fun a _ b _ => integrable_eg_mul h a b) v

/-- The retained innovations make the population Gram form of the earlier coordinates positive definite. -/
lemma pop_gram_lower (h : Standing P K) {S : Finset ℕ} (hS : ∀ a ∈ S, a < K ∧ 0 < P.pivot a) :
    ∃ lam > 0, ∀ v : ℕ → ℝ, lam * ∑ a ∈ S, v a ^ 2 ≤ ∫ u, combo S v u ^ 2 ∂(P.pop K).law := by
  have hi : ∀ a ∈ S, ∀ b ∈ S, Integrable (fun u => eg u a * eg u b) (P.pop K).law :=
    fun a _ b _ => integrable_eg_mul h a b
  obtain ⟨lam, hlam, hf⟩ := gram_floor (F := fun a u => eg u a) (μ := fun _ : Unit => (P.pop K).law)
    (fun _ => le_rfl) hi (fun v hv a ha => by
      by_contra hne
      let T := S.filter fun b => v b ≠ 0
      have ht : T.Nonempty := ⟨a, mem_filter.2 ⟨ha, hne⟩⟩
      obtain ⟨hm, hn⟩ := mem_filter.1 (T.max'_mem ht)
      have hmax : ∀ b ∈ S, v b ≠ 0 → b ≤ T.max' ht :=
        fun b hb hne => T.le_max' b (mem_filter.2 ⟨hb, hne⟩)
      have hp := (mul_pos (sq_pos_of_ne_zero hn) (hS _ hm).2).trans_le
        (pop_sq_lower h (fun i hi => (hS i hi).1) hm hmax)
      exact hp.ne' (integral_eq_zero_of_ae (hv.mono fun u hu => by simp [combo, hu])))
    (fun _ v => integrable_sq_sum hi v)
  exact ⟨lam, hlam, hf ()⟩

end TensorEngine.BorelFeedback
