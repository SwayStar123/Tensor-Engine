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

/-- The retained innovations make the population Gram form of the earlier coordinates positive definite. -/
lemma pop_gram_lower (h : Standing P K) {S : Finset ℕ} (hS : ∀ a ∈ S, a < K ∧ 0 < P.pivot a) :
    ∃ lam > 0, ∀ v : ℕ → ℝ, lam * ∑ a ∈ S, v a ^ 2 ≤ ∫ u, combo S v u ^ 2 ∂(P.pop K).law := by
  classical
  by_cases hne : S.Nonempty
  · let G : S → S → ℝ := fun a b => popGramEntry P K a b
    let qq : (S → ℝ) → ℝ := fun w => ∑ a : S, ∑ b : S, w a * w b * G a b
    let ext : (S → ℝ) → ℕ → ℝ := fun w a => if ha : a ∈ S then w ⟨a, ha⟩ else 0
    have hqq (w : S → ℝ) : qq w = ∫ u, combo S (ext w) u ^ 2 ∂(P.pop K).law := by
      rw [integral_combo_sq h]
      unfold qq
      rw [← Finset.sum_coe_sort S]
      refine Finset.sum_congr rfl fun a _ => ?_
      rw [← Finset.sum_coe_sort S]
      refine Finset.sum_congr rfl fun b _ => ?_
      simp [ext, G]
    have hcont : Continuous qq := by fun_prop
    have hpos (w : S → ℝ) (hw : w ∈ Metric.sphere (0 : S → ℝ) 1) : 0 < qq w := by
      have hw' : ∃ a : S, w a ≠ 0 := by
        by_contra hall
        push_neg at hall
        have : w = 0 := funext hall
        rw [this] at hw
        simp at hw
      have hT : (S.filter fun a => ext w a ≠ 0).Nonempty := by
        obtain ⟨a, ha⟩ := hw'
        exact ⟨a, mem_filter.2 ⟨a.2, by simpa [ext, a.2] using ha⟩⟩
      set m := (S.filter fun a => ext w a ≠ 0).max' hT
      have hmT := Finset.max'_mem _ hT
      have hmS : m ∈ S := (mem_filter.1 hmT).1
      have hmax : ∀ a ∈ S, ext w a ≠ 0 → a ≤ m := fun a ha hv =>
        Finset.le_max' _ a (mem_filter.2 ⟨ha, hv⟩)
      have := pop_sq_lower h (fun a ha => (hS a ha).1) hmS hmax
      rw [← hqq] at this
      exact lt_of_lt_of_le (mul_pos (pow_pos_of_ne_zero (mem_filter.1 hmT).2) (hS m hmS).2) this
    sorry
  · refine ⟨1, one_pos, fun v => ?_⟩
    rw [Finset.not_nonempty_iff_eq_empty.1 hne]
    simp

end TensorEngine.BorelFeedback
