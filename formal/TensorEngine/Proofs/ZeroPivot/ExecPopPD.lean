import TensorEngine.Proofs.DyckTracking.GramFloor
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
  DyckTracking.integral_sq_sum (F := fun a u => eg u a) (fun a _ b _ => integrable_eg_mul h a b) v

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
    have hpos (w : S → ℝ) (hw : w ≠ 0) : 0 < qq w := by
      have hw' : ∃ a : S, w a ≠ 0 := by
        by_contra hall
        push Not at hall
        exact hw (funext hall)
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
      exact lt_of_lt_of_le (mul_pos (sq_pos_of_ne_zero (mem_filter.1 hmT).2) (hS m hmS).2) this
    obtain ⟨lam, hlam, hfloor⟩ := DyckTracking.exists_quad_floor G fun w hw => hpos w hw
    refine ⟨lam, hlam, fun v => ?_⟩
    have hcombo : (combo S v : Row K → ℝ) = combo S (ext fun a : S => v a) := by
      funext u
      unfold combo
      refine Finset.sum_congr rfl fun a ha => ?_
      simp [ext, ha]
    rw [hcombo, ← hqq (fun a : S => v a), ← Finset.sum_coe_sort S fun a => v a ^ 2]
    exact hfloor fun a : S => v a
  · refine ⟨1, one_pos, fun v => ?_⟩
    rw [Finset.not_nonempty_iff_eq_empty.1 hne, Finset.sum_empty, mul_zero]
    exact integral_nonneg fun _ => sq_nonneg _

end TensorEngine.BorelFeedback
