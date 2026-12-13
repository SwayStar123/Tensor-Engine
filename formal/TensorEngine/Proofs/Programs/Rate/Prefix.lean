import TensorEngine.Proofs.Programs.Rate.CvI

open MeasureTheory
open scoped ENNReal

namespace TensorEngine.Rate

/-- Accumulate same-draw column errors, refreshing scalar registers even at stage zero. -/
theorem frozen_feedback_prefix {ι : Type*} {Ω : ι → Type*} [∀ n, MeasurableSpace (Ω n)]
    {I : (ι → ℝ≥0∞) → Prop} (hI : RateClosed I) (μ : ∀ n, Measure (Ω n))
    {K : ℕ} (error : ℕ → ∀ n, Ω n → ℝ) {scalars extra input : ℕ → Prop}
    (hzero : ∀ n ω, error 0 n ω = 0) (initial : extra 0)
    (column : ∀ k < K, CvI I μ (error k) 0 → scalars k → extra k →
      CvI I μ (fun n ω => error (k + 1) n ω - error k n ω) 0 ∧ input k)
    (bootstrap : ∀ k < K, CvI I μ (error k) 0 → scalars k → extra k →
      CvI I μ (error (k + 1)) 0 → input k → extra (k + 1))
    (refresh : ∀ k ≤ K, (∀ j < k, scalars j) → CvI I μ (error k) 0 →
      extra k → scalars k) :
    CvI I μ (error K) 0 ∧ scalars K ∧ extra K := by
  have go : ∀ k ≤ K, CvI I μ (error k) 0 ∧ scalars k ∧ extra k := by
    intro k
    induction k using Nat.strong_induction_on with
    | h k ih =>
      intro hk
      have step : CvI I μ (error k) 0 ∧ extra k := by
        cases k with
        | zero => exact ⟨(CvI.const hI 0).congr (fun n ω => (hzero n ω).symm), initial⟩
        | succ j =>
          obtain ⟨hr, hs, he⟩ := ih j (Nat.lt_succ_self j) (Nat.le_of_lt hk)
          obtain ⟨hd, hx⟩ := column j hk hr hs he
          have hr' : CvI I μ (error (j + 1)) 0 := by
            simpa only [sub_add_cancel, zero_add] using hd.add hI hr
          exact ⟨hr', bootstrap j hk hr hs he hr' hx⟩
      exact ⟨step.1, refresh k hk (fun j hj => (ih j hj (hj.le.trans hk)).2.1) step.1 step.2, step.2⟩
  exact go K le_rfl

end TensorEngine.Rate
