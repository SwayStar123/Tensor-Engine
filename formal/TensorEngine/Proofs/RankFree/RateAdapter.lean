import TensorEngine.Proofs.Programs.Rate.Fast
import TensorEngine.Proofs.Programs.Rate.CvI

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Rate

private lemma width_pow_ne_zero {n : ℕ} (hn : 1 ≤ n) (q : ℕ) :
    (n : ℝ≥0∞)^q ≠ 0 :=
  pow_ne_zero _ (by exact_mod_cast (show n ≠ 0 by omega))

private lemma width_pow_ne_top (n q : ℕ) : (n : ℝ≥0∞)^q ≠ ∞ :=
  ENNReal.pow_ne_top (ENNReal.natCast_ne_top n)

/-- Fast tails are exactly inverse-square tails under every polynomial width weight. -/
lemma fastRate_iff_weighted_invSq {a : ℕ → ℝ≥0∞} :
    FastRate a ↔ ∀ q : ℕ, InvSqRate (fun n => (n : ℝ≥0∞)^q * a n) := by
  constructor
  · intro h q
    obtain ⟨C, hC, h⟩ := h (q + 2)
    refine ⟨C, hC, fun n hn => ?_⟩
    apply (ENNReal.le_div_iff_mul_le (Or.inl (width_pow_ne_zero hn 2))
      (Or.inl (width_pow_ne_top n 2))).2
    have hn' := (ENNReal.le_div_iff_mul_le (Or.inl (width_pow_ne_zero hn (q + 2)))
      (Or.inl (width_pow_ne_top n (q + 2)))).1 (h n hn)
    simpa only [pow_add, mul_comm, mul_left_comm, mul_assoc] using hn'
  · intro h q
    obtain ⟨C, hC, h⟩ := h q
    refine ⟨C, hC, fun n hn => ?_⟩
    apply (ENNReal.le_div_iff_mul_le (Or.inl (width_pow_ne_zero hn q))
      (Or.inl (width_pow_ne_top n q))).2
    have hn' : 1 ≤ (n : ℝ≥0∞) := by exact_mod_cast hn
    calc
      _ ≤ C / (n : ℝ≥0∞)^2 := by simpa only [mul_comm] using h n hn
      _ ≤ C / 1 := ENNReal.div_le_div_left (one_le_pow₀ hn') _
      _ = C := div_one _

/-- Polynomial reweighting of the width-indexed measures, not a change to the events. -/
def widthWeighted {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    (μ : ∀ n, Measure (Ω n)) (q : ℕ) (n : ℕ) : Measure (Ω n) :=
  (n : ℝ≥0∞)^q • μ n

lemma fast_event_iff_weighted {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    (μ : ∀ n, Measure (Ω n)) (E : ∀ n, Set (Ω n)) :
    FastRate (fun n => μ n (E n)) ↔ ∀ q, InvSqRate (fun n => widthWeighted μ q n (E n)) := by
  simpa only [widthWeighted, Measure.smul_apply, smul_eq_mul] using
    (fastRate_iff_weighted_invSq (a := fun n => μ n (E n)))

lemma cvIFast_iff_weighted {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    (μ : ∀ n, Measure (Ω n)) (X : ∀ n, Ω n → ℝ) (x : ℝ) :
    CvI FastRate μ X x ↔ ∀ q, CvI InvSqRate (widthWeighted μ q) X x := by
  constructor
  · intro h q ε hε
    exact (fast_event_iff_weighted μ _).mp (h ε hε) q
  · intro h ε hε
    exact (fast_event_iff_weighted μ _).mpr fun q => h q ε hε

/-- Vanishing at every weight suffices for events under probability laws. -/
lemma fast_event_of_weighted_prob {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    (μ : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (μ n)] (E : ∀ n, Set (Ω n))
    (h : ∀ q, ProbRate (fun n => widthWeighted μ q n (E n))) :
    FastRate (fun n => μ n (E n)) := by
  intro q
  obtain ⟨N, hN⟩ := eventually_atTop.mp ((h q).eventually (Iio_mem_nhds zero_lt_one))
  obtain ⟨C, hC, hb⟩ := FastRate.below N q
  refine ⟨C + 1, ENNReal.add_ne_top.mpr ⟨hC, ENNReal.one_ne_top⟩, fun n hn => ?_⟩
  by_cases he : n < N
  · have hc : 1 ≤ C / (n : ℝ≥0∞) ^ q := by simpa only [if_pos he] using hb n hn
    exact prob_le_one.trans (hc.trans (ENNReal.div_le_div_right le_self_add _))
  · apply (ENNReal.le_div_iff_mul_le (Or.inl (width_pow_ne_zero hn q))
      (Or.inl (width_pow_ne_top n q))).mpr
    have hw : widthWeighted μ q n (E n) < 1 := hN n (le_of_not_gt he)
    rw [mul_comm]
    refine le_trans ?_ (show 1 ≤ C + 1 from le_add_self)
    simpa only [widthWeighted, Measure.smul_apply, smul_eq_mul] using hw.le

/-- Accumulate same-draw column errors, refreshing scalar registers even at stage zero. -/
theorem frozen_feedback_prefix {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    {I : (ℕ → ℝ≥0∞) → Prop} (hI : RateIdeal I 2) (μ : ℕ → ∀ n, Measure (Ω n))
    {K : ℕ} (error : ℕ → ∀ n, Ω n → ℝ) {scalars extra input : ℕ → Prop}
    (hzero : ∀ n ω, error 0 n ω = 0) (initial : extra 0)
    (column : ∀ k < K, (∀ q, CvI I (μ q) (error k) 0) → scalars k → extra k →
      (∀ q, CvI I (μ q) (fun n ω => error (k + 1) n ω - error k n ω) 0) ∧ input k)
    (bootstrap : ∀ k < K, (∀ q, CvI I (μ q) (error k) 0) → scalars k → extra k →
      (∀ q, CvI I (μ q) (error (k + 1)) 0) → input k → extra (k + 1))
    (refresh : ∀ k ≤ K, (∀ j < k, scalars j) → (∀ q, CvI I (μ q) (error k) 0) →
      extra k → scalars k) :
    (∀ q, CvI I (μ q) (error K) 0) ∧ scalars K ∧ extra K := by
  have go : ∀ k ≤ K, (∀ q, CvI I (μ q) (error k) 0) ∧ scalars k ∧ extra k := by
    intro k
    induction k using Nat.strong_induction_on with
    | h k ih =>
      intro hk
      have step : (∀ q, CvI I (μ q) (error k) 0) ∧ extra k := by
        cases k with
        | zero => exact ⟨fun q => (CvI.const (μ := μ q) hI 0).congr (fun n ω => (hzero n ω).symm), initial⟩
        | succ j =>
          obtain ⟨hr, hs, he⟩ := ih j (Nat.lt_succ_self j) (Nat.le_of_lt hk)
          obtain ⟨hd, hx⟩ := column j hk hr hs he
          have hr' (q : ℕ) : CvI I (μ q) (error (j + 1)) 0 := by
            simpa only [sub_add_cancel, zero_add] using CvI.add hI (hd q) (hr q)
          exact ⟨hr', bootstrap j hk hr hs he hr' hx⟩
      exact ⟨step.1, refresh k hk (fun j hj => (ih j hj (hj.le.trans hk)).2.1) step.1 step.2, step.2⟩
  exact go K le_rfl

end TensorEngine.Rate
