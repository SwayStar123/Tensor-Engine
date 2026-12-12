import TensorEngine.Proofs.Programs.Rate.Fast
import TensorEngine.Proofs.Programs.Rate.CvI

open MeasureTheory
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
    obtain ⟨C,hC,h⟩ := h (q+2)
    refine ⟨C,hC,fun n hn => ?_⟩
    apply (ENNReal.le_div_iff_mul_le (Or.inl (width_pow_ne_zero hn 2))
      (Or.inl (width_pow_ne_top n 2))).2
    have hn' := (ENNReal.le_div_iff_mul_le (Or.inl (width_pow_ne_zero hn (q+2)))
      (Or.inl (width_pow_ne_top n (q+2)))).1 (h n hn)
    simpa only [pow_add, mul_comm, mul_left_comm, mul_assoc] using hn'
  · intro h q
    obtain ⟨C,hC,h⟩ := h q
    refine ⟨C,hC,fun n hn => ?_⟩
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

end TensorEngine.Rate
