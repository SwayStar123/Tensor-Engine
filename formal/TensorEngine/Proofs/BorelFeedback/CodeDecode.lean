-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.DyadicCode

open Filter MeasureTheory ProbabilityTheory
open scoped Topology ENNReal Classical

noncomputable section

namespace TensorEngine.BorelFeedback

/-- Sorted distinct samples in (0,1). -/
def SortedSample (n : ℕ) : Set (Row n) := {u | (∀ i, u i ∈ Set.Ioo 0 1) ∧ StrictMono u}

/-- The decoder's forward sample-average map. -/
def codeAverage {n : ℕ} (u : SortedSample n) : ℝ :=
  (∑ i, dyadicCode (u.val i)) / (n : ℝ)

/-- A Borel decoder on each disjoint code image (positive sample sizes). -/
def CodeDecoding : Prop :=
  (∀ n > 0, Function.Injective (@codeAverage n) ∧ MeasurableSet (Set.range (@codeAverage n)) ∧
    ∃ g : Set.range (@codeAverage n) → SortedSample n, Measurable g ∧
      ∀ x, codeAverage (g x) = x.val) ∧
  ∀ n m : ℕ, 0 < n → 0 < m → n ≠ m → Disjoint (Set.range (@codeAverage n)) (Set.range (@codeAverage m))

lemma code_average_injective (h : CodeIndependent) (n : ℕ) (hn : 0 < n) :
    Function.Injective (@codeAverage n) := by
  sorry

lemma code_inverse_borel (n : ℕ) (hn : 0 < n) (h : Function.Injective (@codeAverage n)) :
    MeasurableSet (Set.range (@codeAverage n)) ∧
    ∃ g : Set.range (@codeAverage n) → SortedSample n, Measurable g ∧
      ∀ x, codeAverage (g x) = x.val := by
  sorry

lemma code_sizes_disjoint (h : CodeIndependent) (n m : ℕ) (hn : 0 < n) (hm : 0 < m) (hne : n ≠ m) :
    Disjoint (Set.range (@codeAverage n)) (Set.range (@codeAverage m)) := by
  sorry

lemma code_decoding (h : CodeIndependent) : CodeDecoding :=
  ⟨fun n hn => ⟨code_average_injective h n hn, code_inverse_borel n hn (code_average_injective h n hn)⟩,
    code_sizes_disjoint h⟩

end TensorEngine.BorelFeedback
