import TensorEngine.Core.Consumer
import TensorEngine.Proofs.Core.Scale

namespace TensorEngine.Core.Consumer

open TensorEngine.Rules TensorEngine.Rules.Exp TensorEngine.Core.Scale

variable {A : Finset String} {r : String → ℝ}

variable {axes : List String}

private theorem gap_sound {m h : Exp} (ok : gap axes m h)
    (nonneg : ∀ a ∈ A, 0 ≤ r a) (grows : ∃ a ∈ axes, a ∈ A ∧ 0 < r a) :
    val A r m < val A r h := by
  simp only [gap, List.all_eq_true, decide_eq_true_eq] at ok
  have strict (a) (ha : a ∈ axes ++ (m.axes ++ h.axes)) :
      (m.get a : ℝ) < (h.get a : ℝ) := by
    exact_mod_cast ok a ha
  apply Finset.sum_lt_sum
  · intro a ha
    by_cases hm : a ∈ m.axes ++ h.axes
    · exact mul_le_mul_of_nonneg_right (strict a (List.mem_append.mpr (.inr hm))).le (nonneg a ha)
    · simp [List.mem_append] at hm
      rw [get_eq_zero_of_not_mem _ _ hm.1, get_eq_zero_of_not_mem _ _ hm.2]
  · obtain ⟨a, ha, hA, hg⟩ := grows
    exact ⟨a, hA, mul_lt_mul_of_pos_right (strict a (List.mem_append.mpr (.inl ha))) hg⟩

/-- Strict on every nonnegative ray growing along at least one declared axis.
    The others may all be fixed at reference size. -/
theorem dominates_sound {lower : Scale} {others : List Scale} (ok : dominates axes lower others)
    (nonneg : ∀ a ∈ A, 0 ≤ r a) (grows : ∃ a ∈ axes, a ∈ A ∧ 0 < r a) :
    ∀ upper ∈ others, sval A r upper < sval A r lower := by
  simp only [dominates, Bool.and_eq_true, List.all_eq_true, List.any_eq_true] at ok
  intro u hu
  obtain ⟨wu, F, hF, hf⟩ := ok.2 u hu
  have ne {s : Scale} (hs : s.wf) : s ≠ [] ∧ ∀ g ∈ s, g ≠ [] := by
    simpa [Scale.wf] using hs
  obtain ⟨g,hg,eg⟩ := exists_sval_eq (A := A) (r := r) (ne wu).1
  obtain ⟨m,hm,sm⟩ := hf g hg
  obtain ⟨h,hh,eh⟩ := exists_gval_eq (A := A) (r := r) ((ne ok.1.1).2 F hF)
  rw [eg]
  refine (gval_le hm).trans_lt (lt_of_lt_of_le ?_ (le_sval hF))
  rw [eh]
  exact gap_sound (sm h hh) nonneg grows

example : dominates ["n"] [[[("n", 1)]]] [[[[]]], [[[("n", 1/2)]]]] = true := by decide +kernel
example : dominates ["n","d"] [[[("n", 1)]]] [[[[]]]] = false := by decide +kernel

end TensorEngine.Core.Consumer
