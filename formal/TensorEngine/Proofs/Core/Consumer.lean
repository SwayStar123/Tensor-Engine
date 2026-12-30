import TensorEngine.Core.Consumer
import TensorEngine.Proofs.Core.Scale

namespace TensorEngine.Core.Consumer

open TensorEngine.Rules TensorEngine.Rules.Exp TensorEngine.Core.Scale

variable {A : Finset String} {r : String → ℝ}

private theorem gap_sound {m h : Exp} (ok : gap m h)
    (present : ∀ a ∈ m.axes ++ h.axes, a ∈ A) (positive : ∀ a ∈ A, 0 < r a) :
    val A r m < val A r h := by
  simp only [gap, Bool.and_eq_true, Bool.not_eq_true',
    List.all_eq_true, decide_eq_true_eq] at ok
  have strict (a) (ha : a ∈ m.axes ++ h.axes) :
      (m.get a : ℝ) * r a < (h.get a : ℝ) * r a :=
    mul_lt_mul_of_pos_right (by exact_mod_cast ok.2 a ha) (positive a (present a ha))
  apply Finset.sum_lt_sum
  · intro a _
    by_cases ha : a ∈ m.axes ++ h.axes
    · exact (strict a ha).le
    · simp [List.mem_append] at ha
      rw [get_eq_zero_of_not_mem _ _ ha.1, get_eq_zero_of_not_mem _ _ ha.2]
  · obtain ⟨a, ha⟩ := List.exists_mem_of_ne_nil (m.axes ++ h.axes) (by obtain ⟨he,_⟩ := ok; simpa using he)
    exact ⟨a, present a ha, strict a ha⟩

private theorem covers {s : Scale} {g : List Exp} {m : Exp}
    (hg : g ∈ s) (hm : m ∈ g) {a : String} (ha : a ∈ m.axes) : a ∈ s.axes :=
  (mem_sortAxes _ _).mpr (List.mem_flatMap.mpr ⟨g, hg, List.mem_flatMap.mpr ⟨m, hm, ha⟩⟩)

/-- The selected lower bound is strictly above every competitor at every
    simultaneous positive growth rate on their axes, including max-min scales. -/
theorem dominates_sound {lower : Scale} {others : List Scale} (ok : dominates lower others)
    (present : ∀ s ∈ lower :: others, ∀ a ∈ s.axes, a ∈ A) (positive : ∀ a ∈ A, 0 < r a) :
    ∀ upper ∈ others, sval A r upper < sval A r lower := by
  simp only [dominates, Bool.and_eq_true, List.all_eq_true, List.any_eq_true] at ok
  intro u hu
  obtain ⟨wu, F, hF, hf⟩ := ok.2 u hu
  have ne {s : Scale} (hs : s.wf) : s ≠ [] ∧ ∀ g ∈ s, g ≠ [] := by
    simpa [Scale.wf] using hs
  obtain ⟨g,hg,eg⟩ := exists_sval_eq (A := A) (r := r) (ne wu).1
  obtain ⟨m,hm,sm⟩ := hf g hg
  obtain ⟨h,hh,eh⟩ := exists_gval_eq (A := A) (r := r) ((ne ok.1).2 F hF)
  rw [eg]
  refine (gval_le hm).trans_lt (lt_of_lt_of_le ?_ (le_sval hF))
  rw [eh]
  apply gap_sound (sm h hh) _ positive
  intro a ha
  rcases List.mem_append.mp ha with ha | ha
  · exact present u (by simp [hu]) a (covers hg hm ha)
  · exact present lower (by simp) a (covers hF hh ha)

example : dominates [[[("n", 1)]]] [[[[]]], [[[("n", 1/2)]]]] = true := by decide +kernel

end TensorEngine.Core.Consumer
