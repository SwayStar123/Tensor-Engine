/- The row slot mask bounds dependence (take P to be agreement across executions)
   and, cutting a constant row, tangent support (take P to be zero differential). -/
import Mathlib.Algebra.Field.Basic
import Mathlib.Data.List.Induction
import TensorEngine.Core.ScalarRows

namespace TensorEngine.Core.Scalar

/-- Kernel boundary: a node not itself reading the varied slot preserves P of its
    operands. The cut node must satisfy P unconditionally. Only straight-line DAGs. -/
theorem rowSlots_sound {ns : List Node} {cut : Option Nat} {s : Nat} {P : Nat → Prop}
    (constant : ∀ i, cut = some i → P i)
    (law : ∀ left n right, ns = left ++ n :: right → s ∉ sourceSlots n →
      (∀ j ∈ n.args, j < left.length ∧ P j) → P left.length)
    (ordered : ∀ left n right, ns = left ++ n :: right → ∀ j ∈ n.args, j < left.length) :
    (rowSlots cut ns).size = ns.length ∧
    ∀ i slots, (rowSlots cut ns)[i]? = some slots → s ∉ slots → P i := by
  induction ns using List.reverseRecOn with
  | nil => exact ⟨rfl, fun i slots h => by simp [rowSlots] at h⟩
  | append_singleton pre n ih =>
    obtain ⟨size, sound⟩ := ih
      (fun l a r eq => law l a (r ++ [n]) (by simp [eq]))
      (fun l a r eq => ordered l a (r ++ [n]) (by simp [eq]))
    have eq : rowSlots cut (pre ++ [n]) =
        (rowSlots cut pre).push (rowReads cut (rowSlots cut pre) n) := by
      simp [rowSlots, List.foldl_append]
    rw [eq]
    refine ⟨by simp [size], ?_⟩
    intro i slots h absent
    rw [Array.getElem?_push] at h
    split at h
    · rename_i e
      subst i
      cases h
      rw [size]
      unfold rowReads at absent
      split at absent
      · exact constant _ (by simpa [size] using ‹(cut == some (rowSlots cut pre).size) = true›)
      simp only [List.mem_eraseDups, List.mem_append, List.mem_flatMap, not_or] at absent
      apply law pre n [] rfl absent.1
      intro j hj
      have lt := ordered pre n [] rfl j hj
      have bound : j < (rowSlots cut pre).size := size.symm ▸ lt
      refine ⟨lt, sound j _ (Array.getElem?_eq_getElem bound) ?_⟩
      exact fun mem => absent.2 ⟨j, hj, by simpa [bound] using mem⟩
    · exact sound _ _ h absent

/-- At the cut the single exponential is its own denominator (the sink must
    be absent). The normalised coordinate is constant for all defined inputs. -/
theorem cutRow_sound {K : Type} [Field K] {i j : Nat} {one sink : Bool}
    (cut : cutRow i one sink = some j) {weights : List K} {x : K}
    (support : one → sink = false → weights = [x]) (defined : weights.sum ≠ 0) :
    i = j ∧ x / weights.sum = 1 := by
  unfold cutRow at cut
  split at cut
  · rename_i h
    obtain ⟨a,b⟩ := Bool.and_eq_true_iff.mp h
    rw [support a (by simpa using b), List.sum_singleton] at defined ⊢
    exact ⟨Option.some.inj cut, div_self defined⟩
  contradiction

theorem flatImage_sound {points : List Bool} (h : flatImage points) :
    points ≠ [] ∧ ∀ b ∈ points, b = true := by
  simpa [flatImage] using h

end TensorEngine.Core.Scalar
