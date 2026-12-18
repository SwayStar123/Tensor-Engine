/- The row slot mask bounds dependence (take P to be agreement across executions)
   and, cutting a constant row, tangent support (take P to be zero differential). -/
import Mathlib.Algebra.Field.Basic
import Mathlib.Data.List.Induction
import TensorEngine.Core.ScalarRows
import TensorEngine.Proofs.Core.ScalarKeys
import TensorEngine.Proofs.Core.ScalarTerm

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

/-- Kernel boundary, per window: the row contains an entry from the scores and
    each reported nonempty Cat piece on this axis. Only the score subgraph needs
    to execute (take empty value sets elsewhere), never the quotient being guarded. -/
structure WindowRun (p : Program) (w : Windows) (s k : Nat) where
  row : List (Option ℝ)
  v : Values
  kernel : Kernel
  exec : (∀ j ∈ ((rowSlots none p.nodes)[s]?.getD []), j ≠ p.arity → w.masked[j]? = some false) →
    Executes kernel { precision := .exact, zeros := [] } p.nodes v
  member : ∀ i, i = s ∨ (s,k,i) ∈ w.pieces → ∃ x ∈ row, v i x

/-- The guarded row has a finite logit and its max-shifted sum is positive,
    including when the other pieces are entirely padding or underflow. -/
theorem windowGuard_sound {p : Program} {w : Windows} {s k d : Nat}
    (shape : window? p = some (s,k,d)) (ok : windowGuard w p = some true)
    (r : WindowRun p w s k) (exp : ℝ → ℝ) (nn : ∀ t, 0 ≤ exp t) (unit : exp 0 = 1) :
    let xs := r.row.filterMap id
    ∃ m ∈ xs, (∀ x ∈ xs, x ≤ m) ∧ 0 < (xs.map (fun x => exp (x - m))).sum := by
  simp only [windowGuard, shape, Option.map, Option.some.injEq, windowSafe, Bool.and_eq_true] at ok
  have runs := r.exec (by
    intro j hj ne
    have clear := List.all_eq_true.mp ok.1.1 j hj
    cases mask : w.masked[j]? <;> simp [ne,mask] at clear ⊢
    assumption)
  have visible : ∃ i, (i = s ∨ (s,k,i) ∈ w.pieces) ∧
      finiteAt (facts { precision := .exact, zeros := [] } p.nodes) i := by
    rcases Bool.or_eq_true_iff.mp ok.2 with whole | joined
    · exact ⟨s, Or.inl rfl, whole⟩
    split at joined
    · obtain ⟨⟨c,l,a⟩,mem,h⟩ := List.any_eq_true.mp (Bool.and_eq_true_iff.mp joined).2
      simp only [Bool.and_eq_true, beq_iff_eq] at h
      obtain ⟨⟨rfl,rfl⟩,fin⟩ := h
      exact ⟨a, Or.inr mem, fin⟩
    contradiction
  obtain ⟨i, part, fin⟩ := visible
  obtain ⟨x, mem, val⟩ := r.member i part
  have hx := facts_sound runs i x val
  have present : r.row.filterMap id ≠ [] := by
    cases x with
    | none =>
      have finite := (Bool.and_eq_true_iff.mp fin).2
      simp [Contains,finite] at hx
    | some a =>
      exact List.ne_nil_of_mem (a := a) (List.mem_filterMap.mpr ⟨some a,mem,rfl⟩)
  exact softmax_safe (masked := false) (empty := true) (sink := false)
    _ (fun _ => present) exp nn unit rfl

end TensorEngine.Core.Scalar
