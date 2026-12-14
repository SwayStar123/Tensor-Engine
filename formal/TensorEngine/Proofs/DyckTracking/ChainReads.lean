/- A test reading one class has levels reading that class: zero weights off the class survive the backward chain. -/
import TensorEngine.Proofs.DyckTracking.PBackward
import TensorEngine.Proofs.DyckTracking.PathCompare
import TensorEngine.Proofs.DyckTracking.Tracking

open Finset

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {ι C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k p : ℕ} {U : Usage C M}

/-- An oscillation with zero weight on every coordinate outside a finite set depends only on that set's complement. -/
lemma Osc.eq_of_zero {A : ℝ} {q : ℕ} {w : ℕ → ℝ} {f : Row k → ℝ} (h : Osc A q w f) (s : Finset (Fin k))
    (hs : ∀ j ∈ s, w j = 0) : ∀ u v : Row k, (∀ j ∉ s, u j = v j) → f u = f v := by
  induction s using Finset.induction_on with
  | empty => exact fun u v huv => congrArg f (funext fun j => huv j (notMem_empty j))
  | insert j s hj ih =>
    intro u v huv
    have h1 : f (Function.update u j (v j)) = f v := ih (fun i hi => hs i (mem_insert_of_mem hi)) _ v fun i hi => by
      by_cases hij : i = j
      · subst hij
        simp
      · rw [Function.update_of_ne hij]
        exact huv i (by simp [hij, hi])
    have h2 := h.osc j.val j.isLt u (Function.update u j (v j)) fun i hi => by
      rw [Function.update_of_ne (fun e => hi (congrArg Fin.val e))]
    rw [hs j (mem_insert_self _ _), mul_zero, zero_mul] at h2
    rw [← h1, ← sub_eq_zero]
    exact abs_nonpos_iff.mp h2

omit [Fintype C] [Nonempty C] in
/-- A parametrised test with zero weights off a class reads that class, at every parameter of the cube. -/
lemma POsc.reads {A : ℝ} {q : ℕ} {w : Mask p → ℕ → ℝ} {F : Row k → Jet p} (h : POsc A q w F) {a : C}
    (a' : Mask p) (hw : ∀ j < k, U.skeleton.outputClass j ≠ a → w a' j = 0) {y : Param p} (hy : inside y) :
    Reads U a fun u => F u a' y := fun u v huv =>
  (h.at a' hy).eq_of_zero (univ.filter fun j : Fin k => U.skeleton.outputClass j ≠ a)
    (fun j hj => hw j j.isLt (mem_filter.mp hj).2) u v fun j hj => huv j (by simpa using hj)

/-- A budget of weights vanishing off a class, started off that class, is zero when the transition weights keep classes. -/
lemma wbudget_off_class {α : Type} {bw : ℕ → ℕ → ℝ} {cls : ℕ → α} {k t : ℕ} (hn : ∀ k' < k, ∀ j, 0 ≤ bw k' j)
    (hs : ∀ k' < k, ∀ j, 0 < bw k' j → cls j = cls k') {w : ℕ → ℝ} {a : α}
    (hw : ∀ j < k, cls j ≠ a → w j = 0) (ht : cls t ≠ a) : wbudget bw k t w = 0 :=
  sum_eq_zero fun j hj => by
    by_cases hc : cls j = a
    · rw [pathW_class (n := j) (fun k' hk' => hn k' (hk'.trans_lt (mem_range.mp hj)))
        (fun k' hk' => hs k' (hk'.trans_lt (mem_range.mp hj))) le_rfl (fun h => ht (h.symm.trans hc)), zero_mul]
    · rw [hw j (mem_range.mp hj) hc, mul_zero]

omit [Fintype C] [Nonempty C] in
/-- Every level of the backward chain of a test reading one class reads that class. -/
theorem chain_reads {bw : ℕ → ℕ → ℝ} {Ac : ℝ} {r : ℕ → ℕ} {v : ℕ → Mask p → ℕ → ℝ} {G : ∀ j, Row j → Jet p}
    {w : Mask p → ℕ → ℝ} {a : C} (hn : ∀ k' < k, ∀ j, 0 ≤ bw k' j)
    (hs : ∀ k' < k, ∀ j, 0 < bw k' j → U.skeleton.outputClass j = U.skeleton.outputClass k')
    (hG : ∀ j ≤ k, POsc Ac (r j) (v j) (G j)) (hv : ∀ j ≤ k, ∀ a', ∀ t < j, v j a' t ≤ wbudget bw k t (w a'))
    (hw : ∀ a', ∀ j < k, U.skeleton.outputClass j ≠ a → w a' j = 0) :
    ∀ j ≤ k, ∀ a' y, inside y → Reads U a fun u => G j u a' y := by
  intro j hj a' y hy
  refine (hG j hj).reads a' (fun t ht hta => le_antisymm ?_ ((hG j hj).weights a' t)) hy
  refine (hv j hj a' t ht).trans (wbudget_off_class hn hs (hw a') hta).le

end TensorEngine.DyckTracking
