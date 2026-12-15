import TensorEngine.Proofs.DyckTower.Witness

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim.Tower

open VardimReal.Forward

/-- A and its transpose, then a fresh B. The first and third steps output in class 1. -/
def slice : Usage (Fin 2) 2 0 where
  skeleton := {
    mat := fun j => if j < 2 then 0 else 1
    tr := fun j => decide (j = 1)
    source := fun _ => 0
    target := fun _ => 1
    time := Fin.elim0
    ordered := fun i => Fin.elim0 i
    scalar := fun i => Fin.elim0 i
    φ := fun _ _ => 0
    momentClass := Fin.elim0 }
  reads j := if j = 1 then {0} else if j = 2 then {1} else ∅
  causal := by
    intro j i hi
    split_ifs at hi with h h'
    · subst j
      simp only [Finset.mem_singleton] at hi
      subst i
      exact ⟨by decide,rfl⟩
    · subst j
      simp only [Finset.mem_singleton] at hi
      subst i
      exact ⟨by decide,rfl⟩
    simp at hi

/-- Widths (m, m·k(m)) with k(m) = 3(⌊log₂ m⌋+1) ≍ log m, so the slice's M² = k ≍ log ν. -/
def sliceProfile (j : ℕ) : PosProfile (Fin 2) :=
  ⟨fun x => if x = 1 then (j+1) * (3 * (Nat.log 2 (j+1) + 1)) else j+1,
    fun x => by
      change 0 < (if x = 1 then (j+1) * (3 * (Nat.log 2 (j+1) + 1)) else j+1)
      split_ifs <;> positivity⟩

/-- The window step reads the output of the two-use slice. -/
def sliceWitness : Witness slice 1 0 where
  tree := ⟨⟨by decide,rfl⟩,.leaf (Finset.mem_singleton_self _)⟩
  first := 2
  rest := []
  reads := List.isChain_pair.mpr (Finset.mem_singleton_self _)
  simple := by
    intro j hj i hi
    change j < 3 at hj
    interval_cases j <;> interval_cases i <;> decide
  fresh := List.nodup_singleton _
  clean := by
    intro i hi j hj
    change i ∈ [2] at hi
    change j ∈ [0,1] at hj
    simp at hi hj
    subst i
    rcases hj with rfl | rfl <;> decide

end TensorEngine.BorelFeedback.VarDim.Tower
