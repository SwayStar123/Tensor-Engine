import TensorEngine.Proofs.Programs.OuterNG.Interleaved

/-! Consecutive one-orientation matrix runs, used to certify a nonstaged example. -/

noncomputable section

namespace TensorEngine.Programs.OuterNG

open OuterAS

variable {M V d a b : ℕ}

namespace Nexort

/-- The first line of each matrix's run; the vector count for a matrix not yet used. -/
def first : {a b : ℕ} → Nexort M V d a b → Fin M → ℕ
  | _, _, .init => fun _ => V
  | _, _, .avg N _ => N.first
  | _, _, .matMul (a := a) N W _ _ => fun w => if w ≠ W ∧ N.first w = a then a + 1 else N.first w
  | _, _, .outer (a := a) N _ _ => fun w => if N.first w = a then a + 1 else N.first w

/-- The line after each matrix's run; the vector count for a matrix not yet used. -/
def stop : {a b : ℕ} → Nexort M V d a b → Fin M → ℕ
  | _, _, .init => fun _ => V
  | _, _, .avg N _ => N.stop
  | _, _, .matMul (a := a) N W _ _ => fun w => if w = W ∨ N.first w = a then a + 1 else N.stop w
  | _, _, .outer (a := a) N _ _ => fun w => if N.first w = a then a + 1 else N.stop w

/-- Each matrix's orientation. -/
def flag : {a b : ℕ} → Nexort M V d a b → Fin M → Bool
  | _, _, .init => fun _ => false
  | _, _, .avg N _ => N.flag
  | _, _, .matMul N W t _ => Function.update N.flag W t
  | _, _, .outer N _ _ => N.flag

/-- The staged class: a MatMul by W starts or continues W's run, in its orientation, and reads a vector
    before the run. Backward passes and tied or transposed reuse fail it, and so do uses of one matrix separated by
    another vector instruction even on inputs independent of it (`W x; u = ψ(x); W u`): a limit of this class,
    since such programs can often be reordered. -/
def Staged : {a b : ℕ} → Nexort M V d a b → Prop
  | _, _, .init => True
  | _, _, .avg N _ => N.Staged
  | _, _, .matMul (a := a) N W t x => N.Staged ∧ N.stop W = a ∧ (N.first W < a → N.flag W = t) ∧ x < N.first W
  | _, _, .outer N _ _ => N.Staged

end Nexort

end TensorEngine.Programs.OuterNG
