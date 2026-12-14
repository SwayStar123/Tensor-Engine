/- Which ops' init forward rows the master theorem reads at a compiled program (`Core/Netsor.lean`): a square layer's
   pre-activation, a G-var that is a homogeneous relu / linear chain of initial columns, in the program's unshared,
   kink-free Gaussian class. The checker replaces the forward independence premises there (`restsOn`, forward calls only)
   by the stated Gaussian init draws. Soundness and the gauge lift: `Proofs/Core/NetsorLimit.lean`. -/
import TensorEngine.Core.Netsor

namespace TensorEngine.Core.Netsor

open TensorEngine.Rules Cert

/-- `e` is one atom through relus, so it scales with its atom: an initial column or a G-var below `b`. -/
def Expr.homog (b : Nat) : Expr → Bool
  | .g j => decide (j < b)
  | .mul (.c _) (.v _) => true
  | .act .relu e => e.homog b
  | _ => false

/-- Every forward instruction up to `j` reads a homogeneous map of the G-vars before it. -/
def Prog.homog (p : Prog) (j : Nat) : Bool :=
  (List.range (j + 1)).all fun i => !decide (i < p.forward) || (p.instrs[i]?).all fun ins => ins.input.homog i

/-- Per op, whether a forward row of its output is a homogeneous G-var of an unshared, kink-free program, or why not. -/
def limitStatus (c : Cert) : Except Refusal (List Bool) :=
  match compile c with
  | .ok p =>
    if p.unshared && p.kinkFree then
      .ok <| c.ops.map fun g =>
        match p.rows.find? fun r => r.tensor == g.out && !r.backward with
        | some ⟨_, _, .g j⟩ => decide (j < p.forward) && p.homog j
        | _ => false
    else .error "outside the unshared kink-free class"
  | .error e => .error e

/-- The marks of `limitStatus`; none where the program is outside the class. -/
def limitOps (c : Cert) : List Bool := (limitStatus c).toOption.getD (List.replicate c.ops.length false)

/-- `c` with its effective limit mask (`limitOps` at ops not shown independent) and, when empty, its reason. -/
def withLimit (c : Cert) : Cert :=
  let mask := (List.range c.ops.length).map fun i => (limitOps c).getD i false && !c.indep.getD i false
  { c with limit := mask, limitWhy := match limitStatus c with
    | .error e => e
    | .ok _ => if mask.any id then "" else "no op's init forward row is read through the master theorem" }

end TensorEngine.Core.Netsor
