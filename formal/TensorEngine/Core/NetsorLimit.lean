/- Which ops' forward rows the master theorem reads at a compiled program (`Core/Netsor.lean`): a square layer's
   pre-activation, in the program's unshared Gaussian class. The checker drops the forward independence premises there
   (`restsOn`) for the stated Gaussian init draws. Soundness: `Proofs/Core/NetsorLimit.lean`. -/
import TensorEngine.Core.Netsor

namespace TensorEngine.Core.Netsor

open TensorEngine.Rules Cert

/-- `e` scales with its initial vectors and G-vars below `b`: columns, those G-vars, relu. -/
def Expr.homog (b : Nat) : Expr → Bool
  | .g j => decide (j < b)
  | .mul (.c _) (.v _) => true
  | .act .relu e => e.homog b
  | _ => false

/-- Every forward instruction up to `j` reads a homogeneous map of the G-vars before it. -/
def Prog.homog (p : Prog) (j : Nat) : Bool :=
  (List.range (j + 1)).all fun i => !decide (i < p.forward) || (p.instrs[i]?).all fun ins => ins.input.homog i

/-- Per op, whether a forward row of its output is a homogeneous G-var of an unshared, kink-free program. -/
def limitOps (c : Cert) : List Bool :=
  let refused := c.ops.map fun _ => false
  match compile c with
  | .ok p =>
    if p.unshared && p.kinkFree then
      c.ops.map fun g => p.rows.any fun r => r.tensor == g.out && !r.backward &&
        match r.expr with
        | .g j => decide (j < p.forward) && p.homog j
        | _ => false
    else refused
  | .error _ => refused

end TensorEngine.Core.Netsor
