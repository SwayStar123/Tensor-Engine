/- Which ops' forward rows the master theorem reads at a compiled program (`Core/Netsor.lean`): a square layer's
   pre-activation, in the program's unshared Gaussian class. The checker drops the forward independence premises there
   (`restsOn`) for the stated Gaussian init draws. Soundness: `Proofs/Core/NetsorLimit.lean`. -/
import TensorEngine.Core.Netsor

namespace TensorEngine.Core.Netsor

open TensorEngine.Rules Cert

/-- Per op, whether a forward row of its output is a forward G-var of an unshared, kink-free program. -/
def limitOps (c : Cert) : List Bool :=
  let refused := c.ops.map fun _ => false
  match compile c with
  | .ok p =>
    if p.unshared && p.kinkFree then
      c.ops.map fun g => p.rows.any fun r => r.tensor == g.out && !r.backward &&
        match r.expr with
        | .g j => decide (j < p.forward)
        | _ => false
    else refused
  | .error _ => refused

end TensorEngine.Core.Netsor
