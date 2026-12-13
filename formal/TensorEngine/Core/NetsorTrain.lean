/- A compiled program's SGD run (O34 stage 2): the check that a certificate's optimizer is the SGD the program trains
   with, at O(1) learning-rate constants. Proofs: `Proofs/Core/NetsorTrain.lean`. -/
import TensorEngine.Core.Netsor

namespace TensorEngine.Core.Netsor

open TensorEngine.Rules Cert

/-- Op `g`'s parameter takes plain (linear, gradient-proportional) steps whose size at x* is an O(1) learning-rate
    constant's in the program's units: the step's entries are n^(μ + factor), its gradient (1/n) d·xᵀ is summed over
    a fan-in n^pin, so the step moves the op's output by Θ(1) times its learning-rate constant iff μ + factor = -pin. -/
def sgdOp (c : Cert) (g : GOp) (p : String) : Except Refusal Unit := do
  if c.xfOf p != some .plain then throw s!"{p}: not a plain (SGD) step"
  let some mu := varOf c "mu" p | throw s!"{p}: no update size"
  let fin ← size c g "pin"
  let e := c.lp.at mu + (← factor c g)
  if e != -fin then throw s!"{p}: its step's entries are n^{e}, not SGD's n^{-fin} at an O(1) learning rate"

/-- Every parameter of the certificate takes SGD steps at O(1) learning-rate constants at x*, or why not. -/
def sgdCheck (c : Cert) : Except Refusal Unit := do
  for g in c.ops do
    if let some p := g.param then sgdOp c g p

end TensorEngine.Core.Netsor
