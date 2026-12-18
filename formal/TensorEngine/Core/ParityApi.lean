/- The parity op's protocol (`Core/Api.lean` dispatches `parity` here; `Core/Parity.lean` decides).

   `parity <nparams> <ninstr> <instr>… <nslots> <k_1> …` answers `odd`, `even` or `unknown` per slot k_i, for every
   value of the nparams parameters, the program as in `quad` (`Core/GaussApi.lean`). -/
import TensorEngine.Core.GaussApi
import TensorEngine.Core.Parity

namespace TensorEngine.Core.ParityApi

open TensorEngine.Core.Protocol TensorEngine.Core.Interval TensorEngine.Core.GaussApi

/-- A zero slot is odd (and even). -/
def name : Parity → String
  | .zero | .odd => "odd"
  | .even => "even"
  | .unknown => "unknown"

def run : Parser String := do
  let op ← token
  if op != "parity" then throw s!"unknown op '{op}'"
  let prog ← program (← nat)
  let ks ← slots prog
  if !(← get).isEmpty then throw "trailing input"
  match parityOps.outs prog ks with
  | some ps => pure (" ".intercalate (ps.map name))
  | none => throw "the program did not run"

end TensorEngine.Core.ParityApi
