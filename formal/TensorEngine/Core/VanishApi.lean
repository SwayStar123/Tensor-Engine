/- The zero-set op's protocol (`Core/Api.lean` dispatches `vanish` here; `Core/Vanish.lean` checks).

   `vanish <ninstr> <instr>… <k> <G> <npts> <n_0> … <n_(npts-1)>` answers `none`, `simple` or `undecided <n_i>…`:
   slot k's zeros on [−8, 8] over the cells [n_i, n_(i+1)]·2^−G, the program as in `quad` (`Core/GaussApi.lean`);
   `undecided` lists the left ends of the cells neither enclosure decided (where the caller refines). -/
import TensorEngine.Core.GaussApi
import TensorEngine.Core.Vanish

namespace TensorEngine.Core.VanishApi

open TensorEngine.Core.Protocol TensorEngine.Core.Interval TensorEngine.Core.GaussApi

/-- The left ends of the undecided cells. -/
def openCells (G : Nat) (p : List Instr) (k : Nat) : Int → List Int → List Int
  | _, [] => []
  | a, b :: pts => (if (zeroCell G p k a b).isNone then [a] else []) ++ openCells G p k b pts

def run : Parser String := do
  let op ← token
  if op != "vanish" then throw s!"unknown op '{op}'"
  let prog ← program
  for ins in prog do
    if let .param _ := ins then throw "vanish has no parameters"
  let k ← slot prog
  let (G, pts) ← grid
  match ← StateT.lift (vanish prog k G pts), pts with
  | .none, _ => pure "none"
  | .simple, _ => pure "simple"
  | .undecided, a :: rest => pure (" ".intercalate ("undecided" :: (openCells G prog k a rest).map toString))
  | .undecided, [] => pure "undecided"

end TensorEngine.Core.VanishApi
