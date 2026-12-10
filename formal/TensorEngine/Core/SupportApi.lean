/- The C2 op's protocol (`Core/Api.lean` dispatches `support` here; `Core/Support.lean` checks).

   `support <k> <instr>… <a> <b>` answers `true` (C2 certifies ⟨value a, value b⟩) or `false`. An instruction is
   `g <p>`, `k`, `q <num> <den>`, `l <k> (<num> <den> <i>)…`, `m <i> <j>`, `b <i> <j>`, `o <s> <k> <i>…`,
   `e <s> <k> <i>…`, `f <k> <i>…` or `w <i>` (`Instr`'s constructors in order); indices and flips are decimal. -/
import TensorEngine.Core.Support
import TensorEngine.Core.Protocol

namespace TensorEngine.Core.SupportApi

open TensorEngine.Core.Protocol TensorEngine.Core.Support

def rat : Parser Rat := do
  let num ← int
  let den ← nat
  if den == 0 then throw "a zero denominator"
  pure (mkRat num den)

def instr : Parser Instr := do
  match ← token with
  | "g" => .gen <$> nat
  | "k" => pure .const
  | "q" => .num <$> rat
  | "l" => .lin <$> (nat >>= repeatP (Prod.mk <$> rat <*> nat))
  | "m" => .mul <$> nat <*> nat
  | "b" => .bil <$> nat <*> nat
  | "o" => .odd <$> nat <*> (nat >>= repeatP nat)
  | "e" => .even <$> nat <*> (nat >>= repeatP nat)
  | "f" => .map <$> (nat >>= repeatP nat)
  | "w" => .wrap <$> nat
  | t => throw s!"expected an instruction, got '{t}'"

def run : Parser String := do
  let op ← token
  if op != "support" then throw s!"unknown op '{op}'"
  let prog ← repeatP instr (← nat)
  let a ← nat
  let b ← nat
  if !(← get).isEmpty then throw "trailing input"
  StateT.lift ((check prog a b).map toString)

end TensorEngine.Core.SupportApi
