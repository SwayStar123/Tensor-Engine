/- The Gaussian expectation op's protocol (`Core/Api.lean` dispatches `quad` here; `Core/Gauss.lean` checks).

   `quad <nparams> (<lo_num> <lo_den> <hi_num> <hi_den>)×nparams <ninstr> <instr>… <k> <G> <npts> <n_0> … <n_(npts-1)>`
   answers `<lo_num> <lo_den> <hi_num> <hi_den>`: an enclosure of E g(Z), Z ~ N(0, 1), g = slot k at var = Z, for every
   parameter in its interval [lo, hi], over the cells [n_i, n_(i+1)]·2^−G and the tails beyond. An instruction is
   `r <num> <den>`, `pi`, `p <i>`, `x`, `+ <i> <j>`, `- <i> <j>`, `* <i> <j>`, `neg <i>`, `sq <i>`, `inv <i>`,
   `sqrt <i>`, `exp <i>`, `tanh <i>` or `erf <i>` (`Instr`'s constructors in order), its slots earlier ones. -/
import TensorEngine.Core.Gauss
import TensorEngine.Core.Protocol

namespace TensorEngine.Core.GaussApi

open TensorEngine.Core.Protocol TensorEngine.Core.Interval

def instr : Parser Instr := do
  match ← token with
  | "r" => .rat <$> rat
  | "pi" => pure .pi
  | "p" => .param <$> nat
  | "x" => pure .var
  | "+" => .add <$> nat <*> nat
  | "-" => .sub <$> nat <*> nat
  | "*" => .mul <$> nat <*> nat
  | "neg" => .neg <$> nat
  | "sq" => .sq <$> nat
  | "inv" => .inv <$> nat
  | "sqrt" => .sqrt <$> nat
  | "exp" => .exp <$> nat
  | "tanh" => .tanh <$> nat
  | "erf" => .erf <$> nat
  | t => throw s!"expected an instruction, got '{t}'"

/-- The slots an instruction reads. -/
def reads : Instr → List Nat
  | .add i j | .sub i j | .mul i j => [i, j]
  | .neg i | .sq i | .inv i | .sqrt i | .exp i | .tanh i | .erf i => [i]
  | _ => []

/-- Every instruction reads earlier slots only. -/
def backward : Nat → List Instr → Bool
  | _, [] => true
  | n, ins :: p => (reads ins).all (· < n) && backward (n + 1) p

/-- n integers, by a loop (a request carries one per grid point). -/
def ints (n : Nat) : Parser (List Int) := fun ts => go n ts []
where
  go : Nat → List String → List Int → Except String (List Int × List String)
    | 0, ts, acc => .ok (acc.reverse, ts)
    | _ + 1, [], _ => .error "unexpected end of input"
    | k + 1, t :: ts, acc => match t.toInt? with
      | some n => go k ts (n :: acc)
      | none => .error s!"expected an integer, got '{t}'"

def param : Parser Ival := do
  let lo ← rat
  let hi ← rat
  if hi < lo then throw "an empty parameter interval"
  pure (Ival.ofRat lo hi)

def showEnd (n : Int) : String :=
  let q := mkRat n (Nat.pow 2 P)
  s!"{q.num} {q.den}"

def run : Parser String := do
  let op ← token
  if op != "quad" then throw s!"unknown op '{op}'"
  let box ← repeatP param (← nat)
  let prog ← repeatP instr (← nat)
  if !backward 0 prog then throw "an instruction reads a later slot"
  if prog.any fun | .param i => box.length ≤ i | _ => false then throw "a parameter index beyond nparams"
  let k ← nat
  if prog.length ≤ k then throw "no such output slot"
  let G ← nat
  let pts ← ints (← nat)
  if !(← get).isEmpty then throw "trailing input"
  let I ← StateT.lift (expect prog k box G pts)
  pure s!"{showEnd I.lo} {showEnd I.hi}"

end TensorEngine.Core.GaussApi
