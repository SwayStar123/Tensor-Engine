/- The Gaussian expectation op's protocol (`Core/Api.lean` dispatches `quad` here; `Core/Gauss.lean` checks).

   `quad <ninstr> <instr>… <nslots> <k_1> … <G> <npts> <n_0> … <n_(npts-1)>` answers `<lo_num> <lo_den> <hi_num>
   <hi_den>` per slot k_i: an enclosure of E g(Z), Z ~ N(0, 1), g = slot k_i at var = Z, over the cells
   [n_i, n_(i+1)]·2^−G and the tails beyond (`expectMany`: the program runs once per cell).
   An instruction is `r <num> <den>`, `pi`, `x`, `+ <i> <j>`, `- <i> <j>`, `* <i> <j>`, `neg <i>`, `abs <i>`, `sq <i>`, `inv <i>`,
   `sqrt <i>`, `exp <i>`, `tanh <i>`, `erf <i>`, `sin <i>` or `softplus <i>` (`Instr`'s constructors in order, less
   `param`), its slots earlier ones. -/
import TensorEngine.Core.Differentiate
import TensorEngine.Core.Gauss
import TensorEngine.Core.Protocol

namespace TensorEngine.Core.GaussApi

open TensorEngine.Core.Protocol TensorEngine.Core.Interval

def instr : Parser Instr := do
  match ← token with
  | "r" => .rat <$> rat
  | "pi" => pure .pi
  | "x" => pure .var
  | "+" => .add <$> nat <*> nat
  | "-" => .sub <$> nat <*> nat
  | "*" => .mul <$> nat <*> nat
  | "neg" => .neg <$> nat
  | "abs" => .abs <$> nat
  | "sq" => .sq <$> nat
  | "inv" => .inv <$> nat
  | "sqrt" => .sqrt <$> nat
  | "exp" => .exp <$> nat
  | "tanh" => .tanh <$> nat
  | "erf" => .erf <$> nat
  | "sin" => .sin <$> nat
  | "softplus" => .softplus <$> nat
  | t => throw s!"expected an instruction, got '{t}'"

def encode : Instr → String
  | .rat q => s!"r {q.num} {q.den}"
  | .pi => "pi"
  | .param i => s!"param {i}"
  | .var => "x"
  | .add i j => s!"+ {i} {j}"
  | .sub i j => s!"- {i} {j}"
  | .mul i j => s!"* {i} {j}"
  | .neg i => s!"neg {i}"
  | .abs i => s!"abs {i}"
  | .sq i => s!"sq {i}"
  | .inv i => s!"inv {i}"
  | .sqrt i => s!"sqrt {i}"
  | .exp i => s!"exp {i}"
  | .tanh i => s!"tanh {i}"
  | .erf i => s!"erf {i}"
  | .sin i => s!"sin {i}"
  | .softplus i => s!"softplus {i}"

/-- The slots an instruction reads. -/
def reads : Instr → List Nat
  | .add i j | .sub i j | .mul i j => [i, j]
  | .neg i | .abs i | .sq i | .inv i | .sqrt i | .exp i | .tanh i | .erf i | .sin i | .softplus i => [i]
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

def showEnd (n : Int) : String :=
  let q := mkRat n (Nat.pow 2 P)
  s!"{q.num} {q.den}"

/-- `<ninstr> <instr>…`: a program reading only earlier slots (also `vanish`'s and `parity`'s). -/
def program : Parser (List Instr) := do
  let prog ← repeatP instr (← nat)
  if !backward 0 prog then throw "an instruction reads a later slot"
  pure prog

/-- An output slot of `prog` (also `vanish`'s). -/
def slot (prog : List Instr) : Parser Nat := do
  let k ← nat
  if prog.length ≤ k then throw "no such output slot"
  pure k

/-- `<nslots> <k_1> …`: at least one output slot of `prog` (also `parity`'s). -/
def slots (prog : List Instr) : Parser (List Nat) := do
  let ks ← repeatP (slot prog) (← nat)
  if ks.isEmpty then throw "no output slot"
  pure ks

/-- `<G> <npts> <n_0> …` to the end: the grid exponent and points (also `vanish`'s). -/
def grid : Parser (Nat × List Int) := do
  let G ← nat
  let pts ← ints (← nat)
  if !(← get).isEmpty then throw "trailing input"
  pure (G, pts)

/-- diff <ninstr> <instr>… <slot> <num> <den>: the derivative at (num/den)·x followed by its program, one instruction per line. -/
def derivative : Parser String := do
  let _ ← token
  let p ← program
  let k ← slot p
  let r ← rat
  if !(← get).isEmpty then throw "trailing input"
  match differentiate p k r with
  | some (q, j) => pure ("\n".intercalate (toString j :: q.map encode))
  | none => throw "no globally smooth derivative program certified"

def run : Parser String := do
  let op ← token
  if op != "quad" then throw s!"unknown op '{op}'"
  let prog ← program
  let ks ← slots prog
  let (G, pts) ← grid
  let Is ← StateT.lift (expectMany prog ks [] G pts)
  pure (" ".intercalate (Is.map fun I => s!"{showEnd I.lo} {showEnd I.hi}"))

end TensorEngine.Core.GaussApi
