/- Projection of a Defn for scalar programs and output-factor fusion. Inputs here are
   the entries at the output coordinate. Other reads (including tables), and operations
   without scalar semantics, are opaque functions of their operands. -/
import TensorEngine.Core.Protocol

namespace TensorEngine.Core.ScalarMap

inductive Expr
  | input (slot : Nat)
  | literal (q : Rat)
  | fac
  | stop (x : Expr)
  | add (x y : Expr)
  | mul (x y : Expr)
  | act (slot : Nat)
  | other (id : Nat) (x y : Expr)
  deriving Inhabited

/-- Only the multiplicative spine may carry a factor. Even an opaque node is
    independent if its operands are; a factor controlling a draw is an operand. -/
def degree : Expr → Option Nat
  | .fac => some 1
  | .mul a b => Nat.add <$> degree a <*> degree b
  | .other _ a b | .add a b =>
    if degree a == some 0 && degree b == some 0 then some 0 else none
  | .stop a => if degree a == some 0 then some 0 else none
  | _ => some 0

/-- With `fixed` false, require a program valid even without a value for Fac. -/
def scalar (fixed : Bool) : Expr → Bool
  | .input _ | .literal _ | .act _ => true
  | .fac => fixed
  | .stop a => scalar fixed a
  | .add a b | .mul a b => scalar fixed a && scalar fixed b
  | .other .. => false

/-- A direct multiple of slot zero. Return whether to attach the op's monomial.
    A zero coefficient is exact even when the power has not been solved. -/
def multiple (base : Rat) (known : Bool) : Expr → Option (Rat × Bool)
  | .mul (.input 0) .fac | .mul .fac (.input 0) =>
    if base == 0 then some (0, false) else if known then some (base, true) else none
  | .mul (.input 0) (.literal q) | .mul (.literal q) (.input 0) => some (q, false)
  | _ => none

open Protocol

def node (st : Array Expr) : Parser Expr := do
  let arg : Parser Expr := do
    let some x := st[← nat]? | throw "bad scalar reference"
    return x
  match ← token with
  | "in" => .input <$> nat
  | "act" => .act <$> nat
  | "lit" => .literal <$> rat
  | "fac" => return .fac
  | "stop" => .stop <$> arg
  | "add" => .add <$> arg <*> arg
  | "sub" => return .add (← arg) (.mul (.literal (-1)) (← arg))
  | "neg" => return .mul (.literal (-1)) (← arg)
  | "mul" => .mul <$> arg <*> arg
  | "sq" =>
    let x ← arg
    return .mul x x
  | "other" =>
    let args ← repeatP arg (← nat)
    let z := Expr.literal 0
    return args.foldl (.other st.size) (.other st.size z z)
  | t => throw s!"unknown scalar map instruction {t}"

def bit (b : Bool) : String := if b then "1" else "0"

def run : Parser String := do
  let base ← rat
  let known ← flag
  let fixed ← flag
  let mut st := #[]
  for _ in [:← nat] do
    st := st.push (← node st)
  let some e := st.back? | throw "empty scalar map"
  if !(← get).isEmpty then throw "trailing input"
  let coefficient := match multiple base known e with
    | some (q, power) => s!"{q.num}/{q.den} {bit power}"
    | none => "_"
  return " ".intercalate [bit (degree e == some 1), bit (scalar true e),
    bit (scalar (fixed || base == 0) e), coefficient]

end TensorEngine.Core.ScalarMap
