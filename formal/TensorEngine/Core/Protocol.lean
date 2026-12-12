/- The verified core's request parser: a request is whitespace-separated tokens (`Core/Api.lean`). -/

namespace TensorEngine.Core.Protocol

abbrev Parser := StateT (List String) (Except String)

def tokens (s : String) : List String :=
  ((s.split ' ').toList.map (·.copy)).filter (!·.isEmpty)

def token : Parser String := do
  match ← get with
  | [] => throw "unexpected end of input"
  | t :: ts => set ts; pure t

def nat : Parser Nat := do
  let t ← token
  match t.toNat? with
  | some n => pure n
  | none => throw s!"expected a natural number, got '{t}'"

def int : Parser Int := do
  let t ← token
  match t.toInt? with
  | some n => pure n
  | none => throw s!"expected an integer, got '{t}'"

/-- `<num> <den>`. -/
def rat : Parser Rat := do
  let num ← int
  let den ← nat
  if den == 0 then throw "a zero denominator"
  pure (mkRat num den)

def repeatP {α : Type} (p : Parser α) : Nat → Parser (List α)
  | 0 => pure []
  | k + 1 => do
    let a ← p
    pure (a :: (← repeatP p k))

def flag : Parser Bool := do
  match ← token with
  | "0" => pure false
  | "1" => pure true
  | t => throw s!"expected a flag 0 or 1, got '{t}'"

/-- `<n> <id>…`. -/
def ids : Parser (List Nat) := do repeatP nat (← nat)

end TensorEngine.Core.Protocol
