/- The verified core's request parser: a request is whitespace-separated tokens (`Core/Api.lean`). -/

namespace TensorEngine.Core.Protocol

abbrev Parser := StateT (List String) (Except String)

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

def repeatP {α : Type} (p : Parser α) : Nat → Parser (List α)
  | 0 => pure []
  | k + 1 => do
    let a ← p
    pure (a :: (← repeatP p k))

end TensorEngine.Core.Protocol
