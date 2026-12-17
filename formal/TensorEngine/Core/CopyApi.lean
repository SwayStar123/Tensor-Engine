import TensorEngine.Core.Copy
import TensorEngine.Core.Protocol

namespace TensorEngine.Core.Copy

open Protocol

def slice : Parser Slice := do
  match ← token with
  | "p" => return .port (← nat) (← flag)
  | "t" => return .table (← ids)
  | "a" => return .apply (← ids)
  | "j" => return .join (← ids) (← ids)
  | "m" => return .transport (← nat) (← nat) (← nat) (← flag)
  | "?" => return .unknown
  | t => throw s!"unknown slice {t}"

def action : Parser Action := do
  match ← token with
  | "s" => return .symmetric
  | "i" => return .indexed (← ids)
  | "p" => return .port (← nat) (← nat)
  | "t" => return .table (← nat) (← ids)
  | t => throw s!"unknown action {t}"

def pull : Nat → Parser Pull
  | 0 => throw "incomplete pullback"
  | n+1 => do
    match ← token with
    | "g" => return .seed
    | "-" => return .neg (← pull n)
    | "+" => return .add (← pull n) (← pull n)
    | "*" => return .weight (← pull n)
    | t => throw s!"unknown coefficient {t}"

def run : Parser String := do
  let result ← match ← token with
    | "slices" => do
      let st := (← repeatP slice (← nat)).foldl step #[]
      let outs ← ids
      pure (" ".intercalate (outs.map fun k =>
        let ss := read st k
        " ".intercalate ((ss.length :: ss).map toString)))
    | "anchor" => do
      let n := (← get).length
      pure (toString (anchor (← pull n) (← pull n)))
    | "permute" => do
      let axis ← nat
      pure (toString ((← repeatP action (← nat)).all (allows axis)))
    | t => throw s!"unknown copy query {t}"
  if !(← get).isEmpty then throw "trailing input"
  return result

end TensorEngine.Core.Copy
