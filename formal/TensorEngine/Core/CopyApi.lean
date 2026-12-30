import TensorEngine.Core.Copy
import TensorEngine.Core.Protocol

namespace TensorEngine.Core.Copy

open Protocol

def slice : Parser Slice := do
  match ← token with
  | "p" => return .port (← nat) (← flag)
  | "t" => return .table (← ids)
  | "g" => return .gather (← nat) (← repeatP int (← nat)) (← nat) (← flag)
  | "r" => return .regroup (← ids) (← flag) (← flag)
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

def pull : Parser Pull := do
  match ← token with
  | "g" => return .seed
  | "-" => return .neg (← nat)
  | "+" => return .add (← nat) (← nat)
  | "*" => return .weight (← nat)
  | t => throw s!"unknown coefficient {t}"

def ray : Parser Ray := do
  let powers ← repeatP (do return (← nat, ← nat)) (← nat)
  return ⟨powers, ← flag, ← flag, ← repeatP flag (← nat)⟩

def origin : Parser Origin := do repeatP ray (← nat)

def moved : Parser Origin := do
  return reindex (← origin) (← repeatP ids (← nat))

def bit (b : Bool) := if b then "1" else "0"

def encode (x : Ray) :=
  [toString x.powers.length] ++ x.powers.flatMap (fun p => [toString p.1, toString p.2]) ++
    [bit x.negative, bit x.reduced, toString x.profile.length] ++ x.profile.map bit

def paths (k : Nat) : Parser (Option Origin) := do
  let kind ← token
  match kind with
  | "lit" => return some (literal (← rat))
  | "neg" => return some (negate (← origin))
  | "mul" | "sq" | "div" =>
    let x ← origin
    let y ← if kind == "sq" then pure x else origin
    let l ← repeatP flag (← nat)
    let r ← if kind == "sq" then pure l else repeatP flag (← nat)
    if kind == "div" && !(y.length == 1 && y.all (·.powers.isEmpty)) then return some (atom k)
    if x.length * y.length > countLimit then return none
    return some (product (located x l) (located y r))
  | "move" => return some (← moved)
  | "reduce" => return some (reduce k (← moved) (← ids))
  | "join" => return some (joined k (← repeatP moved (← nat)))
  | "add" | "sub" =>
    let x ← origin
    let y ← origin
    let l ← repeatP flag (← nat)
    let r ← repeatP flag (← nat)
    return route x (if kind == "sub" then negate y else y) l r
  | "atom" => return some (atom k)
  | t => throw s!"unknown copy path {t}"

def run : Parser String := do
  let result ← match ← token with
    | "slices" => do
      let st := (← repeatP slice (← nat)).foldl step #[]
      let outs ← ids
      pure (" ".intercalate (outs.map fun k =>
        let ss := read st k
        " ".intercalate ((ss.length :: ss).map toString)))
    | "route" => do
      let result ← paths (← nat)
      pure (match result with
        | some xs => if xs.length > countLimit then "?" else
            " ".intercalate (toString xs.length :: xs.flatMap encode)
        | none => "?")
    | "exclusive" => pure (toString (exclusive (← nat) (← nat) (← flag) (← repeatP flag (← nat))))
    | "covered" => pure (toString (covered (← ids) (← ids)))
    | "anchor" => do
      let ns ← repeatP pull (← nat)
      pure (toString (anchor ns (← nat) (← nat)))
    | "permute" => do
      let axis ← nat
      pure (toString ((← repeatP action (← nat)).all (allows axis)))
    | t => throw s!"unknown copy query {t}"
  if !(← get).isEmpty then throw "trailing input"
  return result

end TensorEngine.Core.Copy
