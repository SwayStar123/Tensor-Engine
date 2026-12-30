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

def origin : Parser Origin := do
  let powers ← repeatP (do return (← nat, ← nat)) (← nat)
  return ⟨powers, ← flag, ← flag⟩

def encode (x : Origin) :=
  " ".intercalate ([toString x.powers.length] ++
    x.powers.flatMap (fun p => [toString p.1, toString p.2]) ++
    [if x.negative then "1" else "0", if x.reduced then "1" else "0"])

def sumArgs : Parser (Origin × Origin × List Bool × List Bool) := do
  let kind ← token
  let x ← origin
  let y ← origin
  let l ← repeatP flag (← nat)
  let r ← repeatP flag (← nat)
  return (x, if kind == "sub" then negate y else y, l, r)

def path : Parser String := do
  let k ← nat
  let kind ← token
  match kind with
  | "lit" => return encode (literal k (← rat))
  | "neg" => return encode (negate (← origin))
  | "mul" => return encode (product (← origin) (← origin))
  | "sq" =>
    let x ← origin
    return encode (product x x)
  | "div" =>
    let x ← origin
    let y ← origin
    return encode (if y.powers.isEmpty then product x y else atom k)
  | "reduce" => return encode (reduce k (← origin) (← ids))
  | "join" => return encode (joined k (← repeatP origin (← nat)) (← ids))
  | "sum" =>
    let (x, y, l, r) ← sumArgs
    return ((route k x y l r).map encode).getD "?"
  | "atom" => return encode (atom k)
  | t => throw s!"unknown copy path {t}"

def run : Parser String := do
  let result ← match ← token with
    | "slices" => do
      let st := (← repeatP slice (← nat)).foldl step #[]
      let outs ← ids
      pure (" ".intercalate (outs.map fun k =>
        let ss := read st k
        " ".intercalate ((ss.length :: ss).map toString)))
    | "route" => path
    | "sumKey" => do
      let (x, y, l, r) ← sumArgs
      pure (sumKey x y l r)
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
