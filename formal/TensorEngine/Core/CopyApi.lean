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
  return ⟨powers, ← flag, ← flag, ← repeatP flag (← nat), ← flag, ← flag, ← flag, ← flag, ← flag⟩

def origin : Parser Origin := do repeatP ray (← nat)

def choices : Parser Choices := do repeatP origin (← nat)

def moved : Parser Choices := do
  let xs ← choices
  let refs ← repeatP ids (← nat)
  let inserts ← flag
  return xs.map fun x => reindex x refs inserts

def bit (b : Bool) := if b then "1" else "0"

def encode (x : Ray) :=
  [toString x.powers.length] ++ x.powers.flatMap (fun p => [toString p.1, toString p.2]) ++
    [bit x.negative, bit x.reduced, toString x.profile.length] ++ x.profile.map bit ++
    [bit x.block, bit x.indirect, bit x.ordered, bit x.direct, bit x.pos]

def encodeOrigin (x : Origin) := toString x.length :: x.flatMap encode

def paths : Parser (Option Choices) := do
  let kind ← token
  match kind with
  | "lit" => return some [literal (← rat)]
  | "neg" => return some ((← choices).map negate)
  | "move" => return some (← moved)
  | "reduce" =>
    let xs ← moved
    let deps ← ids
    return some (xs.map fun x => reduce x deps)
  | "join" => return some (joined (← repeatP moved (← nat)) (← ids))
  | "mul" | "sq" | "div" | "add" | "sub" =>
    let xs ← choices
    let ys ← if kind == "sq" then pure xs else choices
    let l ← repeatP flag (← nat)
    let r ← if kind == "sq" then pure l else repeatP flag (← nat)
    if xs.length * ys.length > countLimit then return none
    return combine xs ys fun x y =>
      if kind == "add" || kind == "sub" then aligned x (if kind == "sub" then negate y else y) l r
      else if kind == "div" && !(y.length == 1 && y.all constant) then some [scalar none (x ++ y)]
      else if x.length * y.length > countLimit then none
      else some (product (located x l) (located y r))
  | "contract" => return some [[contract (← repeatP (do return (← flag, ← choices)) (← nat))]]
  | "source" => return some [atom (← nat) (← flag) (← flag)]
  | "certifiedPositive" => return some [[{ scalar none (← choices).flatten with pos := true }]]
  | "scalar" =>
    let fn := Term.Fn.ofName (← token)
    let args ← repeatP choices (← nat)
    let single := args.length == 1 && args.all (·.length == 1)
    return some [[scalar (if single then fn else none) args.flatten.flatten]]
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
      let result ← paths
      pure (match result with
        | some xs => if xs.length > countLimit || xs.flatten.length > countLimit then "?" else
            " ".intercalate (toString xs.length :: xs.flatMap encodeOrigin)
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
