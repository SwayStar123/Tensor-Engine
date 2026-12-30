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
  | "e" => return .pair (← nat) (← nat) (← ids)
  | t => throw s!"unknown action {t}"

def pull : Parser Pull := do
  match ← token with
  | "g" => return .seed
  | "-" => return .neg (← nat)
  | "+" => return .add (← nat) (← nat)
  | "*" => return .weight (← nat)
  | t => throw s!"unknown coefficient {t}"

def sign : Parser (Option Bool) := do
  match ← nat with
  | 0 => return none
  | 1 => return some false
  | 2 => return some true
  | _ => throw "invalid sign"

def pulse : Parser Pulse := do
  match ← nat with
  | 0 => return .unknown
  | 1 => return .quiet
  | 2 => return .hit
  | _ => throw "invalid corner witness"

def path : Parser Path := do
  let p : Path := ⟨← flag, ← flag, ← flag, ← flag, ← flag, ← flag, ← flag, ← sign, ← sign, ← nat,
    ← flag, fun _ => .unknown⟩
  let first ← pulse
  let last ← pulse
  return { p with pulse := fun s => if s then last else first }

def axes : Parser (List Axis) := do repeatP (do return (← nat, ← flag)) (← nat)

def bit (b : Bool) := if b then "1" else "0"

def code : Option Bool → String
  | none => "0"
  | some false => "1"
  | some true => "2"

def encode (x : Path) :=
  " ".intercalate [bit x.reduced, bit x.block, bit x.contrast, bit x.pos, bit x.startsZero,
    bit x.zero, bit x.direct, code x.direction, code x.factor, toString x.total, bit x.data,
    toString (x.pulse false).ctorIdx, toString (x.pulse true).ctorIdx]

def paths : Parser (Option Path) := do
  let kind ← token
  match kind with
  | "lit" => return some (literal (← rat))
  | "zero" => return some { forget (← path) with zero := true, pulse := fun _ => .quiet }
  | "neg" => return some (negate (← path))
  | "move" => return move (← path) (← flag) (← ids)
  | "interval" => return crop (← path) (← nat) (← rat) (← rat) (← ids)
  | "reduce" => return reduce (← path) (← ids) (← nat)
  | "join" => return joined (← repeatP path (← nat)) (← ids) (← nat)
  | "add" | "sub" =>
    let x ← path
    let y ← path
    return route x (if kind == "sub" then negate y else y) (← axes) (← axes)
  | "mul" =>
    let x ← path
    let y ← path
    return checked [x,y] (multiply x y (← flag) (← flag))
  | "sq" =>
    let x ← path
    return checked [x,x] (multiply x x false false)
  | "contract" =>
    let args ← repeatP (do return (← flag, ← path)) (← nat)
    return checked (args.map Prod.snd) (contract args)
  | "source" => return some (source (← flag) (← flag) (← flag))
  | "normalized" => return some (normalized (← repeatP path (← nat)) (← repeatP ids (← nat)) (← nat))
  | "scalar" =>
    let fn := Term.Fn.ofName (← token)
    let xs ← repeatP path (← nat)
    return checked xs (scalar fn xs)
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
      pure ((result.map encode).getD "?")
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
