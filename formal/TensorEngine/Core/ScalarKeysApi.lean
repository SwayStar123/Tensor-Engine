/- Pair queries attach the coordinate projection to the scalar DAG. -/
import TensorEngine.Core.ScalarKeys
import TensorEngine.Core.ScalarApi

namespace TensorEngine.Core.ScalarKeysApi

open Scalar ScalarApi Protocol

def expr : Nat → Parser Expr
  | 0 => throw "empty predicate"
  | fuel + 1 => do
    match ← token with
    | "q" => pure .q
    | "k" => pure .k
    | "n" => .count <$> nat <*> flag
    | "+" => .add <$> expr fuel <*> expr fuel
    | "/" => .div <$> expr fuel <*> expr fuel
    | "<" => .lt <$> expr fuel <*> expr fuel
    | "<=" => .le <$> expr fuel <*> expr fuel
    | "&" => .both <$> expr fuel <*> expr fuel
    | "table" => return .table (decide ((← int) < 0))
    | _ => pure .other

def optionalId : Parser (Option Nat) := do
  if ← flag then return some (← nat)
  return none

def layout : Parser Layout := do
  return ⟨← ids, ← ids, ← ids, ← expr (← get).length, ← optionalId, ← optionalId⟩

def action : Action → String
  | .lost => "_"
  | .kept => "kept"
  | .narrowed => "narrowed"
  | .released => "released"

def keys : Parser String := do
  let prog ← repeatP (Node.mk <$> instruction <*> ids) (← nat)
  let shapes ← repeatP layout prog.length
  let own ← flag
  let masked ← flag
  let empty ← flag
  if !(← get).isEmpty then throw "trailing input"
  let pair := (project prog.toArray shapes.toArray).getD .plain
  let (kind, cap, read) := match pair with
    | .mask _ g => ("mask", g.cap, [])
    | .weights i sink => ("weights", [], if sink then [i] else [])
    | .weighted i j => ("sum", [], [i,j])
    | _ => ("_", [], [])
  let fields := fun (xs : List Nat) => (xs.length :: xs).map toString
  return " ".intercalate ([kind, bit (pair.empty own masked empty), action (pair.action true),
    action (pair.action false)] ++ fields pair.inputs ++ fields cap ++ fields read)

def held : Parser Held := do
  let i ← nat
  let masked ← flag
  let empty ← flag
  let state ← match ← token with
    | "kept" => pure Action.kept
    | "narrowed" => pure .narrowed
    | "released" => pure .released
    | "_" => pure .lost
    | t => throw s!"unknown restriction action {t}"
  return ⟨i, masked, empty, state⟩

def restrictions : Parser String := do
  let xs ← repeatP held (← nat)
  if !(← get).isEmpty then throw "trailing input"
  return match resolve xs with
    | .released => "_"
    | .pass i e => s!"pass {i} {bit e}"
    | .lost i => s!"lost {i}"
    | .mixed i n => s!"mix {i} {n}"

end TensorEngine.Core.ScalarKeysApi
