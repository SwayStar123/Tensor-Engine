/- Pair queries attach the coordinate projection to the scalar DAG. -/
import TensorEngine.Core.ScalarApi

namespace TensorEngine.Core.ScalarKeysApi

open Scalar ScalarApi Protocol

def expr : Nat → Parser Expr
  | 0 => throw "empty predicate"
  | fuel + 1 => do
    match ← token with
    | "at" => .coord <$> nat
    | "n" => .count <$> nat <*> flag
    | "+" => .add <$> expr fuel <*> expr fuel
    | "/" => .div <$> expr fuel <*> expr fuel
    | "<" => .lt <$> expr fuel <*> expr fuel
    | "<=" => .le <$> expr fuel <*> expr fuel
    | "&" => .both <$> expr fuel <*> expr fuel
    | "table" => return .table (decide ((← int) < 0))
    | _ => pure .other

def optionalField (parse : Parser α) : Parser (Option α) := do
  if ← flag then return some (← parse)
  return none

def layout : Parser Layout := do
  let pair := Prod.mk <$> nat <*> nat
  let triple := Prod.mk <$> nat <*> pair
  return ⟨← ids, ← ids, ← ids, ← expr (← get).length, ← optionalField nat, ← optionalField pair,
    ← optionalField triple, ← optionalField triple, ← repeatP rat (← nat), ← token, ← optionalField nat,
    ← optionalField (Prod.mk <$> nat <*> ids)⟩

def action : Action → String
  | .lost => "_"
  | .kept => "kept"
  | .narrowed => "narrowed"
  | .released => "released"

def keys : Parser String := do
  let p ← program
  let prog := p.nodes
  let counts ← nat
  let shapes ← repeatP layout prog.length
  if shapes.map (·.labels) != p.labels.toList then throw "invalid projection labels"
  let own ← flag
  let masked ← flag
  let empty ← flag
  if !(← get).isEmpty then throw "trailing input"
  if shapes.any (fun l => !l.keys.all l.labels.contains || !l.queries.all l.labels.contains ||
      l.keys.any l.queries.contains) then throw "invalid pair labels"
  let result := keyReply p shapes own masked empty
  let pair := result.pair
  let (kind, cap, read) := match pair with
    | .unknown => ("unknown", [], [])
    | .mask _ g => ("mask", g.cap, [])
    | .weights i sink => ("weights", [], if sink then [i] else [])
    | .weighted i j => ("sum", [], [i,j])
    | _ => ("_", [], [])
  if !cap.all (· < counts) then throw "invalid count reference"
  let diag := match pair with
    | .mask _ g => g.diagonal
    | _ => none
  let sum := match result.extra with | .sum => true | _ => false
  let fields := fun (xs : List Nat) => (xs.length :: xs).map toString
  return " ".intercalate ([kind, bit result.empty, action (result.action true),
    action (result.action false), diag.elim "_" bit, bit sum] ++
    fields pair.inputs ++ fields cap ++ fields read ++ fields result.kept ++ fields result.axes)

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
  if (← get).head? == some "union" then
    let _ ← token
    let keys ← flag
    let add ← flag
    let xs ← repeatP (Prod.mk <$> flag <*> (Prod.mk <$> flag <*> flag)) (← nat)
    return bit (unionEmpty keys add xs)
  let xs ← repeatP held (← nat)
  if !(← get).isEmpty then throw "trailing input"
  if !xs.zipIdx.all (fun (x,i) => x.index == i) then throw "invalid restriction index"
  return match resolve xs with
    | .released => "_"
    | .pass i e => s!"pass {i} {bit e}"
    | .lost i => s!"lost {i}"
    | .mixed i n => s!"mix {i} {n}"

end TensorEngine.Core.ScalarKeysApi
