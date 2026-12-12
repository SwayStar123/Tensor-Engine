/- Wire format of the scalar projection. Node numbers are postorder offsets. -/
import TensorEngine.Core.Protocol
import TensorEngine.Core.ScalarKeys

namespace TensorEngine.Core.ScalarApi

open Protocol Scalar

def precision : Parser Precision := do
  match ← token with
  | "exact" => pure .exact
  | "float16" => pure .half
  | "bfloat16" => pure .brain
  | "float32" => pure .single
  | "float64" => pure .double
  | t => throw s!"unsupported precision {t}"

def range : Parser Scalar.Range := do
  let s ← match ← token with
    | "positive" => pure positive
    | "nonnegative" => pure { nn := true }
    | "_" => pure {}
    | t => throw s!"unknown floor {t}"
  let np ← flag
  let bounds ← if ← flag then some <$> (Prod.mk <$> int <*> int) else pure none
  return { sign := { s with np }, bounds }

def instruction : Parser Op := do
  match ← token with
  | "in" => .input <$> nat <*> range
  | "param" => .param <$> nat <*> flag
  | "const" => .const <$> rat
  | "mask" => pure .mask
  | "eps" => pure .epsilon
  | "leaf" => pure .leaf
  | "sel" => .sel <$> nat
  | "finite" => pure .partialSel
  | "rel" => .relation <$> token <*> nat <*> nat <*> nat <*> nat
  | "co" => .co <$> token
  | "clamp" => .clamp <$> rat
  | "red" => .red <$> token <*> ids <*> flag <*> flag
  | "ein" => pure .ein
  | "patch" => pure .patch
  | "radix" => pure .radix
  | "stop" => pure .stop
  | "fold" => pure .fold
  | "alias" => pure .alias
  | "state" => pure .state
  | "loop" => pure .loop
  | "?" => pure .unsupported
  | t => throw s!"unknown scalar instruction {t}"

def bit (b : Bool) : String := if b then "1" else "0"

def answer (v : Fact) (entries : Bool) : String :=
  let range := if v.safe && v.range.finite then v.range else unknown
  let floor := if range.sign.pos then "positive" else if range.sign.nn then "nonnegative" else "_"
  let bounds := range.bounds.elim "_" fun (a, b) => s!"{a} {b}"
  let rms := match v.form with
    | .normalized => true
    | _ => false
  " ".intercalate [bit v.safe, v.floor.elim "_" bit, bit v.dominated, bit rms, bit entries, floor,
    bit range.sign.np, bounds]

def evidence (f : Rat → Rat → Sign) : Parser (Option Sign) := do
  if ← flag then return some (f (← rat) (← rat))
  return none

def run : Parser String := do
  let p ← precision
  let z ← boundedList flag
  let prog ← repeatP (Node.mk <$> instruction <*> ids) (← nat)
  let arity ← nat
  let labels ← repeatP ids prog.length
  let masked ← flag
  let empty ← flag
  let rows ← repeatP (Prod.mk <$> evidence rowSign <*> evidence statisticSign) (← nat)
  if !(← get).isEmpty then throw "trailing input"
  if let some (_, _, sink) := normalized prog.toArray labels.toArray then
    if rows.isEmpty then return answer (rowFact sink masked empty) false
    return String.join (rows.map fun (r, _) => bit (rowSafe true r.isNone sink))
  let eval := fun (r, s) => (facts ⟨p, z, r, s⟩ prog).back?.getD top
  if rows.isEmpty then return answer (eval (none, none)) (keeps arity labels.toArray prog)
  return String.join (rows.map fun row => bit (eval row).safe)

def jets : Parser String := do
  let s ← Step.mk <$> boundedList flag <*> boundedList flag <*> boundedList flag
  let prog ← repeatP (Node.mk <$> instruction <*> ids) (← nat)
  if !(← get).isEmpty then throw "trailing input"
  let j := jet s prog
  let dead := (List.range s.start.length).map fun i => bit (!j.live.contains i)
  return String.join (bit j.now :: bit (!j.same) :: dead)

def uniform : Parser String := do
  let fn ← token
  let values ← boundedList rat
  if !(← get).isEmpty then throw "trailing input"
  match values.mapM (flat fn) with
  | none => return "_"
  | some qs => return " ".intercalate (qs.map fun q => toString q.num)

end TensorEngine.Core.ScalarApi
