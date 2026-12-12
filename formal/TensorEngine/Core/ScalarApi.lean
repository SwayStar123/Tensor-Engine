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
    | "negative" => pure negative
    | "nonnegative" => pure { nn := true }
    | "_" => pure {}
    | t => throw s!"unknown floor {t}"
  let np ← flag
  let bounds ← if ← flag then some <$> (Prod.mk <$> int <*> int) else pure none
  return { sign := { s with np }, bounds }

def instruction : Parser Op := do
  match ← token with
  | "in" => .input <$> nat <*> range
  | "param" => .param <$> nat <*> flag <*> (Scalar.Range.sign <$> range)
  | "const" => .const <$> rat
  | "mask" => pure .mask
  | "eps" => pure .epsilon
  | "leaf" => .leaf <$> range
  | "sel" =>
    let axis ← nat
    if (← nat) == 0 then return .partialSel axis
    return .sel axis
  | "finite" => .partialSel <$> nat
  | "square" => pure .sharedMul
  | "rel" => .relation <$> token <*> nat <*> nat <*> nat <*> nat
  | "co" => .co <$> token
  | "clamp" => .clamp <$> rat
  | "red" => .red <$> token <*> ids <*> flag <*> flag <*> nat <*> flag
  | "ein" => pure .ein
  | "patch" => pure .patch
  | "fill" => pure .fill
  | "row" => pure .row
  | "copy" => pure .copy
  | "cat" => pure .cat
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

def program : Parser Program := do
  let arity ← nat
  let count ← nat
  let nodes ← repeatP (Node.mk <$> instruction <*> ids) (← nat)
  let labels ← repeatP ids nodes.length
  let p : Program := ⟨nodes, arity, labels.toArray⟩
  if !p.valid count then throw "invalid scalar program"
  return p

def run : Parser String := do
  let precision ← precision
  let z ← boundedList flag
  let p ← program
  let masked ← flag
  let empty ← flag
  let m ← nat
  let rows ← repeatP (Prod.mk <$> evidence rowSign <*> evidence statisticSign) (← nat)
  if !(← get).isEmpty then throw "trailing input"
  if !rows.isEmpty && m ≥ p.nodes.length then throw "invalid measurement node"
  if !z.isEmpty && z.length != p.arity then throw "wrong input flags"
  if rows.isEmpty then
    let r := analyze p ⟨precision,z,none,none,none⟩ masked empty
    return answer r.value r.entries
  return String.join (rows.map fun (r,s) =>
    bit (analyze p ⟨precision,z,r,s,some m⟩ true r.isNone).value.safe)

def jets : Parser String := do
  let s ← Step.mk <$> boundedList flag <*> boundedList flag <*> boundedList flag
  let p ← program
  if !(← get).isEmpty then throw "trailing input"
  let n := s.start.length
  if s.finish.length != n || s.moved.length != n || n < p.arity || n > p.arity + 1 ||
      p.nodes.any (fun a => match a.op with | .param i _ _ => n ≤ i | _ => false) then
    throw "invalid jet slots"
  let j := jet s p.nodes
  let dead := (List.range n).map fun i => bit (!j.live.contains i)
  return String.join (bit j.now :: bit (!j.same) :: dead)

def scaled : Parser String := do
  let r ← range
  let s := scaledFloor r.sign (← flag) (← flag) (← flag)
  if !(← get).isEmpty then throw "trailing input"
  return bit s.nn ++ bit s.pos

def windows : Parser String := do
  let ok := taps (← nat) (← nat) (← nat) (← nat)
  if !(← get).isEmpty then throw "trailing input"
  return bit ok

def powers : Parser String := do
  let ns ← ids
  if !(← get).isEmpty then throw "trailing input"
  let (repeated, even) := multiplicities ns
  return bit repeated ++ bit even

def uniform : Parser String := do
  let fn ← token
  let values ← boundedList rat
  if !(← get).isEmpty then throw "trailing input"
  match uniformValues fn values with
  | none => return "_"
  | some qs => return " ".intercalate (qs.map fun q => toString q.num ++ "/" ++ toString q.den)

def cells : Parser String := do
  let op ← match ← token with
    | "eval" => pure CellOp.eval
    | "product" => pure .product
    | "quotient" => pure .quotient
    | "difference" => pure .difference
    | "selection" => pure .selection
    | "weights" => pure .weights
    | "guarded" => pure .guarded
    | t => throw s!"unknown cell operation {t}"
  if !(← get).isEmpty then throw "trailing input"
  return String.join ((Scalar.cells op).map fun a => match a with
    | .unknown => "_"
    | .value => "v"
    | .zero => "0"
    | .one => "1")

end TensorEngine.Core.ScalarApi
