/- Wire format of the scalar projection. Node numbers are postorder offsets. -/
import TensorEngine.Core.Protocol
import TensorEngine.Core.ScalarAffine
import TensorEngine.Core.ScalarRows
import TensorEngine.Core.ScalarDirection
import TensorEngine.Core.ScalarKeys
import TensorEngine.Core.ScalarSums
import TensorEngine.Core.ScalarPowers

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
  | "leaf" => (fun nn np pos neg => .leaf ⟨nn, np, pos, neg⟩) <$> flag <*> flag <*> flag <*> flag <*> flag
  | "draw" => pure .draw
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
      p.nodes.any (fun a => match a.op with | .param i _ => n ≤ i | _ => false) then
    throw "invalid jet slots"
  let j := jet s p.nodes
  let dead := (List.range n).map fun i => bit (!j.live.contains i)
  return String.join (bit j.now :: bit (!j.same) :: bit (still s p.nodes) :: dead)

def affinity : Parser String := do
  let p ← program
  if !(← get).isEmpty then throw "trailing input"
  let (affine, plain) := Scalar.affinity p
  return bit affine ++ bit plain

/-- Input `k`'s logical axes are none or a permutation of its input node's feature labels. -/
def placed (p : Program) (features : List Nat) (k : Nat) (axes : List Nat) : Bool :=
  let node := p.nodes.zipIdx.find? fun (n, _) => match n.op with
    | .input i _ => i == k
    | _ => false
  axes.isEmpty || node.any fun (_, j) => axes.isPerm ((p.labels[j]?.getD []).filter features.contains)

/-- A program with its normaliser's key visibility (`masked`, `empty`) and its labelling (feature labels, whole-axis
    selections, then per input its label at each logical axis), as an op line's `prog` field carries it. -/
def guarded : Parser ((Program × Bool × Bool) × Labelling) := do
  let p ← program
  let masked ← flag
  let empty ← flag
  let features ← ids
  let whole ← ids
  let axes ← repeatP ids p.arity
  if !(← get).isEmpty then throw "trailing input"
  if !(axes.zipIdx.all fun (ax, k) => placed p features k ax) then throw "an input's axes not its feature labels"
  if !(whole.all fun j => (p.nodes[j]?).any fun n => n.op matches .sel _) then throw "a whole selection not a sel"
  return ((p, masked, empty), ⟨features, whole, axes⟩)

def opProgram (text : String) : Except String ((Program × Bool × Bool) × Labelling) :=
  guarded.run' (Protocol.tokens text)

def productDomain : Parser String := do
  let p ← program
  let masked ← flag
  let empty ← flag
  let inputs ← boundedList (do
    match ← token with
    | "r" => return Powers.Domain.real
    | "m" => return Powers.Domain.masked
    | "?" => return Powers.Domain.unknown
    | _ => throw "invalid scalar domain")
  if !(← get).isEmpty || inputs.length != p.arity then throw "invalid domain inputs"
  return match Powers.domain inputs.toArray p masked empty with
    | .real => "r"
    | .masked => "m"
    | .unknown => "?"

def productInput : Parser (Powers.View × Powers.Row) := do
  let rank ← if ← flag then some <$> nat else pure none
  let view ← Powers.View.mk rank <$> ids <*> nat <*> ids
  let row ← repeatP (do
    let i ← nat
    let n ← nat
    let axes ← if ← flag then some <$> ids else pure none
    pure (i, n, axes)) (← nat)
  return (view, row)

/-- The returned reads have exactly the format of operand reads, in leaf-slot order. -/
def renderRead (r : Powers.Read) : String :=
  match r.2 with
  | none => s!"{r.1} 0"
  | some axes => " ".intercalate ([toString r.1, "1", toString axes.length] ++ axes.map toString)

def powers : Parser String := do
  let leaves ← nat
  if leaves > (← get).length then throw "invalid product size"
  let args ← repeatP productInput (← nat)
  if !(← get).isEmpty then throw "trailing input"
  match Powers.answer leaves args with
  | none => return "?"
  | some (s, repeated, even) =>
    return ";".intercalate ((bit repeated ++ bit even) :: s.toList.map renderRead)

def uniform : Parser String := do
  let fn ← token
  let values ← boundedList rat
  if !(← get).isEmpty then throw "trailing input"
  match uniformValues fn values with
  | none => return "_"
  | some qs => return " ".intercalate (qs.map fun q => toString q.num ++ "/" ++ toString q.den)

/-- The extra layout facts used by the guard on weighted windows. -/
def window : Parser String := do
  let p ← program
  let masked ← boundedList flag
  let pieces ← repeatP (Prod.mk <$> nat <*> (Prod.mk <$> nat <*> nat)) (← nat)
  let pads ← boundedList flag
  if pads.length != p.nodes.length || masked.length != p.arity || !(← get).isEmpty then throw "invalid window evidence"
  return (windowGuard ⟨masked.toArray, pieces, pads.toArray⟩ p).elim "_" bit

def rowDirection : Parser String := do
  let p ← program
  let axes ← ids
  let factors ← boundedList flag
  let base ← rat
  if factors.length != p.nodes.length || !(← get).isEmpty then throw "invalid factor evidence"
  return bit (direction p ⟨axes, factors.toArray, base⟩)

def row : Parser String := do
  let p ← program
  let fixed ← repeatP (Prod.mk <$> nat <*> nat) (← nat)
  let starts ← repeatP (Scalar.Insert.mk <$> nat <*> nat <*> nat <*> nat <*> nat) (← nat)
  let states ← ids
  if !(← get).isEmpty then throw "trailing input"
  let some r := rowReply p ⟨fixed,starts,states⟩ | return "_"
  let bits := fun (xs : Array Bool) => String.join (xs.toList.map bit)
  return " ".intercalate [toString r.site.weight, toString r.site.scores, toString r.site.axis,
    bits r.used, bits r.flat, r.direct.elim "_" toString, bit r.ordered,
    r.parts.elim "_ _" fun (e, d) => s!"{e} {d}"]

end TensorEngine.Core.ScalarApi
