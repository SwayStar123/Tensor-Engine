/- Syntactic scope on the valued Defn DAG, not evaluation of a Fold (TermEval excludes
   folds and concatenations). Only unary port views recurse; the arithmetic spine has
   bounded depth. Transport, accumulation and Euler's identity need their own premises. -/
import TensorEngine.Core.TermEvalApi

namespace TensorEngine.Core.Fold

open Term

/-- Only insertion of a broadcast axis or removal of a proved singleton. -/
def view (t : Valued) (ls : List Nat) (edge : Movement) : Bool :=
  match edge with
  | (a, [], .copy) =>
    let source := t.labelsOf a
    ls.length == source.length + 1 && ls.filter source.contains == source
  | (a, [l], .pick 0) =>
    (labelOf t.term l).extent == .lit 1 && (t.labelsOf a).contains l && ls == (t.labelsOf a).erase l
  | _ => false

def port (t : Valued) : Nat → Nat → Option Nat
  | 0, _ => none
  | fuel + 1, n => match t.nd n with
    | .input i _ => some i
    | .move ls [e] => if view t ls e then port t fuel e.1 else none
    | _ => none

def factor (t : Valued) (n : Nat) : Bool :=
  match t.nd n, t.val n with
  | .leaf [], .factor => true
  | _, _ => false

def features (t : Valued) (n : Nat) : List Nat :=
  (t.labelsOf n).filter fun l => (labelOf t.term l).sort == .feature

def gain (t : Valued) (x n : Nat) : Bool :=
  match t.nd n, t.val n with
  | .leaf ls, .param => ls == features t x
  | _, _ => false

/-- The inverse RMS must read all and only the stated axes of this exact numerator. -/
def radial (t : Valued) (x inv : Nat) (over : List Nat) : Bool := Id.run do
  let .co ls "rsqrt" [den] := t.nd inv | return false
  let .co ds "add" [stat, eps] := t.nd den | return false
  let .leaf [] := t.nd eps | return false
  let .lit q := t.val eps | return false
  let .red rs axes sq false := t.nd stat | return false
  let .how .mean := t.val stat | return false
  let .co xs "sq" [a] := t.nd sq | return false
  return a == x && q > 0 && !over.isEmpty && axes == over && xs == t.labelsOf x &&
         ls == ds && ds == rs && rs == xs.filter (!over.contains ·)

/-- One old and one singleton history segment, in that order. -/
def appended (t : Valued) (ls : List Nat) (edges : List Movement) : Option (Nat × Nat) := do
  let [(a,[x],.part l 0 xs), (b,[y],.part m 1 ys)] := edges | none
  let .move bs [(v, [], .copy)] := t.nd b | none
  let rest := ls.erase l
  guard (l == m && xs == [x,y] && xs == ys && ls.contains l &&
    [x,y,l].all (fun k => (labelOf t.term k).sort == .entries) &&
    (labelOf t.term y).extent == .lit 1 && t.labelsOf a == ls.map (fun k => if k == l then x else k) &&
    bs == ls.map (fun k => if k == l then y else k) && t.labelsOf v == rest)
  return (a,v)

/-- The copy axis is supplied by the bound transport contract, not inferred from a
    feature contraction. The target is a fresh label of the source's fixed extent. -/
def transport (t : Valued) (copies : List Nat) (ls : List Nat) (s m c b : Nat) : Bool := Id.run do
  let [x] := copies | return false
  let state := t.labelsOf s
  let [y] := ls.filter (!state.contains ·) | return false
  let lead := state.filter fun l => (labelOf t.term l).sort != .feature
  return (labelOf t.term x).sort == .feature && (labelOf t.term x).scale == 1 &&
    (labelOf t.term y).sort == .feature && (labelOf t.term y).extent == .axis x &&
    state.contains x && ls == state.map (fun l => if l == x then y else l) &&
    t.labelsOf m == lead ++ [x,y] && t.labelsOf c == lead ++ [y] && t.labelsOf b == state.erase x

inductive Write where
  | replace (value : Nat)
  | push (value : Nat)
  | sum (value : Nat)
  | interpolate (value : Nat)
  | transport (matrix weight value : Nat)

def read (t : Valued) (copies : List Nat) (s n : Nat) : Option Write :=
  let input := port t t.term.nodes.size
  let ls := t.labelsOf s
  match t.nd n with
  | .co out "add" [a,w] => do
    let .co _ "mul" [u,v] ← some (t.nd w) | none
    if a == s then
      if out == ls && t.labelsOf u == ls && factor t v then .sum <$> input u else none
    else
      let .ein ys [old,m] ← some (t.nd a) | none
      let .co _ "mul" [c,b] ← some (t.nd v) | none
      if old == s && out == ys && factor t u && transport t copies ys s m c b then
        return .transport (← input m) (← input c) (← input b)
      else none
  | .co out "mul" [h,inv] => do
    let .co hs "add" [a,w] ← some (t.nd h) | none
    let .co _ "mul" [k,d] ← some (t.nd w) | none
    let .co _ "mul" [f,p] ← some (t.nd k) | none
    let .co _ "sub" [b,z] ← some (t.nd d) | none
    if a == s && z == s && hs == ls && out == ls && t.labelsOf b == ls &&
       factor t f && gain t s p && radial t h inv (features t s) then
      .interpolate <$> input b
    else none
  | .move ys edges =>
    match appended t ys edges with
    | some (a,b) => if a == s then .push <$> input b else none
    | none => if ys == ls then .replace <$> input n else none
  | .input i ys => if ys == ls then some (.replace i) else none
  | _ => none

def Write.subjects (state : Nat) : Write → List Nat
  | .replace b | .push b | .sum b | .transport _ _ b => [b]
  | .interpolate b => [state, b]

def Write.coefficients : Write → List Nat
  | .transport _ c _ => [c]
  | _ => []

def Write.deferred : Write → List Nat
  | .transport m _ _ => [m]
  | _ => []

def Write.scaled : Write → List Nat
  | .interpolate b => [b]
  | _ => []

def Write.mode : Write → String
  | .replace _ => "replace"
  | .push _ => "append"
  | _ => "add"

def Write.ports (state : Nat) : Write → List Nat
  | .replace b | .push b | .sum b | .interpolate b => [state, b]
  | .transport m c b => [state, m, c, b]

def decide (t : Valued) (copies : List Nat) : Option (Nat × Write) := do
  let .fold _ step state ← some (t.nd t.term.root) | none
  let i ← port t t.term.nodes.size state
  let w ← read t copies state step
  if (w.ports i).Nodup then some (i,w) else none

def list (xs : List Nat) : String :=
  if xs.isEmpty then "_" else ",".intercalate (xs.map toString)

def reply : Protocol.Parser String := do
  let t ← Valued.parse
  let some (i,w) := decide t (← ReadsApi.nats) | return "_"
  return s!"{i} {w.mode} {list (w.subjects i)} {list w.coefficients} {list w.deferred} {list w.scaled}"

/-- Softmax over entries, scoring projections of the same values against a broadcast parameter. -/
def scores (t : Valued) (axis weights values : Nat) : Bool := Id.run do
  let .co _ "div" [num, den] := t.nd weights | return false
  let .red _ [d] total true := t.nd den | return false
  let .how .sum := t.val den | return false
  let .co _ "exp" [arg] := t.nd num | return false
  let .co _ "sub" [logits, shift] := t.nd arg | return false
  let .stop _ mx := t.nd shift | return false
  let .red _ [m] source _ := t.nd mx | return false
  let .how .max := t.val mx | return false
  let .ein ls [keys, query] := t.nd logits | return false
  let .co ks "mul" [v, inv] := t.nd keys | return false
  let .move qs [e] := t.nd query | return false
  let .move ps [f] := t.nd e.1 | return false
  let over := (t.labelsOf values).drop ls.length
  return d == axis && m == axis && total == num && source == logits && v == values &&
         ls.getLast? == some axis && ks == ls ++ over && ks == t.labelsOf v &&
         view t qs e && view t ps f && gain t v f.1 && qs == ls.dropLast ++ features t v &&
         radial t values inv over

def history (t : Valued) : Option (Nat × List Nat) := do
  let .ein ls [weights, values] ← some (t.nd t.term.root) | none
  let [axis] ← some (t.summed ls [weights, values]) | none
  if (labelOf t.term axis).sort == .entries && scores t axis weights values then
    match t.nd values with
    | .input s _ => return (s, [])
    | .move ys edges => do
      let (a,b) ← appended t ys edges
      let .input s _ ← some (t.nd a) | none
      let .input i _ ← some (t.nd b) | none
      return (s, [i])
    | _ => none
  else none

def direction : Protocol.Parser String := do
  let some (s, rest) := history (← Valued.parse) | return "_"
  return list (s :: rest)

end TensorEngine.Core.Fold
