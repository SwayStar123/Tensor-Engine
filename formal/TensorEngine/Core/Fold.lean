/- Syntactic scope on the valued Defn DAG, not evaluation of a Fold (TermEval excludes
   folds and concatenations). Only unary port views recurse; the arithmetic spine has
   bounded depth. Transport, accumulation and Euler's identity need their own premises. -/
import TensorEngine.Core.TermEvalApi

namespace TensorEngine.Core.Fold

open Term

/-- Bc carries its own axis and execution count in addition to the logical labels. -/
structure Diagram extends Valued where
  broadcasts : Array (Option (Nat × Size))

def Diagram.parse : Protocol.Parser Diagram := do
  let t ← Valued.parse
  let bs ← Protocol.repeatP (do
    if ← ReadsApi.bit then return some (← Protocol.nat, ← ReadsApi.size)
    else return none) t.term.nodes.size
  return ⟨t, bs.toArray⟩

def Diagram.bc (t : Diagram) (n : Nat) := t.broadcasts.getD n none

/-- Only insertion of a broadcast axis or removal of a proved singleton. -/
def view (t : Diagram) (ls : List Nat) (edge : Movement) : Bool :=
  match edge with
  | (a, [], .copy) =>
    let source := t.labelsOf a
    ls.length == source.length + 1 && ls.filter source.contains == source
  | (a, [l], .pick 0) =>
    (labelOf t.term l).extent == .lit 1 && (t.labelsOf a).contains l && ls == (t.labelsOf a).erase l
  | _ => false

def port (t : Diagram) : Nat → Nat → Option Nat
  | 0, _ => none
  | fuel + 1, n => match t.nd n with
    | .input i _ => some i
    | .move ls [e] => if view t ls e then port t fuel e.1 else none
    | _ => none

def factor (t : Diagram) (n : Nat) : Bool :=
  match t.nd n, t.val n with
  | .leaf [], .factor => true
  | _, _ => false

def features (t : Diagram) (n : Nat) : List Nat :=
  (t.labelsOf n).filter fun l => (labelOf t.term l).sort == .feature

def gain (t : Diagram) (x n : Nat) : Bool :=
  match t.nd n, t.val n with
  | .leaf ls, .param => ls == features t x
  | _, _ => false

/-- The inverse RMS must read all and only the stated axes of this exact numerator. -/
def radial (t : Diagram) (x inv : Nat) (over : List Nat) : Bool := Id.run do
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
def appended (t : Diagram) (ls : List Nat) (edges : List Movement) : Option (Nat × Nat × Nat) := do
  let [(a,[x],.part l 0 xs), (b,[y],.part m 1 ys)] := edges | none
  let .move bs [(v, [], .copy)] := t.nd b | none
  let rest := ls.erase l
  guard (t.bc b == some (y, .lit 1) && l == m && xs == [x,y] && xs == ys && ls.contains l &&
    [x,y,l].all (fun k => (labelOf t.term k).sort == .entries) &&
    (labelOf t.term y).extent == .lit 1 && t.labelsOf a == ls.map (fun k => if k == l then x else k) &&
    bs == ls.map (fun k => if k == l then y else k) && t.labelsOf v == rest)
  return (a,v,l)

/-- The copy axis is supplied by the bound transport contract, not inferred from a
    feature contraction. The target is a fresh label of the source's fixed extent. -/
def transport (t : Diagram) (copies : List Nat) (ls : List Nat) (s m c b : Nat) : Bool := Id.run do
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

def read (t : Diagram) (copies : List Nat) (s n : Nat) : Option Write :=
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
        let .input j _ ← some (t.nd m) | none
        return .transport j (← input c) (← input b)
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
    | some (a,b,_) => if a == s then .push <$> input b else none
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

/-- Identity tokens describe the live inputs and the producer whose bound the
    builder recorded. Both the slot and its source must match. -/
def decide (t : Diagram) (copies : List Nat) (bounded : Option Nat) (source : Nat)
    (inputs : List Nat) : Option (Nat × Write) := do
  let .fold _ step state ← some (t.nd t.term.root) | none
  let i ← port t t.term.nodes.size state
  let w ← read t copies state step
  if (w.ports i).Nodup ∧ w.deferred = bounded.toList ∧
     w.deferred.all (fun j => inputs[j]? == some source) then some (i,w) else none

def list (xs : List Nat) : String :=
  if xs.isEmpty then "_" else ",".intercalate (xs.map toString)

def reply : Protocol.Parser String := do
  let t ← Diagram.parse
  let copies ← ReadsApi.nats
  let bound ← ReadsApi.optNat
  let source ← Protocol.nat
  let some (i,w) := decide t copies bound source (← ReadsApi.nats) | return "_"
  return s!"{i} {w.mode} {list (w.subjects i)} {list w.coefficients} {list w.deferred} {list w.scaled}"

/-- The softmax denominator and shift are over the same entry label. -/
def logits (t : Diagram) (axis weights : Nat) : Option Nat := do
  let .co ls "div" [num,den] ← some (t.nd weights) | none
  let .red ds [d] total true ← some (t.nd den) | none
  let .how .sum ← some (t.val den) | none
  let .co ns "exp" [arg] ← some (t.nd num) | none
  let .co xs "sub" [z,shift] ← some (t.nd arg) | none
  let .stop ss mx ← some (t.nd shift) | none
  let .red ms [m] source false ← some (t.nd mx) | none
  let .how .max ← some (t.val mx) | none
  guard (d == axis && m == axis && total == num && source == z && ls == t.labelsOf z &&
    ns == ls && xs == ls && ds == ls.erase axis && ss == ds && ms == ds)
  return z

/-- Exactly the per-entry RMS keys of the values being mixed, contracted with
    a common query. Neither broadcast depends on the entry. -/
def scores (t : Diagram) (axis z values : Nat) : Bool := Id.run do
  let .ein [batch,pos,l] [keys,query] := t.nd z | return false
  let .co ks "mul" [v,inv] := t.nd keys | return false
  let .move qs [(p,[],.copy)] := t.nd query | return false
  let .move ps [(w,[],.copy)] := t.nd p | return false
  let over := (t.labelsOf values).drop 3
  return l == axis && v == values && over == features t values && (labelOf t.term batch).sort == .batch &&
    (labelOf t.term pos).sort == .position && ks == [batch,pos,axis] ++ over &&
    ks == t.labelsOf values && qs == batch :: ps && ps == pos :: features t values &&
    t.bc query == some (batch, .axis batch) && t.bc p == some (pos, .axis pos) &&
    gain t values w && radial t values inv over

/-- The stack starts with the input itself, broadcast exactly once. -/
def initial (t : Diagram) : Option Nat := do
  let .fold _ step state ← some (t.nd t.term.root) | none
  let .move (batch :: pos :: axis :: rest) [(x,[],.copy)] ← some (t.nd state) | none
  let .input i xs ← some (t.nd x) | none
  guard (step == state && (labelOf t.term batch).sort == .batch &&
    (labelOf t.term pos).sort == .position && (labelOf t.term axis).sort == .entries &&
    (labelOf t.term axis).extent == .lit 1 && t.bc state == some (axis, .lit 1) &&
    xs == batch :: pos :: rest)
  return i

def sources (t : Diagram) (axis values : Nat) : Option (Nat × List Nat) :=
  match t.nd values with
  | .input s _ => some (s, [])
  | .move ys edges => do
    let (a,b,l) ← appended t ys edges
    let .input s _ ← some (t.nd a) | none
    let .input i _ ← some (t.nd b) | none
    if l == axis && i != s then some (s,[i]) else none
  | _ => none

/-- Only appends keep the start's input as the first entry: only then is its repeated key removed. -/
def repeated (chain : List String) (args extras : List Nat) (key : Nat) : List Nat :=
  if chain.all (· == "append") then extras.filter (fun j => args[j]? == some key) else []

/-- External evidence: the requested graph edge leads to this start through updates
    whose `reply` modes are `chain`, and equal identifiers denote the same tensor. -/
def history (t start : Diagram) (requested : Nat) (args origins : List Nat) (chain : List String) :
    Option (List Nat) := do
  let .ein ls [weights,values] ← some (t.nd t.term.root) | none
  let [axis] ← some (t.summed ls [weights,values]) | none
  let z ← logits t axis weights
  let (s,extras) ← sources t axis values
  let first ← initial start
  let key ← origins[first]?
  if (labelOf t.term axis).sort == .entries && scores t axis z values &&
      ls == (t.labelsOf values).erase axis && requested == s &&
      args.length == 1 + extras.length && (s :: extras).all (· < args.length) then
    some (s :: repeated chain args extras key)
  else none

def direction : Protocol.Parser String := do
  let t ← Diagram.parse
  let start ← Diagram.parse
  let requested ← Protocol.nat
  let args ← ReadsApi.nats
  let origins ← ReadsApi.nats
  let chain ← Protocol.repeatP Protocol.token (← Protocol.nat)
  let some removed := history t start requested args origins chain | return "_"
  return list removed

end TensorEngine.Core.Fold
