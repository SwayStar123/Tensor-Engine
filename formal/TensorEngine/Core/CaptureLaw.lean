/- Population laws for a single execution site. Never compare marginal RMS powers:
   subleading energy can destroy finite support or dominate a diffuse mean. -/
import TensorEngine.Core.TermEvalApi

namespace TensorEngine.Core.CaptureLaw
open Term

inductive Law where
  | frame | mean | diffuse | unknown
  deriving DecidableEq, BEq, Inhabited

structure Request where
  dag : Valued
  laws : Array Law
  identities : Array Nat
  joint : Bool
  alternating : Bool
  complete : Bool
  write : Option (List Nat × List Nat)

-- A transported signal must enter linearly. A multiplier is a *premise*
-- of the coupling, not another signal; record the exact gate node.
structure Mark where
  law : Law := .unknown
  sources : Nat := 0
  gate : Option Nat := none
  deriving Inhabited

def uniform (xs : List Law) : Law :=
  let l := xs.headD .unknown
  if xs.all (fun x => decide (x = l)) then l else .unknown

def weighted (r : Request) (x w : Mark) (gate : Nat) : Law × Option Nat :=
  let allowed := w.sources == 0 || (r.joint && (x.sources &&& w.sources) == 0 && x.law == .diffuse)
  (if allowed then x.law else .unknown, some gate)

/-- Only use dynamic gates when the joint law is declared. Prefer the
    operand carrying a surviving feature absent on the opposite side. -/
def leftGate (t : Valued) (i a b : Nat) (x y : Mark) : Bool :=
  x.sources == 0 || (y.sources != 0 && (match t.nd a with
    | .co _ "div" _ => true
    | _ => false)) || (y.sources != 0 && (t.labelsOf i).any fun l =>
    (labelOf t.term l).sort == .feature && (t.labelsOf b).contains l && !(t.labelsOf a).contains l)

def rule (r : Request) (m : Nat → Mark) (i : Nat) : Law × Option Nat :=
  match r.dag.nd i with
  | .input p _ => (r.laws.getD p .unknown, none)
  | .fold _ a _ | .stop _ a => ((m a).law, none)
  | .move _ es => (uniform (es.map fun e => (m e.1).law), none)
  | .co _ "add" [a,b] | .co _ "sub" [a,b] => (uniform [(m a).law, (m b).law], none)
  | .co _ "mul" [a,b] | .ein _ [a,b] =>
    if leftGate r.dag i a b (m a) (m b) then weighted r (m b) (m a) a
    else weighted r (m a) (m b) b
  | .red _ _ a _ => match r.dag.val i with
    | .how .sum | .how .mean => ((m a).law, none)
    | _ => (.unknown, none)
  | _ => (.unknown, none)

def transfer (r : Request) (m : Nat → Mark) (i : Nat) : Mark :=
  let src := match r.dag.nd i with
    | .input p _ => 1 <<< r.identities.getD p 0
    | nd => (nd.refs.map fun a => (m a).sources).foldl (· ||| ·) 0
  let (l,w) := rule r m i
  ⟨l, src, w⟩

def pass (r : Request) : Array Mark :=
  (List.range r.dag.term.nodes.size).foldl (fun ms i => ms.push (transfer r (ms.getD · {}) i)) #[]

def supported (t : Valued) (i : Nat) : Bool :=
  match t.nd i with
  | .draw .. | .recur .. | .masked => false
  | .fold .. => true
  | .move _ [(_,_,.affine ..)] => match t.val i with
    | .flip _ => true
    | _ => false
  | .move _ ((_, [_], .part ..) :: es) => es.all fun e => match e with
    | (_, [_], .part ..) => true
    | _ => false
  | _ => t.nodeOk i

def entry (t : Valued) (b x : Nat) : Bool :=
  match t.nd b with
  | .move _ [(j,[],.copy)] => match t.nd j with
    | .input p _ => x == p
    | _ => false
  | _ => false

def addend (t : Valued) (w x c : Nat) : Bool := Id.run do
  let .co _ "mul" [f,u] := t.nd w | return false
  let .factor := t.val f | return false
  let .co _ "mul" [k,v] := t.nd u | return false
  let .input p _ := t.nd v | return false
  let .input j _ := t.nd k | return false
  return x == p && c == j

/-- F supplies write subjects. For an append read the new entry, for an
    additive step the entire second addend (including coefficient and Fac). -/
def site (r : Request) : Option Nat :=
  let t := r.dag
  let root := t.term.root
  match r.write with
  | none => some root
  | some ([x], cs) =>
    match t.nd root with
    | .fold _ step state =>
      match t.nd step, cs with
      | .move _ [(a,[u],.part l 0 xs),(b,[v],.part m 1 ys)], [] =>
        if a = state ∧ l = m ∧ xs = [u,v] ∧ ys = [u,v] ∧ entry t b x then some b else none
      | .co _ "add" [_,w], [c] => if addend t w x c then some w else none
      | _, _ => none
    | _ => none
  | _ => none

inductive Evidence where
  | dictionary | response (law : Law) | spread | none

structure Reply where
  evidence : Evidence
  ports : List Nat
  gates : List (Nat × Nat)

def gates (ms : Array Mark) : List (Nat × Nat) :=
  (List.range ms.size).filterMap fun i => (ms.getD i {}).gate.map (i,·)

def valid (r : Request) : Bool :=
  let t := r.dag
  let n := t.term.nodes.size
  r.complete && t.term.root + 1 == n && r.identities.size == r.laws.size &&
    (List.range n).all fun i => supported t i && (t.nd i).refs.all (· < i) &&
      match t.nd i with
      | .input p _ => p < r.laws.size
      | _ => true

/-- A history of frames need not be a frame, and the sum of two
    context means may lose its common component. Don't upgrade either. -/
def simple (r : Request) (l : Law) : Bool :=
  r.dag.term.nodes.all fun nd => match nd with
    | .red .. | .move _ [(_,_,.affine ..)] => l != .frame
    | .co _ "add" _ | .co _ "sub" _ | .move _ (_ :: _ :: _) => r.write.isSome || l != .mean
    | .pred .. => false
    | _ => true

def jointStream (r : Request) : Bool :=
  match r.dag.nd r.dag.term.root with
  | .fold _ a b => a == b || r.write.isSome || r.laws.all (· == .diffuse)
  | _ => true

def select (r : Request) (ms : Array Mark) : Evidence :=
  if valid r then
    match site r with
    | some n =>
      let l := (ms.getD n {}).law
      if n ≥ r.dag.term.nodes.size then .none
      else if r.alternating && r.write.isNone then .spread
      else if l == .frame && r.laws.all (· == .frame) && simple r l then .dictionary
      else if (l = .mean ∧ simple r l) ∨ (l = .diffuse ∧ jointStream r) then .response l
      else .none
    | none => .none
  else .none

def analyse (r : Request) : Reply :=
  let ms := pass r
  ⟨select r ms, List.range r.laws.size, gates ms⟩

open Protocol

def query : Parser String := do
  let t ← Valued.parse
  let laws ← repeatP (do
    match ← token with
    | "frame" => pure Law.frame
    | "mean" => pure Law.mean
    | "diffuse" => pure Law.diffuse
    | "unknown" => pure Law.unknown
    | _ => throw "invalid capture law") (← nat)
  let identities ← ids
  let joint ← flag
  let alternating ← flag
  let factor ← flag
  let complete ← repeatP (do
    match ← token with
    | "_" => pure true
    | "factor" => pure factor
    | "first" | "differential" | "moving" => pure false
    | _ => throw "invalid capture resource") (← nat)
  let write ← if ← flag then do pure (some (← ids, ← ids)) else pure none
  let result := analyse ⟨t, laws.toArray, identities.toArray, joint, alternating,
    complete.length == t.term.nodes.size && complete.all id, write⟩
  let code := match result.evidence with
    | .dictionary => "frame"
    | .response .mean => "mean"
    | .response .diffuse => "diffuse"
    | .spread => "spread"
    | _ => "unknown"
  return code ++ "|" ++ ",".intercalate (result.ports.map toString) ++ "|" ++
    ",".intercalate (result.gates.map fun (i,j) => s!"{i}:{j}")

@[export te_capture_call]
def request (s : String) : String :=
  match (do
    unless (← token) == "capture.law" do throw "unknown request"
    let reply ← query
    unless (← get).isEmpty do throw "trailing data"
    return reply : Parser String).run' (tokens s) with
  | .ok r => "ok " ++ r
  | .error e => "error " ++ e

end TensorEngine.Core.CaptureLaw
