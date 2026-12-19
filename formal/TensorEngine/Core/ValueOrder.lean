/- One finite execution of a Defn (Fold is its step, not an iteration).
   Query a slice: all activation slots together, or a single port including its aliases. -/
import TensorEngine.Core.Protocol
import TensorEngine.Core.ScalarJet

namespace TensorEngine.Core.ValueOrder
open Protocol

structure Port where
  now : Bool
  later : Bool
  moved : Bool
  active : Bool
  hidden : String

/-- Labels are interned. le i j is specifically coordinate i ≤ coordinate j, not table lookup. -/
inductive Node where
  | source (i : Nat)
  | literal (q : Rat)
  | leaf (moving : Bool)
  | size
  | le (i j : Nat)
  | linear (i : Nat) (fill : Rat)
  | sum (i j : Nat)
  | mul (i j : Nat)
  | select (c i j : Nat)
  | prod (axis i : Nat)
  | unary (i : Nat)
  | div (i j : Nat)
  | pow (i j : Nat)
  | unknown
  deriving Inhabited

inductive Degree where
  | fixed | first | other
  deriving DecidableEq, Inhabited

def Degree.plus : Degree → Degree → Degree
  | .other, _ | _, .other => .other
  | .fixed, .fixed => .fixed
  | _, _ => .first

def Degree.times : Degree → Degree → Degree
  | .fixed, b => b
  | a, .fixed => a
  | _, _ => .other

structure Fact where
  jet : Scalar.Jet
  degree : Degree
  positive : Bool := false
  /-- At coordinate zero of this label the condition is true, or the selected value is zero now. -/
  visible : Option Nat := none
  vanishes : Option Nat := none
  deriving Inhabited

def constant (zero := false) (moving := false) : Fact :=
  ⟨⟨zero, zero, !moving, []⟩, .fixed, false, none, none⟩

def add (x y : Fact) : Fact :=
  { jet := x.jet.join y.jet, degree := x.degree.plus y.degree }

def transfer (ports : Array Port) (st : Array (Option Fact)) (n : Node) : Option Fact := do
  let get := fun (i : Nat) => st[i]?.join
  match n with
  | .source i =>
    let p ← ports[i]?
    guard (p.hidden == "_" || p.hidden == "zero")
    return { jet := ⟨p.now,p.later,!p.moved,[]⟩, degree := if p.active then .first else .fixed }
  | .literal q => return { constant (q == 0) with positive := decide (0 < q) }
  | .leaf m => return constant false m
  | .size => return { constant false with positive := true }
  | .le i _ => return { constant false with visible := some i }
  | .linear i q =>
    let a ← get i
    return { jet := a.jet.map (q == 0), degree := a.degree }
  | .sum i j => return add (← get i) (← get j)
  | .mul i j =>
    let a ← get i
    let b ← get j
    return { jet := a.jet.bilinear b.jet, degree := a.degree.times b.degree }
  | .select c i j =>
    let cond ← get c
    guard (cond.degree == .fixed && cond.jet.same)
    let a ← get i
    return { add a (← get j) with vanishes := if a.jet.now then cond.visible else none }
  | .prod axis i =>
    let a ← get i
    return { jet := { now := a.vanishes == some axis, same := a.jet.same }, degree := .other }
  | .unary i =>
    let a ← get i
    guard (a.degree == .fixed && a.jet.same)
    return constant false
  | .div i j | .pow j i =>
    let a ← get i
    let b ← get j
    guard (a.degree == .fixed && a.jet.same && b.positive)
    return constant false
  | .unknown => none

def sweep (ports : Array Port) (ns : List Node) :=
  ns.foldl (fun st n => st.push (transfer ports st n)) #[]

def read (ports : Array Port) (ns : List Node) : Option Fact :=
  (sweep ports ns).back?.join

def report : Option Fact → String
  | none => "_"
  | some a =>
    let order := match a.degree with
      | .fixed => "inf"
      | .first => "1"
      | .other => "?"
    s!"{a.jet.now.toNat} {a.jet.same.toNat} {order}"

/-- The wire retains auxiliary edges even when an instruction is refused. -/
def instruction : Parser Node := do
  let tag ← token
  let data ← ids
  let q ← if tag == "literal" || tag == "window" then rat else pure 0
  let args ← ids
  match tag, data, args with
  | "input", [k,0], [] | "param", [k], [] => return .source k
  | "literal", _, _ => return .literal q
  | "size", [n], [] => return if n == 0 then .unknown else .size
  | "table", [1], _ => return .leaf false
  | "le", [i,j], [] => return .le i j
  | "fixed", _, _ => return .leaf false
  | "buffer", [m], [] => return .leaf (m != 0)
  | "window", _, [i] => return .linear i q
  | "move", _, [i] | "stop", _, [i] | "fold", _, [i,_] | "co:neg", _, [i]
  | "co:identity", _, [i] | "red:sum", _, [i] => return .linear i 0
  | "red:mean", ds, [i] => return if ds.all (· != 0) then .linear i 0 else .unknown
  | "co:add", _, [i,j] | "cat", _, [i,j] => return .sum i j
  | "co:sub", _, [i,j] => return if i == j then .unknown else .sum i j
  | "co:mul", _, [i,j] | "ein", _, [i,j] => return .mul i j
  | "co:where", _, [c,i,j] => return .select c i j
  | "red:prod", [axis,1,n], [i] => return if n == 0 then .unknown else .prod axis i
  | "co:sin", _, [i] | "co:cos", _, [i] => return .unary i
  | "co:div", _, [i,j] => return .div i j
  | "co:pow", _, [i,j] => return .pow i j
  | _, _, _ => return .unknown

def run : Parser String := do
  let ports ← repeatP (Port.mk <$> flag <*> flag <*> flag <*> flag <*> token) (← nat)
  let nodes ← repeatP instruction (← nat)
  return report (read ports.toArray nodes)

def query (request : String) : String :=
  match run.run (tokens request).tail with
  | .ok (answer, []) => "ok " ++ answer
  | .ok _ => "error trailing tokens"
  | .error msg => "error " ++ msg

end TensorEngine.Core.ValueOrder
