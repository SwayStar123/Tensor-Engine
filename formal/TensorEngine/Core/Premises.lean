/- Evidence for a rule application, not for a primitive name. Ports, syntactic occurrences
   and source supports come from the compiler. Missing bindings never license a discharge. -/
import TensorEngine.Core.Protocol

namespace TensorEngine.Core.Premises

def apart (xs ys : List Nat) : Bool :=
  xs.all fun x => !ys.contains x

def separated : List (List Nat) → Bool
  | [] => true
  | s :: ss => ss.all (apart s) && separated ss

/-- A scan needs disjoint supports (including the actual tensors, dense sources and
    maps) and no finite bottleneck on the key chain. Powers omit zero entries. -/
def scan (sources : List (List Nat)) (fans : List (List Rat)) : Bool :=
  separated sources && fans.all fun fan => !fan.isEmpty && fan.all (0 < ·)

/-- A gate's width-limit law may drop a shared *intermediate* widening draw
    under NORM_LIMIT. A shared final draw or fixed-width map is not such a draw. -/
def gate (params grown last others : List Nat) : Bool :=
  apart (params.filter fun p => !grown.contains p || last.contains p) others

def fresh (weight : Nat) (draws atoms : List Nat) (grown : Bool) : Bool :=
  !grown && draws.contains weight && !atoms.contains weight

/-- The pullback reads a coefficient times a value. A carried value does not
    qualify for the training alignment premise. -/
structure Edge where
  coefficient : Nat
  value : Nat
  carried : Bool

/-- A ground instance of a local adjoint. The two ordered DAGs use one symbol alphabet;
    each lists its own nodes (constructor or leaf symbol and child indices) in postorder.
    Counts carry their ordered axis occurrences, not only their growth. -/
structure Instance where
  actual : List (List Nat)
  required : List (List Nat)
  supplied : List Nat
  source : List Nat
  target : List Nat

def Instance.missing (b : Instance) : List Nat :=
  b.source.filter fun axis => !b.target.contains axis

def conforms (b : Instance) : Bool :=
  !b.required.isEmpty && b.actual == b.required && b.supplied == b.missing

/-- One occurrence in the whole rule program. An unsupported context (including
    a read outside the local pullback) is encoded as none, not omitted. -/
structure Read where
  result : Nat
  noise : Nat
  initOnly : Bool
  aligned : Bool
  count : Nat
  initCount : Nat
  alignedCount : Nat
  program : Instance

def matchesEdge (r : Read) (e : Edge) : Bool :=
  r.result == e.coefficient && r.noise == e.value && r.initOnly && r.aligned &&
  r.count == r.initCount && r.count == r.alignedCount && conforms r.program

/-- Is it safe to leave this result uncut for the given upper-bound claim?
    Unknown scope cuts every result. -/
def covered (edges : List Edge) (uses : List (Option Read)) (i : Nat) : Bool :=
  !uses.isEmpty && uses.all fun
    | none => false
    | some r => edges.any fun e => matchesEdge r e && (i != r.result || !e.carried)

structure Axis where
  label : Nat
  feature : Bool
  key : Bool
  uncorrelated : Bool
  sliced : Bool

/-- The coefficient adjoint sums the value axes absent from the coefficient.
    Batch and position are use indices; an extra key cannot use a feature proof. -/
def summed (weights : List Nat) (values : List Axis) : List Axis :=
  values.filter fun a => (a.feature || a.key) && !weights.contains a.label

def coordinates (weights : List Nat) (values : List Axis) (grown : Bool) : Bool :=
  !grown && match summed weights values with
    | [] => false
    | [a] => a.feature && !a.key && a.uncorrelated
    | axes => axes.all fun a => a.feature && !a.key && a.sliced

def discharge (edge : Edge) (uses : List (Option Read)) (weights : List Nat)
    (values : List Axis) (grown : Bool) : Bool :=
  match uses with
  | [some r] => matchesEdge r edge && !edge.carried && coordinates weights values grown
  | _ => false

/-- Enough room for the radial direction and (when centred) the constant.
    On a fixed unknown extent this is conditional on the explicit group premise. -/
def room (powers : List Rat) (entries : Nat) (centred assumed : Bool) : Bool :=
  if powers.isEmpty then assumed || (if centred then 3 else 2) ≤ entries
  else powers.all (0 < ·)

def erasure (lo hi : Rat) : Bool := 0 ≤ lo && lo ≤ hi && hi ≤ 2

def spread (powers : List Rat) (biased positive capped : Bool) : Bool :=
  powers.isEmpty && !biased && positive && capped

/-- Slot tags in the axis links of every consuming port: 1 = parameter, 2 = output. -/
def contracted (ports : List (List Nat)) : Bool :=
  ports.all fun links => links.contains 1 && !links.contains 2

/-- A covariance receipt is produced only at the actual second-moment read. -/
def consumed (value receipt : Nat) (explicit : Bool) : Bool :=
  explicit && value == receipt

open Protocol

private def edge : Parser Edge := do return ⟨← nat, ← nat, ← flag⟩
private def axis : Parser Axis := do return ⟨← nat, ← flag, ← flag, ← flag, ← flag⟩
private def instanceP : Parser Instance := do
  return ⟨← repeatP ids (← nat), ← repeatP ids (← nat), ← ids, ← ids, ← ids⟩
private def site : Parser (Option Read) := do
  if !(← flag) then return none
  return some ⟨← nat, ← nat, ← flag, ← flag, ← nat, ← nat, ← nat, ← instanceP⟩
private def powers : Parser (List Rat) := do repeatP rat (← nat)

def run : Parser String := do
  let result ← match ← token with
    | "spread" => do pure (spread (← powers) (← flag) (← flag) (← flag))
    | "contracted" => do pure (contracted (← repeatP ids (← nat)))
    | "consumed" => do pure (consumed (← nat) (← nat) (← flag))
    | "apart" => do pure (apart (← ids) (← ids))
    | "scan" => do pure (scan (← boundedList ids) (← boundedList powers))
    | "gate" => do pure (gate (← ids) (← ids) (← ids) (← ids))
    | "fresh" => do pure (fresh (← nat) (← ids) (← ids) (← flag))
    | "conforms" => do pure (conforms (← instanceP))
    | "covered" => do pure (covered (← boundedList edge) (← repeatP site (← nat)) (← nat))
    | "discharge" => do
      pure (discharge (← edge) (← repeatP site (← nat)) (← ids) (← repeatP axis (← nat)) (← flag))
    | "room" => do pure (room (← powers) (← nat) (← flag) (← flag))
    | "erasure" => do pure (erasure (← rat) (← rat))
    | t => throw s!"unknown premise {t}"
  if !(← get).isEmpty then throw "trailing input"
  return toString result

end TensorEngine.Core.Premises
