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

/-- The syntax of a shape count. A binding is the axis occurrences at a port,
    dimension attribute or position witness. Operands refer to preceding instructions. -/
inductive CountOp where
  | leaf (binding : Nat)
  | product (args : List Nat)
  | quotient (whole part : Nat)

structure Count where
  bindings : Array (List Nat)
  code : List CountOp

def CountOp.eval (bindings values : Array (List Nat)) : CountOp → Option (List Nat)
  | .leaf i => bindings[i]?
  | .product refs => do
    let items ← refs.mapM (fun i => values[i]?)
    return items.flatten
  | .quotient i j => do
    let whole ← values[i]?
    let part ← values[j]?
    let rest := whole.filter fun a => !part.contains a
    guard (whole.mergeSort == (part ++ rest).mergeSort)
    return rest

/-- Only disjoint products and exact quotients denote sets of axes. Memoizing
    each instruction avoids expanding shared subexpressions, including empty products. -/
def Count.run (bindings : Array (List Nat)) : List CountOp → Array (List Nat) → Option (List Nat)
  | [], values => values.back?.map (·.mergeSort)
  | op :: ops, values => do
    let axes ← op.eval bindings values
    guard (decide axes.Nodup)
    run bindings ops (values.push axes)

def Count.denote (q : Count) := Count.run q.bindings q.code #[]

/-- Instruction symbols and declaration identities share an alphabet between
    the emitted and required DAGs. Scope and application edges remain typed. -/
inductive Instruction where
  | count
  | input (port : Nat)
  | call (law : Nat) (present : Bool) (names args : List Nat)
  | scope (initial : Bool) (premises : List Nat) (body over : Nat)
  | maximum (body : Nat)
  | branch (test : Nat) (choice : Option Bool) (yes no : Nat)
  | add (first : Nat) (rest : List Nat)
  | other (header children : List Nat)
  deriving DecidableEq

def Instruction.before (i : Nat) : Instruction → Bool
  | .call _ _ names args => names.length == args.length && args.all (· < i)
  | .scope _ _ body over => body < i && over < i
  | .maximum body => body < i
  | .branch test _ yes no => test < i && yes < i && no < i
  | .add first rest => first < i && rest.all (· < i)
  | .other head children => !head.isEmpty && children.all (· < i)
  | _ => true

abbrev Program := Array Instruction

def wellFormed (p : Program) : Prop :=
  (∀ i : Fin p.size, Instruction.before i p[i]) ∧
  ∃ i : Fin p.size, (match p[i] with | .call .. => true | _ => false) = true

instance (p : Program) : Decidable (wellFormed p) := by unfold wellFormed; infer_instance

structure Instance where
  actual : Program
  required : Program

def conforms (b : Instance) : Bool :=
  decide (wellFormed b.actual ∧ b.actual = b.required)

/-- A mandatory reading follows a resolved guard or survives both arms of
    a dynamic one. Every summand is evaluated, so any mandatory child suffices. -/
def mandatory (law : Nat) (seen : Array Bool) : Option Instruction → Bool
  | some (.call c false _ _) => c == law
  | some (.branch _ (some b) yes no) => seen[if b then yes else no]? == some true
  | some (.branch _ none yes no) => seen[yes]? == some true && seen[no]? == some true
  | some (.add x xs) => (x :: xs).any fun j => seen[j]? == some true
  | _ => false

def marks (p : Program) (law : Nat) : Nat → Array Bool
  | 0 => #[]
  | n+1 =>
    let seen := marks p law n
    seen.push (mandatory law seen p[n]?)

def active (b : Instance) (law : Nat) : Bool :=
  conforms b && (marks b.actual law b.actual.size)[b.actual.size - 1]? == some true

/-- The whole guard context. The count variable has a single typed binding
    shared by every use, including both guards and the common component. -/
structure Read where
  result : Nat
  noise : Nat
  program : Instance
  count : Count
  source : List Nat
  target : List Nat
  law : Nat
  uncorrelated : Nat
  alignment : Nat

def Read.scoped (r : Read) : Nat → Nat → Bool → Bool → Bool
  | 0, _, _, _ => false
  | n+1, i, init, aligned =>
    let p := r.program.actual
    match p[i]? with
    | some (.maximum child) => r.scoped n child init aligned
    | some (.scope initial premises body over) =>
      decide (p[over]? = some .count) &&
      r.scoped n body (init || (initial && premises.contains r.uncorrelated))
        (aligned || (!initial && premises.contains r.alignment))
    | some (.call law false _ args) =>
      init && aligned && law == r.law &&
      args.any (fun j => decide (p[j]? = some .count)) &&
      args.any (fun j => decide (p[j]? = some (.input r.noise)))
    | _ => false

def matchesEdge (r : Read) (e : Edge) : Bool :=
  r.result == e.coefficient && r.noise == e.value && conforms r.program &&
  r.scoped r.program.actual.size (r.program.actual.size - 1) false false &&
  r.count.denote == some ((r.source.filter fun axis => !r.target.contains axis).mergeSort)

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
  | [some r] => matchesEdge r edge && !edge.carried &&
    r.source == values.map Axis.label && r.target == weights && coordinates weights values grown
  | _ => false

/-- Enough room for the radial direction and (when centred) the constant.
    On a fixed unknown extent this is conditional on the explicit group premise. -/
def room (powers : List Rat) (entries : Nat) (centred assumed : Bool) : Bool :=
  if powers.isEmpty then assumed || (if centred then 3 else 2) ≤ entries
  else powers.all (0 < ·)

def erasure (lo hi : Rat) : Bool := 0 ≤ lo && lo ≤ hi && hi ≤ 2

/-- At the ceiling of a nonnegative port, a full selection has no random weights. -/
def saturated (rms cap : Rat) (k n : Nat) : Bool :=
  0 < cap && rms == cap && 0 < k && k == n

/-- Finite selected-mass guard. Bounds refer to the current execution precision. -/
def massGuard (positive : Bool) (k : Nat) (rms cap eps tiny exactLimit largest : Rat) : Bool :=
  0 < k && 0 < tiny && 0 ≤ eps && (positive || tiny ≤ eps) && rms ≤ cap &&
    k * cap ≤ exactLimit && k * cap + eps ≤ largest

/-- Occurrence labels, not dimension sizes, identify the free member axis of the fresh draw. -/
def privateWrite (member : Nat) (output stored : List Nat) (draw : Nat) (flips : List Nat) : Bool :=
  output == [member] && stored.contains member && flips == [draw]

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
private def instruction : Parser Instruction := do
  match ← token with
  | "count" => return .count
  | "input" => return .input (← nat)
  | "call" => return .call (← nat) (← flag) (← ids) (← ids)
  | "scope" => return .scope (← flag) (← ids) (← nat) (← nat)
  | "max" => return .maximum (← nat)
  | "branch" =>
    let test ← nat
    let choice ← if ← flag then do pure (some (← flag)) else pure none
    return .branch test choice (← nat) (← nat)
  | "add" => return .add (← nat) (← ids)
  | "other" => return .other (← ids) (← ids)
  | t => throw s!"unknown adjoint instruction {t}"
private def instanceP : Parser Instance := do
  return ⟨(← repeatP instruction (← nat)).toArray, (← repeatP instruction (← nat)).toArray⟩
private def countOp : Parser CountOp := do
  match ← token with
  | "leaf" => return .leaf (← nat)
  | "product" => return .product (← ids)
  | "quotient" => return .quotient (← nat) (← nat)
  | t => throw s!"unknown count operation {t}"
private def quantity : Parser Count := do
  return ⟨(← repeatP ids (← nat)).toArray, ← repeatP countOp (← nat)⟩
private def site : Parser (Option Read) := do
  if !(← flag) then return none
  return some ⟨← nat, ← nat, ← instanceP, ← quantity, ← ids, ← ids, ← nat, ← nat, ← nat⟩
private def powers : Parser (List Rat) := do repeatP rat (← nat)

def run : Parser String := do
  let result ← match ← token with
    | "saturated" => do pure (saturated (← rat) (← rat) (← nat) (← nat))
    | "massGuard" => do
      pure (massGuard (← flag) (← nat) (← rat) (← rat) (← rat) (← rat) (← rat) (← rat))
    | "privateWrite" => do pure (privateWrite (← nat) (← ids) (← ids) (← nat) (← ids))
    | "spread" => do pure (spread (← powers) (← flag) (← flag) (← flag))
    | "contracted" => do pure (contracted (← repeatP ids (← nat)))
    | "consumed" => do pure (consumed (← nat) (← nat) (← flag))
    | "apart" => do pure (apart (← ids) (← ids))
    | "scan" => do pure (scan (← boundedList ids) (← boundedList powers))
    | "gate" => do pure (gate (← ids) (← ids) (← ids) (← ids))
    | "fresh" => do pure (fresh (← nat) (← ids) (← ids) (← flag))
    | "quantity" => do pure ((← quantity).denote == some (← ids).mergeSort)
    | "active" => do pure (active (← instanceP) (← nat))
    | "covered" => do pure (covered (← boundedList edge) (← repeatP site (← nat)) (← nat))
    | "discharge" => do
      pure (discharge (← edge) (← repeatP site (← nat)) (← ids) (← repeatP axis (← nat)) (← flag))
    | "room" => do pure (room (← powers) (← nat) (← flag) (← flag))
    | "erasure" => do pure (erasure (← rat) (← rat))
    | t => throw s!"unknown premise {t}"
  if !(← get).isEmpty then throw "trailing input"
  return toString result

end TensorEngine.Core.Premises
