/- Occurrences, not names: a reverse site is an ordered send (including sends to intermediate
   nodes). Its box counts all summands, not the nonzero ones or independent examples. -/
import TensorEngine.Core.TermEval

namespace TensorEngine.Core.GainSites
open Term

inductive Primal where
  | product (over args : List Nat)
  | reduce (over : List Nat) (a : Nat) (mean : Bool)

inductive Pull where
  | product (others : List Nat)
  | deriv (fn : Fn) (k : Nat) (args : List Nat)
  | scatter (axes : List Nat) (act : Action)
  | winners
  | broadcast (divisor : List Nat)

structure Edge where
  target : Nat
  over : List Nat
  pull : Pull

structure Row where
  forward : Option Primal := none
  sends : List Edge := []

def row (t : Valued) (n : Nat) : Row :=
  match t.nd n with
  | .ein ls args =>
    let over := t.summed ls args
    { forward := some (.product over args)
      sends := (leaveOut args).map fun (a, os) =>
        ⟨a, (ls ++ over).filter (! (t.labelsOf a).contains ·), .product os⟩ }
  | .co ls fn args => match Fn.ofName fn with
    | some f => { sends := args.zipIdx.map fun (a, k) =>
        ⟨a, ls.filter (! (t.labelsOf a).contains ·), .deriv f k args⟩ }
    | none => {}
  | .red _ over a _ => match t.val n with
    | .how .sum => ⟨some (.reduce over a false), [⟨a, [], .broadcast []⟩]⟩
    | .how .mean => ⟨some (.reduce over a true), [⟨a, [], .broadcast over⟩]⟩
    | .how .max => { sends := [⟨a, over, .winners⟩] }
    | _ => {}
  | .move ls [(a, axes, act)] => { sends := [⟨a, t.moved ls a axes act, .scatter axes act⟩] }
  | _ => {}

def trace (t : Valued) := (Array.range t.term.nodes.size).map (row t)

/-- Linear guard; distinct input nodes and actual extents are codec obligations.
    Do not expand an unbounded-arity product into quadratically many leave-outs. -/
def admitted (t : Valued) : Bool :=
  t.term.root + 1 == t.term.nodes.size && t.vals.size == t.term.nodes.size &&
  (List.range t.term.nodes.size).all fun n =>
    t.nodeOk n && (t.nd n).refs.all (· < n) && (t.labelsOf n).Nodup &&
    match t.nd n with | .ein _ args => args.length ≤ 4 | _ => true

/-- K active terms, each coherent with R (itself included), otherwise orthogonal.
    The squared RMS gain is K R. No inference of R from K. -/
structure Law where
  active : Nat
  repeats : Nat

def gainSq (l : Law) : Nat := l.active * l.repeats

def gainPower (k r : Rat) : Rat := (k + r) / 2

/-- One source, one scaling ray. A zero coefficient at a reported power means little-o,
    not absence. The same algebra at power zero transports exact signed coefficients. -/
structure Lead where
  power : Rat
  coeff : Rat
  deriving Repr

def plus (x y : Lead) : Lead :=
  if x.power < y.power then y else if y.power < x.power then x else
    ⟨x.power, x.coeff + y.coeff⟩

def times (x y : Lead) : Lead := ⟨x.power + y.power, x.coeff * y.coeff⟩

structure Source where
  inputs : Array Lead
  factor : Lead

def scalar (t : Valued) (a : Nat) : Bool :=
  match t.nd a, t.val a with
  | .leaf [], .factor => true
  | _, _ => false

def transfer (t : Valued) (s : Source) (get : Nat → Option Lead) (n : Nat) : Option Lead :=
  match t.nd n with
  | .input i _ => s.inputs[i]?
  | .stop _ a | .co _ "identity" [a] => get a
  | .co _ "add" [a,b] => return plus (← get a) (← get b)
  | .co _ "neg" [a] => times ⟨0, -1⟩ <$> get a
  | .co _ "sub" [a,b] => return plus (← get a) (times ⟨0, -1⟩ (← get b))
  | .co _ "mul" [a,b] =>
    if scalar t a then times s.factor <$> get b
    else if scalar t b then times s.factor <$> get a
    else none
  | _ => none

def own (t : Valued) (s : Source) : Option Lead :=
  let step := fun (vs : Array (Option Lead)) n => vs.push (transfer t s (vs.getD · none) n)
  ((List.range t.term.nodes.size).foldl step #[]).getD t.term.root none


/-- A varying input against a held one. Select the varying port explicitly;
    no assertion that the other operand is held, even for different ports. -/
structure Mix where
  held : Nat
  over : List Nat

def mix (t : Valued) (port : Nat) : Option Mix :=
  match t.nd t.term.root with
  | .co _ "mul" [p,k] =>
    if scalar t k then
      match t.nd p with
      | .ein ls [a,b] =>
        match t.nd a, t.nd b with
        | .input i _, .input j _ =>
          if i = j then none
          else if port = j then some ⟨i, t.summed ls [a,b]⟩
          else if port = i then some ⟨j, t.summed ls [a,b]⟩
          else none
        | _, _ => none
      | _ => none
    else none
  | _ => none

/-- Each row gives the peer count (including self) at each active member
    of this parameter use. Training evidence only, even when solving at init. -/
def independent (trained : Bool) (rows : List (List Nat)) : Option Nat :=
  let k := (rows.headD []).length
  if trained && 0 < k && rows.all (fun xs => xs.length == k && xs.all (· == 1)) then some k
  else none

/-- Local arithmetic inside a root loop. Its slots are supplied by the
    iteration, not by TermEval's placeholder. A memory is not a trip count. -/
structure Loop where
  state : Nat
  step : Nat
  read : Option Nat
  carry : Nat
  write : Nat

def header (t : Valued) : Option (Nat × Nat × Option Nat) :=
  match t.nd t.term.root with
  | .fold _ step state => some (state, step, none)
  | .recur _ _ state _ step out => some (state, step, some out)
  | _ => none

def bodyOk (t : Valued) (n : Nat) : Bool :=
  match t.nd n with
  | .slot _ => true
  | _ => t.nodeOk n && (t.nd n).refs.all (· < n) &&
    match t.nd n with | .ein _ args => args.length ≤ 4 | _ => true

def loop (t : Valued) : Option Loop :=
  match header t with
  | none => none
  | some (s, n, out) =>
    if t.term.root + 1 == t.term.nodes.size && t.vals.size == t.term.nodes.size &&
        (List.range t.term.root).all (bodyOk t) && n < t.term.root && s < t.term.root then
      match t.nd n with
      | .co _ "add" [a,b] => some ⟨s,n,out,a,b⟩
      | _ => none
    else none

end TensorEngine.Core.GainSites
