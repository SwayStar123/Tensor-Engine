/- Max-norm certificates. One line per valued instruction, operands by index. The max over
   slots of the feature max is independent of every grouping/packing of the entries.
   For positive maps keep a multiplicative two-point bound until dividing by a sum
   containing that entry. No assumed convergence of a finite normalisation schedule. -/
import TensorEngine.Core.TermEvalApi

namespace TensorEngine.Core.NormBounds
open Term Protocol

/-- A line's radius and per-port linear majorant. In log mode only the latter is used. -/
inductive Line where
  | source (port scale : Nat)
  | constant (r : Rat)
  | factor
  | copy (a : Nat)
  | plus (a b : Nat)
  | times (a b count : Nat)
  | scale (a count : Nat)
  | unit (a b : Nat)
  | join (args : List Nat)
  deriving Inhabited, Repr

inductive Mode where
  | unknown | absolute | relative | mass (numerator : Nat) | probability | nonneg
  deriving Inhabited, DecidableEq, Repr

structure Cell where
  mode : Mode
  line : Line
  deriving Inhabited, Repr

def bad : Cell := ⟨.unknown, .constant 0⟩

def Mode.abs (m : Mode) : Bool := decide (m = .absolute ∨ m = .probability ∨ m = .nonneg)
def Mode.rel (m : Mode) : Bool := decide (m = .relative ∨ m = .probability)

inductive Extra where
  | plain
  | blocked
  | scalar (q : Rat)
  | select (k : Nat) (finite : Bool)
  deriving Inhabited, Repr

structure Data where
  ports : Nat
  weight : Nat -- full storage count for an unsliced operator ball, 0 if not available
  sizes : Array Nat -- 0: no executed extent witness
  extra : Array Extra
  deriving Inhabited

def Data.size (d : Data) (i : Nat) := d.sizes.getD i 0
def Data.info (d : Data) (n : Nat) := d.extra.getD n .blocked
def Data.count (d : Data) (ls : List Nat) := Valued.count d.size ls

def add (m : Nat → Mode) (a b : Nat) : Cell :=
  if m b = .nonneg ∧ m a ≠ .unknown then
    match m a with
    | .mass i => ⟨.mass i, .plus a b⟩
    | .relative | .probability => ⟨.relative, .plus a b⟩
    | _ => ⟨.absolute, .plus a b⟩
  else if (m a).abs && (m b).abs then ⟨.absolute, .plus a b⟩ else bad

def co (m : Nat → Mode) : Option Fn → List Nat → Cell
  | some .add, [a,b] => add m a b
  | some .sub, [a,b] | some .max, [a,b] =>
    if (m a).abs && (m b).abs then ⟨.absolute, .plus a b⟩ else bad
  | some .mul, [a,b] =>
    if (m a).abs && (m b).abs then ⟨.absolute, .times a b 1⟩ else bad
  | some .exp, [a] => if (m a).abs then ⟨.relative, .copy a⟩ else bad
  | some .div, [a,b] =>
    if (m a).rel ∧ m b = .mass a then ⟨.probability, .unit a b⟩ else bad
  | _, _ => bad

def reduce (d : Data) (m : Nat → Mode) (ls : List Nat) (a : Nat) : Val → Cell
  | .how .sum =>
    if (m a).rel then ⟨.mass a, .copy a⟩
    else if (m a).abs && d.count ls > 0 then ⟨.absolute, .scale a (d.count ls)⟩ else bad
  | .how .mean | .how .max => if (m a).abs then ⟨.absolute, .copy a⟩ else bad
  | _ => bad

def moveOK (v : Val) (e : Movement) : Bool := match e.2.2 with
  | .part .. => true
  | .affine .. => match v with | .flip _ => true | _ => false
  | act => act.ok v e.2.1

def leaf (d : Data) (x : Extra) : Val → Cell
  | .param => if d.weight > 0 then ⟨.absolute, .source d.ports d.weight⟩ else bad
  | .factor => ⟨.absolute, .factor⟩
  | .lit q => ⟨.absolute, .constant q⟩
  | .buffer => match x with
    | .scalar q => if 0 ≤ q then ⟨.nonneg, .constant q⟩ else ⟨.absolute, .constant q⟩
    | _ => bad
  | _ => bad

def select (d : Data) (l : Nat) : Extra → Cell
  | .select k false => if k = d.size l ∧ k > 0 then ⟨.absolute, .constant 1⟩ else bad
  | _ => bad

def rule (t : Valued) (d : Data) (m : Nat → Mode) (n : Nat) : Cell :=
  match t.nd n with
  | .input i _ => if i < d.ports then ⟨.absolute, .source i 1⟩ else bad
  | .leaf _ => leaf d (d.info n) (t.val n)
  | .stop _ a | .fold _ a _ => ⟨m a, .copy a⟩
  | .move _ es =>
    if es.all (fun e => moveOK (t.val n) e && (m e.1).abs) then
      ⟨.absolute, .join (es.map Prod.fst)⟩ else bad
  | .co _ f args => co m (Fn.ofName f) args
  | .ein ls [a,b] =>
    let k := d.count (t.summed ls [a,b])
    if (m a).abs && (m b).abs && k > 0 then ⟨.absolute, .times a b k⟩ else bad
  | .red _ over a _ => reduce d m over a (t.val n)
  | .sel _ l _ => select d l (d.info n)
  | _ => bad

def step (t : Valued) (d : Data) (prev : Nat → Cell) (n : Nat) : Cell :=
  match d.info n with
  | .blocked => bad
  | _ => rule t d (fun a => if a < n then (prev a).mode else .unknown) n

def program (t : Valued) (d : Data) :=
  (List.range t.term.nodes.size).foldl
    (fun p n => p.push (step t d (p.getD · bad) n)) (#[] : Array Cell)

def Line.valid (n ports : Nat) : Line → Bool
  | .source i _ => i ≤ ports
  | .plus a b | .times a b _ | .unit a b => a < n && b < n
  | .copy a | .scale a _ => a < n
  | .join as => as.all (· < n)
  | _ => true

def checked (p : Array Cell) (d : Data) : Bool :=
  (List.range p.size).all fun n =>
    let z := p.getD n bad
    decide (z.mode ≠ .unknown) && z.line.valid n d.ports

def read (t : Valued) (d : Data) : Option (Array Cell) :=
  let p := program t d
  if t.term.root + 1 = t.term.nodes.size ∧ (p.getD t.term.root bad).mode.abs ∧ checked p d then some p else none

def Line.text : Line → String
  | .constant q => s!"c {q.num} {q.den}"
  | .factor => "f"
  | .source i k => s!"i {i} {k}"
  | .copy a => s!"= {a}"
  | .plus a b => s!"+ {a} {b}"
  | .times a b k => s!"* {a} {b} {k}"
  | .scale a k => s!"s {a} {k}"
  | .unit a b => s!"u {a} {b}"
  | .join args => "j " ++ " ".intercalate (args.map toString)

def extra : Parser Extra := do
  match ← token with
  | "_" => pure .plain
  | "first" | "differential" | "moving" | "attribute" => pure .blocked
  | "c" => .scalar <$> rat
  | "k" => return .select (← nat) (← flag)
  | _ => throw "unknown norm observation"

def answer : Parser String := do
  let (t, xs, _) ← Valued.parseDims
  let kind ← token
  let sliced ← flag
  let cropped ← flag
  let stored ← nat
  let masked ← repeatP flag xs.length
  let weight := if !sliced && !cropped && ["spectral","columns","rows","sign"].contains kind then stored else 0
  let d : Data := ⟨xs.length, weight, (← ids).toArray, (← repeatP extra t.term.nodes.size).toArray⟩
  unless (← get).isEmpty do throw "trailing norm observations"
  if masked.contains true then return "?"
  match read t d with
  | none => pure "?"
  | some p => pure (";".intercalate (p.toList.map (·.line.text)))

/-- Standalone first-pass adapter until this parser joins Queries. -/
@[export te_norm_bounds]
def request (wire : String) : String :=
  match answer.run' (tokens wire).tail with
  | .ok s => "ok " ++ s
  | .error e => "error " ++ e

end TensorEngine.Core.NormBounds
