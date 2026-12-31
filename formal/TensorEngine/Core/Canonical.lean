/- Common arithmetic of valued terms. Labels have common wire numbers; supplied leaves are indexed by
   node, not by shape. Hashes order operands only: acceptance compares the complete shared forms. -/
import TensorEngine.Core.TermEvalApi

namespace TensorEngine.Core.Term.Canonical

inductive Op where
  | plus | times | lo | hi
  deriving DecidableEq, Hashable

inductive Unary where
  | root | inv | reduce (how : How) (over : List Nat)
  deriving DecidableEq

inductive Form where
  | input (i : Nat) (ls : List Nat)
  | param (n : Nat) (ls : List Nat)
  | lit (q : Rat)
  | unary (u : Unary) (a : Form) (key : UInt64)
  | binary (op : Op) (a b : Form) (key : UInt64)
  deriving DecidableEq

def key : Form → UInt64
  | .input i ls => hash (0, i, ls)
  | .param n ls => hash (1, n, ls)
  | .lit q => hash (2, q.num, q.den)
  | .unary _ _ k | .binary _ _ _ k => k

def unary (u : Unary) (a : Form) : Form :=
  let tag := match u with
    | .root => 3
    | .inv => 4
    | .reduce h ls => hash (5, h == .mean, ls)
  .unary u a (mixHash tag (key a))

def ordered (op : Op) (a b : Form) : Form :=
  .binary op a b (hash (op, key a, key b))

def comm (op : Op) (a b : Form) : Form :=
  if key a < key b then ordered op a b else ordered op b a

def inverse : Form → Form
  | .lit q => .lit (1 / q)
  | a => unary .inv a

def scale (a : Form) (q : Rat) : Form :=
  if q = 1 then a else match a with
    | .lit p => .lit (p * q)
    | .binary .times x (.lit p) _ => if p * q = 1 then x else ordered .times x (.lit (p * q))
    | _ => ordered .times a (.lit q)

def times : Form → Form → Form
  | .lit q, b => scale b q
  | a, .lit q => scale a q
  | a, b => comm .times a b

def one (a : Form) : Fn → Option Form
  | .sqrt => some (unary .root a)
  | .rsqrt => some (inverse (unary .root a))
  | .sq => some (times a a)
  | .neg => some (scale a (-1))
  | _ => none

def two (a b : Form) : Fn → Option Form
  | .add => some (comm .plus a b)
  | .sub => some (comm .plus a (scale b (-1)))
  | .mul => some (times a b)
  | .div => some (times a (inverse b))
  | .max => some (comm .hi a b)
  | .min => some (comm .lo a b)
  | _ => none

def step (t : Valued) (f : Nat → Option Form) (n : Nat) : Option Form :=
  match t.nd n with
  | .input i ls => some (.input i ls)
  | .leaf ls => match t.val n with
    | .lit q => some (.lit q)
    | .param => some (.param n ls)
    | _ => none
  | .co _ name [a] => do one (← f a) (← Fn.ofName name)
  | .co _ name [a,b] => do two (← f a) (← f b) (← Fn.ofName name)
  -- a broadcast: a pure copy reads its operand at its own coordinate
  | .move _ [(a, [], .copy)] => f a
  | .ein ls [a,b] => do
    return unary (.reduce .sum (t.summed ls [a,b])) (times (← f a) (← f b))
  | .red _ over a _ => match t.val n with
    | .how h => (unary (.reduce h over)) <$> f a
    | _ => none
  | _ => none

def canonical (t : Valued) (n : Nat) : Option Form :=
  ((List.range t.term.nodes.size).foldl (fun vs i => vs.push (step t (vs.getD · none) i)) #[]).getD n none

/-- Short-circuit at every shared child, including when a later sibling will differ. -/
def same (a b : Form) : Decidable (a = b) :=
  withPtrEqDecEq a b fun _ => by
    cases a <;> cases b <;> try (apply isFalse; intro h; cases h; done)
    case unary.unary u x k v y j =>
      letI := same x y
      simp only [Form.unary.injEq]
      infer_instance
    case binary.binary op x y k p r s j =>
      letI := same x r
      letI := same y s
      simp only [Form.binary.injEq]
      infer_instance
    all_goals infer_instance

def compareForms (x y : Option Form) : Bool :=
  match ShareCommon.shareCommon' (x, y) with
  | (some a, some b) => @decide (a = b) (same a b)
  | _ => false

def paramLeaf (t : Valued) (n : Nat) : Bool :=
  match t.nd n, t.val n with
  | .leaf _, .param => true
  | _, _ => false

/-- Leaves are supplied by node: a parameter leaf only at node 0 is the one weight both wires read. -/
def onlyParamAtZero (t : Valued) : Bool :=
  (List.range t.term.nodes.size).all fun n => n == 0 || !paramLeaf t n

def equivalent (a b : Valued) : Bool :=
  onlyParamAtZero a && onlyParamAtZero b && a.labelsOf a.term.root == b.labelsOf b.term.root &&
    compareForms (canonical a a.term.root) (canonical b b.term.root)

def query : Protocol.Parser String := do
  let a ← Valued.parse
  let b ← Valued.parse
  return if a.evaluable && b.evaluable && equivalent a b then "1" else "_"

end TensorEngine.Core.Term.Canonical
