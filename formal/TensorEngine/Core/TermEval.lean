/- A term's value (`Term.eval`) and its reverse-mode derivative (`Term.vjp`), mirroring `tensor_engine/defn/run.py` and
   torch autograd. Generic over the scalar type (Lean core only, as `Ops`), so the `primcheck_term` exe evaluates it on
   Float and `Proofs/Core/TermEval.lean` proves it over ℝ: `vjp` is the derivative of `eval`, each `stop` held
   (torch's `detach`), wherever every `co` node is differentiable.

   A tensor is a function of a full coordinate assignment (`Coord`: a coordinate per label); a node's value reads only
   its own labels' coordinates. The structure (`Term`) carries no values, so `Valued` adds per node what its value
   needs: a leaf's source and a reduction's kind. The environment supplies the label extents, the op's inputs, its
   leaves (parameter, factor, buffer) and its draws; a literal leaf is the term's own constant.

   Covered: `input`, `leaf`, `draw`, `stop`, `ein`, `co` with the `Fn` catalogue (add, sub, mul, div, neg, sq, sqrt,
   rsqrt, exp, max, min, identity, relu, tanh, sigmoid, silu), `red` (sum, mean). Every other node, and a `co` of an
   unknown fn, evaluates to 0 and `evaluable` refuses it. Out of scope for now: run.py's log, abs, pow, reciprocal,
   where, clamp, sqrt0, equal, sin, cos, share, slope, winner, gelu and torch_ops.act's other names, and red
   max/prod. Division is the scalar type's: over ℝ x / 0 = 0, on Float NaN (a mean over zero rows). -/
import TensorEngine.Core.Term
import TensorEngine.Ops.Elementwise

namespace TensorEngine.Core.Term

open TensorEngine.Ops

/-- A reduction's kind. -/
inductive How where
  | sum | mean
  deriving Repr, Inhabited, BEq, DecidableEq

/-- What a node's value needs beyond its structure (`none`: nothing). -/
inductive Val where
  | none
  | param | factor | buffer         -- leaves the environment supplies
  | lit (q : Rat)                    -- a constant leaf
  | how (h : How)                    -- a reduction
  deriving Repr, Inhabited, BEq

structure Valued where
  term : Term
  vals : Array Val
  deriving Repr, Inhabited

/-- The scalar functions a `co` node applies (`Fn.ofName` reads the term's name). -/
inductive Fn where
  | add | sub | mul | div | neg | sq | sqrt | rsqrt | exp | max | min | identity
  | relu | tanh | sigmoid | silu
  deriving Repr, Inhabited, BEq, DecidableEq

def Fn.ofName : String → Option Fn
  | "add" => some .add | "sub" => some .sub | "mul" => some .mul | "div" => some .div | "neg" => some .neg
  | "sq" => some .sq | "sqrt" => some .sqrt | "rsqrt" => some .rsqrt | "exp" => some .exp
  | "max" => some .max | "min" => some .min | "identity" => some .identity
  | "relu" => some .relu | "tanh" => some .tanh | "sigmoid" => some .sigmoid | "silu" => some .silu
  | _ => none

def Fn.arity : Fn → Nat
  | .add | .sub | .mul | .div | .max | .min => 2
  | _ => 1

def Coord.set (c : Coord) (l k : Nat) : Coord := fun m => if m = l then k else c m

/-- `c` with the labels `ls` at the coordinates `xs`. -/
def Coord.put (c : Coord) : List Nat → List Nat → Coord
  | l :: ls, x :: xs => (c.set l x).put ls xs
  | _, _ => c

abbrev Tensor (α : Type) := Coord → α

/-- The scalar operations a value needs (`LT` and `decLt` for relu's and max/min's branches). -/
class Num (α : Type) extends Zero α, One α, Add α, Sub α, Mul α, Neg α, Div α, Max α, Min α, LT α, Scalar α where
  decLt : DecidableRel (α := α) (· < ·)

instance : Num Float := { decLt := fun a b => inferInstanceAs (Decidable (a < b)) }

variable {α : Type} [Num α]

instance : DecidableRel (α := α) (· < ·) := Num.decLt

def ofRat (q : Rat) : α :=
  let m : α := Scalar.ofNat q.num.natAbs / Scalar.ofNat q.den
  if q.num < 0 then -m else m

/-- Σ over the labels `ls` (each over its extent), the others held at `c`. -/
def boxSum (ext : Nat → Nat) : List Nat → Tensor α → Tensor α
  | [], f, c => f c
  | l :: ls, f, c => (List.range (ext l)).foldl (fun acc k => acc + boxSum ext ls f (c.set l k)) 0

def prodList : List α → α := List.foldl (· * ·) 1

/-- Each entry with the others, in order. -/
def leaveOut {β : Type} : List β → List (β × List β)
  | [] => []
  | a :: as => (a, as) :: (leaveOut as).map fun (b, bs) => (b, a :: bs)

def Fn.apply : Fn → List α → α
  | .add, [a, b] => a + b
  | .sub, [a, b] => a - b
  | .mul, [a, b] => a * b
  | .div, [a, b] => a / b
  | .max, [a, b] => Max.max a b
  | .min, [a, b] => Min.min a b
  | .neg, [a] => -a
  | .sq, [a] => a * a
  | .sqrt, [a] => Scalar.sqrt a
  | .rsqrt, [a] => 1 / Scalar.sqrt a
  | .exp, [a] => Scalar.exp a
  | .identity, [a] => a
  | .relu, [a] => Ops.relu a
  | .tanh, [a] => Ops.tanhAct a
  | .sigmoid, [a] => Ops.sigmoid a
  | .silu, [a] => Ops.silu a
  | _, _ => 0

/-- The partial derivative in argument `k`, as torch autograd takes it (a kink's one-sided convention: relu' 0 = 0,
    max and min split a tie evenly). -/
def Fn.partial : Fn → Nat → List α → α
  | .add, _, [_, _] => 1
  | .sub, k, [_, _] => if k = 0 then 1 else -1
  | .mul, k, [a, b] => if k = 0 then b else a
  | .div, k, [a, b] => if k = 0 then 1 / b else -(a / b) / b
  | .max, k, [a, b] => let (x, y) := if k = 0 then (a, b) else (b, a)
      if y < x then 1 else if x < y then 0 else 1 / Scalar.ofNat 2
  | .min, k, [a, b] => let (x, y) := if k = 0 then (a, b) else (b, a)
      if x < y then 1 else if y < x then 0 else 1 / Scalar.ofNat 2
  | .neg, _, [_] => -1
  | .sq, _, [a] => Scalar.ofNat 2 * a
  | .sqrt, _, [a] => 1 / (Scalar.ofNat 2 * Scalar.sqrt a)
  | .rsqrt, _, [a] => -(1 / Scalar.sqrt a) / (Scalar.ofNat 2 * a)
  | .exp, _, [a] => Scalar.exp a
  | .identity, _, [_] => 1
  | .relu, _, [a] => reluVjp 1 a
  | .tanh, _, [a] => tanhVjp 1 a
  | .sigmoid, _, [a] => sigmoidVjp 1 a
  | .silu, _, [a] => siluVjp 1 a
  | _, _, _ => 0

/-- What the environment supplies: each label's extent, the op's inputs (at their node's labels' coordinates, in its
    label order), its supplied leaves and its draws (by node). -/
structure Env (α : Type) where
  ext : Nat → Nat
  input : Nat → List Nat → α
  leaf : Nat → List Nat → α
  draw : Nat → List Nat → α

namespace Valued

variable (t : Valued)

def nd (n : Nat) : Node := node t.term n

def val (n : Nat) : Val := t.vals.getD n .none

def labelsOf (n : Nat) : List Nat := (t.nd n).labels

/-- The labels an `ein` sums away: its operands' labels not among its own. -/
def summed (ls args : List Nat) : List Nat :=
  ((args.flatMap t.labelsOf).eraseDups).filter (!ls.contains ·)

def count (ext : Nat → Nat) (over : List Nat) : Nat := (over.map ext).foldl (· * ·) 1

/-- Node `n`'s value, given the values of the nodes before it. -/
def step (env : Env α) (at_ : Nat → Tensor α) (n : Nat) : Tensor α :=
  match t.nd n with
  | .input i ls => fun c => env.input i (ls.map c)
  | .leaf ls => match t.val n with
    | .lit q => fun _ => ofRat q
    | _ => fun c => env.leaf n (ls.map c)
  | .draw ls => fun c => env.draw n (ls.map c)
  | .stop _ a => at_ a
  | .ein ls args => boxSum env.ext (t.summed ls args) fun c => prodList (args.map (at_ · c))
  | .co _ fn args => match Fn.ofName fn with
    | some f => fun c => f.apply (args.map (at_ · c))
    | none => fun _ => 0
  | .red _ over a _ => match t.val n with
    | .how .sum => boxSum env.ext over (at_ a)
    | .how .mean => fun c => boxSum env.ext over (at_ a) c / Scalar.ofNat (count env.ext over)
    | _ => fun _ => 0
  | _ => fun _ => 0

/-- Every node's value, in node order, each kept as `store` makes it and read back by `load` (`primcheck_term`
    tabulates); `zero` is read where there is none. -/
def valuesWith {β : Type} (env : Env α) (zero : β) (store : Nat → Tensor α → β) (load : Nat → β → Tensor α) :
    Array β :=
  (List.range t.term.nodes.size).foldl
    (fun vs n => vs.push (store n (t.step env (fun m => load m (vs.getD m zero)) n))) #[]

def values (env : Env α) : Array (Tensor α) := t.valuesWith env (fun _ => 0) (fun _ f => f) (fun _ f => f)

def eval (env : Env α) : Tensor α := (t.values env).getD t.term.root fun _ => 0

/-- Node `n`'s cotangent `dy` sent to each of its operands: (operand, contribution). -/
def send (env : Env α) (at_ : Nat → Tensor α) (n : Nat) (dy : Tensor α) : List (Nat × Tensor α) :=
  match t.nd n with
  | .ein ls args =>
    (leaveOut args).map fun (a, others) =>
      (a, boxSum env.ext ((ls ++ t.summed ls args).filter fun l => !(t.labelsOf a).contains l)
        fun c => dy c * prodList (others.map (at_ · c)))
  | .co ls fn args => match Fn.ofName fn with
    | some f => args.zipIdx.map fun (a, k) =>
      (a, boxSum env.ext (ls.filter fun l => !(t.labelsOf a).contains l)
        fun c => dy c * f.partial k (args.map (at_ · c)))
    | none => []
  | .red _ over a _ => match t.val n with
    | .how .sum => [(a, dy)]
    | .how .mean => [(a, fun c => dy c / Scalar.ofNat (count env.ext over))]
    | _ => []
  | _ => []

/-- Every node's cotangent, from `dy` at the root, swept from the root down, values and cotangents kept as in
    `valuesWith`. -/
def cotangentsWith {β : Type} (env : Env α) (zero : β) (store : Nat → Tensor α → β) (load : Nat → β → Tensor α)
    (dy : Tensor α) : Array β :=
  let vs := t.valuesWith env zero store load
  let init := (Array.replicate t.term.nodes.size zero).set! t.term.root (store t.term.root dy)
  (List.range t.term.nodes.size).foldr (fun n cs =>
    (t.send env (fun m => load m (vs.getD m zero)) n (load n (cs.getD n zero))).foldl
      (fun cs (a, f) => cs.modify a fun g => store a fun c => load a g c + f c) cs) init

/-- Every node's cotangent, from `dy` at the root, swept from the root down. -/
def cotangents (env : Env α) (dy : Tensor α) : Array (Tensor α) :=
  t.cotangentsWith env (fun _ => 0) (fun _ f => f) (fun _ f => f) dy

/-- The cotangent of op input `i`, at its node's labels' coordinates. -/
def vjpInput (env : Env α) (dy : Tensor α) (i : Nat) (xs : List Nat) : α :=
  let cs := t.cotangents env dy
  (List.range t.term.nodes.size).foldl (fun acc n => match t.nd n with
    | .input j ls => if j = i then acc + cs.getD n (fun _ => 0) (Coord.put (fun _ => 0) ls xs) else acc
    | _ => acc) 0

/-- The cotangent of supplied leaf `n` (a parameter, factor or buffer), at its labels' coordinates. -/
def vjpLeaf (env : Env α) (dy : Tensor α) (n : Nat) (xs : List Nat) : α :=
  (t.cotangents env dy).getD n (fun _ => 0) (Coord.put (fun _ => 0) (t.labelsOf n) xs)

/-- The nodes `eval` and `vjp` cover, with the data each needs: a `co` or `stop` broadcasts its operands, a `red`
    keeps its operand's labels other than `over`. -/
def nodeOk (n : Nat) : Bool := match t.nd n, t.val n with
  | .input .., _ | .draw _, _ | .ein .., _ => true
  | .stop ls a, _ => (t.labelsOf a).all ls.contains
  | .leaf _, .param | .leaf _, .factor | .leaf _, .buffer | .leaf _, .lit _ => true
  | .co ls fn args, _ =>
    (Fn.ofName fn).any (fun f => f.arity == args.length) && args.all fun a => (t.labelsOf a).all ls.contains
  -- the additive flag agrees with the kind; a grouped reduction (a label in both `ls` and `over`) fails the Nodup
  | .red ls over a b, .how w =>
    b == (w == .sum) && (ls ++ over).Nodup && (t.labelsOf a).all (ls ++ over).contains &&
      (ls ++ over).all (t.labelsOf a).contains
  | _, _ => false

def evaluable : Bool :=
  t.vals.size == t.term.nodes.size && t.term.root + 1 == t.term.nodes.size &&
    (List.range t.term.nodes.size).all fun n =>
      t.nodeOk n && (t.nd n).refs.all (· < n) &&
        (t.labelsOf n).Nodup &&
        -- each op input is read by one node
        (List.range t.term.nodes.size).all fun m => match t.nd n, t.nd m with
          | .input i _, .input j _ => i != j || n == m
          | _, _ => true

end Valued

end TensorEngine.Core.Term
