/- A term's value (`Term.eval`) and its reverse-mode derivative (`Term.vjp`), mirroring `tensor_engine/defn/run.py` and
   torch autograd. Generic over the scalar type (Lean core only, as `Ops`), so the `primcheck_term` exe evaluates it on
   Float and `Proofs/Core/TermEval.lean` proves it over ℝ: `vjp` is the derivative of `eval`, each `stop` held
   (torch's `detach`), wherever every `co` node is differentiable and every max has one winner.

   A tensor is a function of a full coordinate assignment (`Coord`: a coordinate per label); a node's value reads only
   its own labels' coordinates. The structure (`Term`) carries no values, so `Valued` adds per node what its value
   needs: a leaf's source, a reduction's kind, an affine move's tap order, a predicate's expression. The environment
   supplies the label extents, the op's inputs, its leaves (parameter, factor, buffer) and its draws; a literal leaf is
   the term's own constant.

   Covered: `input`, `leaf`, `draw`, `stop`, `ein`, `co` with the `Fn` catalogue, `red` (sum, mean, max), `pred` (an
   integer expression of coordinates and extents, `Ix`), and a one-operand `move` that reads its operand at one
   coordinate or nowhere (a zero): a broadcast, a pick, a slice, a fixed gather, a roll, a zero-padded affine window
   and a radix reshape, its sizes closed in the label extents. Every other node evaluates to 0 and `evaluable` refuses
   it. Left out:
   - `masked` (−∞ is not real), `sel` (a top-k is not locally a function of given slots);
   - `fold`, `recur` (a growing axis), `table`, `shape`, `slot`, `opaque` (no value data on the wire);
   - `cat` (several operands), a non-zero-padded window, a size naming a dim, a grouped or first-winner max, red prod;
   - log, softplus (no `Scalar` op), clamp (no floor on the wire), hardsigmoid (float32 slope), and run.py's
     other functions (reciprocal, sqrt0, equal, share, slope, winner, other acts).
   Division is the scalar type's: over ℝ x / 0 = 0, on Float NaN (a mean over zero rows). -/
import TensorEngine.Core.Term
import TensorEngine.Ops.Elementwise
import TensorEngine.Ops.Gelu

namespace TensorEngine.Core.Term

open TensorEngine.Ops

/-- A reduction's kind. -/
inductive How where
  | sum | mean | max
  deriving Repr, Inhabited, BEq, DecidableEq

/-- An integer operation of a predicate (comparisons and `and` give 0 or 1: run.py's `and` joins relations); `div`
    and `mod` floor, as Python's. -/
inductive Bin where
  | le | lt | eq | add | mul | div | mod | and
  deriving Repr, Inhabited, BEq, DecidableEq

/-- A predicate's expression (`defn/term.py::Pred`): a label's coordinate, a literal, a label's extent, a table read
    at an index, `floor32` (⌊e · q⌋ in float32), an operation. -/
inductive Ix where
  | coord (l : Nat)
  | lit (n : Int)
  | size (l : Nat)
  | table (data : List Int) (i : Ix)
  | floor32 (e : Ix) (q : Rat)
  | bin (op : Bin) (a b : Ix)
  deriving Repr, Inhabited, BEq

/-- What a node's value needs beyond its structure (`none`: nothing). -/
inductive Val where
  | none
  | param | factor | buffer         -- leaves the environment supplies
  | lit (q : Rat)                    -- a constant leaf
  | how (h : How)                    -- a reduction
  | flip (b : Bool)                  -- a zero-padded affine move, its taps reversed or not
  | pred (e : Ix)                    -- a predicate
  deriving Repr, Inhabited, BEq

structure Valued where
  term : Term
  vals : Array Val
  deriving Repr, Inhabited

/-- The scalar functions a `co` node applies (`Fn.ofName` reads the term's name). -/
inductive Fn where
  | add | sub | mul | div | neg | sq | sqrt | rsqrt | exp | max | min | identity
  | relu | tanh | sigmoid | silu | gelu | sin | cos | abs | pow | «where»
  deriving Repr, Inhabited, BEq, DecidableEq

def Fn.ofName : String → Option Fn
  | "add" => some .add | "sub" => some .sub | "mul" => some .mul | "div" => some .div | "neg" => some .neg
  | "sq" => some .sq | "sqrt" => some .sqrt | "rsqrt" => some .rsqrt | "exp" => some .exp
  | "max" => some .max | "min" => some .min | "identity" => some .identity
  | "relu" => some .relu | "tanh" => some .tanh | "sigmoid" => some .sigmoid | "silu" => some .silu
  | "gelu" => some .gelu
  | "sin" => some .sin | "cos" => some .cos | "abs" => some .abs | "pow" => some .pow | "where" => some .where
  | _ => none

def Fn.arity : Fn → Nat
  | .add | .sub | .mul | .div | .max | .min | .pow => 2
  | .where => 3
  | _ => 1

def Coord.set (c : Coord) (l k : Nat) : Coord := fun m => if m = l then k else c m

/-- `c` with the labels `ls` at the coordinates `xs` (0 where `xs` runs out). -/
def Coord.put (c : Coord) : List Nat → List Nat → Coord
  | [], _ => c
  | l :: ls, xs => (c.set l (xs.headD 0)).put ls xs.tail

abbrev Tensor (α : Type) := Coord → α

/-- The scalar operations a value needs (`LT` and `decLt` for relu's and max/min's branches, `log` for a power's
    derivative in its exponent, `ScalarErf` for gelu). -/
class Num (α : Type) extends Zero α, One α, Add α, Sub α, Mul α, Neg α, Div α, Max α, Min α, LT α, Scalar α,
    ScalarErf α where
  decLt : DecidableRel (α := α) (· < ·)
  log : α → α

instance : Num Float := { decLt := fun a b => inferInstanceAs (Decidable (a < b)), log := Float.log }

variable {α : Type} [Num α]

instance : DecidableRel (α := α) (· < ·) := Num.decLt

def ofRat (q : Rat) : α :=
  let m : α := Scalar.ofNat q.num.natAbs / Scalar.ofNat q.den
  if q.num < 0 then -m else m

/-- Σ over the labels `ls` (each over its extent), the others held at `c`. -/
def boxSum (ext : Nat → Nat) : List Nat → Tensor α → Tensor α
  | [], f, c => f c
  | l :: ls, f, c => (List.range (ext l)).foldl (fun acc k => acc + boxSum ext ls f (c.set l k)) 0

/-- The maximum over the labels `ls` (each over its extent; an empty box gives the value at its first corner). -/
def boxMax (ext : Nat → Nat) : List Nat → Tensor α → Tensor α
  | [], f, c => f c
  | l :: ls, f, c => ((List.range (ext l)).map fun k => boxMax ext ls f (c.set l k)).foldl Max.max
      (boxMax ext ls f (c.set l 0))

/-- `x` read where `pull` points, 0 where it points nowhere. -/
def readAt (pull : Coord → Option Coord) (x : Tensor α) : Tensor α := fun c => match pull c with
  | some p => x p
  | none => 0

/-- What `pull` sends from `c` to the coordinate `c'` of its target's labels `la`: `dy c` if it reads there, else 0. -/
def sendAt (la : List Nat) (pull : Coord → Option Coord) (dy : Tensor α) (c' : Coord) : Tensor α := fun c =>
  match pull c with
  | some p => if la.map p = la.map c' then dy c else 0
  | none => 0

/-- 1 where `x` reaches `m`, else 0. -/
def winnersAt (m x : Tensor α) : Tensor α := fun c => if x c < m c then 0 else 1

/-- 1 where `x` attains its maximum over `ls`, else 0. -/
def winners (ext : Nat → Nat) (ls : List Nat) (x : Tensor α) : Tensor α := winnersAt (boxMax ext ls x) x

def prodList : List α → α := List.foldl (· * ·) 1

/-- Each entry with the others, in order. -/
def leaveOut {β : Type} : List β → List (β × List β)
  | [] => []
  | a :: as => (a, as) :: (leaveOut as).map fun (b, bs) => (b, a :: bs)

/-- `c ≠ 0` (torch's `bool`, but NaN false). -/
def nonzero (c : α) : Bool := decide (c < 0) || decide (0 < c)

def Fn.apply : Fn → List α → α
  | .add, [a, b] => a + b
  | .sub, [a, b] => a - b
  | .mul, [a, b] => a * b
  | .div, [a, b] => a / b
  | .max, [a, b] => Max.max a b
  | .min, [a, b] => Min.min a b
  | .pow, [a, b] => Scalar.rpow a b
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
  | .gelu, [a] => Ops.gelu a
  | .sin, [a] => Scalar.sin a
  | .cos, [a] => Scalar.cos a
  | .abs, [a] => if a < 0 then -a else a
  | .where, [c, a, b] => if nonzero c then a else b
  | _, _ => 0

/-- The partial derivative in argument `k`, as torch autograd takes it (a kink's one-sided convention: relu' 0 = 0,
    max and min split a tie evenly, abs' 0 = 0; `where` passes nothing to its condition). -/
def Fn.partial : Fn → Nat → List α → α
  | .add, _, [_, _] => 1
  | .sub, k, [_, _] => if k = 0 then 1 else -1
  | .mul, k, [a, b] => if k = 0 then b else a
  | .div, k, [a, b] => if k = 0 then 1 / b else -(a / b) / b
  | .max, k, [a, b] => let (x, y) := if k = 0 then (a, b) else (b, a)
      if y < x then 1 else if x < y then 0 else 1 / Scalar.ofNat 2
  | .min, k, [a, b] => let (x, y) := if k = 0 then (a, b) else (b, a)
      if x < y then 1 else if y < x then 0 else 1 / Scalar.ofNat 2
  | .pow, k, [a, b] => if k = 0 then b * Scalar.rpow a (b - 1) else Scalar.rpow a b * Num.log a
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
  | .gelu, _, [a] => geluVjp 1 a
  | .sin, _, [a] => Scalar.cos a
  | .cos, _, [a] => -Scalar.sin a
  | .abs, _, [a] => if a < 0 then -1 else if 0 < a then 1 else 0
  | .where, 1, [c, _, _] => if nonzero c then 1 else 0
  | .where, 2, [c, _, _] => if nonzero c then 0 else 1
  | _, _, _ => 0

/-- `if b then 1 else 0`. -/
def ofBool (b : Bool) : Int := if b then 1 else 0

def Bin.apply : Bin → Int → Int → Int
  | .le, a, b => ofBool (a ≤ b)
  | .lt, a, b => ofBool (a < b)
  | .eq, a, b => ofBool (a = b)
  | .add, a, b => a + b
  | .mul, a, b => a * b
  | .div, a, b => a.fdiv b
  | .mod, a, b => a.fmod b
  | .and, a, b => ofBool (a != 0 && b != 0)

/-- ⌊x · q⌋ in float32, as torch's `(x.float() * q).floor()` (q a double, so exactly `num / den`). -/
def floorMul32 (x : Int) (q : Rat) : Int :=
  let s := (Float.ofInt q.num / Float.ofNat q.den).toFloat32
  (Float32.ofInt x * s).floor.toInt64.toInt

/-- A predicate's value at `c` (a negative table index counts from the end, one off the table reads 0). -/
def Ix.eval (ext : Nat → Nat) (c : Coord) : Ix → Int
  | .coord l => c l
  | .lit n => n
  | .size l => ext l
  | .table data i =>
    let k := i.eval ext c
    let j := if k < 0 then k + data.length else k
    if 0 ≤ j then data.getD j.toNat 0 else 0
  | .floor32 e q => floorMul32 (e.eval ext c) q
  | .bin op a b => op.apply (a.eval ext c) (b.eval ext c)

/-- The labels whose coordinates an expression reads. -/
def Ix.labels : Ix → List Nat
  | .coord l => [l]
  | .table _ i | .floor32 i _ => i.labels
  | .bin _ a b => a.labels ++ b.labels
  | _ => []

/-- An index size's value from the label extents (`none`: it names a dim or is unknown); `div` floors. -/
def Size.eval (ext : Nat → Nat) : Size → Option Int
  | .lit n => some n
  | .axis l => some (ext l)
  | .add a b => return (← a.eval ext) + (← b.eval ext)
  | .mul a b => return (← a.eval ext) * (← b.eval ext)
  | .div a b => return (← a.eval ext).fdiv (← b.eval ext)
  | _ => none

def Size.closed (s : Size) : Bool := (s.eval fun _ => 0).isSome

def natOf? (i : Int) : Option Nat := if 0 ≤ i then some i.toNat else none

/-- Python's `slice.indices` start. -/
def sliceStart (n : Int) (start : Option Int) (step : Int) : Int :=
  match start with
  | none => if step < 0 then n - 1 else 0
  | some s =>
    let s := if s < 0 then s + n else s
    if step < 0 then (if s < 0 then -1 else if n ≤ s then n - 1 else s)
    else (if s < 0 then 0 else if n < s then n else s)

/-- The row-major offset of the coordinates `xs` of the labels `ls`. -/
def flat (ext : Nat → Nat) (ls xs : List Nat) : Nat := (ls.zip xs).foldl (fun acc (l, x) => acc * ext l + x) 0

/-- The row-major coordinates of the labels `ls` at offset `i` (the first one unbounded). -/
def digits (ext : Nat → Nat) : List Nat → Nat → List Nat
  | [], _ => []
  | [_], i => [i]
  | _ :: ls, i => let p := (ls.map ext).foldl (· * ·) 1
    (i / p) :: digits ext ls (i % p)

/-- The labels whose coordinates a move reads its operand's at. -/
def Action.reads : Action → List Nat
  | .slice out .. | .gather out _ | .roll out .. => [out]
  | .affine w tap _ => w :: tap.toList
  | .radix _ outs => outs
  | _ => []

/-- A one-operand move's operand coordinates along `axes` (`defn/run.py::_move`), from its own coordinates `xs` of
    `reads` (`none`: below 0, a zero; `flip`: the affine taps reversed). -/
def Action.index (ext : Nat → Nat) (flip : Bool) (axes : List Nat) : Action → List Nat → Option (List Nat)
  | .copy, _ => some []
  | .pick k, _ => let n : Int := ext (axes.headD 0)
    (natOf? (if k < 0 then k + n else k)).map ([·])
  | .slice _ start _ step, xs => let s := step.getD 1
    (natOf? (sliceStart (ext (axes.headD 0)) start s + xs.headD 0 * s)).map ([·])
  | .gather _ ids, xs => let i := ids.getD (xs.headD 0) 0
    (natOf? (if i < 0 then i + ext (axes.headD 0) else i)).map ([·])
  | .roll _ shift _, xs =>
    (natOf? ((xs.headD 0 - (shift.eval ext).getD 0).fmod (ext (axes.headD 0)))).map ([·])
  | .affine _ tap frames, xs =>
    let f := frames.headD default
    let v := fun s : Size => (s.eval ext).getD 0
    let t : Int := if tap.isSome then (xs.drop 1).headD 0 else 0
    let off := v f.dilation * (if flip then v f.kernel - 1 - t else t)
    (natOf? (v f.stride * xs.headD 0 + off - v f.lo)).map ([·])
  | .radix _ outs, xs => some (digits ext axes (flat ext outs xs))
  | _, _ => none

/-- Which moves `Action.index` covers, with the value data each needs. -/
def Action.ok (v : Val) (axes : List Nat) : Action → Bool
  | .copy => axes.isEmpty && v == .none
  | .pick _ | .gather .. => axes.length == 1 && v == .none
  | .slice _ _ _ step => axes.length == 1 && step != some 0 && v == .none
  | .roll _ shift _ => axes.length == 1 && shift.closed && v == .none
  | .affine _ _ [f] => axes.length == 1 && [f.lo, f.stride, f.dilation, f.kernel].all Size.closed &&
      match v with | .flip _ => true | _ => false
  | .radix .. => v == .none
  | _ => false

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

def flipOf (n : Nat) : Bool := match t.val n with | .flip b => b | _ => false

/-- Where move node `n` reads its operand `a` at `c`: `none` outside its box (a zero). -/
def pull (ext : Nat → Nat) (n a : Nat) (axes : List Nat) (act : Action) (c : Coord) : Option Coord :=
  (act.index ext (t.flipOf n) axes (act.reads.map c)).bind fun xs =>
    if (t.labelsOf a).all fun l => c.put axes xs l < ext l then some (c.put axes xs) else none

/-- A move's labels other than those it copies from its operand `a` unread: where its scatter-add sums. -/
def moved (ls : List Nat) (a : Nat) (axes : List Nat) (act : Action) : List Nat :=
  ls.filter fun l => act.reads.contains l || axes.contains l || !(t.labelsOf a).contains l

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
    | .how .max => boxMax env.ext over (at_ a)
    | _ => fun _ => 0
  | .pred _ _ => match t.val n with
    | .pred e => fun c => ofRat (e.eval env.ext c)
    | _ => fun _ => 0
  | .move _ [(a, axes, act)] => readAt (t.pull env.ext n a axes act) (at_ a)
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
    -- split evenly between tied winners (those reaching the node's value), as torch's amax
    | .how .max => let w := winnersAt (at_ n) (at_ a)
      [(a, fun c => dy c / boxSum env.ext over w c * w c)]
    | _ => []
  -- the scatter-add of what reads each operand coordinate, over the labels it does not copy
  | .move ls [(a, axes, act)] =>
    [(a, fun c' =>
      boxSum env.ext (t.moved ls a axes act) (sendAt (t.labelsOf a) (t.pull env.ext n a axes act) dy c') c')]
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
    keeps its operand's labels other than `over`, a predicate reads its own labels, a move writes its operand's labels
    other than its own. -/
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
  | .pred ls _, .pred e => e.labels.all ls.contains
  | .move ls [(a, axes, act)], v =>
    act.ok v axes && act.reads.all ls.contains && (t.labelsOf a).all fun l => axes.contains l || ls.contains l
  | _, _ => false

/-- Each op input's node, its supplied leaves and its draws, in node order. -/
def inputNodes : List Nat := (List.range t.term.nodes.size).filter fun n => (t.nd n) matches .input ..
def suppliedNodes : List Nat := (List.range t.term.nodes.size).filter fun n => match t.nd n, t.val n with
  | .leaf _, .param | .leaf _, .factor | .leaf _, .buffer => true
  | _, _ => false
def drawNodes : List Nat := (List.range t.term.nodes.size).filter fun n => (t.nd n) matches .draw _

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

/-- Every coordinate of the box over the labels `ls`, row-major. -/
def box (ext : Nat → Nat) : List Nat → List (List Nat)
  | [] => [[]]
  | l :: ls => (List.range (ext l)).flatMap fun k => (box ext ls).map (k :: ·)


/-- `f` over node `n`'s label box, row-major: exact for `valuesWith` and `cotangentsWith`, `nodeOk` making each node
    read only its own labels. -/
def Valued.tabulate (t : Valued) (ext : Nat → Nat) (n : Nat) (f : Tensor α) : Array α :=
  ((box ext (t.labelsOf n)).map fun xs => f (Coord.put (fun _ => 0) (t.labelsOf n) xs)).toArray

/-- Node `n`'s table as a tensor. -/
def Valued.lookup (t : Valued) (ext : Nat → Nat) (n : Nat) (table : Array α) : Tensor α :=
  fun c => table.getD (flat ext (t.labelsOf n) ((t.labelsOf n).map c)) 0

/-- A node's instruction, naming a `co` node's function. -/
def Node.tag : Node → String
  | .input .. => "input" | .leaf _ => "leaf" | .masked => "masked" | .slot _ => "slot" | .ein .. => "ein"
  | .co _ fn _ => s!"co {fn}" | .red .. => "red" | .sel .. => "sel" | .move .. => "move" | .fold .. => "fold"
  | .shape .. => "shape" | .pred .. => "pred" | .table .. => "table" | .stop .. => "stop" | .draw _ => "draw"
  | .recur .. => "rec" | .opaque .. => "opaque"

/-- Why `evaluable` refuses: the first node `nodeOk` refuses, else its structure. -/
def Valued.refusal (t : Valued) : String :=
  s!"not evaluable: {(((List.range t.term.nodes.size).find? (!t.nodeOk ·)).map (Node.tag ∘ t.nd)).getD "its structure"}"

end TensorEngine.Core.Term
