/- Positive rescalings of a primitive's term (`Primitive.rescaling`): positive factors exp ℓ_s on its slots (the
   inputs, then the parameter at `arity`) scale the output by exp (deg · ℓ) wherever every tie vanishes on ℓ.

   A forward pass over the scalar program (`Core/ScalarTerm.lean`, `tensor_engine/defn/scalar.py`) gives each node a
   log-scale `Form` over the slots and a loop's state (coordinate `arity + 1`), `zero` (identically zero: every
   degree) or `top`, and collects the linear constraints it rests on: summands and joined operands scale alike, a
   function not positively homogeneous is pinned, a loop's next state scales as its state. A divisor's floor (a positive
   constant added to, or a clamp of, what a reciprocal or reciprocal root reads) is erased where `erase`: the eps-free
   reading, whose moved forms are the `premises`. The constraints are solved by elimination (untrusted) and the solution
   checked: each constraint, with the state written in the slots, reduces to zero by the ties.
   Soundness: `Proofs/Core/Rescale.lean`. Lean core only. -/
import TensorEngine.Core.ScalarTerm

namespace TensorEngine.Core.Rescale

open Scalar

/-- Coefficients of the log-factors, by coordinate (absent: 0). -/
abbrev Form := List Rat

def Form.get (f : Form) (i : Nat) : Rat := f.getD i 0

/-- a f + b g over `dim` coordinates. -/
def lin (dim : Nat) (a : Rat) (f : Form) (b : Rat) (g : Form) : Form :=
  (List.range dim).map fun i => a * f.get i + b * g.get i

def unit (dim i : Nat) : Form := (List.range dim).map fun j => if j = i then 1 else 0

def nil (dim : Nat) : Form := (List.range dim).map fun _ => 0

/-- `f` with coordinate `s` zeroed. -/
def drop (dim s : Nat) (f : Form) : Form := (List.range dim).map fun i => if i = s then 0 else f.get i

inductive Val
  | zero
  | form (f : Form)
  | top
  deriving Inhabited

structure Env where
  dim : Nat
  state : Nat
  homogeneous : List Nat    -- nodes computing a positively homogeneous function of degree one (`ACTIVATIONS`)
  floors : List (Nat × Nat) -- floor nodes, each with the node it floors
  erase : Bool

/-- How a node scales, read alike by `transfer` and the semantics (`Proofs/Core/Rescale.lean`). -/
inductive Rule
  | slot (i : Nat)
  | fixed
  | zero
  | invariant       -- unchanged by a positive factor on its operand (a top-k indicator)
  | state
  | joint           -- degree one in its operands jointly (a sum, a join, a max)
  | select          -- `where`: its condition fixed, degree one in its branches jointly
  | product         -- degree one in each operand
  | square
  | quotient
  | power (p : Rat) -- degree p in its operand (a positively homogeneous activation, a linear map: 1)
  | floor (m : Nat) (summed : Bool)
  | pinned
  | loop

def exponent : String → Option Rat
  | "neg" | "abs" | "identity" => some 1
  | "sq" => some 2
  | "sqrt" | "sqrt0" => some (1/2)
  | "rsqrt" => some (-1/2)
  | "reciprocal" => some (-1)
  | _ => none

def classify (env : Env) (k : Nat) (n : Node) : Rule :=
  match n.op with
  | .input i _ | .param i _ => .slot i
  | .const q => if q == 0 then .zero else .fixed
  | .epsilon | .leaf | .mask | .relation .. => .fixed
  | .sel _ | .partialSel _ => .invariant
  | .state => .state
  | .co "add" | .co "sub" | .co "max" | .co "min" | .cat =>
    match env.floors.lookup k with
    | some m => .floor m true
    | none => .joint
  | .co "where" => .select
  | .co "mul" | .ein => .product
  | .sharedMul => .square
  | .co "div" => .quotient
  | .co fn => match exponent fn with
    | some p => .power p
    | none => if n.args.length == 1 && env.homogeneous.contains k then .power 1 else .pinned
  | .clamp _ => match env.floors.lookup k with
    | some m => .floor m false
    | none => .pinned
  | .red how _ _ _ _ _ => if how == "sum" || how == "mean" || how == "max" || how == "min" then .power 1 else .pinned
  | .copy | .radix | .patch | .alias | .fold => .power 1
  | .loop => .loop
    | _ => .pinned

structure Out where
  val : Val
  ties : List Form := []
  premises : List Form := []

def forms (vs : List Val) : List Form := vs.filterMap fun | .form f => some f | _ => none

def Val.isTop : Val → Bool
  | .top => true
  | _ => false

def hasTop (vs : List Val) : Bool := vs.any Val.isTop

/-- Operands held fixed: each form vanishes. -/
def pins (dim : Nat) (vs : List Val) : Out :=
  if hasTop vs then ⟨.top, [], []⟩ else ⟨.form (nil dim), forms vs, []⟩

/-- Operands scaling alike: the first non-zero one's form. -/
def joint (dim : Nat) (vs : List Val) : Out :=
  if hasTop vs then ⟨.top, [], []⟩ else
  match forms vs with
  | [] => ⟨.zero, [], []⟩
  | f :: gs => ⟨.form f, gs.map (lin dim 1 f (-1)), []⟩

/-- A product: forms add, a zero factor makes it zero. -/
def product (dim : Nat) (vs : List Val) : Val :=
  if vs.any (fun | .zero => true | _ => false) then .zero
  else if hasTop vs then .top
  else .form ((forms vs).foldl (lin dim 1 · 1 ·) (nil dim))

/-- An entrywise power p; at zero a fixed value. -/
def power (dim : Nat) (p : Rat) : Val → Val
  | .zero => if 0 < p then .zero else .form (nil dim)
  | .form f => .form (lin dim p f 0 f)
  | .top => .top

def transfer (env : Env) (vals : List Val) (n : Node) : Out :=
  let k := vals.length
  let at_ := fun (i : Nat) => vals.getD i .top
  let arg := fun (i : Nat) => at_ (n.args.getD i k)
  let args := n.args.map at_
  let dim := env.dim
  let plain := fun (v : Val) => (⟨v, [], []⟩ : Out)
  match classify env k n with
  | .slot i => plain (.form (unit dim i))
  | .fixed => plain (.form (nil dim))
  | .invariant => plain (if hasTop [arg 0] then .top else .form (nil dim))
  | .zero => plain .zero
  | .state => plain (.form (unit dim env.state))
  | .joint => joint dim args
  | .select =>
    let g := pins dim [arg 0]
    let o := joint dim [arg 1, arg 2]
    if hasTop [arg 0] then plain .top else { o with ties := g.ties ++ o.ties }
  | .product => plain (product dim args)
  | .square => plain (product dim [arg 0, arg 0])
  | .quotient => plain (product dim [arg 0, power dim (-1) (arg 1)])
  | .power p => plain (power dim p (arg 0))
  | .floor m summed =>
    if !env.erase then (if summed then joint dim args else pins dim args) else
    match at_ m with
    | .form f =>
      let rest := pins dim ((n.args.filter (· != m)).map at_)
      if hasTop [rest.val] then plain .top else ⟨.form f, rest.ties, [f]⟩
    | .zero => pins dim args
    | .top => plain .top
  | .pinned => pins dim args
  | .loop =>
    match arg 0 with
    | .zero => plain (arg 1)
    | .form f => ⟨arg 1, [lin dim 1 f (-1) (unit dim env.state)], []⟩
    | .top => plain .top

/-- Values, constraints and premises of a program's nodes. -/
def sweep (env : Env) (prog : List Node) : List Val × List Form × List Form :=
  prog.foldl (fun acc n => let o := transfer env acc.1 n; (acc.1 ++ [o.val], acc.2.1 ++ o.ties, acc.2.2 ++ o.premises))
    ([], [], [])

/-- Nodes a reciprocal or a reciprocal root reads (through square roots): a divisor's argument. -/
def divisors (prog : List Node) : List Nat :=
  prog.zipIdx.foldr (fun (n, j) found => match n.op, n.args with
    | .co "rsqrt", [a] => a :: found
    | .co "div", [_, b] => b :: found
    | .co "sqrt", [a] | .co "sqrt0", [a] => if found.contains j then a :: found else found
    | _, _ => found) []

/-- A divisor's argument adding a positive constant to, or clamping from below, another node: (node, that node). -/
def floors (prog : List Node) : List (Nat × Nat) :=
  let d := divisors prog
  let positive := fun (i : Nat) => match (prog.getD i default).op with
    | .const q => decide (0 < q)
    | .epsilon => true
    | _ => false
  prog.zipIdx.filterMap fun (n, j) => if !d.contains j then none else match n.op, n.args with
    | .clamp q, [m] => if 0 < q then some (j, m) else none
    | .co "add", [a, b] => if positive b then some (j, a) else if positive a then some (j, b) else none
    | _, _ => none

def Env.of (arity : Nat) (homogeneous : List Nat) (erase : Bool) (prog : List Node) : Env :=
  ⟨arity + 2, arity + 1, homogeneous, Rescale.floors prog, erase⟩

/-- f with each basis row's pivot coordinate cancelled (rows: (pivot, row)). -/
def reduce (dim : Nat) (basis : List (Nat × Form)) (f : Form) : Form :=
  basis.foldl (fun g r => lin dim 1 g (-(g.get r.1)) r.2) f

/-- Reduced row echelon form, pivots taken in `order` (untrusted: `rescale` checks what it reads from it). -/
def eliminate (dim : Nat) (order : List Nat) (rows : List Form) : List (Nat × Form) :=
  rows.foldl (fun basis r =>
    let r := reduce dim basis r
    match order.find? (r.get · != 0) with
    | none => basis
    | some p =>
      let r := lin dim (1 / r.get p) r 0 r
      basis.map (fun (q, s) => (q, lin dim 1 s (-(s.get p)) r)) ++ [(p, r)]) []

/-- `f` with its state coefficient carried by `s`, the state's form over the slots. -/
def subst (dim state : Nat) (s f : Form) : Form := lin dim 1 (drop dim state f) (f.get state) s

/-- The output's form (a zero output: the zero form). -/
def output (dim : Nat) (vals : List Val) : Option Form :=
  match vals.getLast? with
  | some (.form f) => some f
  | some .zero => some (nil dim)
  | _ => none

/-- One loop at most, the last node; every slot below the state's coordinate. -/
def shaped (env : Env) (prog : List Node) : Bool :=
  let loops := (prog.filter fun n => n.op matches .loop).length
  prog.zipIdx.all (fun (n, k) => match classify env k n with | .slot i => decide (i < env.state) | _ => true) &&
    (loops == 0 || loops == 1 && prog.getLast?.any fun n => n.op matches .loop)

structure Reply where
  degrees : Form
  ties : List Form
  premises : List Form

/-- The output's degrees, the ties and the premises' forms over the slots; none where not derived. -/
def rescale (arity : Nat) (homogeneous : List Nat) (erase : Bool) (prog : List Node) : Option Reply :=
  let env := Env.of arity homogeneous erase prog
  let sw := sweep env prog
  let basis := eliminate env.dim (env.state :: (List.range env.state).reverse) sw.2.1
  let s := match basis.lookup env.state with
    | some r => lin env.dim (-1) (drop env.dim env.state r) 0 r
    | none => nil env.dim
  let ties := basis.filter (·.1 != env.state)
  let solved := fun f => reduce env.dim ties (subst env.dim env.state s f)
  match output env.dim sw.1 with
  | some f =>
    if shaped env prog && sw.2.1.all (fun c => (solved c).all (· == 0)) then
      some ⟨solved f, ties.map (·.2), sw.2.2.map solved⟩
    else none
  | none => none

end TensorEngine.Core.Rescale
