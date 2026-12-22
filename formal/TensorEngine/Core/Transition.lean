/- A recurrence step acts independently on fibres of one state axis. Interpret the
   valued DAG once, retaining the origins of rank-one factors through broadcasts.
   Nothing here certifies the write relation, read law or stochastic cross term. -/
import TensorEngine.Core.TermEvalApi
import TensorEngine.Core.Scalar
import TensorEngine.Core.ScaleCodec

namespace TensorEngine.Core.Term.Valued

variable {α : Type} [Term.Num α]

/-- Supply just the slots of one step. All other nodes use the usual TermEval step. -/
def bindSlot (t : Valued) (slots : Nat → List Nat → α) (state : Nat) (old : Tensor α)
    (n : Nat) (value : Tensor α) : Tensor α :=
  match t.nd n with
  | .slot ls => if n = state then old else fun c => slots n (ls.map c)
  | _ => value

def stepValues (t : Valued) (env : Env α) (slots : Nat → List Nat → α) (state : Nat)
    (old : Tensor α) : Array (Tensor α) :=
  t.valuesWith env (fun _ => 0) (t.bindSlot slots state old) (fun _ v => v)

/-- Next state of a Rec at a fixed position, given its position inputs by slot node. -/
def evalStep (t : Valued) (env : Env α) (slots : Nat → List Nat → α) (old : Tensor α) : Tensor α :=
  match t.nd t.term.root with
  | .recur _ _ state _ next _ => (t.stepValues env slots state old).getD next (fun _ => 0)
  | _ => fun _ => 0

end TensorEngine.Core.Term.Valued

namespace TensorEngine.Core.Transition

open Term

/-- A real unit-ball producer can also supply a kernel rounding contract. -/
inductive Key where
  | exactUnit
  | guarded (squaredCap : Rat)

def Key.cap : Key → Rat
  | .exactUnit => 1
  | .guarded c => c

structure Port where
  band : Option (Rat × Rat) := none
  key : Option Key := none
  features : Dims := []
  deriving Inhabited

def Port.capOn (p : Port) (axis : Nat) (ls : List Nat) : Option Rat :=
  if p.features.getLast?.map Prod.snd == some axis && ls.getLast? == some axis then
    p.key.map Key.cap
  else none

inductive Op where
  | unknown
  | state
  | slot (flat : Bool) (cap : Option Rat) (band : Option (Rat × Rat))
  | literal (q : Rat)
  | alias (i : Nat)
  | permute (i : Nat)
  | select (mask i j : Nat)
  | sigmoid (i : Nat)
  | tanh (i : Nat)
  | neg (i : Nat)
  | square (i : Nat)
  | sum (i : Nat)
  | invRoot (i : Nat)
  | add (i j : Nat)
  | sub (i j : Nat)
  | mul (i j : Nat)
  | dot (i j : Nat)
  deriving Inhabited

structure Body where
  axis : Nat
  next : Nat
  ops : Array Op

def contracted (t : Valued) (n : Nat) : List Nat :=
  match t.nd n with
  | .ein ls [i,j] => t.summed ls [i,j]
  | .red _ over .. => over
  | .move _ [(_,[l],.roll ..)] => [l]
  | _ => []

def coordinate : Option Fn → List Nat → Op
  | some .«where», [g,i,j] => .select g i j
  | some .identity, [i] => .alias i
  | some .sigmoid, [i] => .sigmoid i
  | some .tanh, [i] => .tanh i
  | some .neg, [i] => .neg i
  | some .sq, [i] => .square i
  | some .rsqrt, [i] => .invRoot i
  | some .add, [i,j] => .add i j
  | some .sub, [i,j] => .sub i j
  | some .mul, [i,j] => if i = j then .square i else .mul i j
  | _, _ => .unknown

def ordinary (t : Valued) (axis n : Nat) : Op :=
  match t.nd n with
  | .leaf [] => match t.val n with | .lit q => .literal q | _ => .unknown
  | .move ls [(i,[l],.roll o shift false)] =>
    if shift.closed && l == axis && o == axis && ls == t.labelsOf i then .permute i else .unknown
  | .co _ name args => coordinate (Fn.ofName name) args
  | .ein ls [i,j] =>
    match t.summed ls [i,j] with
    | [] => .mul i j
    | [a] => if a = axis then .dot i j else .unknown
    | _ => .unknown
  | .red _ [a] i true =>
    if a == axis && (t.labelsOf i).contains a && t.val n == .how .sum then .sum i else .unknown
  | _ => .unknown

def decode (t : Valued) (axis state : Nat) (ports : Array (Option Port)) (n : Nat) : Op :=
  match t.nd n with
  | .slot ls =>
    if n = state then .state else
    match ports.getD n none with
    | none => .unknown
    | some p => .slot (!ls.contains axis) (p.capOn axis ls) p.band
  | _ => ordinary t axis n

def portOf (t : Valued) (inputs : Array Port) (arg : Nat) : Option Port :=
  match t.nd arg with
  | .input i _ => some (inputs.getD i {})
  | _ => none

def bindPorts (t : Valued) (inputs : Array Port) (pairs : List (Nat × Nat)) :=
  pairs.foldl (fun ps (a, s) => ps.setIfInBounds s (portOf t inputs a))
    (Array.replicate t.term.nodes.size none)

def compatible (t : Valued) (axis : Nat) (inputs : Array Port) (args slots : List Nat) : Option Unit := do
  -- A singleton key broadcast against a different channel space is no longer unit.
  let mut channel := none
  for (arg, s) in args.zip slots do
    let .input i labels := t.nd arg | none
    let some pos := labels.find? (fun l => (labelOf t.term l).sort == .position) | none
    guard (t.labelsOf s == labels.erase pos)
    let p := inputs.getD i {}
    if labels.contains axis && (labelOf t.term axis).sort == .feature then
      -- Check physical order before removing the position; it can masquerade as a feature.
      guard ((p.features.map Prod.snd).isSuffixOf labels)
      let [(name, _)] := p.features.filter (·.2 == axis) | none
      guard (channel.isNone || channel == some name)
      channel := some name
  return ()

def body (t : Valued) (inputs : Array Port) : Option Body := do
  let .recur _ args state slots next _ := t.nd t.term.root | none
  let ls := t.labelsOf state
  let stateAxes := Std.HashSet.ofList ls
  let nextAxes := Std.HashSet.ofList (t.labelsOf next)
  guard ((t.labelsOf next).all stateAxes.contains && ls.all nextAxes.contains)
  let ids := List.range (next + 1)
  let active := ids.findSome? fun n =>
    match contracted t n with
    | [a] => if stateAxes.contains a then some a else none
    | _ => none
  let axis ← active.or ls.getLast?
  -- Non-feature runs have no common extent witness on this wire.
  guard (active.isNone || (labelOf t.term axis).sort == .feature)
  guard (ls.contains axis)
  compatible t axis inputs args slots
  let ports := bindPorts t inputs (args.zip slots)
  return ⟨axis, next, (ids.map (decode t axis state ports)).toArray⟩

/-- A squared-norm cap is an upper bound, not a tied-write equality. -/
inductive Data where
  | raw (flat : Bool := false)
  | band (flat : Bool) (lo hi : Rat)
  | square (source : Nat)
  | energy (source : Nat) (positive : Bool)
  | inverse (source : Nat)
  | key (cap : Rat)
  | scaled (key : Nat)
  | complement (gate : Nat)
  deriving Inhabited

inductive Fact where
  | unknown
  | fixed (d : Data)
  | affine (r : Rat)
  | part (gate : Nat) (flip : Bool) (r : Rat)
  | probe (key base : Nat)
  | rank (base : Nat)
  deriving Inhabited

def Fact.radius : Fact → Option Rat
  | .fixed _ => some 0
  | .affine r | .part _ _ r => some r
  | _ => none

def Fact.forget : Fact → Fact
  | .part _ _ r => .affine r
  | a => a

def Data.flat : Data → Bool
  | .band f .. | .raw f => f
  | _ => false

def slot (flat : Bool) (cap : Option Rat) (band : Option (Rat × Rat)) : Data :=
  match cap with
  | some c => .key c
  | none => match band with
    | none => .raw flat
    | some (l,h) => .band flat l h

def gate (name : String) : Fact → Fact
  | .fixed d =>
    match (Scalar.activation name {}).bounds with
    | some (l,h) => .fixed (.band d.flat l h)
    | none => .fixed (.raw d.flat)
  | _ => .unknown

def square (i : Nat) : Fact → Fact
  | .fixed _ => .fixed (.square i)
  | _ => .unknown

def reduce : Fact → Fact
  | .fixed (.square i) => .fixed (.energy i false)
  | .fixed _ => .fixed (.raw true)
  | _ => .unknown

def invRoot : Fact → Fact
  | .fixed (.energy i true) => .fixed (.inverse i)
  | _ => .unknown

def fixedAdd : Data → Data → Data
  | .energy i _, .band _ l _ | .band _ l _, .energy i _ =>
    if 0 < l then .energy i true else .raw
  | _, _ => .raw

def plus (x y : Fact) : Fact :=
  match x, y with
  | .fixed d, .fixed e => .fixed (fixedAdd d e)
  | _, _ => match x.radius, y.radius with
    | some a, some b => .affine (a + b)
    | _, _ => .unknown

/-- Complementary weights share a scalar, not merely an interval. -/
def mix (x y : Fact) : Fact :=
  match x, y with
  | .part i a r, .part j b s =>
    if i = j ∧ a ≠ b then .affine (max r s) else plus x y
  | _, _ => plus x y

def neg : Fact → Fact
  | .fixed _ => .fixed .raw
  | .affine r => .affine r
  | _ => .unknown

def minus (i j : Nat) (x y : Fact) : Fact :=
  match x, y with
  | .fixed (.band _ l h), .fixed (.band true a b) =>
    if l = 1 ∧ h = 1 ∧ 0 ≤ a ∧ b ≤ 1 then .fixed (.complement j) else .fixed .raw
  | .affine r, .rank b => if i = b then .affine r else .unknown
  | _, _ => plus x (neg y)

def covers (c l h : Rat) : Bool :=
  decide (0 ≤ c ∧ 0 ≤ l ∧ l ≤ h ∧ h * c ≤ 2)

def fixedMul (i j : Nat) : Data → Data → Data
  | .inverse a, _ => if a = j then .key 1 else .raw
  | _, .inverse a => if a = i then .key 1 else .raw
  | .band true l h, .key c => if covers c l h then .scaled j else .raw
  | .key c, .band true l h => if covers c l h then .scaled i else .raw
  | _, _ => .raw

def scale (i : Nat) : Data → Fact → Fact
  | .band f l h, .affine r =>
    if f ∧ l = 0 ∧ h = 1 then .part i false r else .affine (max (-l) h * r)
  | .complement a, .affine r => .part a true r
  | .key c, .probe k b => if i = k ∧ covers c 1 1 then .rank b else .unknown
  | .scaled a, .probe k b => if a = k then .rank b else .unknown
  | _, _ => .unknown

def times (i j : Nat) : Fact → Fact → Fact
  | .fixed d, .fixed e => .fixed (fixedMul i j d e)
  | .fixed d, y => scale i d y
  | x, .fixed e => scale j e x
  | _, _ => .unknown

def dot (i j : Nat) : Fact → Fact → Fact
  | .fixed _, .fixed _ => .fixed (.raw true)
  | .fixed (.key _), .affine _ => .probe i j
  | .affine _, .fixed (.key _) => .probe j i
  | _, _ => .unknown

def permute (x : Fact) : Fact :=
  match x.radius with
  | some r => .affine r
  | none => .unknown

/-- A mask constant on each fibre selects an orthogonal direct sum. -/
def select (g x y : Fact) : Fact :=
  match g, x.radius, y.radius with
  | .fixed a, some r, some s => if a.flat then .affine (max r s) else .unknown
  | _, _, _ => .unknown

def step (get : Nat → Fact) : Op → Fact
  | .unknown => .unknown
  | .state => .affine 1
  | .slot f u b => .fixed (slot f u b)
  | .literal q => .fixed (.band true q q)
  | .alias i => get i
  | .permute i => permute (get i)
  | .select g i j => select (get g) (get i) (get j)
  | .sigmoid i => gate "sigmoid" (get i)
  | .tanh i => gate "tanh" (get i)
  | .neg i => neg (get i).forget
  | .square i => square i (get i)
  | .sum i => reduce (get i)
  | .invRoot i => invRoot (get i)
  | .add i j => mix (get i) (get j)
  | .sub i j => minus i j (get i).forget (get j).forget
  | .mul i j => times i j (get i).forget (get j).forget
  | .dot i j => dot i j (get i).forget (get j).forget

def push (fs : Array Fact) (op : Op) : Array Fact :=
  fs.push (step (fun i => fs.getD i .unknown) op)

def output (b : Body) : Fact :=
  (b.ops.toList.foldl push #[]).getD b.next .unknown

/-- Apply the same fibre calculus to a direct producer. Its inputs are
    unconstrained parameters, not slots of the recurrence. -/
def producer (t : Valued) (xs : Array Dims) (out dst : Dims) : Option Body := do
  let some (name, axis) := out.getLast? | none
  guard (out.map Prod.fst == dst.map Prod.fst && (t.labelsOf t.term.root).getLast? == some axis)
  let parse := fun n => match t.nd n with
    | .input i ls =>
      let dims := xs.getD i []
      if !ls.contains axis || ((dims.map Prod.snd).isSuffixOf ls &&
          dims.filter (·.2 == axis) == [(name, axis)]) then Op.slot (!ls.contains axis) none none
      else .unknown
    | _ => ordinary t axis n
  return ⟨axis, t.term.root, ((List.range t.term.nodes.size).map parse).toArray⟩

def unitBall (t : Valued) (xs : Array Dims) (out dst : Dims) : Bool :=
  match (producer t xs out dst).map output with
  | some (.fixed (.key 1)) => true
  | _ => false

def radius (b : Body) : Option Rat := do
  let r ← (output b).radius
  guard (0 ≤ r ∧ r ≤ 1)
  return r

/-- The extra premise asks about ports, not a caller-chosen norm bound. -/
structure Erasure where
  key : Nat
  strength : Option Nat

def Erasure.band (e : Erasure) (inputs : Array Port) : Option (Rat × Rat) :=
  match e.strength with
  | none => some (1, 1)
  | some i => (inputs.getD i {}).band

def erasureOK (inputs : Array Port) : Option Erasure → Bool
  | none => true
  | some e =>
    match (inputs.getD e.key {}).key, e.band inputs with
    | some (.guarded c), some (l, h) => covers c l h
    | _, _ => false

def check (t : Valued) (inputs : Array Port) (request : Option Erasure) :=
  if erasureOK inputs request then (body t inputs).bind radius else none

def reply : Protocol.Parser String := do
  let (t, xs, _) ← Valued.parseDims
  let ps ← xs.mapM fun features => do
    let key ← if ← Protocol.flag then do
      let (src, args, out) ← Valued.parseDims
      let bound ← if ← Protocol.flag then Key.guarded <$> Protocol.rat else pure Key.exactUnit
      pure (if unitBall src args.toArray out features then some bound else none)
    else pure none
    let band ← if ← Protocol.flag then some <$> (Prod.mk <$> Protocol.rat <*> Protocol.rat) else pure none
    pure (⟨band, key, features⟩ : Port)
  let request ← if ← Protocol.flag then do
    let i ← Protocol.nat
    let strength ← if ← Protocol.flag then some <$> Protocol.nat else pure none
    pure (some (Erasure.mk i strength))
  else pure none
  return match check t ps.toArray request with
  | some r => s!"{ScaleCodec.showInt r.num} {ScaleCodec.showInt r.den}"
  | none => "_"

end TensorEngine.Core.Transition
