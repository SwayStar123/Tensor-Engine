/- Design, compiled half: the multi-state recurrence's definitions for the verified core (Lean core only, no Mathlib).
   Statements over ℝ: `multistate_rec.lean`. Note: `multistate_rec.md`.

   NEVER COMPILED, and not compilable as one file: each part is written against master bbf02df8f5 with the edits
   marked "replaces" applied at its destination. The standalone part is built already:
   `formal/TensorEngine/Core/Rec.lean`, `formal/TensorEngine/Proofs/Core/Rec.lean`.

   Mechanical followers of the new `Node.recur`, not written here: `Node.labels`, `Node.operands` (`args`),
   `selsBelow`, `arcs`, `ReadsApi.node`, `PrimCheck/Term.lean:50`, `Proofs/Core/Term.lean:488,657`; in `Core/Degree`
   the wire of `run` (weights and gradings), `ray` and `tokensOf` (a `signal` token).

   Python deleted: parts 1-3 none (del_c: step 1 adds 50-70 lines, step 2 40-80). Part 4, with the reader that
   calls it (del_c step 3): 433 with every non-spectral class and the interface, 811 with `symbolic_betas.py` (243)
   and `damped.py` (88); 165 in SGD / Adam / amsgrad / RMSprop alone. `maxBound` and `Sched` serve step 4: the 17
   lines of reader refusals (`stock_reading.py:90-106`).

   Open (dropped from the first draft or not designed; `multistate_rec.md` section 7):
   - `send`'s recurrence arm over several carries, and the read-analysis soundness with declared inits.
   - The feedback-grading uniqueness rule. `recurFact` proves a true identity at any passing grading; until the rule
     is stated the reader reports no degree for a recurrence with a `feedback` carry.
   - `Input.grade` and `Input.damping` as moment pairs; the composition of carry filters into `Input.momentum`,
     `step`, `bounds`; a schedule scalar's node as `Gaps` or `Sched`.
   - Refusing `slow` at a literal ratio or `hybrid` at a ratio shared between roles: both tighten shipped behaviour.
   - `ema_variance_nonneg` (centred RMSprop's root): it verifies nothing shipped and lifts no refusal.
   - Per-site eps lists (`Site`): proposer-side; the statement is `exact_sound` at `Weights.leaf`.
   - `maxBound`'s divergence direction; polynomial rates; `Sched` sums and quotients. -/

/-! ## 1. `Core/Step.lean` -/

namespace TensorEngine.Core.Step

/-- A sign leaf's value at `x < 0`, at `0`, at `0 < x`. The one list of their names. -/
def sign : String → Option (Bool × Bool × Bool)
  | "positive" => some (false, false, true)
  | "negative" => some (true, false, false)
  | "nonnegative" => some (false, true, true)
  | "nonpositive" => some (true, true, false)
  | _ => none

/-- Replaces `leaf` (`Core/Step.lean:13`): its first arm reads `sign`. -/
def leaf (fn : String) : Option Leaf :=
  if (sign fn).isSome then some ⟨0, 0, 1⟩ else match fn with
    | "floor" => some ⟨1, -1, 0⟩
    | "ceil" => some ⟨1, 0, 1⟩
    | "round" => some ⟨1, -1/2, 1/2⟩
    | "trunc" => some ⟨1, -1, 1⟩
    | _ => none

end TensorEngine.Core.Step

/-! ## 2. `Core/Term.lean` -/

namespace TensorEngine.Core.Term

/-- One state: its slot, its value before the first step, its value after a step (node indices). `zero`: the init is
    the literal 0, as the wire says (the read wire holds no values; `Degree.zerosOk` checks it on the valued one). -/
structure Carry where
  slot : Nat
  init : Nat
  next : Nat
  zero : Bool
  deriving Repr, Inhabited, DecidableEq

/- Replaces `Node.recur` (`Core/Term.lean:85`), in place:
     | recur (ls : List Nat) (args : List Nat) (carries : List Carry) (at_ : List Nat) (out along : Nat)
   `along`: the label the steps run along, in place of the first `position` label of `ls`. -/

namespace Recur

/-- `Node.refs`' arm (`Core/Term.lean:493`): every node a recurrence names, so `Node.valid`'s `refs.all (· < i)`
    bounds them all. -/
def refs (args : List Nat) (carries : List Carry) (at_ : List Nat) (out : Nat) : List Nat :=
  args ++ at_ ++ out :: carries.flatMap fun c => [c.slot, c.init, c.next]

/-- The slots whose state is zero before the first step: `send` passes them to `below`. -/
def zeroSlots (carries : List Carry) : List Nat := (carries.filter (·.zero)).map (·.slot)

end Recur

/-- The stream operand of slot `n`, in the first recurrence naming it. -/
def streamOf (t : Term) (n : Nat) : Option Nat :=
  t.nodes.toList.findSome? fun nd => match nd with
    | .recur _ args _ at_ _ _ => (at_.zip args).lookup n
    | _ => none

/-- The carry of slot `n`, in the first recurrence naming it. -/
def carryOf (t : Term) (n : Nat) : Option Carry :=
  t.nodes.toList.findSome? fun nd => match nd with
    | .recur _ _ carries _ _ _ => carries.find? (·.slot == n)
    | _ => none

/-- Replaces `below` (`Core/Term.lean:179`): a recurrence's body is entered, and a product with a zero state passes
    only to its zero-state factors. -/
def below (t : Term) (roots : List Nat) (zero : List Nat := []) : List Nat :=
  (List.range t.nodes.size).foldr (fun n seen =>
    if !seen.contains n then seen else
    let args := match node t n with
      | .co _ "mul" args => if args.any zero.contains then args.filter zero.contains else args
      | .recur _ args carries _ out _ => args ++ out :: carries.flatMap fun c => [c.init, c.next]
      | nd => nd.operands
    args ++ seen) roots

/-- `Node.valid`'s arm (`Core/Term.lean:535`). Each slot is a slot node off `along`, owned by this recurrence alone
    in this one role; a stream runs along `along` and precedes its slot, an init precedes its slot (the scan has the
    operand's fact when it reaches the slot) and reads no slot of the recurrence, nested bodies included. -/
def Recur.valid (t : Term) (args : List Nat) (carries : List Carry) (at_ : List Nat) (along : Nat) : Bool :=
  let slots := carries.map (·.slot) ++ at_
  let within := fun a s => (node t a).labels.all (node t s).labels.contains
  args.length == at_.length &&
  slots.all (fun s => match node t s with | .slot ls => !ls.contains along | _ => false) &&
  (at_.zip args).all (fun (s, a) => streamOf t s == some a && a < s && (node t a).labels.contains along) &&
  carries.all fun c =>
    carryOf t c.slot == some c && streamOf t c.slot == none && c.init < c.slot &&
    within c.init c.slot && within c.next c.slot && !(below t [c.init]).any slots.contains

end TensorEngine.Core.Term

/-! ## 3. `Core/Degree.lean` -/

namespace TensorEngine.Core.Degree

open Term

/-- A weight per scaled quantity, in place of `Slot`'s indicator: input `j` scales by `c ^ input j`, every parameter
    by `c ^ param`, buffer leaf `n` by `c ^ leaf n` (an eps: the weight at which `read` is exact is its degree). -/
structure Weights where
  input : Nat → Rat
  param : Rat := 0
  leaf : Nat → Rat := fun _ => 0

/-- The wire's slots (`Slot`, `Core/Degree.lean:12`) as weights. -/
def Weights.ofSlot : Slot → Weights
  | some i => {input := fun j => if j = i then 1 else 0}
  | none => {input := fun _ => 0, param := 1}

/-- A proposed degree per state slot. Untrusted: `recurFact` checks it. -/
abbrev Grading := Nat → Option Rat

/-- Which side dominates at each site (an addition, an extremum, a state slot with a constant init), by node. -/
abbrev Dominance := Nat → Bool

/-- Replaces `Function` (`Core/Degree.lean:38`). -/
inductive Function where
  | basic (f : Fn)
  | power | inv | leaky | other
  | sign (neg zero pos : Bool)

/-- Replaces `function` (`:42`). -/
def function (fn : String) (attr : Val) : Function :=
  match Fn.ofName fn, Step.sign fn with
  | some f, _ => .basic f
  | none, some (a, z, p) => .sign a z p
  | none, none =>
    if fn == "clamp" && attr == .lit 0 then .basic .relu
    else if fn == "pow" then .power
    else if fn == "reciprocal" then .inv
    else if fn == "sqrt0" then .basic .sqrt
    else if fn == "leaky_relu" then .leaky
    else .other

/-- Replaces `unary` (`:55`): a sign leaf is invariant at any operand degree. -/
def unary (x : Rat) : Function → Fact
  | .basic .sq => known (x * 2)
  | .basic .sqrt => known (x * (1/2))
  | .basic .rsqrt => known (x * (-(1/2)))
  | .inv => known (-x)
  | .basic .abs | .basic .relu | .basic .neg | .basic .identity | .leaky => known x
  | .sign .. => known 0
  | _ => fixed x

/-- Replaces `binary` (`:63`): `max` and `min` take `plus`'s facts (a positive factor commutes with both). -/
def binary (dominant : Bool) (a b : Fact) (x y : Rat) : Function → Fact
  | .basic .mul => known (x + y)
  | .basic .div => known (x - y)
  | .basic .add | .basic .max | .basic .min => plus dominant a b x y
  | .basic .sub => equal x y
  | .power => match b.literal with
    | some q => known (x * q)
    | none => if x = 0 then fixed y else {}
  | _ => if x = 0 then fixed y else {}

/-- `where`'s branches, of degrees `x` and `y`: a literal-zero branch takes the other's degree. -/
def pick (a b : Fact) (x y : Rat) : Fact :=
  if a.literal = some 0 then known y else if b.literal = some 0 then known x else equal x y

/-- Replaces `coordinate` (`:73`): a `where` whose condition has degree 0 (its value does not move) reads `pick`. -/
def coordinate (dominant : Bool) (fn : Function) (get : Nat → Fact) : List Nat → Fact
  | [a] => match (get a).degree with
    | some x => unary x fn
    | none => {}
  | [a, b] => match (get a).degree, (get b).degree with
    | some x, some y => binary dominant (get a) (get b) x y fn
    | _, _ => {}
  | [p, a, b] => match fn, (get a).degree, (get b).degree with
    | .basic .where, some x, some y => if (get p).degree == some 0 then pick (get a) (get b) x y else {}
    | _, _, _ => if [p, a, b].all (fun n => (get n).degree == some 0) then known 0 else {}
  | args => if args.all fun a => (get a).degree == some 0 then known 0 else {}

/-- The init edge's shift when an init of fact `init` starts a state of degree `d` (`none`: refused). Zero has every
    degree; a constant is rescaled, as an addition's constant operand is. -/
def admit (init : Fact) (d : Rat) : Option Rat :=
  if init.literal = some 0 then some 0
  else match init.degree with
    | some x => if x = d then some 0 else if init.constant then some (x - d) else none
    | none => none

/-- `transfer`'s `.slot` arm. A stream slot has its operand's degree and nothing else of its fact. A state slot has
    its proposed degree, with the init shift on its node; built on a nonzero constant init it is the constant side
    where the constant dominates. -/
def slotFact (t : Term) (γ : Grading) (dominant : Bool) (get : Nat → Fact) (n : Nat) : Fact :=
  match streamOf t n, carryOf t n, γ n with
  | some a, _, _ => {degree := (get a).degree}
  | none, some c, some d =>
    match admit (get c.init) d with
    | some s =>
      {degree := some d, shift := (s, 0),
       constant := dominant && (get c.init).constant && (get c.init).literal != some 0}
    | none => {}
  | _, _, _ => {}

/-- Every carry keeps its proposed degree over one step and admits its init. -/
def graded (γ : Grading) (get : Nat → Fact) (carries : List Carry) : Bool :=
  carries.all fun c => match γ c.slot with
    | some d => (get c.next).degree == some d && (admit (get c.init) d).isSome
    | none => false

/-- `transfer`'s `.recur` arm: the output's degree, when the grading passes. -/
def recurFact (γ : Grading) (get : Nat → Fact) (carries : List Carry) (out : Nat) : Fact :=
  if graded γ get carries then {degree := (get out).degree} else {}

/-- The weight of a supplied leaf (0: none). -/
def leafWeight (t : Diagram) (w : Weights) (n : Nat) : Rat :=
  match t.nd n, t.val n with
  | .leaf _, .param => w.param
  | .leaf _, .buffer => w.leaf n
  | _, _ => 0

/-- Replaces `transfer` (`:115`). New: the weights, the `.slot` and `.recur` arms, the dominance by node. -/
def transfer (t : Diagram) (w : Weights) (γ : Grading) (dominant : Dominance) (get : Nat → Fact) (n : Nat) : Fact :=
  match t.nd n with
  | .input j _ => known (w.input j)
  | .leaf _ => match t.val n with
    | .param => known (leafWeight t w n)
    | .lit q => {degree := some 0, literal := some q, constant := true}
    | .buffer => {degree := some (leafWeight t w n), constant := t.tag n == .const}
    | .factor => known 0
    | _ => {}
  | .draw _ | .shape .. | .table .. => known 0
  | .pred .. => match t.val n with
    | .pred _ => known 0
    | _ => {}
  | .stop _ a => {degree := (get a).degree}
  | .slot _ => slotFact t.term γ (dominant n) get n
  | .recur _ _ carries _ out _ => recurFact γ get carries out
  | .co _ name args => coordinate (dominant n) (function name (t.val n)) get args
  | .ein _ args => {degree := total get args}
  | .red _ _ a _ => match (get a).degree with
    | some x => reduction t n x
    | none => {}
  | .move _ es =>
    if movable (t.val n) (t.tag n) then {degree := common (es.map fun e => (get e.1).degree)} else {}
  | .sel _ _ a => if (get a).degree == some 0 then known 0 else {}
  | _ => {}

/-- Replaces `scan` (`:139`). -/
def scan (t : Diagram) (w : Weights) (γ : Grading) (dominant : Dominance) : Array Fact :=
  (List.range t.term.nodes.size).foldl
    (fun ds n => ds.push (transfer t w γ dominant (ds.getD · {}) n)) #[]

/-- Replaces `profile` (`:147`). A mixed regime (Adagrad's two constants) is asked here. -/
def profile (t : Diagram) (w : Weights) (γ : Grading) (dominant : Dominance) : Option Profile := do
  let ds := scan t w γ dominant
  let d ← (ds.getD t.term.root {}).degree
  return ⟨d, ds.map (·.shift)⟩

/-- Replaces `Answer` (`:152`). `signal`: the signal profile alone, where the dominant one fails. -/
inductive Answer where
  | exact (d : Rat)
  | floor (signal dominant : Profile)
  | signal (signal : Profile)

/-- Replaces `read` (`:156`). `γ false`: the signal regime's grading, `γ true` the dominant one's. -/
def read (t : Diagram) (w : Weights) (γ : Bool → Grading) : Option Answer := do
  let a ← profile t w (γ false) (fun _ => false)
  if a.shifts.all (· == (0,0)) then return .exact a.degree
  match profile t w (γ true) (fun _ => true) with
  | some b => return .floor a b
  | none => return .signal a

/-- The valued wire agrees with each carry's zero flag. Joins `run`'s `valid` (`:245`). -/
def zerosOk (t : Valued) : Bool :=
  t.term.nodes.toList.all fun nd => match nd with
    | .recur _ _ carries _ _ _ => carries.all fun c => !c.zero || t.val c.init == .lit 0
    | _ => true

end TensorEngine.Core.Degree

/-! ## 4. `Core/TimeCarry.lean` (new; imports `Core/Term`, `Core/TimeProgram`) -/

namespace TensorEngine.Core.Time

/-- How a carry updates, read off its `next` (node indices). -/
inductive CarryKind where
  -- next = ratio · slot + gain · x (`none`: the factor 1); ratio and gain read no slot
  | affine (ratio gain : Option Nat) (x : Nat)
  -- next = max (ratio · slot) x; ratio reads no slot
  | extremum (ratio : Option Nat) (x : Nat)
  -- in both, x reads no state that reads the carry: the filter is of a sequence the carry does not feed
  | schedule                        -- next reads no stream and no other state
  | feedback                        -- anything else: Degree may still answer, the filter reading refuses
  deriving Repr, BEq

/-- `n` as the slot times a factor: the factor (`some none`: `n` is the slot). -/
def scaled (t : Term.Term) (slot n : Nat) : Option (Option Nat) :=
  if n == slot then some none else
  match Term.node t n with
  | .co _ "mul" [a, b] => if b == slot then some (some a) else if a == slot then some (some b) else none
  | _ => none

/-- The slots whose state reads `slot`'s through any chain of carries, itself included. -/
def dependents (t : Term.Term) (carries : List Term.Carry) (slot : Nat) : List Nat :=
  (List.range carries.length).foldl (fun seen _ =>
    (carries.filter fun c => (Term.below t [c.next]).any seen.contains).map (·.slot) ++ seen) [slot]

def carryKind (t : Term.Term) (carries : List Term.Carry) (at_ : List Nat) (c : Term.Carry) : CarryKind :=
  let slots := carries.map (·.slot) ++ at_
  let free := fun (r : Option Nat) => r.all fun n => !(Term.below t [n]).any slots.contains
  -- the sequence a carry filters or bounds reads no state that reads the carry
  let outside := fun n => !(Term.below t [n]).any (dependents t carries c.slot).contains
  -- `q` as gain · x, the gain reading no slot
  let split : Nat → Option Nat × Nat := fun q => match Term.node t q with
    | .co _ "mul" [g, x] =>
      if free (some g) && outside x then (some g, x)
      else if free (some x) && outside g then (some x, g) else (none, q)
    | _ => (none, q)
  let affine := fun (r : Option Nat) (q : Nat) =>
    if free r && outside (split q).2 then CarryKind.affine r (split q).1 (split q).2 else CarryKind.feedback
  match Term.node t c.next with
  | .co _ "add" [p, q] => match scaled t c.slot p, scaled t c.slot q with
    | some r, _ => affine r q
    | none, some r => affine r p
    | none, none => .feedback
  | .co _ "max" [p, x] => match scaled t c.slot p, scaled t c.slot x with
    | some r, _ => if free r && outside x then .extremum r x else .feedback
    | none, some r => if free r && outside p then .extremum r p else .feedback
    | none, none => .feedback
  | _ => if (Term.below t [c.next]).all (fun n => n == c.slot || !slots.contains n) then .schedule else .feedback

/-- An affine carry's filter on its sequence: h_k = gain · ratio ^ k (`Filter.isEma`'s encoding at ratio 1 - g). -/
def solved (ratio gain : Gaps) : Filter := ⟨[gain], [(gain, ratio)]⟩

/-- What the step divides by: the divisors at or below `out`, and everything below them. -/
def divisors (t : Term.Term) (out : Nat) : List Nat :=
  Term.below t ((Term.below t [out]).filterMap fun n => match Term.node t n with
    | .co _ "div" [_, b] => some b
    | .co _ fn [a] => if fn == "rsqrt" || fn == "reciprocal" then some a else none
    | _ => none)

/-- A carry the step divides by runs on the second clock; any other on the first. -/
def normaliser (t : Term.Term) (out : Nat) (c : Term.Carry) : Bool :=
  (divisors t out).contains c.next || (divisors t out).contains c.slot

/-- The memory classes a group may declare for a step (`normalised`: some carry is a `normaliser`). It is
    `checked_memory_class` (`calculus.py:442`) and no more: the hybrid clock is a second moment's. -/
def admissible (m : Program.Memory) (normalised : Bool) : Bool := m != .hybrid || normalised

/-- `C` with `Σ_k |a_k| / ρ ^ k ≤ C`: a numerator filter against a decayed running max (`none`: `ρ ≤ 0`, or a tail
    ratio not below `ρ`). -/
def maxBound (a : RFilter) (ρ : Rat) : Option Rat :=
  if 0 < ρ && a.tails.all (fun t => magnitude t.2 < ρ) then
    some (((List.range a.heads.length).map fun k => magnitude (a.weight k) / ρ ^ k).sum +
      (a.tails.map fun t => magnitude t.1 * (magnitude t.2 / ρ) ^ a.heads.length / (1 - magnitude t.2 / ρ)).sum)
  else none

/-- A schedule scalar at rational settings: its first values, then a limit approached geometrically. -/
structure Sched where
  heads : List Rat
  limit : Rat
  ratio : Rat
  bound : Rat
  deriving Repr

/-- A bias correction, `1 / (1 - β ^ (t + 1))` at step `t`. -/
def Sched.debias (β : Rat) : Sched := ⟨[], 1, β, β / (1 - β)⟩

/-- One more explicit value. -/
def Sched.pad (s : Sched) (v : Rat) : Sched := {s with heads := s.heads ++ [v]}

/-- The product of two scalars with as many explicit values. -/
def Sched.mul (a b : Sched) : Sched :=
  ⟨List.zipWith (· * ·) a.heads b.heads, a.limit * b.limit, if a.ratio < b.ratio then b.ratio else a.ratio,
   a.bound * magnitude b.limit + magnitude a.limit * b.bound + a.bound * b.bound⟩

/-- What a step program supplies of `Program.Input` (`Core/TimeProgram.lean:53-93`); every other field is the
    model's or the run's. -/
structure StepReading where
  momentum : Option Filter
  step : Option Filter
  bounds : List (Filter × Filter)
  separateDamping : Bool
  secondCorrected : Bool
  corrected : Bool
  uncorrected : Bool
  grade : Option Program.Grade
  damping : List Program.Grade

def StepReading.onto (r : StepReading) (i : Program.Input) : Program.Input :=
  { i with
    momentum := r.momentum, step := r.step, bounds := r.bounds, separateDamping := r.separateDamping,
    secondCorrected := r.secondCorrected, corrected := r.corrected, uncorrected := r.uncorrected,
    grade := r.grade, damping := r.damping }

end TensorEngine.Core.Time
