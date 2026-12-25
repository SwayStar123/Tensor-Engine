/- Statements for the multi-state recurrence (`docs/research/multistate_rec.md`), for lead 2bf2b201.

   NEVER COMPILED: written on a machine that runs no Lean. Expect elaboration fixes. Every proof is `sorry`.
   It sits outside `formal/` on purpose: an unimported file under `formal/TensorEngine` fails the orphan test, and a
   `sorry` in a built module fails the claims suite. Destinations: part A `Core/Term.lean`, parts B and C
   `Core/Degree.lean` with `Proofs/Core/Degree.lean`, part D `Core/StepBound.lean`, `Core/TimeFilter.lean` and
   their proofs. -/
import TensorEngine.Core.Degree
import TensorEngine.Core.TimeProgram
import Mathlib.Analysis.SpecialFunctions.Pow.Real

noncomputable section

/-! ## A. The node -/

namespace TensorEngine.Core.Term

/-- One state: its slot, its value before the first step, its value after a step (node indices). -/
structure Carry where
  slot : Nat
  init : Nat
  next : Nat
  deriving Repr, Inhabited, BEq

/-- `Node.recur`'s new fields. -/
structure Recur where
  labels : List Nat
  args : List Nat
  carries : List Carry
  at_ : List Nat
  out : Nat
  along : Nat
  deriving Repr, Inhabited

def Recur.slots (r : Recur) : List Nat := r.carries.map (·.slot)

/-- `i`: the recurrence's own node index. A stream precedes its slot and an init its slot, so a forward scan has the
    operand's fact when it reaches the slot; no slot of the recurrence is below an init. -/
def Recur.valid (t : Term) (i : Nat) (r : Recur) : Bool :=
  let isSlot := fun a => match node t a with | .slot _ => true | _ => false
  let every := r.slots ++ r.at_
  let within := fun a s => (node t a).labels.all fun l => (node t s).labels.contains l
  every.all isSlot && every.eraseDups.length == every.length &&
  r.args.length == r.at_.length && !r.args.isEmpty && r.out < i &&
  (r.args.zip r.at_).all (fun p => p.1 < p.2) &&
  r.carries.all fun c =>
    c.init < c.slot && c.next < i && within c.init c.slot && within c.next c.slot &&
    !(node t c.slot).labels.contains r.along &&
    !(below t [c.init]).any every.contains

/-- The slots whose state is zero before the first step: the only ones `below`'s zero-state blocking may name. -/
def Recur.zeroSlots (literalZero : Nat → Bool) (r : Recur) : List Nat :=
  (r.carries.filter fun c => literalZero c.init).map (·.slot)

end TensorEngine.Core.Term

/-! ## B. Unrolling -/

namespace TensorEngine.Core.Rec

/-- The states before step `t`: `σ` all the carries, `ι` the streams' values at one step. -/
def states {σ ι : Type} (init : σ) (step : Nat → σ → ι → σ) (x : Nat → ι) : Nat → σ
  | 0 => init
  | t + 1 => step t (states init step x t) (x t)

/-- The output at step `t`. -/
def output {σ ι ο : Type} (init : σ) (step : Nat → σ → ι → σ) (out : Nat → σ → ι → ο) (x : Nat → ι) (t : Nat) : ο :=
  out t (states init step x t) (x t)

/-- The whole run commutes with an action when the init and one step do. `step'`, `init'` are the adjusted program
    (the shifts applied); with no shift they are `step`, `init`. This is the induction the `recur` case rests on. -/
theorem states_equivariant {σ ι : Type} (act : σ → σ) (actIn : ι → ι) (init init' : σ)
    (step step' : Nat → σ → ι → σ) (x : Nat → ι)
    (h0 : init = act init')
    (hs : ∀ t s u, step t (act s) (actIn u) = act (step' t s u)) :
    ∀ t, states init step (fun k => actIn (x k)) t = act (states init' step' x t) := by
  sorry

end TensorEngine.Core.Rec

/-! ## C. Degree -/

namespace TensorEngine.Core.Degree

open Term

/-- A weight per scaled quantity, in place of `Slot`'s indicator: input `j` scales by `c ^ input j`, every parameter
    occurrence by `c ^ param`. -/
structure Weights where
  input : Nat → Rat
  param : Rat := 0

def Weights.ofSlot : Slot → Weights
  | some i => {input := fun j => if j = i then 1 else 0}
  | none => {input := fun _ => 0, param := 1}

/-- Which side dominates at each site (an addition, an extremum, a state slot with a constant init). -/
abbrev Regime := Nat → Bool

/-- A proposed degree per state slot. Untrusted: the scan checks it. -/
abbrev Grading := Nat → Option Rat

/-- Case 1: the sign leaves are invariant under a positive rescaling of their argument. -/
def signLeaf (fn : String) : Bool := ["positive", "negative", "nonnegative", "nonpositive"].contains fn

def signLeafValue : String → ℝ → ℝ
  | "positive" => fun u => if 0 < u then 1 else 0
  | "negative" => fun u => if u < 0 then 1 else 0
  | "nonnegative" => fun u => if 0 ≤ u then 1 else 0
  | "nonpositive" => fun u => if u ≤ 0 then 1 else 0
  | _ => fun _ => 0

theorem signLeaf_sound (fn : String) {c : ℝ} (hc : 0 < c) (u : ℝ) :
    signLeafValue fn (c * u) = signLeafValue fn u := by
  sorry

/-- Case 2: `max` and `min` take `plus`'s facts. A positive factor commutes with both. -/
def extremum (dominant : Bool) (a b : Fact) (x y : Rat) : Fact := plus dominant a b x y

theorem extremum_sound {c : ℝ} (hc : 0 < c) (x y d : ℚ) (u v : ℝ) :
    max (c ^ (x : ℝ) * u) (c ^ (y : ℝ) * v) =
        c ^ (d : ℝ) * max (c ^ ((x - d : ℚ) : ℝ) * u) (c ^ ((y - d : ℚ) : ℝ) * v) ∧
    min (c ^ (x : ℝ) * u) (c ^ (y : ℝ) * v) =
        c ^ (d : ℝ) * min (c ^ ((x - d : ℚ) : ℝ) * u) (c ^ ((y - d : ℚ) : ℝ) * v) := by
  sorry

/-- Case 3: the signal profile alone answers when the dominant one fails. -/
inductive Reading where
  | exact (d : Rat)
  | floor (signal dominant : Profile)
  | signal (signal : Profile)

/-- Case 4: `where` with a condition of degree 0 (`a`, `b` its branches, of degrees `x`, `y`). -/
def pick (a b : Fact) (x y : Rat) : Fact :=
  if a.literal = some 0 then known y else if b.literal = some 0 then known x else equal x y

theorem pick_sound {c : ℝ} (hc : 0 < c) (d : ℚ) (k : Bool) (u v : ℝ) :
    (if k then c ^ (d : ℝ) * u else c ^ (d : ℝ) * v) = c ^ (d : ℝ) * (if k then u else v) ∧
    (if k then (0 : ℝ) else c ^ (d : ℝ) * v) = c ^ (d : ℝ) * (if k then 0 else v) := by
  sorry

/-- The init edge's shift when an init of fact `init` starts a state of degree `d` (`none`: refused). Zero has every
    degree; a constant is rescaled, as an addition's constant operand is. -/
def admit (init : Fact) (d : Rat) : Option Rat :=
  if init.literal = some 0 then some 0
  else match init.degree with
    | some x => if x = d then some 0 else if init.constant then some (x - d) else none
    | none => none

/-- A recurrence's slots: a stream slot's operand, a state slot's carry. -/
structure Roles where
  stream : Nat → Option Nat
  carry : Nat → Option Carry

/-- `transfer`'s `.slot` case. A state built on a constant init stays the constant side where the constant dominates. -/
def slotFact (roles : Roles) (γ : Grading) (dominant : Regime) (get : Nat → Fact) (n : Nat) : Fact :=
  match roles.stream n, roles.carry n, γ n with
  | some a, _, _ => get a
  | none, some c, some d =>
    match admit (get c.init) d with
    | some s => {degree := some d, constant := dominant n && (get c.init).constant, shift := (s, 0)}
    | none => {}
  | _, _, _ => {}

/-- `transfer`'s `.recur` case: the output's degree, when every carry keeps its proposed degree. -/
def recurFact (γ : Grading) (get : Nat → Fact) (r : Recur) : Fact :=
  if r.carries.all (fun c => match γ c.slot with
      | some d => (get c.next).degree == some d && (admit (get c.init) d).isSome
      | none => false)
  then {degree := (get r.out).degree} else {}

/-- The scaled environment at weights `w`. -/
def scaleW (t : Diagram) (w : Weights) (c : ℝ) (e : Env ℝ) : Env ℝ :=
  { e with
    input := fun j xs => c ^ (w.input j : ℝ) * e.input j xs
    leaf := fun n xs => match t.nd n, t.val n with
      | .leaf _, .param => c ^ (w.param : ℝ) * e.leaf n xs
      | _, _ => e.leaf n xs }

/- Targets, once `transfer`, `scan`, `profile`, `read` take `(w : Weights) (γ : Grading) (dominant : Regime)` and
   `Proofs.Core.Degree.step` evaluates `.recur` by `Rec.states` (a slot's adjusted init is `c ^ shift.1 * init`):

   theorem exact_sound (ht : Domain t) (ctx : Context) (h : read t w γ = some (.exact d)) (hc : 0 < c) :
       eval t ctx (scaleW t w c e) = c ^ (d : ℝ) • eval t ctx e

   theorem floor_sound (ht : Domain t) (ctx : Context) (h : read t w γ = some (.floor a b)) (hc : 0 < c) :
       ∀ p ∈ [a, b], eval t ctx (scaleW t w c e) = c ^ (p.degree : ℝ) • evaluate t ctx e c (p.shifts.getD · (0, 0))

   theorem signal_sound (ht : Domain t) (ctx : Context) (h : read t w γ = some (.signal a)) (hc : 0 < c) :
       eval t ctx (scaleW t w c e) = c ^ (a.degree : ℝ) • evaluate t ctx e c (a.shifts.getD · (0, 0))

   At `w = Weights.ofSlot i` and a term with no `recur` these are today's `exact_sound` and `floor_sound`. -/

/-- An eps site: the node, its constant operand (a slot's init), and the degree of the quantity the constant meets. -/
structure Site where
  node : Nat
  constant : Nat
  degree : Rat
  deriving Repr

/-- The sites of a signal profile: its nonzero shifts. The constant side is the one rescaled down. `operands n`: an
    addition's or extremum's two operands, a state slot's init twice. -/
def sites (operands : Nat → Option (Nat × Nat)) (p : Profile) : List Site :=
  (List.range p.shifts.size).filterMap fun n =>
    let s := p.shifts.getD n (0, 0)
    match operands n with
    | some (a, b) =>
      if s.1 != 0 then some ⟨n, a, -s.1⟩ else if s.2 != 0 then some ⟨n, b, -s.2⟩ else none
    | none => none

end TensorEngine.Core.Degree

/-! ## D. Time -/

namespace TensorEngine.Core.Time

open TensorEngine.Core.Rec

/-- How a carry updates. `x`: the node of the sequence it filters or bounds. -/
inductive Kind where
  | affine (ratio gain : Gaps) (x : Nat)     -- next = ratio · slot + gain · x; x reads no state of its component
  | extremum (ratio : Gaps) (x : Nat)        -- next = max (ratio · slot) x
  | schedule                                 -- no stream below next
  | feedback                                 -- anything else
  deriving Repr

/-- An affine carry's filter on its sequence: h_k = gain · ratio ^ k. -/
def solved (ratio gain : Gaps) : Filter := ⟨[gain], [(gain, ratio)]⟩

def rsolved (r b : Rat) : RFilter := ⟨[b], [(b, r)]⟩

/-- The recurrence tie: the state after `t` steps is the truncated filter on the sequence, plus the init's decay. -/
theorem solved_unroll (r b : ℚ) (s₀ : ℝ) (x : ℕ → ℝ) (t : ℕ) :
    states s₀ (fun _ s u => (r : ℝ) * s + (b : ℝ) * u) x t =
      (r : ℝ) ^ t * s₀ + ∑ k ∈ Finset.range t, (((rsolved r b).weight k : ℚ) : ℝ) * x (t - 1 - k) := by
  sorry

/-- A first-step gain `b₀` (SGD's dampening: `b₀ = 1`, `b = 1 - τ`) adds one decaying head. -/
theorem solved_unroll_first (r b b₀ : ℚ) (x : ℕ → ℝ) (t : ℕ) (ht : 0 < t) :
    states 0 (fun k s u => (r : ℝ) * s + (if k = 0 then (b₀ : ℝ) else (b : ℝ)) * u) x t =
      (∑ k ∈ Finset.range t, (((rsolved r b).weight k : ℚ) : ℝ) * x (t - 1 - k)) +
        ((b₀ : ℝ) - (b : ℝ)) * (r : ℝ) ^ (t - 1) * x 0 := by
  sorry

/-- An EMA's partial sum: what a bias correction divides by. -/
theorem ema_partial_sum (β : ℝ) (t : ℕ) :
    ∑ k ∈ Finset.range t, (1 - β) * β ^ k = 1 - β ^ t := by
  sorry

/-- A running extremum is at least every decayed earlier entry (amsgrad: `ρ = 1`). -/
theorem extremum_ge (ρ : ℝ) (hρ : 0 ≤ ρ) (s₀ : ℝ) (x : ℕ → ℝ) (t k : ℕ) (hk : k < t) :
    ρ ^ k * x (t - 1 - k) ≤ states s₀ (fun _ s u => max (ρ * s) u) x t := by
  sorry

/-- A numerator filter against a decayed running max of the absolute values (Adamax): bounded when
    `Σ |a_k| / ρ ^ k` is. For a geometric numerator of ratio `r` that is `|r| < ρ`. -/
theorem max_bound (a : ℕ → ℝ) (ρ C : ℝ) (hρ : 0 < ρ)
    (hC : ∀ t, ∑ k ∈ Finset.range t, |a k| / ρ ^ k ≤ C) (x : ℕ → ℝ) (t : ℕ) :
    |∑ k ∈ Finset.range t, a k * x (t - 1 - k)| ≤
      C * states 0 (fun _ s u => max (ρ * s) |u|) x t := by
  sorry

/-- The root of a difference of two filters on one sequence is real when the weights are nonnegative and sum to at
    most one (centred RMSprop: `StepBound`'s `bounded c` with `c ≤ 1`). -/
theorem ema_variance_nonneg (w : ℕ → ℝ) (hw : ∀ k, 0 ≤ w k) (t : ℕ)
    (h1 : ∑ k ∈ Finset.range t, w k ≤ 1) (x : ℕ → ℝ) :
    (∑ k ∈ Finset.range t, w k * x k) ^ 2 ≤ ∑ k ∈ Finset.range t, w k * x k ^ 2 := by
  sorry

/-- A schedule scalar at rational settings: its first values, then a limit approached geometrically. -/
structure Sched where
  heads : List Rat
  limit : Rat
  ratio : Rat
  bound : Rat
  deriving Repr

def Sched.Holds (s : Sched) (σ : ℕ → ℝ) : Prop :=
  (∀ t, t < s.heads.length → σ t = ((s.heads.getD t 0 : ℚ) : ℝ)) ∧
  ∀ t, s.heads.length ≤ t → |σ t - (s.limit : ℝ)| ≤ (s.bound : ℝ) * (s.ratio : ℝ) ^ t

/-- A bias correction at step `t + 1`. -/
theorem debias_holds (β : ℚ) (h0 : 0 ≤ β) (h1 : β < 1) :
    Sched.Holds ⟨[], 1, β, β / (1 - β)⟩ (fun t => 1 / (1 - (β : ℝ) ^ (t + 1))) := by
  sorry

theorem Sched.mul_holds (a b : Sched) (σ τ : ℕ → ℝ) (ha : a.Holds σ) (hb : b.Holds τ)
    (hl : a.heads.length = b.heads.length) (hr : 0 ≤ a.ratio ∧ a.ratio ≤ 1 ∧ 0 ≤ b.ratio ∧ b.ratio ≤ 1)
    (hn : 0 ≤ a.bound ∧ 0 ≤ b.bound) :
    Sched.Holds
      ⟨(a.heads.zip b.heads).map (fun p => p.1 * p.2), a.limit * b.limit, max a.ratio b.ratio,
        a.bound * |b.limit| + |a.limit| * b.bound + a.bound * b.bound⟩
      (fun t => σ t * τ t) := by
  sorry

/-- A stateful ratio: a gap symbol or a literal. -/
inductive Ratio where
  | gap (j : Nat)
  | literal (r : Rat)
  deriving DecidableEq, Repr

/-- A state's part in the step: the sign of the output's degree in it. -/
inductive Role where
  | numerator | normaliser
  deriving DecidableEq, Repr

structure Clocked where
  ratio : Ratio
  role : Role
  deriving DecidableEq, Repr

def Clocked.symbolic (c : Clocked) : Bool := c.ratio matches .gap _

/-- The memory classes a group may declare for a step with these states. -/
def admissible (m : Program.Memory) (cs : List Clocked) : Bool :=
  let shared := cs.any fun a => cs.any fun b => a.symbolic && a.role != b.role && a.ratio == b.ratio
  match m with
  | .fixed => true
  | .slow => !cs.isEmpty && cs.all (·.symbolic)
  | .hybrid => !shared && cs.any fun c => c.role == .normaliser && c.symbolic

end TensorEngine.Core.Time
