/- The onset recurrence's step (`onset._step_order` and the per-step state update of `onset._recurrence`), executable
   and compiled into the verified core (`Core/Api.lean`: `time.round`, `time.class`). The Python loop keeps the rule
   evaluator F (`solve.state`) and calls `round` once per step with that step's readings, so the trajectory the engine
   computes is `run` with the readings F gave. A key is a parameter's copy: 0 the representative, 1 the earliest layer.
   One `run` is one bracket (aligned or unaligned); brackets and the slice recurrence are separate runs.
   Soundness: `Proofs/Core/TimeStep.lean`. -/
import TensorEngine.Core.Scale

namespace TensorEngine.Core.Time

open TensorEngine.Rules TensorEngine.Core

/-- One trained parameter copy's step (`_step_order`'s inputs other than the gradient and history). -/
structure StepDesc where
  degree : Rat            -- `Optimizer.noise_powers(...)[0]`: the step is homogeneous of this degree in g
  damped : Option Rat     -- `below_damping_degree`: its degree below eps (none: no damping)
  matched : Bool          -- `matched_memory`: a falling step reads its cap only
  mu : Scale              -- `scales[p].mu`, the steady update order
  sized : Scale           -- the gradient its lr is sized at (`sized[p]`: training gradient, max the SGD peak)
  eps : Option Scale      -- `_eps_at` (none: no damping read in this run)
deriving Inhabited

/-- `eps ≤ max g h`, asking `le eps g` first (answers wherever either does, more often than the one `le` on the max). -/
def leMax (e g : Scale) (h : Option Scale) : Except String Bool := do
  if ← Scale.le e g then return true
  match h with
  | none => return false
  | some h => Scale.le e (Scale.max g h)

/-- `onset._step_order`: the update order at gradient `g` (none: no gradient read) given `h`, the largest earlier
    gradient of this copy. -/
def stepOrder (d : StepDesc) (g h : Option Scale) : Except String (Option Scale) := do
  let some g := g | return none
  if d.degree < 0 then
    if let some e := d.eps then
      let cap := Scale.add d.mu (Scale.smul d.degree (Scale.sub e d.sized))
      if d.matched then return some cap
      return some (Scale.add cap (Scale.sub (h.elim g (Scale.max g)) e))
  let carries := d.degree ≥ 0 && d.damped.all (0 ≤ ·)        -- history is read where the step is monotone in g
  let g' := if carries then h.elim g (Scale.max g) else g
  if let (some e, some δ) := (d.eps, d.damped) then
    if !(← if carries then leMax e g h else Scale.le e g) then
      let top := Scale.max g' e
      return some (Scale.add (Scale.add d.mu (Scale.smul d.degree (Scale.sub top d.sized)))
        (Scale.smul δ (Scale.sub g' top)))
  return some (Scale.add d.mu (Scale.smul d.degree (Scale.sub g' d.sized)))

/-- A key: (parameter, copy), copy 0 the representative, 1 the earliest layer. -/
abbrev Key := String × Fin 2

/-- A trained parameter: its step and static onsets (`onset.onset`). -/
structure Param where
  desc : StepDesc
  onset : Option Nat      -- `on.update[p]`: its gradient is read from this step on (none: never)
  stepping : Bool         -- `Optimizer.steps_at_zero_gradient`: λW alone moves it a full step
  moved : Option Nat      -- `on.moved[p]`
deriving Inhabited

/-- The recurrence's state after a step: everything the next step reads. -/
structure State where
  grown : Key → Option Scale        -- the grown order (none: not moved yet)
  history : Key → Option Scale      -- the largest gradient read so far
  update : Key → Option Scale       -- this step's update order

/-- `f` with its value at `q` replaced. -/
def put (f : Key → Option Scale) (q : Key) (v : Option Scale) : Key → Option Scale := fun a => if a = q then v else f a

def State.zero : State := ⟨fun _ => none, fun _ => none, fun _ => none⟩

/-- `x ∨ u`, `x` itself where it already holds every group of `u` (as `exponents.mono_max` of one distinct scale). -/
def join : Option Scale → Option Scale → Option Scale
  | none, u => u
  | x, none => x
  | some x, some u => some (if u.all (· ∈ x) then x else Scale.max x u)

/-- `onset.Onset` gate: step `k` reads `p`'s gradient. -/
def reads (p : Param) (k : Nat) : Bool := p.onset.any (· ≤ k)

/-- Key `q`'s step `k` at readings `r`: its update order and the gradient it read. A copy reads only where copy 0's
    gated reading exists; a `stepping` parameter with no gradient steps `mu` from `moved` on (following copy 0); an
    update above `mu` is refused, the recurrence's no-overstep check. -/
def stepKey (p : Param) (k : Nat) (r : Key → Option Scale) (x : State) (q : Key) :
    Except String (Option Scale × Option Scale) := do
  let g0 := if reads p k then r (q.1, 0) else none
  let g := g0.bind fun _ => r q
  let u ← if g0.isNone && p.stepping && p.moved.any (· ≤ k) then pure (some p.desc.mu)
    else stepOrder p.desc g (x.history q)
  if let some v := u then
    if v != p.desc.mu then
      if !(← Scale.le v p.desc.mu) then throw "overstep"
  return (u, g)

def copies (names : List String) : List Key := names.flatMap fun n => [(n, 0), (n, 1)]

/-- Step `k` of `_recurrence` at the readings `r` (F's, at the state before the step); grown never falls
    (x' = x ∨ u). -/
def round (ps : String → Param) (names : List String) (k : Nat) (r : Key → Option Scale) (x : State) :
    Except String State :=
  (copies names).foldlM (init := { x with update := fun _ => none }) fun y q => do
    let (u, g) ← stepKey (ps q.1) k r x q
    return { grown := put y.grown q (join (x.grown q) u),
             history := put y.history q (join (x.history q) g),
             update := put y.update q u }

/-- The engine's trajectory from the zero state, `rs k` the readings of step `k`. -/
def run (ps : String → Param) (names : List String) (rs : Nat → Key → Option Scale) :
    Nat → Except String State
  | 0 => pure State.zero
  | k + 1 => do round ps names (k + 1) (rs (k + 1)) (← run ps names rs k)

/-- The static staircase σ_k: each copy at its steady order from its onset (or, for a stepping one, `moved`,
    whichever is first) on, else not moved. -/
def staircase (ps : String → Param) (names : List String) (k : Nat) : Key → Option Scale := fun q =>
  let p := ps q.1
  if q.1 ∈ names ∧ (reads p k || p.stepping && p.moved.any (· ≤ k)) = true then some p.desc.mu else none

/-- H1: every step has degree 0 and damping degree ≥ 0 or none (falling, gradient-linear steps excluded). -/
def h1 (ps : String → Param) (names : List String) : Bool :=
  names.all fun n => (ps n).desc.degree == 0 && (ps n).desc.damped.all (0 ≤ ·)

/-- H2 at one step: every copy whose gradient step `k` reads has its readings, at or above its eps (by `le`). -/
def h2At (ps : String → Param) (names : List String) (k : Nat) (r : Key → Option Scale) : Except String Bool :=
  (copies names).allM fun q => do
    let p := ps q.1
    if !reads p k then return true
    let some _ := r (q.1, 0) | return false
    let some g := r q | return false
    match p.desc.eps with
    | none => return true
    | some e => Scale.le e g

/-- `time.class`: the staircase class at the readings `rs k` of steps 1 .. K+1 at the staircase states, K bounding
    every finite onset (so all K+1 steps are present). -/
def staircaseClass (ps : String → Param) (names : List String) (K : Nat) (rs : Nat → Key → Option Scale) :
    Except String Bool := do
  let inK (o : Option Nat) := o.all fun j => 1 ≤ j && j ≤ K
  if !(h1 ps names && names.all fun n => inK (ps n).onset && inK (ps n).moved) then return false
  (List.range (K + 1)).allM fun i => h2At ps names (i + 1) (rs (i + 1))

/-- The step with its eps dropped, as the undamped run takes it (a falling step keeps its eps: it is read at its cap). -/
def undamped (d : StepDesc) : StepDesc := if d.degree < 0 then d else { d with eps := none }

def undampedPs (ps : String → Param) : String → Param := fun n => { ps n with desc := undamped (ps n).desc }

/-- The trajectory with the rule evaluator in the loop: `F k` reads off the grown states before step `k`, newest first. -/
def runF (ps : String → Param) (names : List String)
    (F : Nat → List (Key → Option Scale) → Key → Option Scale) : Nat → Except String (List State)
  | 0 => pure [State.zero]
  | k + 1 => do
    let xs ← runF ps names F k
    let x ← round ps names (k + 1) (F (k + 1) (xs.map (·.grown))) (xs.headD State.zero)
    return x :: xs

/-- The readings `runF` feeds step `k` (none where an earlier step failed). -/
def fed (ps : String → Param) (names : List String) (F : Nat → List (Key → Option Scale) → Key → Option Scale)
    (k : Nat) : Key → Option Scale :=
  match runF ps names F (k - 1) with
  | .ok xs => F k (xs.map (·.grown))
  | .error _ => fun _ => none

end TensorEngine.Core.Time
