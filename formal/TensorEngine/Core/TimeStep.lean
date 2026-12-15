/- The onset recurrence's step (the step order and per-step state update of `onset._recurrence`), executable
   and compiled into the verified core (`Core/Api.lean`: `time.round`, `time.class`). The Python loop keeps the rule
   evaluator F (`solve.state`) and calls `round` once per step with that step's readings, so the trajectory the engine
   computes is `run` with the readings F gave. A key is a parameter's copy: 0 the representative, 1 the earliest layer.
   One `run` is one bracket (aligned or unaligned); brackets and the slice recurrence are separate runs. The state also
   carries which readings were only upper bounds (`historyUpper`, `bounded`) and the largest attained update
   (`attained`), the engine's `Orders.upper` marks. Soundness: `Proofs/Core/TimeStep.lean`. -/
import TensorEngine.Core.ScaleCodec

namespace TensorEngine.Core.Time

open TensorEngine.Rules TensorEngine.Core TensorEngine.Core.ScaleCodec

/-- One trained parameter copy's step (the inputs of the step order other than the gradient and history). -/
structure StepDesc where
  degree : Rat            -- `Optimizer.noise_powers(...)[0]`: the step is homogeneous of this degree in g
  damped : Option Rat     -- `below_damping_degree`: its degree below eps (none: no damping)
  matched : Bool          -- `matched_memory`: a falling step reads its cap only
  mu : Scale              -- `scales[p].mu`, the steady update order
  sized : Scale           -- the gradient its lr is sized at (`sized[p]`: training gradient, max the SGD peak)
  eps : Option Scale      -- `_eps_at` (none: no damping read in this run)
deriving Inhabited

/-- `holds e`: the decision `e` answered true (an error is not a proof). -/
def holds (e : Except String Bool) : Bool := e matches .ok true

/-- Try deletions one at a time; a pair of individually redundant terms might not be redundant together. -/
private def thin {α : Type} (drop : α → List α → Bool) : List α → List α → List α
  | [], kept => kept
  | a :: rest, kept =>
    if drop a (kept ++ rest) then thin drop rest kept
    else thin drop rest (kept ++ [a])

/-- Each term of the right minimum dominates some term of the left. -/
def groupLe (g h : List Exp) : Bool := h.all fun m => g.any (Exp.le · m)

/-- LP-free reduction: prune within each minimum, then compare minima directly. -/
private def cheap (s : Scale) : Scale :=
  let groups := s.map fun g => thin (fun m rest => rest.any (Exp.le · m)) g.eraseDups []
  thin (fun g rest => rest.any (groupLe g ·)) groups.eraseDups []

/-- One LP proposal per search node. Count the tree remaining after each left group's
    componentwise exclusions, saturating past the budget. -/
def within (budget : Nat) (x y : Scale) : Bool :=
  x.length ≤ budget && x.foldl (fun cost F =>
    if cost > budget then cost else
    cost + y.foldr (fun H size => min (budget + 1) (1 + (Scale.searchOptions F H).length * size)) 1) 0 ≤ budget

def quickLe (budget : Nat) (x y : Scale) : Bool :=
  x.wf && y.wf && (x.all (fun g => y.any (groupLe g ·)) || within budget x y && holds (Scale.le x y))

private def mixed (s : Scale) : Bool := s.length > 1 && s.any (fun g => g.length > 1)

/-- Propose a pure min or max from the pieces above or below the envelope, then remove redundant terms
    even inside groups. A term can be redundant against the whole envelope but essential to its own group. -/
private def proposeCompact (budget : Nat) (s : Scale) : Scale := Id.run do
  let mut t := s
  if mixed t then
    let ms := t.flatten.eraseDups
    let above := ms.filter fun m => quickLe budget t [[m]]
    if !above.isEmpty && quickLe budget [above] t then
      t := [above]
    else
      let below := (ms.filter fun m => quickLe budget [[m]] t).map (fun m => [m])
      if !below.isEmpty && quickLe budget t below then t := below
  let groups := t.map fun g => thin (fun _ rest => !rest.isEmpty && quickLe budget [rest] t) g []
  return thin (fun g rest => !rest.isEmpty && quickLe budget [g] rest) groups []

/-- Accept a shorter form only on mutual order certificates, using only existing monomials. -/
def reduceTo (budget : Nat) (s t : Scale) : Scale :=
  if t.flatten.length < s.flatten.length && t.flatten.all (· ∈ s.flatten) &&
      quickLe budget t s && quickLe budget s t then t else s

/-- A pure min or max tries at most n deletions and checks equality both ways. A mixed form
    tries both pure forms (2n + 2), up to n term and n group deletions and the two final checks. -/
def compact (s : Scale) : Scale :=
  if s matches [[_]] then s else
  let t := reduceTo 0 s (cheap s)
  let n := t.flatten.length
  let budget := 512 / (if mixed t then 4 * n + 4 else n + 2)
  if budget = 0 then t else reduceTo budget t (proposeCompact budget t)

/-- Keep the new reading recognisably covered, even when a comparison is undecided (`join_idem`). -/
def merge (x u : Scale) : Scale :=
  if u.all (· ∈ x) || quickLe 128 u x then x else
  let t := compact (Scale.max x u)
  if quickLe 128 u t then t else Scale.max x u

def join : Option Scale → Option Scale → Option Scale
  | none, u => u
  | x, none => x
  | some x, some u => some (merge x u)

/-- `eps ≤ max g h`, asking `le eps g` first (answers wherever either does, more often than the one `le` on the max). -/
def leMax (e g : Scale) (h : Option Scale) : Except String Bool := do
  if ← Scale.le e g then return true
  match h with
  | none => return false
  | some h => Scale.le e (Scale.max g h)

/-- The order without a damping correction. Keep the exact steady order when reached. -/
def steadyUpdate (d : StepDesc) (g : Scale) : Scale :=
  let u := Scale.add d.mu (Scale.smul d.degree (Scale.sub g d.sized))
  if u == d.mu then u else compact u

/-- g - max(g, e) = min(0, g - e): avoid distributing the negative of a growing history. -/
def dampedUpdate (d : StepDesc) (g e : Scale) (δ : Rat) : Scale :=
  let top := merge g e
  let gap := Scale.min [[Exp.one]] (Scale.sub g e)
  compact (Scale.add (Scale.add d.mu (Scale.smul d.degree (Scale.sub top d.sized))) (Scale.smul δ gap))

/-- The step order: the update order at gradient `g` (none: no gradient read) given `h`, the largest earlier
    gradient of this copy. -/
def stepOrder (d : StepDesc) (g h : Option Scale) : Except String (Option Scale) := do
  let some g := g | return none
  if d.degree < 0 then
    if let some e := d.eps then
      let cap := Scale.add d.mu (Scale.smul d.degree (Scale.sub e d.sized))
      if d.matched then return some (compact cap)
      return some (compact (Scale.add cap (Scale.sub (h.elim g (merge · g)) e)))
  let carries := d.degree ≥ 0 && d.damped.all (0 ≤ ·)        -- history is read where the step is monotone in g
  let g' := if carries then h.elim g (merge · g) else g
  if let (some e, some δ) := (d.eps, d.damped) then
    if !(← if carries then leMax e g h else Scale.le e g) then
      return some (dampedUpdate d g' e δ)
  return some (steadyUpdate d g')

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
  historyUpper : Key → Bool         -- any upper reading so far, even one since dominated
  attained : Key → Option Scale     -- the largest update read at an attained gradient
  bounded : Key → Bool              -- this step's update is an upper reading only

/-- `f` with its value at `q` replaced. -/
def put {β : Type} (f : Key → β) (q : Key) (v : β) : Key → β := fun a => if a = q then v else f a

def State.zero : State := ⟨fun _ => none, fun _ => none, fun _ => none, fun _ => false, fun _ => none, fun _ => false⟩

/-- `onset.Onset` gate: step `k` reads `p`'s gradient. -/
def reads (p : Param) (k : Nat) : Bool := p.onset.any (· ≤ k)

/-- The same order: equal, or each at most the other. -/
def same (a b : Scale) : Bool := a == b || holds (Scale.le a b) && holds (Scale.le b a)

/-- Whether a reading is attained, for a gradient `g` at its history: a falling step's reading is attained only at the cap its
    gradient sits at (matched memory, `g` at eps's size), any other is. -/
def stepAttained (d : StepDesc) (g : Scale) : Bool :=
  d.degree ≥ 0 || (match d.eps with
    | none => true
    | some e => d.matched && same g e)

/-- An upper reading: the caller marks it, or history exceeds `g` and either an earlier reading was upper
    (not necessarily the largest) or the step reads differently without history. -/
def upperRead (d : StepDesc) (g : Scale) (seen : Option Scale) (hu up : Bool) (value : Option Scale) : Bool :=
  let differs := match stepOrder d (some g) none with
    | .ok (some v) => !(value.any (same v ·))
    | _ => true
  up || seen.any fun s => !holds (Scale.le s g) && (hu || differs)

/-- One key's step: its update order, the gradient it read, and whether that reading is an upper one and the update
    attained. -/
structure Step where
  update : Option Scale
  read : Option Scale
  upper : Bool
  attained : Bool

/-- Key `q`'s step `k` at readings `r` (`up`: the graph analysis marks this parameter's reading an upper one). A copy
    reads only where copy 0's gated reading exists; a `stepping` parameter with no gradient steps `mu` from `moved` on
    (following copy 0). -/
def stepKey (p : Param) (k : Nat) (r : Key → Option Scale) (x : State) (up : Bool) (q : Key) :
    Except String Step := do
  let g0 := if reads p k then r (q.1, 0) else none
  let g := g0.bind fun _ => r q
  if g0.isNone && p.stepping && p.moved.any (· ≤ k) then return ⟨some p.desc.mu, g, false, true⟩
  let u ← stepOrder p.desc g (x.history q)
  let some gv := g | return ⟨u, none, false, true⟩
  let upper := upperRead p.desc gv (x.history q) (x.historyUpper q) up u
  let seen := (join (x.history q) g).getD gv
  return ⟨u, g, upper, !upper && stepAttained p.desc seen⟩

/-- An update above `mu`, the recurrence's no-overstep check. -/
def overstepped (p : Param) (u : Option Scale) : Except String Bool :=
  match u with
  | none => pure false
  | some v => if v == p.desc.mu then pure false else do pure !(← Scale.le v p.desc.mu)

def copies (names : List String) : List Key := names.flatMap fun n => [(n, 0), (n, 1)]

/-- The keys' updates as `<n> (<name> <copy> <scale>)…`. -/
def entryTokens (entries : List (Key × Scale)) : List String :=
  toString entries.length :: entries.flatMap fun (q, s) => escape q.1 :: toString q.2.val :: scaleTokens s

/-- The keys among `l` whose update is above `mu`. -/
def overKeys (ps : String → Param) (y : State) (l : List Key) : Except String (List Key) :=
  l.foldlM (init := []) fun acc q => do
    if ← overstepped (ps q.1) (y.update q) then pure (q :: acc) else pure acc

/-- The state with key `q`'s step `s` absorbed. Grown never falls and historyUpper never clears. -/
def absorb (x : State) (s : Step) (y : State) (q : Key) : State :=
  { grown := put y.grown q (join (x.grown q) s.update),
    history := put y.history q (join (x.history q) s.read),
    update := put y.update q s.update,
    historyUpper := put y.historyUpper q (x.historyUpper q || s.upper),
    attained := put y.attained q (join (x.attained q) (if s.attained then s.update else none)),
    bounded := put y.bounded q !s.attained }

/-- The keys whose grown order is above every attained one (`le`, an undecided one counting as above): grown by an
    upper reading only. -/
def inflatedKeys (names : List String) (y : State) : List Key :=
  (copies names).filter fun q => (y.grown q).any fun g => !((y.attained q).any fun a => holds (Scale.le g a))

/-- Step `k` of `_recurrence` at the readings `r` (F's, at the state before the step; `up` the parameters the graph
    analysis marks upper). An update above `mu` is refused, naming each such key's. -/
def round (ps : String → Param) (names : List String) (k : Nat) (r : Key → Option Scale) (up : String → Bool)
    (x : State) : Except String State := do
  let y ← (copies names).foldlM (init := { x with update := fun _ => none, bounded := fun _ => false }) fun y q => do
    return absorb x (← stepKey (ps q.1) k r x (up q.1) q) y q
  let over ← overKeys ps y (copies names)
  if over.isEmpty then return y
  throw ("overstep " ++ " ".intercalate (entryTokens (over.filterMap fun q => (y.update q).map (q, ·))))

/-- The engine's trajectory from the zero state, `rs k` the readings of step `k`, `ups k` its upper marks. -/
def run (ps : String → Param) (names : List String) (rs : Nat → Key → Option Scale) (ups : Nat → String → Bool) :
    Nat → Except String State
  | 0 => pure State.zero
  | k + 1 => do round ps names (k + 1) (rs (k + 1)) (ups (k + 1)) (← run ps names rs ups k)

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

end TensorEngine.Core.Time
