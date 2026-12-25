/- The Proposal schema and the emitting checker's soundness statements (`docs/research/proposal_schema.md`).
   Design skeleton: never compiled, every body `sorry`. It becomes `formal/TensorEngine/Core/Proposal.lean` (the
   definitions, Lean core only) and `Proofs/Core/Proposal.lean` (the theorems). Verifies, once filled: the
   coefficients `tensor_engine.certificate.check` reports certified, with `Cert.required` replaced by `emit`. -/
import TensorEngine.Core.Cert
import TensorEngine.Proofs.Core.Divisor

namespace TensorEngine.Core.Proposal

open TensorEngine.Solver TensorEngine.Core.Cert

/-! ### The statement (trusted: built by the binder from the trace, never by the proposer) -/

/-- No variable list, kinds, order, pins, calls or decided value has a field here: each is derived or absent. -/
structure Problem where
  ops : List GOp                              -- structure and declared init only
  streams : List Dependence.Carry
  axis : String
  weights : Rules.Exp
  assume : Rules.Protocol.Fields              -- the user's assumptions; no `init_coherent`, `depth_tied`, `earliest`
  desiderata : List String
  stated : List (String × Option String)      -- (premise, op output it is stated for; `none`: every op)
  given : List (String × String × Rat)        -- (kind, owner, value): the user's exponents, by variable identity

/-- The LP's variables (kind, owner), from the ops: `sigma` / `mu` per live parameter, `F` per output, `D<c>` /
    `A<c>` per output and channel its kind has a delta rule in, `S` / `Sprop` per stream, `alpha` per free factor. -/
def vars (P : Problem) : List (String × String) := sorry

/-- The recipe's lexicographic order of the solved variables (`cl-cert-trust-boundary` defines it). -/
def order (P : Problem) : Checked (List Nat) := sorry

/-- The variables held at their given values. -/
def pins (P : Problem) : List (Nat × Rat) := sorry

/-! ### Keys: the recipe's rows by address -/

inductive Fn | forward | delta
deriving DecidableEq

inductive Channel | shared | «local» | prop | propGrown
deriving DecidableEq

/-- The evaluation point along depth: the block's representative layer, or stream `s`'s earliest layer
    (`Assumptions.earliest`, today a call field the core labels decided). -/
inductive Layer | representative | earliest (stream : Nat)
deriving DecidableEq

/-- Where a generated rule runs. The core fills inputs, changes, parameter scales and context (`instantiate`). -/
structure Site where
  op : Nat
  fn : Fn
  channel : Channel
  layer : Layer := .representative
  attained : Bool := false          -- reads `A<c>` changes in place of `D<c>`
  exact : Option Nat := none        -- rerun at this choice of its inputs' exact forms (`Cert.choices`)
  lower : Bool := false             -- at the op's share none: its terms bound a lower-bound row
deriving DecidableEq

inductive Key
  | cap (var : Nat)                                -- `var ≤ 0`
  | term (var : Nat) (site : Site) (n : Nat)       -- term `n` of the site's replay bounds `var`
  | require (site : Site) (n : Nat)
  | minimum (var : Nat) (site : Site) (n : Nat)    -- the engine's exact minimum `M`, one alternative per choice
  | nonLazy (op : Nat)
  | nondegenerate (site : Site) (read : Nat)
  | stepBound (param : Nat)                        -- a mapped parameter's `mu ≤ 0`
deriving DecidableEq

/-- Why a key has no entry. Never a default reading. -/
inductive Gap
  | undecided (decider : String) (op : Nat)        -- a fact no core decider shows (coherence, depth tying, overlap)
  | unstated (premise : String) (op : Nat)         -- read at this op, neither discharged nor stated for it
  | unattained (what : String)                     -- an update path or an upper claim's reading not shown attained
  | uncovered (op : Nat) (why : String)            -- a desideratum member the core does not show covered
  | unsupported (what : String)                    -- unit tensor, split reads, copy axis, a symbolic branch, kind `T`

/-- A recipe point meets one of `alts` (a plain row: one; a demand's pair: two; per choice of exact forms: several).
    Forms read a divisor `F` negatively at the divisor scales `s`; `relaxed` reads them at their cap, so a bound may
    weigh it at any `s`. -/
structure Entry where
  alts : List Row
  relaxed : List Row
  premises : List Nat               -- indices into `Problem.stated`: computed by the core, never sent
  givens : List Nat                 -- the given variables its rows read

def keys (P : Problem) : List Key := sorry

/-- The call the recipe makes at a site: constructed from the Problem, not recognised among sent calls. -/
def instantiate (P : Problem) (s : Site) : Checked Call := sorry

/-- The emission: every key, with its entry or its gap. It does not read the point and never aborts. -/
def emit (P : Problem) : List (Key × Except Gap Entry) := sorry

/-- Each op's exact forward scale at a point, where the core shows it attained from both sides (`Cert.exactOf`). -/
def scalesAt (P : Problem) (x : Nat → Rat) : Nat → Rat := sorry

/-! ### The proposal (untrusted: exact rationals and keys only) -/

/-- A bound's multipliers address rows by key and alternative, never by a sent row. -/
abbrev Dual := List (Key × Nat × Rat)

/-- A bound on one target: multipliers, or a case split on a key's alternatives. -/
inductive Bound
  | leaf (dual : Dual)
  | empty (dual : Dual)
  | split (key : Key) (children : List Bound)

structure Proposal where
  problem : String                  -- the Problem's digest: names it, never restates it
  point : List Rat                  -- x*, one entry per `vars P`
  steps : List Bound                -- one per `order P`, in that order
  ubs : List (Form × Bound)

def Proposal.at (p : Proposal) (i : Nat) : Rat := p.point.getD i 0

inductive Verdict
  | certified (premises givens : List Nat)
  | bounded (premises givens : List Nat) (open_ : List (Key × Gap))   -- an upper bound; attainment open
  | rejected (why : Rejection)

def Verdict.bounds : Verdict → Bool
  | .rejected _ => false
  | _ => true

def Verdict.isCertified : Verdict → Bool
  | .certified .. => true
  | _ => false

/-- Step `k`'s verdict. `certified`: its bound checks over emitted keys, x* meets an alternative of every key at
    `scalesAt`, the emission has no gap, and every earlier step is certified. `bounded`: the bound checks and every
    earlier step bounds. -/
def check (P : Problem) (p : Proposal) (k : Nat) : Verdict := sorry

/-! ### Soundness (`Proofs/Core/Proposal.lean`) -/

/-- The specification: `y` meets the recipe of `P` at divisor scales `s`. To be stated from `Rules.Model`, not from
    `emit` (today's `Cert.Holds` is defined through the checker's replays of the certificate's calls). -/
def Recipe (P : Problem) (s y : ℕ → ℝ) : Prop := sorry

/-- Forward scales are capped (`Cert.CappedScales`, over `vars P`). -/
def Capped (P : Problem) (s : ℕ → ℝ) : Prop := ∀ v o, (vars P)[v]? = some ("F", o) → s v ≤ 0

/-- Every premise the entry rests on holds (the stated premises are hypotheses of the derivation). -/
def Premised (P : Problem) (e : Entry) : Prop := sorry

/-- A row's value with its divisor reads at `s` (`Cert.readAt`). -/
noncomputable def readAt (P : Problem) (s y : ℕ → ℝ) (r : Row) : ℝ := sorry

/-- Emission is total over the recipe's keys. -/
theorem emit_keys (P : Problem) : (emit P).map (·.1) = keys P := sorry

/-- A recipe point meets one alternative of every emitted entry, and every relaxed row at any capped scales. -/
theorem emit_sound (P : Problem) (key : Key) (e : Entry) (h : (key, .ok e) ∈ emit P) (s y : ℕ → ℝ)
    (hs : Capped P s) (hy : Recipe P s y) (hp : Premised P e) :
    (∃ r ∈ e.alts, readAt P s y r ≤ r.bound) ∧ ∀ r ∈ e.relaxed, evalR r.form y ≤ r.bound := sorry

/-- With no gap, the emission is the recipe: meeting one alternative of every entry is meeting it. -/
theorem emit_complete (P : Problem) (hgap : ∀ item ∈ emit P, ∃ e, item.2 = .ok e) (s y : ℕ → ℝ) (hs : Capped P s)
    (h : ∀ key e, (key, .ok e) ∈ emit P → ∃ r ∈ e.alts, readAt P s y r ≤ r.bound) : Recipe P s y := sorry

/-- The exact minimum's alternatives hold at recipe points. Conjecture: rests on `Cert.exactOf`, trusted today. -/
theorem minimum_sound (P : Problem) (v : Nat) (site : Site) (n : Nat) (e : Entry)
    (h : (Key.minimum v site n, .ok e) ∈ emit P) (s y : ℕ → ℝ) (hs : Capped P s) (hy : Recipe P s y)
    (hp : Premised P e) : ∃ r ∈ e.alts, readAt P s y r ≤ r.bound := sorry

/-- A step that bounds has a prefix that bounds; a certified one, a certified prefix (G02's hole). -/
theorem check_prefix (P : Problem) (p : Proposal) (k j : Nat) (hj : j < k) :
    ((check P p k).bounds → (check P p j).bounds) ∧
      ((check P p k).isCertified → (check P p j).isCertified) := sorry

/-- A step that bounds: no recipe point agreeing with x* on the pins and the prefix exceeds x* at the target. Holds
    whatever the emission left out. -/
theorem bounded_sound (P : Problem) (p : Proposal) (k t : Nat) (o : List Nat) (ho : order P = .ok o)
    (ht : o[k]? = some t) (h : (check P p k).bounds) (s y : ℕ → ℝ) (hs : Capped P s) (hy : Recipe P s y)
    (hprem : ∀ key e, (key, .ok e) ∈ emit P → Premised P e)
    (hfix : ∀ i ∈ (pins P).map (·.1) ++ o.take k, y i = p.at i) : y t ≤ p.at t := sorry

/-- A certified step: x* is a recipe point at its own exact scales, so with `bounded_sound` its value is the
    lexicographic maximum. -/
theorem certified_lexMax (P : Problem) (p : Proposal) (k : Nat) (h : (check P p k).isCertified) :
    Recipe P (fun i => (scalesAt P p.at i : ℝ)) (fun i => (p.at i : ℝ)) ∧
      Capped P (fun i => (scalesAt P p.at i : ℝ)) := sorry

/-- Two accepted proposals of one problem agree on a certified coefficient: a wrong rounding is a rejection. -/
theorem certified_unique (P : Problem) (p q : Proposal) (k t : Nat) (o : List Nat) (ho : order P = .ok o)
    (ht : o[k]? = some t) (hp : (check P p k).isCertified) (hq : (check P q k).isCertified) :
    p.at t = q.at t := sorry

/-- A verdict's premises and givens are the core's: those of the entries its bound weighs, closed under the prefix. -/
theorem verdict_reads (P : Problem) (p : Proposal) (k : Nat) (ps gs : List Nat)
    (h : check P p k = .certified ps gs) (key : Key) (e : Entry) (he : (key, .ok e) ∈ emit P)
    (hw : sorry /- step `k` or a step of its prefix weighs `key` -/) :
    (∀ i ∈ e.premises, i ∈ ps) ∧ ∀ i ∈ e.givens, i ∈ gs := sorry

end TensorEngine.Core.Proposal
