/- Design, Mathlib half: the value of a recurrence and the statements over it. Definitions for the compiled core:
   `multistate_rec_core.lean`. Note: `multistate_rec.md`.

   NEVER COMPILED: written on a machine that runs no Lean; every proof but one is `sorry`. Part A edits
   `Proofs/Core/Degree.lean` (unchanged there and used here: `Context`, `factor`, `Valid`, `step`, `boxProd`,
   `routed`, `broadcastAt`; `build` of `Proofs/Core/TermEval.lean:635`), part B goes to a new
   `Proofs/Core/TimeCarry.lean`. Imports at the destinations: `Core/Rec`, `Proofs/Core/Rec`, Mathlib's `Pow.Real`;
   part B also `Proofs/Core/StepBound` (`emaR`).

   What each statement verifies in the shipped engine (master bbf02df8f5):
   - `recur_states_sound`, `recur_sound`, `value_sound`, `exact_sound`, `floor_sound`, `signal_sound`: the declared
     homogeneity records, `grades.Homogeneity` (`grades.py:260`), `Transform.below_damping_degree`
     (`calculus.py:766`), `weight_relative` (`:602`); at leaf weights, `Homogeneity.damped`. Today a `recur` and a
     `slot` node evaluate to zero (`Core/TermEval.lean:363`), so no degree of a recurrence says anything.
   - `unary_sound`, `binary_sound`, `coordinate_sound` (master's statements, new cases): no Python; the sign leaves
     of `aten_lowering`, amsgrad's `torch.maximum`, `where`. They lift nothing alone.
   - `affine_unroll`, `solved_sound`: the declared `momentum_filter` / `second_moment_filter` (`calculus.py:1771,
     1783`). `mom1_eq`, `mom2_eq` (`AdamSharp.lean:27,40`), `mom1s_eq`, `mom2s_eq` (`AdamClock.lean:44,54`) become
     instances (`b = 1 - a`, `s₀ = 0`) once `mom1s` is `Rec.states`; `emaR_weight` (`Proofs/Core/StepBound.lean:682`)
     is reused, not restated.
   - `debias_holds`, `debias_normalises`, `Sched.Holds.pad`, `Sched.mul_holds`: the declared flags `bias_corrected`,
     `second_moment_bias_corrected` (`calculus.py:593-594`) at constant betas. The executed correction divides by 1
     minus the product of the betas (`calculus.py:459`): per-step betas are `affine_unroll`'s, not `Sched`'s.
   - `extremum_unroll`, `amsgrad_bound`: amsgrad's `step_bounds` pair, a comment today (`calculus.py:1776-1781`).
     The shipped pair `(δ, ema β₂)` stays as declared. `amsgrad_bound` is a hand-written three-carry step bounding
     m against v̂max, not a read of the traced program in `Filter` / `StepBound` form.
   - `maxBound_sound`: the bound Adamax's refusal states and says no claim proves (`stock_reading.py:99-102`).
   - `kind_affine_sound`, `kind_extremum_sound`, `kind_schedule_sound`: nothing shipped; they are the hypotheses of
     the unrolls, read off the term. `evaluate_build`, `valueAt_fuel`, `first_state_zero`, `admit_sound`: nothing
     shipped; they pin the new value to master's, to the wire's zero flags (`Carry.zero`, `zerosOk`,
     `Recur.zeroSlots`) and to the init shift.
   - `admissible_refuses`, `hybrid_clock`: `checked_memory_class` (`calculus.py:442-451`), only with `normalised`
     the declared `keeps_second_moment` (`calculus.py:609`). No statement reads that flag off the program (open).
   - Until `Core/TermEval.lean:363` gives `recur` a value, `recur_sound`, `value_sound` and the exact / floor /
     signal statements verify nothing shipped.

   Python deleted (del_c, measured on master): part A 0; part B with its reader 433 (811 with `symbolic_betas.py`
   243 and `damped.py` 88), all in step 3; 17 reader-refusal lines in step 4. -/

noncomputable section

/-! ## A. `Proofs/Core/Degree.lean` -/

namespace TensorEngine.Core.Degree

open Term

/-- Replaces `scale` (`:39`). At `Weights.ofSlot i` it is `scale t i` (`c ^ 1 = c`, `c ^ 0 = 1`). -/
def scaleW (t : Diagram) (w : Weights) (c : ℝ) (e : Env ℝ) : Env ℝ :=
  { e with
    input := fun j xs => factor c (w.input j) * e.input j xs
    leaf := fun n xs => factor c (leafWeight t w n) * e.leaf n xs }

/-- Replaces `apply` (`:47`). New: the shifted `max` and `min`, the sign leaves. `where` is `Fn.apply`'s. -/
def apply (ctx : Context) (n : Nat) (c : ℝ) (s : Shift) : Function → List ℝ → ℝ
  | .basic .add, [x,y] => factor c s.1 * x + factor c s.2 * y
  | .basic .max, [x,y] => max (factor c s.1 * x) (factor c s.2 * y)
  | .basic .min, [x,y] => min (factor c s.1 * x) (factor c s.2 * y)
  | .basic f, xs => f.apply xs
  | .power, [x,y] => x ^ y
  | .inv, [x] => x⁻¹
  | .leaky, [x] => if x < 0 then ctx.slope n * x else x
  | .sign a z p, [x] => if (if x < 0 then a else if 0 < x then p else z) then 1 else 0
  | _, xs => ctx.scalar n xs

/-- Values bound to nodes: a recurrence's slots inside its body (`none`: the node is evaluated). -/
abbrev Binding := Nat → Option (Tensor ℝ)

namespace Recur

variable (args : List Nat) (carries : List Term.Carry) (at_ : List Nat) (out along : Nat)

/-- The body's slots at one step: the state slots at `σ`, the stream slots at `u`. -/
def bind (outer : Binding) (σ u : Nat → Tensor ℝ) : Binding := fun n =>
  if carries.any (·.slot == n) then some (σ n) else if at_.contains n then some (u n) else outer n

/-- The streams at step `k`: each stream slot reads its operand at position `k` of `along`. -/
def streams (get : Nat → Tensor ℝ) (k : Nat) : Nat → Tensor ℝ := fun s p =>
  match (at_.zip args).lookup s with
  | some a => get a (p.set along k)
  | none => 0

/-- The states before the first step: each init, evaluated once outside the body, through its init shift. -/
def init (c : ℝ) (shifts : Nat → Shift) (get : Nat → Tensor ℝ) : Nat → Tensor ℝ := fun s p =>
  match carries.find? (·.slot == s) with
  | some cr => factor c (shifts s).1 * get cr.init p
  | none => 0

/-- One step: every `next`, read from the states before it. `body b n`: node `n` under the binding `b`. -/
def next (body : Binding → Nat → Tensor ℝ) (outer : Binding) (k : Nat) (σ u : Nat → Tensor ℝ) : Nat → Tensor ℝ :=
  fun s p => match carries.find? (·.slot == s) with
    | some cr => body (bind carries at_ outer σ u) cr.next (p.set along k)
    | none => 0

/-- The states before step `k`, by slot. -/
def states (c : ℝ) (shifts : Nat → Shift) (body : Binding → Nat → Tensor ℝ) (outer : Binding) :
    Nat → Nat → Tensor ℝ :=
  Rec.states (init carries c shifts (body outer)) (next carries at_ along body outer)
    (streams args at_ along (body outer))

/-- A `recur` node's value: at each position of `along`, the output of that step. -/
def value (c : ℝ) (shifts : Nat → Shift) (body : Binding → Nat → Tensor ℝ) (outer : Binding) : Tensor ℝ :=
  fun p => Rec.output (init carries c shifts (body outer)) (next carries at_ along body outer)
    (fun _ σ u => body (bind carries at_ outer σ u) out) (streams args at_ along (body outer)) (p along) p

end Recur

/-- The extension of `step` (`:70`) to bound nodes and recurrences: node `n` under a binding. `fuel` above `n`
    suffices where operands precede their users. -/
def valueAt (t : Diagram) (ctx : Context) (e : Env ℝ) (c : ℝ) (shifts : Nat → Shift) :
    Nat → Binding → Nat → Tensor ℝ
  | 0, _, _ => fun _ => 0
  | fuel + 1, b, n =>
    match b n with
    | some v => v
    | none =>
      match t.nd n with
      | .recur _ args carries at_ out along =>
        Recur.value args carries at_ out along c shifts (valueAt t ctx e c shifts fuel) b
      | _ => step t ctx e c (shifts n) (valueAt t ctx e c shifts fuel b) n

/-- Replaces `evaluate` (`:88`). -/
def evaluate (t : Diagram) (ctx : Context) (e : Env ℝ) (c : ℝ) (shifts : Nat → Shift) : Tensor ℝ :=
  valueAt t ctx e c shifts t.term.nodes.size (fun _ => none) t.term.root

/-- As master (`:91`). -/
def eval (t : Diagram) (ctx : Context) (e : Env ℝ) : Tensor ℝ :=
  evaluate t ctx e 1 (fun _ => (0,0))

/-- Replaces `Domain` (`:95`): every reference precedes its user (not only `operands`: a recurrence names its
    carries and output), and each recurrence is valid. -/
structure Domain (t : Diagram) : Prop where
  root : t.term.root < t.term.nodes.size
  earlier : ∀ n < t.term.nodes.size, ∀ a ∈ (t.nd n).refs, a < n
  recurs : ∀ n ls args carries at_ out along, t.nd n = .recur ls args carries at_ out along →
    Term.Recur.valid t.term args carries at_ along = true

/-- The scan's fact of node `n`. -/
def factOf (t : Diagram) (w : Weights) (γ : Grading) (dom : Dominance) (n : Nat) : Fact :=
  (scan t w γ dom).getD n {}

/-- Two bindings bind the same nodes, to values the facts relate. -/
def Related (c : ℝ) (ds : Nat → Fact) (b b' : Binding) : Prop :=
  ∀ n, match b n, b' n with
    | some v, some w => Valid c (ds n) v w
    | none, none => True
    | _, _ => False

/-- The degree the scan gave each stream slot. -/
def streamDegree (at_ : List Nat) (ds : Nat → Fact) : Nat → Option ℚ :=
  fun j => if at_.contains j then (ds j).degree else none

/-- What the recurrence case holds at a `recur` node `i`: the scan's facts below it, and the invariant for every
    node below it under every related pair of bindings (the body is re-evaluated at each step). -/
structure Scanned (t : Diagram) (c : ℝ) (w : Weights) (γ : Grading) (dom : Dominance) (ds : Nat → Fact) (i : Nat)
    (args : List Nat) (carries : List Term.Carry) (at_ : List Nat) (out along : Nat)
    (body body' : Binding → Nat → Tensor ℝ) (outer outer' : Binding) : Prop where
  pos : 0 < c
  valid : Term.Recur.valid t.term args carries at_ along = true
  refs : ∀ a ∈ Term.Recur.refs args carries at_ out, a < i
  facts : ∀ n < i, ds n = transfer t w γ dom ds n
  inner : ∀ b b', Related c ds b b' → ∀ a < i, Valid c (ds a) (body b a) (body' b' a)
  bound : Related c ds outer outer'

variable {t : Diagram} {e : Env ℝ} {c : ℝ} {w : Weights} {γ : Grading} {dom : Dominance} {ds : Nat → Fact}
  {i : Nat} {args : List Nat} {carries : List Term.Carry} {at_ : List Nat} {out along : Nat}
  {body body' : Binding → Nat → Tensor ℝ} {outer outer' : Binding}

/-! ### The small cases: master's statements (`:129, 177, 258`), over the new `apply` -/

theorem unary_sound (ctx : Context) (n : Nat) (hc : 0 < c) (f : Function) (x d : ℚ) (u : ℝ)
    (hd : (unary x f).degree = some d) :
    apply ctx n 1 (0,0) f [factor c x * u] = factor c d * apply ctx n c (unary x f).shift f [u] := by
  sorry

theorem binary_sound (ctx : Context) (n : Nat) (hc : 0 < c) (f : Function) (dominant : Bool) (a b : Fact)
    (x y d : ℚ) (u v : ℝ)
    (ha : ∀ q : ℚ, a.literal = some q → factor c x * u = q ∧ u = q)
    (hb : ∀ q : ℚ, b.literal = some q → factor c y * v = q ∧ v = q)
    (hd : (binary dominant a b x y f).degree = some d) :
    apply ctx n 1 (0,0) f [factor c x * u, factor c y * v] =
      factor c d * apply ctx n c (binary dominant a b x y f).shift f [u,v] := by
  sorry

theorem coordinate_sound (ctx : Context) (n : Nat) (hc : 0 < c) (dominant : Bool) (f : Function)
    (ds : Nat → Fact) (v u : Nat → Tensor ℝ) (args : List Nat)
    (ih : ∀ a ∈ args, Valid c (ds a) (v a) (u a)) :
    Valid c (coordinate dominant f ds args)
      (fun p => apply ctx n 1 (0,0) f (args.map (v · p)))
      (fun p => apply ctx n c (coordinate dominant f ds args).shift f (args.map (u · p))) := by
  sorry

/-! ### The recurrence case -/

/-- An admitted init starts the state at its proposed degree, through the init shift. -/
theorem admit_sound (hc : 0 < c) {init : Fact} {d s : ℚ} (h : admit init d = some s) {v u : Tensor ℝ}
    (hv : Valid c init v u) : ∀ p, v p = factor c d * (factor c s * u p) := by
  sorry

/-- `Rec.states_graded`'s `h0`: the inits, from `admit` and the init shifts on the slot nodes. -/
theorem recur_init (h : Scanned t c w γ dom ds i args carries at_ out along body body' outer outer')
    (hg : graded γ ds carries = true) :
    ∀ s d, γ s = some d →
      Recur.init carries 1 (fun _ => (0,0)) (body outer) s =
        c ^ (d : ℝ) • Recur.init carries c (fun n => (ds n).shift) (body' outer') s := by
  sorry

/-- `Rec.states_graded`'s `hs`: one step, from `(ds next).degree = γ slot` and the invariant below `i`. -/
theorem recur_step (h : Scanned t c w γ dom ds i args carries at_ out along body body' outer outer')
    (hg : graded γ ds carries = true) :
    ∀ k (σ σ' u u' : Nat → Tensor ℝ),
      (∀ s d, γ s = some d → σ s = c ^ (d : ℝ) • σ' s) →
      (∀ j d, streamDegree at_ ds j = some d → u j = c ^ (d : ℝ) • u' j) →
      ∀ s d, γ s = some d →
        Recur.next carries at_ along body outer k σ u s =
          c ^ (d : ℝ) • Recur.next carries at_ along body' outer' k σ' u' s := by
  sorry

/-- `Rec.states_graded`'s `hx`: the streams, from their operands' facts. -/
theorem recur_streams (h : Scanned t c w γ dom ds i args carries at_ out along body body' outer outer') :
    ∀ k j d, streamDegree at_ ds j = some d →
      Recur.streams args at_ along (body outer) k j =
        c ^ (d : ℝ) • Recur.streams args at_ along (body' outer') k j := by
  sorry

/-- The central claim: where the grading passes, the scaled run's states are the adjusted run's, each at its
    proposed degree. `Rec.states_graded` at the three lemmas above. -/
theorem recur_states_sound (h : Scanned t c w γ dom ds i args carries at_ out along body body' outer outer')
    (hg : graded γ ds carries = true) :
    ∀ k s d, γ s = some d → ∀ p,
      Recur.states args carries at_ along 1 (fun _ => (0,0)) body outer k s p =
        factor c d * Recur.states args carries at_ along c (fun n => (ds n).shift) body' outer' k s p := by
  intro k s d hd p
  exact congrFun (Rec.states_graded γ (streamDegree at_ ds) c _ _ _ _ _ _
    (recur_init h hg) (recur_step h hg) (recur_streams h) k s d hd) p

/-- `transfer_sound`'s `.recur` case: the node's value has the fact `recurFact` reports. -/
theorem recur_sound (h : Scanned t c w γ dom ds i args carries at_ out along body body' outer outer') :
    Valid c (recurFact γ ds carries out)
      (Recur.value args carries at_ out along 1 (fun _ => (0,0)) body outer)
      (Recur.value args carries at_ out along c (fun n => (ds n).shift) body' outer') := by
  sorry

/-- On a wire passing `zerosOk`, each slot a recurrence flags zero holds zero before the first step, under any
    binding of slot nodes: what a read blocked at `Recur.zeroSlots` may assume. -/
theorem first_state_zero (ht : Domain t) (hz : zerosOk t.toValued = true) (ctx : Context) (e : Env ℝ) (c : ℝ)
    (shifts : Nat → Shift) {n : Nat} {ls : List Nat} (hn : n < t.term.nodes.size)
    (hr : t.nd n = .recur ls args carries at_ out along)
    (outer : Binding) (houter : ∀ m v, outer m = some v → ∃ ks, t.nd m = .slot ks) {fuel : Nat} (hf : n ≤ fuel) :
    ∀ s ∈ Term.Recur.zeroSlots carries, ∀ p,
      Recur.states args carries at_ along c shifts (valueAt t ctx e c shifts fuel) outer 0 s p = 0 := by
  sorry

/-- The invariant at every node under every related pair of bindings: `profile_sound`'s `inv` (`:493`), with
    `recur_sound` at the `recur` nodes and the bindings at the slots. -/
theorem value_sound (ht : Domain t) (ctx : Context) (hc : 0 < c) (w : Weights) (γ : Grading) (dom : Dominance)
    {b b' : Binding} (hb : Related c (factOf t w γ dom) b b') {n fuel : Nat} (hn : n < t.term.nodes.size)
    (hf : n < fuel) :
    Valid c (factOf t w γ dom n)
      (valueAt t ctx (scaleW t w c e) 1 (fun _ => (0,0)) fuel b n)
      (valueAt t ctx e c (fun m => (factOf t w γ dom m).shift) fuel b' n) := by
  sorry

/-- Fuel above the node does not matter. -/
theorem valueAt_fuel (ht : Domain t) (ctx : Context) (e : Env ℝ) (c : ℝ) (shifts : Nat → Shift) (b : Binding)
    {n f f' : Nat} (hf : n < f) (hf' : n < f') :
    valueAt t ctx e c shifts f b n = valueAt t ctx e c shifts f' b n := by
  sorry

/-- Without a recurrence the new `evaluate` is master's fold, so `eval_agrees` (`:533`) stands. -/
theorem evaluate_build (ht : Domain t)
    (hr : ∀ n ls args carries at_ out along, t.nd n ≠ .recur ls args carries at_ out along)
    (ctx : Context) (e : Env ℝ) (c : ℝ) (shifts : Nat → Shift) :
    evaluate t ctx e c shifts =
      build (fun _ => 0) (fun get n => step t ctx e c (shifts n) get n) t.term.nodes.size t.term.root := by
  sorry

theorem profile_sound (ht : Domain t) (ctx : Context) (hc : 0 < c) (w : Weights) (γ : Grading) (dom : Dominance)
    (p : Profile) (hp : profile t w γ dom = some p) :
    eval t ctx (scaleW t w c e) = factor c p.degree • evaluate t ctx e c (p.shifts.getD · (0,0)) := by
  sorry

/-- Every weighted quantity scaled at once, all draws fixed. At `Weights.ofSlot i` and a term with no recurrence
    this is master's `exact_sound` (`:577`). -/
theorem exact_sound (ht : Domain t) (ctx : Context) {w : Weights} {γ : Bool → Grading} {d : ℚ}
    (h : read t w γ = some (.exact d)) (hc : 0 < c) :
    eval t ctx (scaleW t w c e) = c ^ (d : ℝ) • eval t ctx e := by
  sorry

theorem floor_sound (ht : Domain t) (ctx : Context) {w : Weights} {γ : Bool → Grading} {a b : Profile}
    (h : read t w γ = some (.floor a b)) (hc : 0 < c) :
    ∀ p ∈ [a,b], eval t ctx (scaleW t w c e) =
      c ^ (p.degree : ℝ) • evaluate t ctx e c (p.shifts.getD · (0,0)) := by
  sorry

theorem signal_sound (ht : Domain t) (ctx : Context) {w : Weights} {γ : Bool → Grading} {a : Profile}
    (h : read t w γ = some (.signal a)) (hc : 0 < c) :
    eval t ctx (scaleW t w c e) = c ^ (a.degree : ℝ) • evaluate t ctx e c (a.shifts.getD · (0,0)) := by
  sorry

end TensorEngine.Core.Degree

/-! ## B. `Proofs/Core/TimeCarry.lean` -/

namespace TensorEngine.Core.Time

open TensorEngine.Core.Degree

/-! ### Unrolling one carry -/

/-- A carry with per-step ratio and gain is the weighted sum of its sequence, plus the init's decay. The one
    statement of the recurrence-to-filter tie. -/
theorem affine_unroll (a b : ℕ → ℝ) (s₀ : ℝ) (x : ℕ → ℝ) (t : ℕ) :
    Rec.states s₀ (fun k s u => a k * s + b k * u) x t =
      (∏ i ∈ Finset.range t, a i) * s₀ +
        ∑ k ∈ Finset.range t, (b k * ∏ l ∈ Finset.Ico (k + 1) t, a l) * x k := by
  sorry

/-- At rational gaps the weights are `solved`'s. -/
theorem solved_sound {ρ b : Gaps} {g : Rat × Rat} {f : RFilter} {r q : ℚ}
    (hρ : ρ.atBase g = some r) (hb : b.atBase g = some q) (hf : (solved ρ b).atBase g = some f)
    (s₀ : ℝ) (x : ℕ → ℝ) (t : ℕ) :
    Rec.states s₀ (fun _ s u => (r : ℝ) * s + (q : ℝ) * u) x t =
      (r : ℝ) ^ t * s₀ + ∑ k ∈ Finset.range t, (f.weight k : ℝ) * x (t - 1 - k) := by
  sorry

/-- A decayed running extremum is the largest of the decayed init and the decayed earlier entries. -/
theorem extremum_unroll {ρ : ℝ} (hρ : 0 ≤ ρ) (s₀ : ℝ) (x : ℕ → ℝ) (t : ℕ) :
    let s := Rec.states s₀ (fun _ s u => max (ρ * s) u) x t
    ρ ^ t * s₀ ≤ s ∧ (∀ k < t, ρ ^ k * x (t - 1 - k) ≤ s) ∧
      (s = ρ ^ t * s₀ ∨ ∃ k < t, s = ρ ^ k * x (t - 1 - k)) := by
  sorry

/-- amsgrad's three carries `(m, v, v̂max)`: the first moment is bounded by the running max of the second, at
    every betas in [0, 1]. -/
theorem amsgrad_bound {β₁ β₂ : ℝ} (h1 : 0 ≤ β₁) (h1' : β₁ ≤ 1) (h2 : 0 ≤ β₂) (h2' : β₂ ≤ 1) (g : ℕ → ℝ) (t : ℕ) :
    let s := Rec.states ((0, 0, 0) : ℝ × ℝ × ℝ)
      (fun _ s u => (β₁ * s.1 + (1 - β₁) * u, β₂ * s.2.1 + (1 - β₂) * u ^ 2,
        max s.2.2 (β₂ * s.2.1 + (1 - β₂) * u ^ 2))) g t
    (1 - β₂) * s.1 ^ 2 ≤ s.2.2 := by
  sorry

/-- A numerator filter on `y` against a decayed running max of `x ≥ |y|` (Adamax: `x = |g| + ε`). -/
theorem maxBound_sound {a : RFilter} {ρ C : ℚ} (h : maxBound a ρ = some C) (x y : ℕ → ℝ)
    (hy : ∀ k, |y k| ≤ x k) (t : ℕ) :
    |∑ k ∈ Finset.range t, (a.weight k : ℝ) * y (t - 1 - k)| ≤
      (C : ℝ) * Rec.states (0 : ℝ) (fun _ s u => max ((ρ : ℝ) * s) u) x t := by
  sorry

/-! ### The kinds, on the executed body (`c = 1`, pointwise operands) -/

/-- An optional factor's value (`none`: 1). -/
def factorAt (V : Nat → Term.Tensor ℝ) (r : Option Nat) (q : Term.Coord) : ℝ :=
  match r with
  | some n => V n q
  | none => 1

section Kinds

variable {t : Diagram} (ht : Domain t) (ctx : Context) (e : Term.Env ℝ) (shifts : Nat → Shift)
  {args : List Nat} {carries : List Term.Carry} {at_ : List Nat} {along : Nat} {cr : Term.Carry}
  (hv : Term.Recur.valid t.term args carries at_ along = true) (hcr : cr ∈ carries)
  (outer : Binding) (houter : ∀ n v, outer n = some v → ∃ ls, t.nd n = .slot ls)

include ht hv hcr houter

theorem kind_affine_sound {r g : Option Nat} {x : Nat} (hk : carryKind t.term carries at_ cr = .affine r g x)
    (shared : ctx.broadcast = fun _ _ => id) {fuel : ℕ} (hf : cr.next < fuel) (k : ℕ)
    (σ u : Nat → Term.Tensor ℝ) (p : Term.Coord) :
    let V := valueAt t ctx e 1 shifts fuel (Recur.bind carries at_ outer σ u)
    let q := p.set along k
    Recur.next carries at_ along (valueAt t ctx e 1 shifts fuel) outer k σ u cr.slot p =
      factorAt V r q * σ cr.slot q + factorAt V g q * V x q := by
  sorry

theorem kind_extremum_sound {r : Option Nat} {x : Nat} (hk : carryKind t.term carries at_ cr = .extremum r x)
    (shared : ctx.broadcast = fun _ _ => id) {fuel : ℕ} (hf : cr.next < fuel) (k : ℕ)
    (σ u : Nat → Term.Tensor ℝ) (p : Term.Coord) :
    let V := valueAt t ctx e 1 shifts fuel (Recur.bind carries at_ outer σ u)
    let q := p.set along k
    Recur.next carries at_ along (valueAt t ctx e 1 shifts fuel) outer k σ u cr.slot p =
      max (factorAt V r q * σ cr.slot q) (V x q) := by
  sorry

/-- A schedule carry's step reads its own state alone. -/
theorem kind_schedule_sound (hk : carryKind t.term carries at_ cr = .schedule) (c : ℝ) (fuel k : ℕ)
    (σ σ' u u' : Nat → Term.Tensor ℝ) (hσ : σ cr.slot = σ' cr.slot) :
    Recur.next carries at_ along (valueAt t ctx e c shifts fuel) outer k σ u cr.slot =
      Recur.next carries at_ along (valueAt t ctx e c shifts fuel) outer k σ' u' cr.slot := by
  sorry

end Kinds

/-! ### Schedule scalars -/

/-- `σ` has the normal form `s`. -/
def Sched.Holds (s : Sched) (σ : ℕ → ℝ) : Prop :=
  0 ≤ s.ratio ∧ s.ratio < 1 ∧ 0 ≤ s.bound ∧
  (∀ t, t < s.heads.length → σ t = ((s.heads.getD t 0 : ℚ) : ℝ)) ∧
  ∀ t, s.heads.length ≤ t → |σ t - (s.limit : ℝ)| ≤ (s.bound : ℝ) * (s.ratio : ℝ) ^ t

theorem debias_holds (β : ℚ) (h0 : 0 ≤ β) (h1 : β < 1) :
    (Sched.debias β).Holds fun t => 1 / (1 - (β : ℝ) ^ (t + 1)) := by
  sorry

/-- What `corrected` means: the correction times the EMA's partial sum is 1. -/
theorem debias_normalises (β : ℚ) (t : ℕ) (hβ : (β : ℝ) ^ (t + 1) ≠ 1) :
    1 / (1 - (β : ℝ) ^ (t + 1)) * ∑ k ∈ Finset.range (t + 1), ((emaR β).weight k : ℝ) = 1 := by
  sorry

theorem Sched.Holds.pad {s : Sched} {σ : ℕ → ℝ} (h : s.Holds σ) {v : ℚ} (hv : σ s.heads.length = (v : ℝ)) :
    (s.pad v).Holds σ := by
  sorry

theorem Sched.mul_holds {a b : Sched} {σ τ : ℕ → ℝ} (ha : a.Holds σ) (hb : b.Holds τ)
    (hl : a.heads.length = b.heads.length) :
    (a.mul b).Holds fun t => σ t * τ t := by
  sorry

/-! ### Memory class -/

/-- The one refusal: `checked_memory_class`'s when `normalised` is the declared `keeps_second_moment`. -/
theorem admissible_refuses (m : Program.Memory) (normalised : Bool) :
    admissible m normalised = false ↔ m = .hybrid ∧ normalised = false := by
  sorry

/-- Against the clocks `Program.valid` accepts (`Core/TimeProgram.lean:109`): when the second clock alone moves, a
    carry runs on it. -/
theorem hybrid_clock {m : Program.Memory} {normalised : Bool} {c : Clocks}
    (ha : admissible m normalised = true) (hv : Program.valid m c = true)
    (h1 : (c.first == .zero) = true) (h2 : (c.second == .zero) = false) : normalised = true := by
  sorry

end TensorEngine.Core.Time
