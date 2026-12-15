/- The backward route across the LP's feasible set (O34 piece 3c: `Core/NetsorLimit.lean`'s `bwdRoute`, `bwdLift`;
   `Core/Chain.lean`'s `Solved.relabelled`). The logits' gain is the product of its base constants' factors
   (`Prog.logit_atoms`), so a point `y` of the LP moves it by `n` to the change of the gain form (`gainForm`); a certified
   `ub` on that form keeps it at most 1 at every feasible point, where the lift holds (`ub_lift`). A report drops
   `bwdPremise` only at reads whose every source is a marked op's `linear_backward_random` reading, the route's bound
   certified with its pins among the read's (`report_relabel_sound`), and keeps every other premise
   (`relabelled_spec`, `named_relabelled`) and credit condition (`relabel_credit`). Open (`bwdRefusal`): each marked
   call's row tied to its chain's gain. -/
import TensorEngine.Proofs.Core.Cert
import TensorEngine.Proofs.Core.NetsorGain

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Core.Netsor

open TensorEngine.Programs TensorEngine.Rate TensorEngine.Solver TensorEngine.Core.Cert

variable {p : Prog}

/-! ### The logits' gain form -/

/-- `Expr.facK` is the product of `Expr.atoms`' factors. -/
theorem Expr.facK_atoms (e : ℕ → ℝ) {tg : ℕ → ℝ} {ta : ℕ → List ℕ} (h : ∀ j, tg j = ((ta j).map e).prod) :
    ∀ x : Expr, x.facK e tg = ((x.atoms ta).map e).prod
  | .g j => h j
  | .v _ | .c _ | .add _ _ | .seed => by simp [Expr.facK, Expr.atoms]
  | .act _ x => by simpa [Expr.facK, Expr.atoms] using Expr.facK_atoms e h x
  | .vjp _ dy _ => by simpa [Expr.facK, Expr.atoms] using Expr.facK_atoms e h dy
  | .mul a b => by cases a <;> cases b <;> simp [Expr.facK, Expr.atoms]

/-- `Prog.gainK` is the product of `Prog.gainAtoms`' factors. -/
theorem Prog.gainK_atoms (p : Prog) (e : ℕ → ℝ) (j : ℕ) : p.gainK e j = ((p.gainAtoms j).map e).prod := by
  induction j using Nat.strong_induction_on with
  | _ j ih =>
    have hg : ∀ i, (if _ : i < j then p.gainK e i else 1) =
        ((if _ : i < j then p.gainAtoms i else []).map e).prod := fun i => by
      split
      · exact ih i ‹_›
      · rfl
    rw [Prog.gainK, Prog.gainAtoms]
    cases p.instrs[j]? with
    | none => rfl
    | some ins =>
      rw [List.map_cons, List.prod_cons]
      exact congrArg (_ * ·) (Expr.facK_atoms e hg _)

/-- **The logits' gain is its base constants' product** (`Prog.logitAtoms`): the factor `bwdLimitOps_lift_bounded`
    bounds. -/
theorem Prog.logit_atoms (p : Prog) (e : ℕ → ℝ) :
    e p.scale * p.readout.facK e (p.gainK e) = (p.logitAtoms.map e).prod := by
  rw [Prog.logitAtoms, List.map_cons, List.prod_cons, Expr.facK_atoms e (p.gainK_atoms e)]

theorem prod_rpow {b : ℝ} (hb : 0 < b) (d : ℕ → ℝ) :
    ∀ l : List ℕ, (l.map fun q => b ^ d q).prod = b ^ (l.map d).sum
  | [] => by simp
  | q :: l => by rw [List.map_cons, List.prod_cons, prod_rpow hb d l, List.map_cons, List.sum_cons, Real.rpow_add hb]

/-- Base constant `q`'s gauge form (`gaugeForm` of its parameter; empty where it has none). -/
def gaugeOf (c : Cert) (p : Prog) (q : ℕ) : Form := ((p.params[q]?).bind (gaugeForm c)).getD []

theorem sum_map_sub' {α : Type} (a b : α → ℝ) :
    ∀ l : List α, (l.map fun q => a q - b q).sum = (l.map a).sum - (l.map b).sum
  | [] => by simp
  | q :: l => by
    simp only [List.map_cons, List.sum_cons, sum_map_sub' a b l]
    ring

theorem evalR_flatMap {α : Type} (g : α → Form) (y : ℕ → ℝ) :
    ∀ l : List α, evalR (l.flatMap g) y = (l.map fun a => evalR (g a) y).sum
  | [] => rfl
  | a :: l => by rw [List.flatMap_cons, evalR_append, evalR_flatMap g y l, List.map_cons, List.sum_cons]

/-- The gain form is the sum of the logits' base constants' gauge forms. -/
theorem gainForm_eval {c : Cert} {f : Form} (h : gainForm c p = some f) (y : ℕ → ℝ) :
    evalR f y = (p.logitAtoms.map fun q => evalR (gaugeOf c p q) y).sum := by
  unfold gainForm at h
  dsimp only at h
  split at h
  · obtain rfl := Option.some.inj h
    rw [List.flatMap_map]
    exact evalR_flatMap _ y _
  · cases h

/-- `sameForm` forms agree at every point. -/
theorem sameForm_eval {f g : Form} (h : sameForm f g = true) (y : ℕ → ℝ) : evalR f y = evalR g y := by
  have hc := evalR_clean (f ++ g.map fun e => (e.1, -e.2)) y
  rw [List.isEmpty_iff.mp h, evalR_nil, evalR_append, evalR_neg] at hc
  linarith

/-- The constant a fixed factor adds to a gauge (`factor`'s fixed case); 0 for a multiplier variable or none. -/
def fixedFactor (c : Cert) (g : GOp) : ℚ :=
  match g.factor with
  | some (some e) => (along c e).getD 0
  | _ => 0

/-- `gaugeForm` is the gauge `compile` reads (`gauge`) at `x*` less its fixed factor's constant, so at a point `y` the
    gauge is the form at `y` plus that constant, and `gaugeGain`'s exponent is its change from `x*` to `y`. -/
theorem gaugeForm_gauge {c : Cert} {q : String} {g : GOp} {f : Form} {a : ℚ}
    (hg : c.ops.find? (·.param == some q) = some g) (hf : gaugeForm c q = some f) (ha : gauge c g q = .ok a) :
    (a : ℝ) = evalR f (solved c) + fixedFactor c g := by
  simp only [gaugeForm, hg, Option.bind_eq_bind, Option.bind_some] at hf
  simp only [gauge] at ha
  cases hs : varOf c "sigma" q with
  | none => simp [hs] at hf
  | some s =>
    simp only [hs, Option.bind_some] at hf ha
    unfold factor at ha
    unfold fixedFactor
    rcases hfac : g.factor with _ | _ | e
    · simp only [hfac] at hf ha
      cases hf
      cases ha
      simp [evalR, solved]
    · simp only [hfac] at hf ha
      cases hal : varOf c "alpha" g.out with
      | none => simp [hal] at hf
      | some al =>
        simp only [hal, Option.map_some, Option.some.injEq] at hf ha
        subst hf
        cases ha
        simp [evalR, solved]
    · simp only [hfac] at hf ha
      cases hf
      cases hal : along c e with
      | none => simp [hal, Option.elim, throw, throwThe, MonadExceptOf.throw] at ha
      | some v =>
        simp only [hal, Option.elim] at ha
        cases ha
        simp [evalR, solved, hal]

/-! ### The lift across the feasible set -/

/-- How base constant `q` moves from `x*` to the LP point `y` at width `n` (from 1 on): by `n` to the change of its gauge
    (`gaugeOf`, `gaugeForm_gauge`), the weight `κ n^gauge` its compiled op reads (`Prog.weight`) at `y` over that at
    `x*`. -/
def gaugeGain (c : Cert) (p : Prog) (y : ℕ → ℝ) (n q : ℕ) : ℝ :=
  ((max n 1 : ℕ) : ℝ) ^ (evalR (gaugeOf c p q) y - evalR (gaugeOf c p q) (solved c))

/-- **The backward lift at every feasible point (gate iii).** If the checker certifies a `ub` line (`ubVerdict`, strict)
    whose form is the logits' gain form (`gainForm`, `sameForm`: `bwdRoute`'s choice), then at every point `y` of the
    LP's feasible set (the recipe at any capped divisor scales, the bound's pins fixed) the move of the base constants
    from `x*` to `y` (`gaugeGain`) keeps the logits' gain at most 1, so each op `limitOps` marks backward has its
    backward row's lift (`bwdLimitOps_lift_bounded`) under every abc rescaling with that move. -/
theorem ub_lift {c : Cert} (hc : compile c = .ok p) (hstrict : c.whatIf = []) {j : ℕ} {why : ℕ → Option Rejection}
    (hub : ubVerdict c (splitsOf c (replays c)) (errors c) (unmet c) why j = none) {f form : Form} {proof : Proof}
    (hg : gainForm c p = some f) (hj : c.ubs[j]? = some (form, proof)) (hf : sameForm form f = true)
    {i : ℕ} (hi : (limitOps c .backward)[i]? = some true) (μ : Model) (hμ : μ.Proved c)
    (hκ : ∀ q < p.params.length, μ.κ q ≠ 0) {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s)
    {sc y : ℕ → ℝ} (hsc : CappedScales c sc) (hy : Holds c (replays c) sc y)
    (hpins : ∀ k ∈ c.ubPins (splitsOf c (replays c)) j, y k = solved c k)
    {κ' η' τ : ℕ → ℕ → ℝ} (hcl : BwdClass μ κ' η' τ (gaugeGain c p y)) :
    ∃ g t, c.ops[i]? = some g ∧ g.ins = [t] ∧ BwdLift (I := I) p μ κ' η' τ (gaugeGain c p y) t := by
  obtain ⟨-, -, form', hform', hb⟩ := certified_ub c j hub hstrict
  obtain rfl : form' = form := by simpa [hj] using hform'.symm
  have hle := hb sc y hsc hy hpins
  refine bwdLimitOps_lift_bounded hc hi μ hμ hκ hI hcl 1 fun n => ?_
  have hb1 : (1 : ℝ) ≤ ((max n 1 : ℕ) : ℝ) := by exact_mod_cast le_max_right n 1
  rw [Prog.logit_atoms]
  show (p.logitAtoms.map fun q => ((max n 1 : ℕ) : ℝ) ^
    (evalR (gaugeOf c p q) y - evalR (gaugeOf c p q) (solved c))).prod ≤ 1
  rw [prod_rpow (by linarith) _ p.logitAtoms]
  refine Real.rpow_le_one_of_one_le_of_nonpos hb1 ?_
  rw [sum_map_sub', ← gainForm_eval hg, ← gainForm_eval hg, ← sameForm_eval hf, ← sameForm_eval hf]
  linarith

/-! ### The route -/

/-- What a route claims (`bwdRoute`): the certificate compiles, the route's bound is a `ub` line on the logits' gain
    form, and it marks only ops `limitOps` marks backward. -/
def _root_.TensorEngine.Core.Cert.Lift.Sound (l : Lift) (c : Cert) : Prop :=
  ∀ j mask, l.route = some (j, mask) → ∃ p f form proof, compile c = .ok p ∧ gainForm c p = some f ∧
    c.ubs[j]? = some (form, proof) ∧ sameForm form f = true ∧
    ∀ op, mask.getD op false = true → (limitOps c .backward)[op]? = some true

theorem bwdRoute_spec {c : Cert} {j : ℕ} {mask : List Bool} (h : bwdRoute c p = some (j, mask)) :
    ∃ f form proof, gainForm c p = some f ∧ c.ubs[j]? = some (form, proof) ∧ sameForm form f = true ∧
      mask = p.limitOps c .backward := by
  unfold bwdRoute at h
  split at h
  · cases hg : gainForm c p with
    | none => simp [hg] at h
    | some f =>
      simp only [hg, Option.bind_some, Option.map_eq_some_iff, Prod.mk.injEq] at h
      obtain ⟨j', hj, rfl, rfl⟩ := h
      obtain ⟨hlt, hp, -⟩ := List.findIdx?_eq_some_iff_getElem.mp hj
      exact ⟨f, _, _, rfl, List.getElem?_eq_getElem hlt, hp, rfl⟩
  · cases h

/-- The routes `bwdRoute` gives are sound: `bwdLift` with its marks in place of none (slice C's switch). -/
theorem bwdRoute_sound {c : Cert} (hc : compile c = .ok p) (why : String) :
    Lift.Sound { route := bwdRoute c p, why } c := by
  intro j mask h
  obtain ⟨f, form, proof, hf, hj, hs, rfl⟩ := bwdRoute_spec h
  refine ⟨p, f, form, proof, hc, hf, hj, hs, fun op hop => ?_⟩
  simp only [limitOps, hc]
  rw [List.getD_eq_getElem?_getD] at hop
  cases ho : (p.limitOps c .backward)[op]? <;> simp_all

/-- `bwdLift`'s route is sound: `bwdRoute`'s bound, no op marked. -/
theorem bwdLift_sound (c : Cert) : (bwdLift c (compile c)).Sound c := by
  intro j mask h
  cases hc : compile c with
  | error e => simp [bwdLift, hc, Except.toOption] at h
  | ok p =>
    simp only [bwdLift, hc, Except.toOption, Option.bind_some, Option.map_eq_some_iff, Prod.mk.injEq] at h
    obtain ⟨⟨j', m⟩, hr, rfl, rfl⟩ := h
    obtain ⟨f, form, proof, hf, hj, hs, -⟩ := bwdRoute_spec hr
    exact ⟨p, f, form, proof, rfl, hf, hj, hs, fun op hop => by simp at hop⟩

end TensorEngine.Core.Netsor

namespace TensorEngine.Core.Cert

open TensorEngine.Programs TensorEngine.Rate TensorEngine.Solver TensorEngine.Core.Netsor

/-! ### The relabelled report -/

/-- A lifted source is `linear_backward_random`'s reading at the backward edge of an op the mask marks. -/
theorem lifted_site {marked : List Bool} {src : Source} (h : src.lifted marked = true) :
    src.claim = some bwdClaim ∧ ∃ op, src.site = some (op, .backward) ∧ marked.getD op false = true := by
  unfold Source.lifted at h
  simp only [Bool.and_eq_true, beq_iff_eq] at h
  obtain ⟨hc, hs⟩ := h
  refine ⟨hc, ?_⟩
  split at hs
  · exact ⟨_, ‹_›, hs⟩
  · cases hs

/-- An op `Solved.liftMask` marks is the route's, its bound certified in the solve with its pins among `pins`. -/
theorem liftMask_spec {s : Solved} {pins : List ℕ} {op : ℕ} (h : (s.liftMask pins).getD op false = true) :
    ∃ j mask, s.lift.route = some (j, mask) ∧ s.ubs[j]? = some none ∧
      (∀ k ∈ s.cert.ubPins s.splits j, k ∈ pins) ∧ mask.getD op false = true := by
  unfold Solved.liftMask at h
  cases hr : s.lift.route with
  | none => simp [hr] at h
  | some route =>
    obtain ⟨j, mask⟩ := route
    simp only [hr] at h
    by_cases hc : ((s.ubs[j]?).any (·.isNone) && (s.cert.ubPins s.splits j).all pins.contains) = true
    · simp only [hc, ↓reduceIte] at h
      simp only [Bool.and_eq_true, List.all_eq_true, List.contains_iff_mem] at hc
      obtain ⟨hu, hp⟩ := hc
      refine ⟨j, mask, rfl, ?_, hp, h⟩
      cases hj : s.ubs[j]? with
      | none => simp [hj] at hu
      | some v => cases v <;> simp_all
    · simp [hc] at h

/-- A bound `settle` reports certified has the verdict `ub_lift` reads. -/
theorem settle_ub {prior : List Solved} {c : Cert} {l : Lift} {j : ℕ} (h : (settle prior c l).ubs[j]? = some none) :
    ubVerdict c (splitsOf c (replays c)) (errors c) (unmet c) (pinWhy prior c) j = none := by
  simp only [settle, List.getElem?_map] at h
  by_cases hj : j < c.ubs.length
  · rw [List.getElem?_range hj] at h
    simpa using h
  · rw [List.getElem?_eq_none (by simpa using hj)] at h
    cases h

/-- **A dropped `bwdPremise` is lifted (gate b).** If a read of a solve settled with a sound route (`bwdLift_sound`)
    `lifts` at the mask `Solved.liftMask` gives it (so `relabel` drops `bwdPremise`), then every source of `bwdPremise`
    is `linear_backward_random`'s reading at the backward edge of an op whose lift (`BwdLift`) holds at every point of
    the LP's feasible set agreeing with the read's pins (`ub_lift`: the route's bound is certified in the solve, its pins
    among the read's). -/
theorem report_relabel_sound {prior : List Solved} {c : Cert} {l : Lift} (hl : l.Sound c) (hstrict : c.whatIf = [])
    {pins : List ℕ} {ps : List Source} (h : Source.lifts ((settle prior c l).liftMask pins) ps = true) :
    ∃ p, compile c = .ok p ∧ ∀ src ∈ ps, src.premise = bwdPremise → src.claim = some bwdClaim ∧
      ∃ op, src.site = some (op, .backward) ∧
      ∀ μ : Model, μ.Proved c → (∀ q < p.params.length, μ.κ q ≠ 0) → ∀ {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ},
        RateIdeal I s → ∀ sc y : ℕ → ℝ, CappedScales c sc → Holds c (replays c) sc y →
        (∀ k ∈ pins, y k = solved c k) → ∀ {κ' η' τ : ℕ → ℕ → ℝ}, BwdClass μ κ' η' τ (gaugeGain c p y) →
          ∃ g t, c.ops[op]? = some g ∧ g.ins = [t] ∧ BwdLift (I := I) p μ κ' η' τ (gaugeGain c p y) t := by
  obtain ⟨⟨s0, hs0, hp0⟩, hall⟩ := (lifts_iff _ _).1 h
  obtain ⟨-, _, -, hm0⟩ := lifted_site (hall s0 hs0 hp0)
  obtain ⟨j, mask, hr, hu, hpins, -⟩ := liftMask_spec (s := settle prior c l) hm0
  obtain ⟨p, f, form, proof, hc, hf, hj, hs, hmask⟩ := hl j mask hr
  refine ⟨p, hc, fun src hsrc hp => ?_⟩
  obtain ⟨hcl, op, hso, hm⟩ := lifted_site (hall src hsrc hp)
  obtain ⟨j', mask', hr', -, -, hm'⟩ := liftMask_spec (s := settle prior c l) hm
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj (hr.symm.trans hr'))
  exact ⟨hcl, op, hso, fun μ hμ hκ I s hI sc y hsc hy hpy κ' η' τ hB =>
    ub_lift hc hstrict (settle_ub hu) hf hj hs (hmask op hm') μ hμ hκ hI hsc hy (fun k hk => hpy k (hpins k hk)) hB⟩

/-- **What a report prints (gate a).** A read's reported premises (`Solved.relabelled`) are its own but `bwdPremise`;
    `bwdPremise` unless the read `lifts`; `limitPremise` and the route's bound's premises where it does. Its claims are
    its own, and the bound's where it lifts. -/
theorem relabelled_spec (s : Solved) (gain : Read) (pins : List ℕ) (r : Read) :
    (∀ q, q ∈ (s.relabelled gain pins r).2.1 ↔
      (q ∈ r.2.1.map (·.premise) ∧ (q ≠ bwdPremise ∨ Source.lifts (s.liftMask pins) r.2.1 = false)) ∨
      ((q = limitPremise ∨ q ∈ gain.2.1.map (·.premise)) ∧ Source.lifts (s.liftMask pins) r.2.1 = true)) ∧
    (∀ cl ∈ r.1, cl ∈ (s.relabelled gain pins r).1) ∧
    (Source.lifts (s.liftMask pins) r.2.1 = true → ∀ cl ∈ gain.1, cl ∈ (s.relabelled gain pins r).1) := by
  refine ⟨fun q => ?_, fun cl hcl => ?_, fun hl cl hcl => ?_⟩
  · simp only [Solved.relabelled, relabel_iff, List.mem_cons]
  · simp only [Solved.relabelled]
    split <;> simp [hcl]
  · simp [Solved.relabelled, hl, hcl]

/-- A member premise the solve names (`Named`) is reported with every step, relabelled: as itself unless it is
    `bwdPremise` at a read that lifts (`named_reported`, pre-relabel). -/
theorem named_relabelled {prior : List Solved} {c : Cert} {l : Lift} {name : String} (h : Named c (replays c) name)
    (gain : Read) (k : ℕ) :
    let s := settle prior c l
    let r := readsOf c (replays c) (solvePremises c (replays c)) k
    name ∈ (s.relabelled gain (pinReads c s.splits k) r).2.1 ∨
      name = bwdPremise ∧ Source.lifts (s.liftMask (pinReads c s.splits k)) r.2.1 = true := by
  intro s r
  have hm := named_reported h k
  rw [(relabelled_spec s gain _ r).1]
  by_cases hn : name = bwdPremise
  · cases hl : Source.lifts (s.liftMask (pinReads c s.splits k)) r.2.1
    · exact Or.inl (Or.inl ⟨hm, Or.inr rfl⟩)
    · exact Or.inr ⟨hn, rfl⟩
  · exact Or.inl (Or.inl ⟨hm, Or.inl hn⟩)

/-- Only `linear_backward_random`'s credit carries `bwdPremise` as a condition (`Generated/Credit.lean`). -/
theorem credit_bwdPremise : ∀ cr ∈ Generated.credits, bwdPremise ∈ cr.conditions → cr.claim = bwdClaim := by
  decide +kernel

/-- **Credit conditions survive the relabelling (gate c).** Each condition of a credit row that a read rests on is
    reported, but `bwdPremise`, `linear_backward_random`'s only, at a read that lifts (`report_relabel_sound`). -/
theorem relabel_credit (s : Solved) (gain : Read) (pins : List ℕ) (r : Read) {cr : Generated.Credit}
    (hcr : cr ∈ Generated.credits) {cond : String} (hc : cond ∈ cr.conditions) (hr : cond ∈ r.2.1.map (·.premise)) :
    cond ∈ (s.relabelled gain pins r).2.1 ∨
      cond = bwdPremise ∧ cr.claim = bwdClaim ∧ Source.lifts (s.liftMask pins) r.2.1 = true := by
  rw [(relabelled_spec s gain pins r).1]
  by_cases hn : cond = bwdPremise
  · cases hl : Source.lifts (s.liftMask pins) r.2.1
    · exact Or.inl (Or.inl ⟨hr, Or.inr rfl⟩)
    · exact Or.inr ⟨hn, credit_bwdPremise cr hcr (hn ▸ hc), rfl⟩
  · exact Or.inl (Or.inl ⟨hr, Or.inl hn⟩)

end TensorEngine.Core.Cert
