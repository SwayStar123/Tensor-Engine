/- The generated act rule read through `Reads`: every activation at once (`genFwdHyp_act`), from the real reading of
   whichever claim the rule selects for the activation. No activation is named, so one added to the registry needs no
   new theorem here; the Link3 theorems derive the reading from the claims. -/
import TensorEngine.Proofs.RuleCheck.ActBounded
import TensorEngine.Proofs.RuleCheck.LangReads

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- A `case` is read through the alternative it selects for the string it takes (`none`: the rule fails). -/
theorem reads_case {env : Env} {sx : Str} {cases : Cases} {q : ℝ → ℝ} (v : String)
    (hs : ∀ s0 v' s1, (env.str sx).run s0 = .ok (v', s1) → v' = v)
    (hall : ∀ e, cases.select v = some e → Reads A r env e q) : Reads A r env (.case sx cases) q := by
  cases hsel : cases.select v with
  | some e => exact Reads.case hs hsel (hall e hsel)
  | none =>
    refine Reads.leaf fun s ts s' hrun _ => ?_
    simp only [eval] at hrun
    obtain ⟨v', s1, h1, h2⟩ := run_bind_ok' _ _ _ _ _ hrun
    obtain rfl := hs s v' s1 h1
    exact absurd h2 (evalCase_none env v' cases hsel s1 (ts, s'))

/-- Every alternative of the cases satisfies `P`. -/
def Cases.All (P : Expr → Prop) : Cases → Prop
  | .nil => True
  | .cons _ e rest => P e ∧ Cases.All P rest

theorem Cases.select_all {P : Expr → Prop} {v : String} {e : Expr} :
    ∀ {cs : Cases}, Cases.All P cs → cs.select v = some e → P e
  | .nil, _, h => by simp [Cases.select] at h
  | .cons values e' rest, hall, h => by
    by_cases hv : values.contains v = true
    · simp only [Cases.select, hv, ite_true, Option.some.injEq] at h
      subst h
      exact hall.1
    · simp only [Cases.select, hv] at h
      exact Cases.select_all hall.2 h

/-- The claim `c` of the act op's input as a rule alternative. -/
abbrev actClaimOf (c : Claim) : Expr := .claim c (.cons "x" (.input 0) .nil) false

/-- The input-law flags an act rule branches on (`act._by_fn`), which `Env.flag` reads off the op (`opFlag`). -/
def ActFlag (f : Flag) : Prop := f = .nonpositiveInput ∨ f = .subgaussianInput

/-- An input-law flag's value on the op. -/
def opFlag (op : OpInfo) : Flag → Bool
  | .nonpositiveInput => op.nonpositiveInput
  | .subgaussianInput => op.subgaussianInput
  | _ => false

/-- The act rule reads claim `c` of its input: directly, or down the arms of its input-law `ite`s that the op's
    flags select. -/
inductive ActClaim (op : OpInfo) : Expr → Claim → Prop
  | leaf (c : Claim) : ActClaim op (actClaimOf c) c
  | yes {f a b c} : opFlag op f = true → ActClaim op a c → ActClaim op (.ite (.flag f) a b) c
  | no {f a b c} : opFlag op f = false → ActClaim op b c → ActClaim op (.ite (.flag f) a b) c

/-- A claim with nonnegative coefficients (so it needs only an upper bound on the input). -/
def NonnegClaim (c : Claim) : Prop := ∀ t ∈ c.terms, ∀ p ∈ t, 0 ≤ p.2

/-- A claim of the act op's input with nonnegative coefficients, or an input-law `ite` of two such trees. -/
inductive ActTree : Expr → Prop
  | leaf {c} : NonnegClaim c → ActTree (actClaimOf c)
  | node {f a b} : ActFlag f → ActTree a → ActTree b → ActTree (.ite (.flag f) a b)

/-- An alternative of the act rule: the input itself or a claim tree (`ActTree`). -/
def ActAlt (e : Expr) : Prop := e = .input 0 ∨ ActTree e

/-- The alternatives of the generated act forward rule's `case` over the activation (after its bounded-input check). -/
def actForwardCases : Cases :=
  match Gen.act.forward with
  | .seq _ (.case _ cases) => cases
  | _ => .nil

theorem actForwardCases_alts : Cases.All ActAlt actForwardCases := by
  simp only [actForwardCases, Gen.act, Cases.All, ActAlt]
  repeat' apply And.intro
  all_goals first | exact trivial | exact Or.inl trivial | refine Or.inr ?_
  repeat' first | apply ActTree.node | apply ActTree.leaf
  all_goals first
    | exact Or.inl rfl
    | exact Or.inr rfl
    | simp [NonnegClaim, Claims.BOUNDED_DECAY_FORWARD, Claims.ACT_BOUNDED_FORWARD,
             Claims.ACT_HARDSIGMOID_FORWARD, Claims.ACT_RELU_FORWARD, Claims.ACT_SIGMOID_FORWARD,
             Claims.ACT_SOFTPLUS_FORWARD, Claims.ACT_ABS_FORWARD, Claims.ACT_EXP_FORWARD,
             Claims.ACT_EXP_SUBGAUSSIAN_FORWARD, Claims.ACT_EXP_NONPOSITIVE_FORWARD, Claims.ACT_LEAKY_RELU_FORWARD,
             Claims.ACT_SQRT_FORWARD]

/-- A claim tree (`ActTree`) is read by the claim the op's flags select, given that each such claim is. -/
theorem actTree_reads {op : OpInfo} {xs : List Exp} {p : Option ParamScales} {ctx : Ctx} {qy : ℝ → ℝ} {e₀ : Expr}
    (hclaim : ∀ c, ActClaim op e₀ c → NonnegClaim c → Reads A r { op, xs, p, ctx } (actClaimOf c) qy)
    {e : Expr} (ht : ActTree e) : (∀ c, ActClaim op e c → ActClaim op e₀ c) → Reads A r { op, xs, p, ctx } e qy := by
  induction ht with
  | leaf hnn => exact fun hsub => hclaim _ (hsub _ (.leaf _)) hnn
  | @node f a b hf _ _ iha ihb =>
    intro hsub
    cases hv : opFlag op f
    · refine Reads.iteFalse (fun s v s' h => ?_) (ihb fun c hc => hsub c (.no hv hc))
      rcases hf with rfl | rfl <;> simp only [opFlag] at hv <;> simp [holds, Env.flag, hv] at h <;>
        exact (Prod.mk.inj (ok_pure_inj h)).1.symm
    · refine Reads.iteTrue (fun s v s' h => ?_) (iha fun c hc => hsub c (.yes hv hc))
      rcases hf with rfl | rfl <;> simp only [opFlag] at hv <;> simp [holds, Env.flag, hv] at h <;>
        exact (Prod.mk.inj (ok_pure_inj h)).1.symm

/-- A quantity of a scale that is at most O(1) is bounded. -/
theorem bounded_of_upper (hr : ∀ a, 0 ≤ r a) {q : ℝ → ℝ} {x : Exp} (hx : Upper A r q x) (hle : x.le Exp.one = true) :
    ∃ C, ∀ N : ℝ, 1 ≤ N → q N ≤ C := by
  obtain ⟨C, hC⟩ := hx
  have hv : val A r x ≤ 0 := by simpa using val_mono A r hr ((le_true_iff x Exp.one).mp hle)
  refine ⟨max C 0, fun N hN => (hC N hN).trans ?_⟩
  have h1 : N ^ (2 * val A r x) ≤ 1 := Real.rpow_le_one_of_one_le_of_nonpos hN (by linarith)
  have h2 : 0 ≤ N ^ (2 * val A r x) := Real.rpow_nonneg (by linarith) _
  calc C * N ^ (2 * val A r x) ≤ max C 0 * N ^ (2 * val A r x) := mul_le_mul_of_nonneg_right (le_max_left _ _) h2
    _ ≤ max C 0 * 1 := mul_le_mul_of_nonneg_left h1 (le_max_right _ _)
    _ = max C 0 := mul_one _

theorem act_forward_shape : Gen.act.forward
    = .seq (.ite (.strIn (.var .fn) actBoundedFns) (.regime (.input 0) .unit true "input" false) .none)
      (.case (.var .fn) actForwardCases) :=
  rfl

/-- **Every activation at once.** For an act op and an input of scale `x`, the generated forward rule is read from the
    real reading `hid` of whichever claim the generated rule selects for `op.fn` (`qy ≤ K Σ_terms Π qx^coef`), or of
    `qy ≤ K qx` for an activation without one (output ~ input). `hid` may use that the input is bounded when the rule
    checks it is O(1) (`actBoundedFns`): a claim without input terms (sigmoid, softplus, ...) holds only there. No
    activation is named here, so a new one in the registry needs no new theorem here; `hid` stays a hypothesis
    (derived from the claims by the Link3 theorems). Under the input-law `ite`s, `hid` is asked only of the claim
    the op's flags select (`ActClaim`). -/
theorem act_forward_reads (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (x : Exp) (rest : List Exp) (p : Option ParamScales)
    (ctx : Ctx) (qx qy : ℝ → ℝ) (hx : Upper A r qx x) (h0 : Nonneg qx)
    (hid : ∀ e, Cases.select op.fn actForwardCases = some e →
      (op.fn ∈ actBoundedFns → ∃ C, ∀ N : ℝ, 1 ≤ N → qx N ≤ C) → ∃ K : ℝ,
      (e = .input 0 → ∀ N : ℝ, 1 ≤ N → qy N ≤ K * qx N) ∧
      (∀ c, ActClaim op e c → ∀ N : ℝ, 1 ≤ N → qy N ≤ K * claimSum c (fun _ => qx) N)) :
    Reads A r { op, xs := x :: rest, p, ctx } Gen.act.forward qy := by
  rw [act_forward_shape]
  refine Reads.seq (op.fn ∈ actBoundedFns → (x.add Exp.one).le Exp.one = true) (fun s ts s' hrun hc hm => ?_) fun hb =>
    reads_case op.fn (fun s0 v' s1 hs => (Prod.mk.inj (ok_pure_inj hs)).1.symm) fun e hsel => ?_
  · simp [eval, holds, Env.str, nth, need, requireAll_run] at hrun
    rw [if_pos hm] at hrun
    obtain ⟨u, h1, -⟩ := run_map_ok _ _ _ _ _ hrun
    have hreq : (requireLe (x.add Exp.one) Exp.one).run s
        = .ok (PUnit.unit, { requires := s.requires ++ [(x.add Exp.one, Exp.one)], emits := s.emits }) := rfl
    rw [hreq] at h1
    cases h1
    exact hc (x.add Exp.one, Exp.one) (by simp)
  obtain ⟨K, hK1, hK2⟩ := hid e hsel fun hm => bounded_of_upper hr hx
    ((le_true_iff _ _).mpr fun a => by simpa using (le_true_iff _ _).mp (hb hm) a)
  have hclaim : ∀ c, ActClaim op e c → NonnegClaim c →
      Reads A r { op, xs := x :: rest, p, ctx } (actClaimOf c) qy := by
    intro c hc hnn
    refine Reads.claim (fun _ => qx) (fun _ N hN => h0 N hN) ?_ (fun h => by simp at h) (fun h => by simp at h) K
      (hK2 c hc)
    intro s vals s' hrun nv hnv
    simp [evalArgs, eval, nth, need] at hrun
    obtain ⟨rfl, -⟩ := hrun
    simp only [List.mem_singleton] at hnv
    subst hnv
    exact Or.inr ⟨x, rfl, fun t ht p hp _ => ⟨fun _ => hx, fun hneg => absurd (hnn t ht p hp) (not_le.mpr hneg)⟩⟩
  rcases Cases.select_all actForwardCases_alts hsel with rfl | htree
  · refine Reads.leaf fun s ts s' hrun _ => ?_
    simp [eval, nth, need] at hrun
    obtain ⟨rfl, -⟩ := hrun
    exact upperSum_of_le (upperSum_single hx) K (hK1 rfl) h0
  exact actTree_reads hclaim htree fun c hc => hc

/-- **`GenFwdHyp` for every activation, given its claim's reading.** An act op is read by its generated rule from
    `act_forward_reads`' hypotheses (`hid`), which concern the real quantities only. -/
theorem genFwdHyp_act (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (p : Option ParamScales) (ctx : Ctx) (hk : op.kind = "act")
    (qx qy : ℝ → ℝ) (rest : List (ℝ → ℝ)) (h0 : Nonneg qx)
    (hid : ∀ e, Cases.select op.fn actForwardCases = some e →
      (op.fn ∈ actBoundedFns → ∃ C, ∀ N : ℝ, 1 ≤ N → qx N ≤ C) → ∃ K : ℝ,
      (e = .input 0 → ∀ N : ℝ, 1 ≤ N → qy N ≤ K * qx N) ∧
      (∀ c, ActClaim op e c → ∀ N : ℝ, 1 ≤ N → qy N ≤ K * claimSum c (fun _ => qx) N)) :
    GenFwdHyp A r op p ctx (qx :: rest) qy := by
  refine ⟨Gen.act, by simp [Gen.forwardRules, hk], fun es hes => ?_⟩
  cases hes with
  | cons hx _ => exact act_forward_reads hr op _ _ p ctx qx qy hx h0 hid

/-- An activation the act rule reads from one claim `c` of its input: `hid` is that claim's real reading (the input
    bounded where the rule checks it is O(1)). -/
theorem genFwdHyp_act_claim (hr : ∀ a, 0 ≤ r a) {op : OpInfo} {p : Option ParamScales} {ctx : Ctx}
    (hk : op.kind = "act") (c : Claim) (hsel : Cases.select op.fn actForwardCases = some (actClaimOf c))
    {qx qy : ℝ → ℝ} {rest : List (ℝ → ℝ)} (h0 : Nonneg qx)
    (hid : (op.fn ∈ actBoundedFns → ∃ C, ∀ N : ℝ, 1 ≤ N → qx N ≤ C) →
      ∃ K : ℝ, ∀ N : ℝ, 1 ≤ N → qy N ≤ K * claimSum c (fun _ => qx) N) :
    GenFwdHyp A r op p ctx (qx :: rest) qy :=
  genFwdHyp_act hr op p ctx hk qx qy rest h0 fun e hsel' hb => by
    rw [hsel] at hsel'
    obtain rfl := Option.some.inj hsel'
    obtain ⟨K, hK⟩ := hid hb
    exact ⟨K, (fun h => nomatch h), fun c' hc N hN => by cases hc; exact hK N hN⟩

/-- An activation the act rule reads as its input (identity, gelu_tanh, sin): `qy ≤ K qx`. -/
theorem genFwdHyp_act_input (hr : ∀ a, 0 ≤ r a) {op : OpInfo} {p : Option ParamScales} {ctx : Ctx}
    (hk : op.kind = "act") (hsel : Cases.select op.fn actForwardCases = some (.input 0))
    {qx qy : ℝ → ℝ} {rest : List (ℝ → ℝ)} (h0 : Nonneg qx) (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K * qx N) :
    GenFwdHyp A r op p ctx (qx :: rest) qy :=
  genFwdHyp_act hr op p ctx hk qx qy rest h0 fun e hsel' _ => by
    rw [hsel] at hsel'
    obtain rfl := Option.some.inj hsel'
    exact ⟨K, fun _ => hid, fun c hc => nomatch hc⟩

theorem claimSum_linear {c : Claim} (hc : c.terms = [[("x", 1)]]) (qx : ℝ → ℝ) (N : ℝ) :
    claimSum c (fun _ => qx) N = qx N := by
  simp [claimSum, termProd, hc]

theorem claimSum_const {c : Claim} (hc : c.terms = [[]]) (qx : ℝ → ℝ) (N : ℝ) : claimSum c (fun _ => qx) N = 1 := by
  simp [claimSum, termProd, hc]

/-- An activation read from a claim whose one term is its input (`ACT_RELU_FORWARD`, `ACT_BOUNDED_FORWARD`, ...):
    `qy ≤ K qx`. -/
theorem genFwdHyp_act_linear (hr : ∀ a, 0 ≤ r a) {op : OpInfo} {p : Option ParamScales} {ctx : Ctx}
    (hk : op.kind = "act") {c : Claim} (hc : c.terms = [[("x", 1)]])
    (hsel : Cases.select op.fn actForwardCases = some (actClaimOf c)) {qx qy : ℝ → ℝ} {rest : List (ℝ → ℝ)}
    (h0 : Nonneg qx) (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K * qx N) : GenFwdHyp A r op p ctx (qx :: rest) qy :=
  genFwdHyp_act_claim hr hk c hsel h0 fun _ => ⟨K, fun N hN => by rw [claimSum_linear hc]; exact hid N hN⟩

/-- An activation read from a claim with no input term (`ACT_SIGMOID_FORWARD`, `ACT_SOFTPLUS_FORWARD`, ...): `qy` is
    bounded, given the input bounded where the rule checks it is O(1). -/
theorem genFwdHyp_act_bound (hr : ∀ a, 0 ≤ r a) {op : OpInfo} {p : Option ParamScales} {ctx : Ctx}
    (hk : op.kind = "act") {c : Claim} (hc : c.terms = [[]])
    (hsel : Cases.select op.fn actForwardCases = some (actClaimOf c)) {qx qy : ℝ → ℝ} {rest : List (ℝ → ℝ)}
    (h0 : Nonneg qx) (hid : (op.fn ∈ actBoundedFns → ∃ C, ∀ N : ℝ, 1 ≤ N → qx N ≤ C) →
      ∃ K : ℝ, ∀ N : ℝ, 1 ≤ N → qy N ≤ K) : GenFwdHyp A r op p ctx (qx :: rest) qy :=
  genFwdHyp_act_claim hr hk c hsel h0 fun hb => by
    obtain ⟨K, hK⟩ := hid hb
    exact ⟨K, fun N hN => by rw [claimSum_const hc]; simpa using hK N hN⟩

theorem exSel_exp : Cases.select "exp" actForwardCases
    = some (.ite (.flag .nonpositiveInput) (actClaimOf ACT_EXP_NONPOSITIVE_FORWARD)
      (.ite (.flag .subgaussianInput) (actClaimOf ACT_EXP_SUBGAUSSIAN_FORWARD) (actClaimOf ACT_EXP_FORWARD))) := by
  rfl

/-- exp, read from whichever of its three claims the input-law flags select (each without an input term): `qy` is
    bounded. -/
theorem genFwdHyp_act_exp (hr : ∀ a, 0 ≤ r a) {op : OpInfo} {p : Option ParamScales} {ctx : Ctx}
    (hk : op.kind = "act") (hf : op.fn = "exp") {qx qy : ℝ → ℝ} {rest : List (ℝ → ℝ)} (h0 : Nonneg qx) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K) : GenFwdHyp A r op p ctx (qx :: rest) qy :=
  genFwdHyp_act hr op p ctx hk qx qy rest h0 fun e hsel _ => by
    rw [hf, exSel_exp] at hsel
    obtain rfl := Option.some.inj hsel
    refine ⟨K, (fun h => nomatch h), fun c hc N hN => ?_⟩
    have hterms : c.terms = [[]] := by
      cases hc with
      | yes _ h => cases h; rfl
      | no _ h =>
        cases h with
        | yes _ h' => cases h'; rfl
        | no _ h' => cases h'; rfl
    rw [claimSum_const hterms]
    simpa using hid N hN

end TensorEngine.Rules
