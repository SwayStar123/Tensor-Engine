/- Soundness of the model's norm rules on the floor-bound branch (`op.floorBound`: the normalising moment is at or
   below eps), from the claims `norm_floor_output`, `norm_floor_change` and `norm_floor_backward` /
   `centred_norm_floor_backward` (a clamped l2 norm, `op.clamp`: their `clamped_norm_floor_*` counterparts, of the same
   terms); the gain gradient's is `param_activation_norm_floor_sound` (`Param.lean`). Every kind, with or without a
   gain (`hσ`: the gain's entry scale, 1 without one). -/
import TensorEngine.Proofs.RuleCheck.Delta2Basic
import TensorEngine.Proofs.RuleCheck.DeltaBasic
import TensorEngine.Proofs.RuleCheck.Forward2Basic
import TensorEngine.Proofs.RuleCheck.Forward3Basic
import TensorEngine.Proofs.RuleCheck.GenRules
import TensorEngine.Rules.Backward
import TensorEngine.Rules.Delta
import TensorEngine.Rules.Forward

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- A claim with the single term a·b is sound: its exponent bounds every q ≤ K · qa · qb. -/
theorem product_claim_sound (hr : ∀ a, 0 ≤ r a) (C : Claim) (na nb : String) (hne : na ≠ nb)
    (hC : C.terms = [[(na, (1 : Rat)), (nb, (1 : Rat))]]) (ea eb : Exp) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (C.exponent [(na, ea), (nb, eb)]).run s = .ok (ts, s')) (q qa qb : ℝ → ℝ) (ha : Upper A r qa ea)
    (hb : Upper A r qb eb) (h0 : Nonneg qa ∧ Nonneg qb) (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → q N ≤ K * (qa N * qb N)) :
    ∃ m, maxList ts = some m ∧ Upper A r q m := by
  let Q : String → ℝ → ℝ := fun nm => if nm = na then qa else qb
  refine exponent_sound_max hr _ (by simp [hC]) _ ts s s' h Q ?_ ?_ q ⟨K, fun N hN => ?_⟩
  · simp only [hC, List.mem_singleton, forall_eq, List.forall_mem_cons, Q]
    simp [hne.symm]
    exact ⟨h0.1, h0.2⟩
  · simp only [hC, List.mem_singleton, forall_eq, Scaled, List.forall_mem_cons, lookupE, Q]
    simp [hne, hne.symm]
    exact ⟨ha, hb⟩
  · simpa [claimSum, termProd, hC, Q, hne.symm] using hid N hN

/-- `forward` of a floor-bound norm of any kind, with or without a gain: claims.NORM_FLOOR_OUTPUT,
    ms(out) ≤ g² ms(x)/eps (`qg` bounds the gain's squared entries, 1 without a gain; `qx` the input's mean square,
    centred for a layer norm; eps a constant). `hl2`: the l2 conversion the regime reads, which a unit-L2 norm
    needs its `over` size for. -/
theorem forward_norm_floor_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "norm")
    (hfb : op.floorBound = true) (sh : Exp) (hl2 : l2Shift op = pure sh) (x σ : Exp) (rest : List Exp)
    (p : Option ParamScales) (hσ : p.elim (some Exp.one) (·.sigma) = some σ) (ctx : Ctx) (s : Effects)
    (ts : List Exp) (s' : Effects) (h : (forwardPrim op (x :: rest) p ctx).run s = .ok (ts, s'))
    (qy qg qx : ℝ → ℝ) (hg : Upper A r qg σ) (hx : Upper A r qx x) (h0 : Nonneg qg ∧ Nonneg qx) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K * (qg N * qx N)) : ∃ m, maxList ts = some m ∧ Upper A r qy m := by
  let C := if op.clamp then CLAMPED_NORM_FLOOR_OUTPUT else NORM_FLOOR_OUTPUT
  have heq : (forwardPrim op (x :: rest) p ctx).run s = (C.exponent [("gain", σ), ("x", x)]).run s := by
    cases hcl : op.clamp <;> cases p with
    | none =>
      simp only [Option.elim, Option.some.injEq] at hσ
      subst hσ
      simp [C, forwardPrim, hk, hfb, hcl, hl2, Gen.normFloorOutput, need, nth, evalArgs, claimTerms, combinations,
        oneTerm]
    | some q =>
      simp only [Option.elim] at hσ
      simp [C, forwardPrim, hk, hfb, hcl, hl2, hσ, Gen.normFloorOutput, need, nth, evalArgs, claimTerms, combinations,
        oneTerm]
  rw [heq] at h
  exact product_claim_sound hr C "gain" "x" (by decide)
    (by cases hcl : op.clamp <;> simp [C, hcl, NORM_FLOOR_OUTPUT, CLAMPED_NORM_FLOOR_OUTPUT]) σ x s ts s' h qy qg qx hg
    hx h0 K hid

/-- `backward` of a floor-bound RMS or L2 norm: claims.NORM_FLOOR_BACKWARD, ms(vjp) ≤ g² ms(u)/eps, with no
    dependence on the input's scale (`qg` bounds the output gradient's mean square, `qw` the gain's squared
    entries, 1 without a gain). With or without a gain; not the layer kind (`backward_norm_floor_centred_sound`). -/
theorem backward_norm_floor_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "norm")
    (hfb : op.floorBound = true) (hll : op.normKind ≠ "layer") (x : Exp) (xr : List Exp) (g σ : Exp)
    (p : Option ParamScales) (hσ : p.elim (some Exp.one) (·.sigma) = some σ) (factor : Option Exp) (a : Assumptions)
    (s : Effects) (out : List (Option Exp)) (s' : Effects) (h : (backward op (x :: xr) g p factor a).run s = .ok (out, s'))
    (qgx qg qw : ℝ → ℝ) (hg : Upper A r qg g) (hw : Upper A r qw σ) (h0 : Nonneg qg ∧ Nonneg qw) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qgx N ≤ K * (qg N * qw N)) : ∃ m, out = [some m] ∧ Upper A r qgx m := by
  let C := if op.clamp then CLAMPED_NORM_FLOOR_BACKWARD else NORM_FLOOR_BACKWARD
  have heq : (backward op (x :: xr) g p factor a).run s
      = ((fun ts => [maxList ts]) <$> C.exponent [("g", g), ("gain", σ)]).run s := by
    cases hcl : op.clamp <;> cases p with
    | none =>
      simp only [Option.elim, Option.some.injEq] at hσ
      subst hσ
      simp [C, backward, hk, hfb, hcl, hll, nth, need]
    | some q =>
      simp only [Option.elim] at hσ
      simp [C, backward, hk, hfb, hcl, hll, hσ, nth, need]
  rw [heq] at h
  obtain ⟨ts, h1, rfl⟩ := run_map_ok _ _ _ _ _ h
  obtain ⟨m, hm, hU⟩ := product_claim_sound hr C "g" "gain" (by decide)
    (by cases hcl : op.clamp <;> simp [C, hcl, NORM_FLOOR_BACKWARD, CLAMPED_NORM_FLOOR_BACKWARD]) g σ s ts s' h1 qgx qg
    qw hg hw h0 K hid
  exact ⟨m, by rw [hm], hU⟩

/-- `backward` of a floor-bound layer norm: claims.CENTRED_NORM_FLOOR_BACKWARD, the same bound in the centred
    output gradient (whose mean square is at most the gradient's). -/
theorem backward_norm_floor_centred_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "norm")
    (hfb : op.floorBound = true) (hl : op.normKind = "layer") (x : Exp) (xr : List Exp) (g σ : Exp)
    (p : Option ParamScales) (hσ : p.elim (some Exp.one) (·.sigma) = some σ) (factor : Option Exp) (a : Assumptions)
    (s : Effects) (out : List (Option Exp)) (s' : Effects) (h : (backward op (x :: xr) g p factor a).run s = .ok (out, s'))
    (qgx qg qw : ℝ → ℝ) (hg : Upper A r qg g) (hw : Upper A r qw σ) (h0 : Nonneg qg ∧ Nonneg qw) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qgx N ≤ K * (qg N * qw N)) : ∃ m, out = [some m] ∧ Upper A r qgx m := by
  have heq : (backward op (x :: xr) g p factor a).run s
      = ((fun ts => [maxList ts]) <$> CENTRED_NORM_FLOOR_BACKWARD.exponent [("g", g), ("gain", σ)]).run s := by
    cases p with
    | none =>
      simp only [Option.elim, Option.some.injEq] at hσ
      subst hσ
      simp [backward, hk, hfb, hl, nth, need]
    | some q =>
      simp only [Option.elim] at hσ
      simp [backward, hk, hfb, hl, hσ, nth, need]
  rw [heq] at h
  obtain ⟨ts, h1, rfl⟩ := run_map_ok _ _ _ _ _ h
  obtain ⟨m, hm, hU⟩ := product_claim_sound hr _ "g" "gain" (by decide) (by simp [CENTRED_NORM_FLOOR_BACKWARD]) g σ
    s ts s' h1 qgx qg qw hg hw h0 K hid
  exact ⟨m, by rw [hm], hU⟩

/-- The generated delta of a floor-bound norm for a present input change: claims.NORM_FLOOR_CHANGE's gain + dx where
    it is below the saturated bound, the output scale gain + `sh` (`normOutput`), else that bound; then the gain's
    own step through claims.NORM_FLOOR_OUTPUT, mu + x. Not a zero gain or an absent input change. -/
theorem delta_norm_floor_run (op : OpInfo) (hk : op.kind = "norm") (hfb : op.floorBound = true)
    (hzg : op.zeroGain = false) (sh : Exp) (hl2 : l2Shift op = pure sh) (p : Option ParamScales) (σ : Exp)
    (hσ : p.elim (some Exp.one) (·.sigma) = some σ) (x : Exp) (xr : List Exp) (d : Exp) (dr : List (Option Exp))
    (ctx : Ctx) :
    delta op (x :: xr) (some d :: dr) p ctx = pure
      ((if ((one.add σ).add d).le ((one.add σ).add sh) = true then (one.add σ).add d else (one.add σ).add sh) ::
        (p.bind (·.mu)).toList.map fun m => (one.add m).add x) := by
  cases p with
  | none =>
    simp only [Option.elim, Option.some.injEq] at hσ
    subst hσ
    cases hcl : op.clamp <;> cases hce : ctx.exact <;>
      simp [delta, hk, hfb, hzg, hl2, hcl, hce, Env.atExact, nth, need, normOutput, Gen.normOwnUpdate, evalArgs,
        claimTerms, combinations, NORM_FLOOR_CHANGE, NORM_FLOOR_OUTPUT, CLAMPED_NORM_FLOOR_CHANGE,
        CLAMPED_NORM_FLOOR_OUTPUT, RMS_NORM_OUTPUT, Claim.exponent, Claim.termValue, oneTerm]
  | some q =>
    simp only [Option.elim] at hσ
    cases hcl : op.clamp <;> cases hce : ctx.exact <;> cases hm : q.mu <;>
      simp [delta, hk, hfb, hzg, hl2, hσ, hm, hcl, hce, Env.atExact, nth, need, normOutput, Gen.normOwnUpdate,
        evalArgs, claimTerms, combinations, NORM_FLOOR_CHANGE, NORM_FLOOR_OUTPUT, CLAMPED_NORM_FLOOR_CHANGE,
        CLAMPED_NORM_FLOOR_OUTPUT, RMS_NORM_OUTPUT, Claim.exponent, Claim.termValue, oneTerm]

/-- `delta` of a floor-bound norm of any kind, for a present input change: the change term, claims.NORM_FLOOR_CHANGE
    (`hrel1`: qrel ≤ K1 qg qdx, g the gain's squared entries, dx the input change's mean square, centred for a layer
    norm) or the saturated bound (`hrel2`: qrel ≤ K2 qg qsh, `qsh` the l2 conversion's square, 1 for rms and layer),
    plus the gain's own step, claims.NORM_FLOOR_OUTPUT with the step as its gain (`hown`: qown ≤ K3 qm qx). Unlike
    the eps-free branch it needs no lower bound on the input. Not a zero gain or an absent input change. Not wired
    into a `DeltaHyp` / ChannelBridge constructor: graph-level soundness of a floor-bound norm's change is open. -/
theorem delta_norm_floor_sound (op : OpInfo) (hk : op.kind = "norm") (hfb : op.floorBound = true)
    (hzg : op.zeroGain = false) (sh : Exp) (hl2 : l2Shift op = pure sh) (p : Option ParamScales) (σ : Exp)
    (hσ : p.elim (some Exp.one) (·.sigma) = some σ) (x : Exp) (xr : List Exp) (d : Exp) (dr : List (Option Exp))
    (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (delta op (x :: xr) (some d :: dr) p ctx).run s = .ok (ts, s'))
    (qdy qrel qown qg qdx qsh qm qx : ℝ → ℝ) (hg : Upper A r qg σ) (hdx : Upper A r qdx d) (hsh : Upper A r qsh sh)
    (hm : OptScale A r qm (p.bind (·.mu))) (hx : Upper A r qx x)
    (h0 : Nonneg qg ∧ Nonneg qdx ∧ Nonneg qsh ∧ Nonneg qm ∧ Nonneg qx) (K1 K2 K3 : ℝ)
    (hrel1 : ∀ N : ℝ, 1 ≤ N → qrel N ≤ K1 * (qg N * qdx N)) (hrel2 : ∀ N : ℝ, 1 ≤ N → qrel N ≤ K2 * (qg N * qsh N))
    (hown : ∀ N : ℝ, 1 ≤ N → qown N ≤ K3 * (qm N * qx N))
    (hid : ∀ N : ℝ, 1 ≤ N → qdy N ≤ qrel N + qown N) : UpperSum A r qdy ts := by
  obtain ⟨g0, d0, s0, m0, x0⟩ := h0
  rw [delta_norm_floor_run op hk hfb hzg sh hl2 p σ hσ x xr d dr ctx] at h
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
  have hrel : Upper A r qrel (if ((one.add σ).add d).le ((one.add σ).add sh) = true then (one.add σ).add d
      else (one.add σ).add sh) := by
    split_ifs
    · exact upper_of_val_eq (upper_of_le_mul hg hdx g0 d0 K1 hrel1) (by simp)
    · exact upper_of_val_eq (upper_of_le_mul hg hsh g0 s0 K2 hrel2) (by simp)
  generalize (if ((one.add σ).add d).le ((one.add σ).add sh) = true then (one.add σ).add d
      else (one.add σ).add sh) = ch at hrel
  generalize p.bind (·.mu) = mu at hm
  cases mu with
  | none =>
    obtain ⟨C, hC⟩ := hrel
    refine ⟨C, fun N hN => ?_⟩
    have h1 := hown N hN
    rw [(hm : ∀ N : ℝ, 1 ≤ N → qm N = 0) N hN, zero_mul, mul_zero] at h1
    simp only [Option.toList_none, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero]
    linarith [hid N hN, hC N hN]
  | some m =>
    have hU : Upper A r qown ((one.add m).add x) :=
      upper_of_val_eq (upper_of_le_mul (hm : Upper A r qm m) hx m0 x0 K3 hown) (by simp)
    obtain ⟨C1, hC10, hC1⟩ := upper_nonneg_const hrel
    obtain ⟨C2, hC20, hC2⟩ := upper_nonneg_const hU
    refine ⟨C1 + C2, fun N hN => ?_⟩
    have hN0 : 0 < N := by linarith
    have p1 := Real.rpow_nonneg hN0.le (2 * val A r ch)
    have p2 := Real.rpow_nonneg hN0.le (2 * val A r ((one.add m).add x))
    simp only [Option.toList_some, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero]
    nlinarith [hid N hN, hC1 N hN, hC2 N hN]

end TensorEngine.Rules
