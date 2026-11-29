/- The forward cases the bridges did not cover yet: the activations without a forward claim, softplus / sqrt_softplus
   (bounded through the rule's O(1)-input requirement), the unit-L2 norm without a gain, a zero-initialised linear op
   with any update structure. -/
import TensorEngine.Proofs.RuleCheck.Delta4Basic
import TensorEngine.Proofs.RuleCheck.Forward2Basic
import TensorEngine.Proofs.RuleCheck.GenRules
import TensorEngine.Proofs.RuleCheck.Present
import TensorEngine.Rules.Forward

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 2000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- `forward` of an activation the act rule reads without a claim (identity, gelu_tanh, sin): the input's scale. The
    `require_le` on a bounded one's input is not needed for this upper bound. -/
theorem forward_act_pass_sound (op : OpInfo) (hk : op.kind = "act")
    (hf : op.fn = "identity" ∨ op.fn = "gelu_tanh" ∨ op.fn = "sin") (x : Exp)
    (rest : List Exp) (p : Option ParamScales) (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: rest) p ctx).run s = .ok (ts, s'))
    (qy qx : ℝ → ℝ) (hx : Upper A r qx x) (h0 : Nonneg qx) (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K * qx N) :
    ∃ m, maxList ts = some m ∧ Upper A r qy m := by
  rcases hf with hf | hf | hf <;>
  · simp [forwardPrim, hk, hf, nth, need, requireLe] at h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    exact ⟨x, rfl, upper_of_single hx K hid h0⟩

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

/-- A quantity at most K (qx + 1), with qx of a scale x for which `x + 1 ≤ 1` (the rule's O(1)-input requirement),
    is O(1). -/
theorem upper_one_of_affine (hr : ∀ a, 0 ≤ r a) {qx qy : ℝ → ℝ} {x : Exp} (hx : Upper A r qx x)
    (hle : (x.add one).le one = true) (h0 : Nonneg qx) (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K * (qx N + 1)) :
    Upper A r qy one := by
  obtain ⟨C, hC⟩ := bounded_of_upper hr hx ((le_true_iff _ _).mpr fun a => by
    simpa using (le_true_iff _ _).mp hle a)
  refine ⟨max K 0 * (max C 0 + 1), fun N hN => ?_⟩
  have hq : qx N + 1 ≤ max C 0 + 1 := by linarith [hC N hN, le_max_left C 0]
  calc qy N ≤ K * (qx N + 1) := hid N hN
    _ ≤ max K 0 * (qx N + 1) := mul_le_mul_of_nonneg_right (le_max_left _ _) (by linarith [h0 N hN])
    _ ≤ max K 0 * (max C 0 + 1) := mul_le_mul_of_nonneg_left hq (le_max_right _ _)
    _ = max K 0 * (max C 0 + 1) * N ^ (2 * val A r one) := by simp

/-- `forward` of softplus / sqrt_softplus: claims.ACT_SOFTPLUS_FORWARD (ms(act x) ≤ K (ms x + 1)), read at the
    exponent 0 the rule gives. Sound only through the rule's requirement that the input be O(1) (`hreq`: x ≤ 1). -/
theorem forward_act_affine_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "act")
    (hf : op.fn = "softplus" ∨ op.fn = "sqrt_softplus") (x : Exp)
    (rest : List Exp) (p : Option ParamScales) (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: rest) p ctx).run s = .ok (ts, s')) (hreq : ∀ b ∈ s'.requires, b.1.le b.2 = true)
    (qy qx : ℝ → ℝ) (hx : Upper A r qx x) (h0 : Nonneg qx) (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K * (qx N + 1)) :
    ∃ m, maxList ts = some m ∧ Upper A r qy m := by
  have hrun : ts = [one] ∧ (x.add one, one) ∈ s'.requires := by
    rcases hf with hf | hf <;>
    · simp [forwardPrim, hk, hf, nth, need, requireLe, Claim.exponent, Claim.termValue, ACT_SOFTPLUS_FORWARD] at h
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj (ok_pure_inj h)
      simp
  obtain ⟨rfl, hm⟩ := hrun
  exact ⟨_, rfl, upper_one_of_affine hr hx (hreq _ hm) h0 K hid⟩

/-- `forward` of abs: claims.ACT_ABS_FORWARD (|c z| = c |z|, so the output's scale is the input's). -/
theorem forward_act_abs_sound (op : OpInfo) (hk : op.kind = "act") (hf : op.fn = "abs") (x : Exp)
    (rest : List Exp) (p : Option ParamScales) (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: rest) p ctx).run s = .ok (ts, s'))
    (qy qx : ℝ → ℝ) (hx : Upper A r qx x) (h0 : Nonneg qx) (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K * qx N) :
    ∃ m, maxList ts = some m ∧ Upper A r qy m := by
  simp [forwardPrim, hk, hf, nth, need, requireLe, Claim.exponent, Claim.termValue, ACT_ABS_FORWARD] at h
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
  exact ⟨_, rfl, upper_of_val_eq (upper_of_single hx K hid h0) (by simp)⟩

/-- `forward` of exp / sqrt: claims.ACT_EXP_FORWARD / ACT_SQRT_FORWARD on their input's range or floor (`hid`:
    ms(act x) ≤ K (ms x + 1)), read at the exponent 0 the rule gives (for exp also on a sub-Gaussian or nonpositive input). Sound
    only through the rule's requirement that the input be O(1) (`hreq`: x ≤ 1). -/
theorem forward_act_range_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "act")
    (hf : op.fn = "exp" ∨ op.fn = "sqrt") (x : Exp)
    (rest : List Exp) (p : Option ParamScales) (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: rest) p ctx).run s = .ok (ts, s')) (hreq : ∀ b ∈ s'.requires, b.1.le b.2 = true)
    (qy qx : ℝ → ℝ) (hx : Upper A r qx x) (h0 : Nonneg qx) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K * (qx N + 1)) : ∃ m, maxList ts = some m ∧ Upper A r qy m := by
  have hrun : ts = [one] ∧ (x.add one, one) ∈ s'.requires := by
    rcases hf with hf | hf
    · by_cases hnp : op.nonpositiveInput = true <;> by_cases hsg : op.subgaussianInput = true <;>
      · simp [forwardPrim, hk, hf, hnp, hsg, nth, need, requireLe, Claim.exponent, Claim.termValue, ACT_EXP_FORWARD,
          ACT_EXP_SUBGAUSSIAN_FORWARD, ACT_EXP_NONPOSITIVE_FORWARD] at h
        obtain ⟨rfl, rfl⟩ := Prod.mk.inj (ok_pure_inj h)
        simp
    · simp [forwardPrim, hk, hf, nth, need, requireLe, Claim.exponent, Claim.termValue, ACT_SQRT_FORWARD] at h
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj (ok_pure_inj h)
      simp
  obtain ⟨rfl, hm⟩ := hrun
  exact ⟨_, rfl, upper_one_of_affine hr hx (hreq _ hm) h0 K hid⟩

/-- `forward` of a unit-L2 norm without a gain: claims.L2_NORM_OUTPUT with g = 1, Σ_i out_i² ≤ 1, so the mean square
    over the D = n entries is ≤ 1/n (`hid`: qy · n ≤ K). -/
theorem forward_norm_l2_nogain_sound (op : OpInfo) (hk : op.kind = "norm") (hfb : op.floorBound = false)
    (hl : op.normKind = "l2") (o : Exp)
    (ho : op.over = some o) (x : Exp) (rest : List Exp) (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: rest) none ctx).run s = .ok (ts, s')) (qy n : ℝ → ℝ)
    (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r o) (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qy N * n N ≤ K) :
    ∃ m, maxList ts = some m ∧ Upper A r qy m := by
  simp [forwardPrim, hk, hfb, hl, ho, normOutput, l2Shift, need, nth, Claim.exponent, Claim.termValue, RMS_NORM_OUTPUT,
    L2_NORM_OUTPUT] at h
  norm_num at h
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
  refine ⟨_, rfl, max K 0, fun N hN => ?_⟩
  have hN0 : 0 < N := by linarith
  have hnpos : 0 < n N := by rw [hn N hN]; exact Real.rpow_pos_of_pos hN0 _
  have hv : val A r (List.foldl Exp.max ((one.add one).add ((one.add one).add (smul (-(1 / 2)) o))) [])
      = - (val A r o / 2) := by simp; push_cast; ring
  rw [hv, show 2 * -(val A r o / 2) = - val A r o by ring, Real.rpow_neg hN0.le, ← hn N hN, ← div_eq_mul_inv,
    le_div_iff₀ hnpos]
  exact (hid N hN).trans (le_max_left _ _)

/-- `forward` of a zero-initialised linear op with any update structure (the gains `gs` of `linearUpdateGains`, `hGq`):
    claims.LINEAR_ZERO_INIT_GROWN, the grown weight acts as an update of that structure, one term per gain:
    ms ≤ K kk qG Gq qx. -/
theorem forward_linear_zero_init_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "linear") (ctx : Ctx)
    (st : String) (hst : structureOf op ctx.assumptions = pure st) (rk : Option RankSetting)
    (hrank : rankOf op ctx.assumptions = pure rk) (gs : List Exp) (hgs : gs ≠ [])
    (hug : linearUpdateGains op st rk = pure gs) (x k gr : Exp) (rest : List Exp)
    (μ : Option Exp) (hf : ctx.factor = some k) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: rest) (some ⟨none, μ, some gr⟩) ctx).run s = .ok (ts, s'))
    (qy qG qx kk Gq : ℝ → ℝ) (hG : Upper A r qG gr) (hx : Upper A r qx x) (hkk : Upper A r kk k)
    (hGq : UpperSum A r Gq gs) (h0 : Nonneg qG ∧ Nonneg qx ∧ Nonneg kk ∧ Nonneg Gq) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K * (Gq N * (kk N * qG N * qx N))) :
    ∃ m, maxList ts = some m ∧ Upper A r qy m := by
  obtain ⟨nG, nx, nkk, nGq⟩ := h0
  simp [forwardPrim, hk, hst, hrank, hug, hf, nth, need, ctxFactor, ← List.map_eq_flatMap, List.map_map,
    Function.comp_def] at h
  rw [foldlM_exponent_run LINEAR_ZERO_INIT_GROWN gs (fun g => [("grown", gr), ("gain", g), ("x", x), ("factor", k)])
    (fun g => [(((one.add gr).add g).add x).add k]) (fun g _ => by
      simp [Claim.exponent, Claim.termValue, LINEAR_ZERO_INIT_GROWN]; rfl) [] s] at h
  obtain ⟨hts, -⟩ := Prod.mk.inj (Except.ok.inj h)
  rw [← List.map_eq_flatMap] at hts
  subst hts
  have h2 : Upper A r (fun N => kk N * qG N * qx N) ((k.add gr).add x) :=
    upper_mul (upper_mul hkk hG nkk nG) hx (nonneg_mul nkk nG) nx
  have u := upperSum_map_add hGq h2 nGq (nonneg_mul (nonneg_mul nkk nG) nx) K (q := qy) (fun N hN => by
    simpa [mul_comm] using hid N hN)
  have u' := upperSum_congr u (ts' := gs.map fun gain => (((one.add gr).add gain).add x).add k)
    (by simp [List.map_map, Function.comp_def]; intros; ring)
  obtain ⟨m, hm⟩ := maxList_some (ts := gs.map fun gain => (((one.add gr).add gain).add x).add k) (by simpa using hgs)
  exact ⟨m, hm, upper_of_upperSum hr u' hm⟩

end TensorEngine.Rules
