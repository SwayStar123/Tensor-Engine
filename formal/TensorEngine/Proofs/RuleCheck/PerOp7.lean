/- The forward cases the bridges did not cover yet: the activations without a forward claim, the unit-L2
   norm without a gain, a zero-initialised linear op with any update structure. -/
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

/-- `forward` of a unit-L2 norm without a gain: claims.L2_NORM_OUTPUT with g = 1, Σ_i out_i² ≤ 1, so the mean square
    over the D = n entries is ≤ 1/n (`hid`: qy · n ≤ K). -/
theorem forward_norm_l2_nogain_sound (op : OpInfo) (hk : op.kind = "norm") (hl : op.normKind = "l2") (o : Exp)
    (ho : op.over = some o) (x : Exp) (rest : List Exp) (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: rest) none ctx).run s = .ok (ts, s')) (qy n : ℝ → ℝ)
    (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r o) (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qy N * n N ≤ K) :
    ∃ m, maxList ts = some m ∧ Upper A r qy m := by
  simp [forwardPrim, hk, hl, ho, normOutput, l2Shift, need, nth, Claim.exponent, Claim.termValue, RMS_NORM_OUTPUT,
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

/-- `forward` of a zero-initialised linear op with any update structure (the gains `gs` of `update_gains`, `hGq`):
    claims.LINEAR_ZERO_INIT_GROWN, the grown weight acts as an update of that structure, one term per gain:
    ms ≤ K kk qG Gq qx. -/
theorem forward_linear_zero_init_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "linear") (ctx : Ctx)
    (st : String) (hst : structureOf op ctx.assumptions = pure st) (rk : Option RankSetting)
    (hrank : rankOf op ctx.assumptions = pure rk) (gs : List Exp) (hgs : gs ≠ [])
    (hug : updateGains (fans op).1 (fans op).2 st (positionsOf op) rk = pure gs) (x k gr : Exp) (rest : List Exp)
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
