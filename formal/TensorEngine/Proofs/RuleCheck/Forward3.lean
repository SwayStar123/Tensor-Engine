/- Soundness of the model's forward rules, continued: attention scores, softmax, attention average, lerp. -/
import Mathlib.Probability.Independence.Basic
import TensorEngine.Proofs.RuleCheck.Forward2Basic
import TensorEngine.Proofs.RuleCheck.Forward3Basic
import TensorEngine.Proofs.RuleCheck.Forward3Rule
import TensorEngine.Proofs.RuleCheck.ForwardBasic
import TensorEngine.Proofs.RuleCheck.GenRules
import TensorEngine.Rules.Forward

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- `forward` of a score contraction of two different tensors: claims.CONTRACT_INIT_FORWARD,
    E[S_qk²] = k² d sa² sb² (orthogonal query coordinates, independent query and key rows). -/
theorem forward_contract_init_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "contract")
    (hsame : op.sameInputs = false) (o : Exp) (ho : op.over = some o) (x y k : Exp) (rest : List Exp)
    (p : Option ParamScales) (ctx : Ctx) (hf : ctx.factor = some k) (hcoh : initCoherent op ctx.assumptions = false)
    (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: y :: rest) p ctx).run s = .ok (ts, s'))
    (qz qx qy kk n : ℝ → ℝ) (hx : Upper A r qx x) (hy : Upper A r qy y) (hkk : Upper A r kk k)
    (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r o) (h0 : Nonneg qx ∧ Nonneg qy ∧ Nonneg kk)
    (hid : ∀ N : ℝ, 1 ≤ N → qz N = kk N * n N * qx N * qy N) : ∃ m, maxList ts = some m ∧ Upper A r qz m := by
  have heq : (forwardPrim op (x :: y :: rest) p ctx).run s
      = (CONTRACT_INIT_FORWARD.exponent [("a", x), ("b", y), ("size", o), ("factor", k)]).run s := by
    simp [forwardPrim, hk, hsame, hcoh, ho, hf, nth, need, ctxFactor]
  rw [heq] at h
  let Q : String → ℝ → ℝ := fun nm => if nm = "a" then qx else if nm = "b" then qy
    else if nm = "size" then (fun N => n N ^ 2) else kk
  refine exponent_sound_max hr _ (by simp [CONTRACT_INIT_FORWARD]) _ ts s s' h Q ?_ ?_ qz ?_
  · simp only [CONTRACT_INIT_FORWARD, List.mem_singleton, forall_eq, List.forall_mem_cons, Q]
    simp
    exact ⟨h0.1, h0.2.1, fun N _ => sq_nonneg _, h0.2.2⟩
  · simp only [CONTRACT_INIT_FORWARD, List.mem_singleton, forall_eq, Scaled, List.forall_mem_cons, lookupE, Q]
    simp
    exact ⟨hx, hy, upper_count hn, hkk⟩
  · refine ⟨1, fun N hN => ?_⟩
    have hn0 : 0 ≤ n N := count_nonneg hn N hN
    simp [claimSum, termProd, CONTRACT_INIT_FORWARD, Q, hid N hN]
    rw [← Real.rpow_natCast, ← Real.rpow_mul hn0]
    norm_num
    linarith

/-- `forward` of a self-contraction (the diagonal score): claims.CONTRACT_SELF_DIAGONAL gives E[S_qq] = k d s²
    (a coherent sum); its second moment is that squared up to the fluctuation, which the claim does not formalize:
    `hid` (qz ≤ K k² d² qx qy) is that assumption. -/
theorem forward_contract_self_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "contract")
    (hsame : op.sameInputs = true) (o : Exp) (ho : op.over = some o) (x y k : Exp) (rest : List Exp)
    (p : Option ParamScales) (ctx : Ctx) (hf : ctx.factor = some k) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: y :: rest) p ctx).run s = .ok (ts, s'))
    (qz qx qy kk n : ℝ → ℝ) (hx : Upper A r qx x) (hy : Upper A r qy y) (hkk : Upper A r kk k)
    (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r o) (h0 : Nonneg qx ∧ Nonneg qy ∧ Nonneg kk) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ K * (kk N * n N ^ 2 * qx N * qy N)) :
    ∃ m, maxList ts = some m ∧ Upper A r qz m := by
  have heq : (forwardPrim op (x :: y :: rest) p ctx).run s
      = (CONTRACT_SELF_DIAGONAL.exponent [("a", x), ("b", y), ("size", o), ("factor", k)]).run s := by
    simp [forwardPrim, hk, hsame, ho, hf, nth, need, ctxFactor]
  rw [heq] at h
  let Q : String → ℝ → ℝ := fun nm => if nm = "a" then qx else if nm = "b" then qy
    else if nm = "size" then (fun N => n N ^ 2) else kk
  refine exponent_sound_max hr _ (by simp [CONTRACT_SELF_DIAGONAL]) _ ts s s' h Q ?_ ?_ qz ?_
  · simp only [CONTRACT_SELF_DIAGONAL, List.mem_singleton, forall_eq, List.forall_mem_cons, Q]
    simp
    exact ⟨h0.1, h0.2.1, fun N _ => sq_nonneg _, h0.2.2⟩
  · simp only [CONTRACT_SELF_DIAGONAL, List.mem_singleton, forall_eq, Scaled, List.forall_mem_cons, lookupE, Q]
    simp
    exact ⟨hx, hy, upper_count hn, hkk⟩
  · refine ⟨K, fun N hN => (hid N hN).trans_eq ?_⟩
    congr 1
    simp [claimSum, termProd, CONTRACT_SELF_DIAGONAL, Q]
    ring

/-- `forward` of the causal softmax: claims.SOFTMAX_UNIFORM_INIT (spread attention: every weight within e^{±2M}/K
    of 1/K, K = N^keys keys), so the weights' mean square is ≤ K'/K² (`hid`: qz · n² ≤ K'). The keys enter with
    coefficient -1, through the exact count (a lower bound on n²). `hid` is essentially the conclusion: it IS the
    spread-attention assumption (score range ≤ 2M with M bounded in N), which does NOT follow from the `require_le`
    the rule records (x ≤ 1 bounds the scores' RMS, not their largest entry: a range of order log K keeps the RMS
    O(1) and concentrates the weights). -/
theorem forward_softmax_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "softmax") (kx : Exp)
    (hkeys : op.keys = some kx) (x : Exp) (rest : List Exp) (p : Option ParamScales) (ctx : Ctx) (s : Effects)
    (ts : List Exp) (s' : Effects) (h : (forwardPrim op (x :: rest) p ctx).run s = .ok (ts, s'))
    (qz n : ℝ → ℝ) (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r kx) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qz N * n N ^ 2 ≤ K) : ∃ m, maxList ts = some m ∧ Upper A r qz m := by
  have heq : (forwardPrim op (x :: rest) p ctx).run s
      = (requireLe (x.add Exp.one) Exp.one >>= fun _ =>
          SOFTMAX_UNIFORM_INIT.exponent [("keys", kx)]).run s := by
    simp [forwardPrim, hk, hkeys, nth, need]
  rw [heq] at h
  obtain ⟨_, s1, h1⟩ := run_bind_ok _ _ _ _ _ h
  let Q : String → ℝ → ℝ := fun _ => (fun N => n N ^ 2)
  refine exponent_sound_max hr _ (by simp [SOFTMAX_UNIFORM_INIT]) _ ts s1 s' h1 Q ?_ ?_ qz ?_
  · simp [SOFTMAX_UNIFORM_INIT, Q]; exact fun N _ => sq_nonneg _
  · simp only [SOFTMAX_UNIFORM_INIT, List.mem_singleton, forall_eq, Scaled, List.forall_mem_cons, lookupE, Q]
    simp
    exact lower_count hn
  · refine ⟨K, fun N hN => ?_⟩
    have hnpos : 0 < n N := by rw [hn N hN]; exact Real.rpow_pos_of_pos (by linarith) _
    simp [claimSum, termProd, SOFTMAX_UNIFORM_INIT, Q]
    rw [Real.rpow_neg_one]
    have hsq : 0 < n N ^ 2 := by positivity
    rw [← div_eq_mul_inv, le_div_iff₀ hsq]
    exact hid N hN

/-- `forward` of the attention average: claims.ATTEND_MEAN_PLUS_NOISE, E[out²] = (Σ_k p_k)² m² + (Σ_k p_k²) s², i.e.
    n² qw qm + n qw qs for n = N^keys keys of uniform squared weight qw (`hid`), with the values' common part m of
    the scale the model gives it (value scale shifted by -K_eff/2, `hm`: the value_independence assumption, or K_eff = 1
    for an average read coherent, `averageCoherence`, whose `hid` `fwdHyp_attend_coherent_of_claim` derives from
    claims.ATTEND_COHERENT_BOUND for a causal softmax row of bounded scores), and the model's
    prune (a dominated term is dropped). `heff`: the model's K_eff for these keys; `hao`: no score-value covariance
    read (`Assumptions.across_overlaps`, P36: not modelled here). -/
theorem forward_attend_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "attend") (kx eff : Exp)
    (hkeys : op.keys = some kx) (ctx : Ctx)
    (heff : effectiveCount kx (averageCoherence op ctx.assumptions ctx.assumptions.valueIndependence) = pure eff)
    (hao : acrossOverlapOf op ctx.assumptions = none) (w v : Exp) (rest : List Exp)
    (p : Option ParamScales) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (w :: v :: rest) p ctx).run s = .ok (ts, s'))
    (qz qw qm qs n : ℝ → ℝ) (hw : Upper A r qw w) (hm : Upper A r qm (v.add ((eff.neg).smul (1 / 2))))
    (hs : Upper A r qs v) (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r kx) (h0 : Nonneg qw ∧ Nonneg qm ∧ Nonneg qs)
    (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ K * (n N ^ 2 * qw N * qm N + n N * qw N * qs N)) :
    ∃ m, maxList ts = some m ∧ Upper A r qz m := by
  have heq : (forwardPrim op (w :: v :: rest) p ctx).run s
      = (prune <$> ATTEND_MEAN_PLUS_NOISE.exponent [("size", kx), ("weight", w), ("noise", v),
          ("mean", v.add (eff.smul (-1 / 2)))]).run s := by
    by_cases hc : op.outputName ∈ ctx.assumptions.coherentAverages <;>
      simp [averageCoherence, hc] at heff <;>
      simp [forwardPrim, hk, hkeys, averageCoherence, hc, heff, hao, nth, need, Gen.softmaxVisible,
        Gen.attendValuesCommon, Claim.coef, EQUICORRELATED_SUM]
  rw [heq] at h
  replace hm : Upper A r qm (v.add (eff.smul (-1 / 2))) := upper_of_val_eq hm (by simp; ring)
  obtain ⟨ts0, h0', rfl⟩ := run_map_ok _ _ _ _ _ h
  let Q : String → ℝ → ℝ := fun nm => if nm = "size" then (fun N => n N ^ 2) else if nm = "weight" then qw
    else if nm = "mean" then qm else qs
  have hsum : UpperSum A r qz ts0 := by
    refine exponent_sound _ _ ts0 s s' h0' Q ?_ ?_ qz ?_
    · simp only [ATTEND_MEAN_PLUS_NOISE, List.mem_cons, List.mem_singleton, forall_eq_or_imp, forall_eq,
        List.forall_mem_cons, Q]
      simp
      exact ⟨⟨fun N _ => sq_nonneg _, h0.1, h0.2.1⟩, fun N _ => sq_nonneg _, h0.1, h0.2.2⟩
    · simp only [ATTEND_MEAN_PLUS_NOISE, List.mem_cons, List.mem_singleton, forall_eq_or_imp, forall_eq, Scaled,
        List.forall_mem_cons, lookupE, Q]
      simp
      refine ⟨⟨upper_count hn, hw, ?_⟩, upper_count hn, hw, hs⟩
      simpa using hm
    · refine ⟨K, fun N hN => (hid N hN).trans_eq ?_⟩
      have hn0 : 0 ≤ n N := count_nonneg hn N hN
      congr 1
      simp [claimSum, termProd, ATTEND_MEAN_PLUS_NOISE, Q]
      rw [← Real.rpow_natCast, ← Real.rpow_mul hn0]
      norm_num
      ring
  have hlen := exponent_length _ _ ts0 s s' h0'
  have hne : ts0 ≠ [] := by
    intro h'; rw [h'] at hlen; simp [ATTEND_MEAN_PLUS_NOISE] at hlen
  obtain ⟨m, hmax⟩ := maxList_some (prune_ne_nil hne)
  exact ⟨m, hmax, upper_of_upperSum hr (upperSum_prune hr hsum) hmax⟩

/-- `forward` of `lerp` (a + w (b - a), learned weight w): claims.LERP_FORWARD, lerp² ≤ 3 (a² + w² b² + w² a²). -/
theorem forward_lerp_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "lerp") (x y σ : Exp)
    (rest : List Exp) (μ g : Option Exp) (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: y :: rest) (some ⟨some σ, μ, g⟩) ctx).run s = .ok (ts, s'))
    (qz qa qb qw : ℝ → ℝ) (ha : Upper A r qa x) (hb : Upper A r qb y) (hw : Upper A r qw σ)
    (h0 : Nonneg qa ∧ Nonneg qb ∧ Nonneg qw) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ K * (qa N + qw N * qb N + qw N * qa N)) :
    ∃ m, maxList ts = some m ∧ Upper A r qz m := by
  have heq : (forwardPrim op (x :: y :: rest) (some ⟨some σ, μ, g⟩) ctx).run s
      = (LERP_FORWARD.exponent [("a", x), ("b", y), ("sigma", σ)]).run s := by simp [forwardPrim, hk, nth, need]
  rw [heq] at h
  let Q : String → ℝ → ℝ := fun nm => if nm = "a" then qa else if nm = "b" then qb else qw
  refine exponent_sound_max hr _ (by simp [LERP_FORWARD]) _ ts s s' h Q ?_ ?_ qz ?_
  · simp only [LERP_FORWARD, List.mem_cons, List.mem_singleton, forall_eq_or_imp, forall_eq, List.forall_mem_cons, Q]
    simp
    exact ⟨h0.1, ⟨h0.2.2, h0.2.1⟩, h0.2.2, h0.1⟩
  · simp only [LERP_FORWARD, List.mem_cons, List.mem_singleton, forall_eq_or_imp, forall_eq, Scaled,
      List.forall_mem_cons, lookupE, Q]
    simp
    exact ⟨ha, ⟨hw, hb⟩, hw, ha⟩
  · exact ⟨K, fun N hN => (hid N hN).trans_eq (by congr 1; simp [claimSum, termProd, LERP_FORWARD, Q] <;> ring)⟩

end TensorEngine.Rules
