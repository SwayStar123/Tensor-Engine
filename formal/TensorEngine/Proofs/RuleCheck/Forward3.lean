/- Soundness of the model's forward rules, continued: attention scores, softmax, attention average, lerp. -/
import Mathlib.Probability.Independence.Basic
import TensorEngine.Proofs.RuleCheck.Backward2Basic
import TensorEngine.Proofs.RuleCheck.BackwardBasic
import TensorEngine.Proofs.RuleCheck.Delta4Basic
import TensorEngine.Proofs.RuleCheck.Forward2Basic
import TensorEngine.Proofs.RuleCheck.Forward3Basic
import TensorEngine.Proofs.RuleCheck.Forward3Rule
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
    (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r o) (h0 : Nonneg qx ∧ Nonneg qy ∧ Nonneg kk) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ K * (kk N * n N * qx N * qy N)) : ∃ m, maxList ts = some m ∧ Upper A r qz m := by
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
  · refine ⟨K, fun N hN => (hid N hN).trans_eq ?_⟩
    have hn0 : 0 ≤ n N := count_nonneg hn N hN
    congr 1
    simp [claimSum, termProd, CONTRACT_INIT_FORWARD, Q]
    rw [← Real.rpow_natCast, ← Real.rpow_mul hn0]
    norm_num
    ring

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

/-- One mean term of claims.ATTEND_MEAN_PLUS_NOISE, E[out²] = (Σ_k p_k)² m² + (Σ_k p_k²) s²: n² qw qm + n qw qs for
    n = N^keys keys of uniform squared weight qw and a mean of quantity qm (`hid`). -/
theorem attend_mean_sound (kx w v mean : Exp) (ts : List Exp) (s s' : Effects)
    (h : (ATTEND_MEAN_PLUS_NOISE.exponent [("size", kx), ("weight", w), ("noise", v), ("mean", mean)]).run s
      = .ok (ts, s'))
    (qz qw qm qs n : ℝ → ℝ) (hw : Upper A r qw w) (hm : Upper A r qm mean) (hs : Upper A r qs v)
    (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r kx) (h0 : Nonneg qw ∧ Nonneg qm ∧ Nonneg qs) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ K * (n N ^ 2 * qw N * qm N + n N * qw N * qs N)) : UpperSum A r qz ts := by
  let Q : String → ℝ → ℝ := fun nm => if nm = "size" then (fun N => n N ^ 2) else if nm = "weight" then qw
    else if nm = "mean" then qm else qs
  refine exponent_sound _ _ ts s s' h Q ?_ ?_ qz ?_
  · simp only [ATTEND_MEAN_PLUS_NOISE, List.mem_cons, List.mem_singleton, forall_eq_or_imp, forall_eq,
      List.forall_mem_cons, Q]
    simp
    exact ⟨⟨fun N _ => sq_nonneg _, h0.1, h0.2.1⟩, fun N _ => sq_nonneg _, h0.1, h0.2.2⟩
  · simp only [ATTEND_MEAN_PLUS_NOISE, List.mem_cons, List.mem_singleton, forall_eq_or_imp, forall_eq, Scaled,
      List.forall_mem_cons, lookupE, Q]
    simp
    exact ⟨⟨upper_count hn, hw, hm⟩, upper_count hn, hw, hs⟩
  · refine ⟨K, fun N hN => (hid N hN).trans_eq ?_⟩
    have hn0 : 0 ≤ n N := count_nonneg hn N hN
    congr 1
    simp [claimSum, termProd, ATTEND_MEAN_PLUS_NOISE, Q]
    rw [← Real.rpow_natCast, ← Real.rpow_mul hn0]
    norm_num
    ring

/-- The pruned max of an attention average's terms bounds it. -/
theorem attend_max_sound (hr : ∀ a, 0 ≤ r a) {qz : ℝ → ℝ} {ts : List Exp} (hne : ts ≠ []) (h : UpperSum A r qz ts) :
    ∃ m, maxList (prune ts) = some m ∧ Upper A r qz m := by
  obtain ⟨m, hmax⟩ := maxList_some (prune_ne_nil hne)
  exact ⟨m, hmax, upper_of_upperSum hr (upperSum_prune hr h) hmax⟩

/-- `forward` of the attention average: claims.ATTEND_MEAN_PLUS_NOISE (`attend_mean_sound`) with the values' common
    part m of the scale the model gives it (value scale shifted by -K_eff/2, `hm`: the value_independence assumption,
    or K_eff = 1 for an average read coherent, `averageCoherence`, whose `hid` `fwdHyp_attend_coherent_of_claim`
    derives from claims.ATTEND_COHERENT_BOUND for a causal softmax row of bounded scores), and the model's prune (a
    dominated term is dropped). `heff`: the model's K_eff for these keys; `hao`: no score-value covariance read
    (`Assumptions.across_overlaps`; that branch is `forward_attend_overlap_sound`). -/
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
    by_cases hc : averagedCoherent op ctx.assumptions = true <;>
      simp [averageCoherence, hc] at heff <;>
      simp [forwardPrim, hk, hkeys, averageCoherence, hc, heff, hao, nth, need, Gen.softmaxVisible,
        Gen.attendValuesCommon, Claim.coef, EQUICORRELATED_SUM]
  rw [heq] at h
  replace hm : Upper A r qm (v.add (eff.smul (-1 / 2))) := upper_of_val_eq hm (by simp; ring)
  obtain ⟨ts0, h0', rfl⟩ := run_map_ok _ _ _ _ _ h
  have hne : ts0 ≠ [] := by
    intro h'
    have hlen := exponent_length _ _ ts0 s s' h0'
    rw [h'] at hlen
    simp [ATTEND_MEAN_PLUS_NOISE] at hlen
  exact attend_max_sound hr hne (attend_mean_sound _ _ _ _ ts0 s s' h0' qz qw qm qs n hw hm hs hn h0 K hid)

theorem attentionScoreScale_run (c l e : Exp) (s : Effects) :
    (ATTENTION_SCORE_SCALE_MOMENT.exponent [("common", c), ("logits", l), ("overlap", e)]).run s
      = pure ([one.add c, (one.add l).add e], s) := by
  simp [ATTENTION_SCORE_SCALE_MOMENT, Claim.exponent, StateT.run, StateT.lift, List.mapM]
  rfl

theorem attendMeanPlusNoise_run (kx w v m : Exp) (s : Effects) :
    (ATTEND_MEAN_PLUS_NOISE.exponent [("size", kx), ("weight", w), ("noise", v), ("mean", m)]).run s
      = pure ([((one.add kx).add w).add m, ((one.add (kx.smul (1 / 2))).add w).add v], s) := by
  simp [ATTEND_MEAN_PLUS_NOISE, Claim.exponent, StateT.run, StateT.lift, List.mapM, List.mapM.loop, Claim.termValue,
    List.foldlM]

/-- `forward` of an average read coherent with a derived score-value covariance (`Assumptions.across_overlaps` entry
    e, P36): claims.ATTEND_MEAN_PLUS_NOISE (`attend_mean_sound`) at each mean term claims.ATTENTION_SCORE_SCALE_MOMENT
    reads, the values' common part m (`heff`: value independence capped by the lookup collision) and the logits' quantity
    ql times P = N^(2e); `hid` is that claim on the real quantities (`fwdHyp_attend_overlap_of_claim` derives it on
    the executed ops from the exact output's upper bound σ_v² (m + λP) under that lemma's premises; SCORE_REMAINDER
    otherwise). -/
theorem forward_attend_overlap_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "attend") (kx eff e : Exp)
    (hkeys : op.keys = some kx) (ctx : Ctx) (hcoh : averagedCoherent op ctx.assumptions = true)
    (heff : acrossEffectiveCount op ctx.assumptions kx = pure eff)
    (hao : acrossOverlapOf op ctx.assumptions = some e) (w v l : Exp) (rest : List Exp)
    (p : Option ParamScales) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (w :: v :: l :: rest) p ctx).run s = .ok (ts, s'))
    (qz qw qm qs ql n : ℝ → ℝ) (hw : Upper A r qw w) (hm : Upper A r qm (v.add ((eff.neg).smul (1 / 2))))
    (hs : Upper A r qs v) (hl : Upper A r ql l) (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r kx)
    (h0 : Nonneg qw ∧ Nonneg qm ∧ Nonneg qs ∧ Nonneg ql) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ K * (n N ^ 2 * qw N * qm N
      + n N ^ 2 * qw N * (qs N * ql N * N ^ (2 * val A r e)) + n N * qw N * qs N)) :
    ∃ m, maxList ts = some m ∧ Upper A r qz m := by
  have heq : (forwardPrim op (w :: v :: l :: rest) p ctx).run s
      = pure (prune ([((one.add kx).add w).add (v.add (one.add (eff.smul (-1 / 2)))),
          ((one.add (kx.smul (1 / 2))).add w).add v, ((one.add kx).add w).add (v.add ((one.add l).add e)),
          ((one.add (kx.smul (1 / 2))).add w).add v]), s) := by
    simp [forwardPrim, hk, hkeys, averageCoherence, hcoh, heff, hao, nth, need, Gen.softmaxVisible,
      Gen.attendOverlapCommon, Claim.coef, EQUICORRELATED_SUM, attentionScoreScale_run, combinations, List.foldlM,
      attendMeanPlusNoise_run, refuseNegated_nonneg ATTEND_MEAN_PLUS_NOISE (by decide +kernel)]
  rw [heq] at h
  obtain ⟨hts, -⟩ := Prod.mk.inj (Except.ok.inj h)
  subst hts
  let qo : ℝ → ℝ := fun N => qs N * ql N * N ^ (2 * val A r e)
  have nsl : Nonneg fun N => qs N * ql N := fun N hN => mul_nonneg (h0.2.2.1 N hN) (h0.2.2.2 N hN)
  have no : Nonneg qo := fun N hN => mul_nonneg (nsl N hN) (Real.rpow_nonneg (by linarith) _)
  have hP : Upper A r (fun N => N ^ (2 * val A r e)) e := ⟨1, fun N _ => (one_mul _).ge⟩
  have hsl : Upper A r (fun N => qs N * ql N) (v.add l) := upper_mul hs hl h0.2.2.1 h0.2.2.2
  have ho' : Upper A r qo ((v.add l).add e) := upper_mul hsl hP nsl fun N hN => Real.rpow_nonneg (by linarith) _
  have ho : Upper A r qo (v.add ((one.add l).add e)) := upper_of_val_eq ho' (by simp; ring)
  have hm' : Upper A r qm (v.add (one.add (eff.smul (-1 / 2)))) := upper_of_val_eq hm (by simp; ring)
  have h1 := attend_mean_sound _ _ _ _ _ s s (attendMeanPlusNoise_run kx w v _ s) _ qw qm qs n hw hm' hs hn
    ⟨h0.1, h0.2.1, h0.2.2.1⟩ (max K 0) (fun N _ => le_refl _)
  have h2 := attend_mean_sound _ _ _ _ _ s s (attendMeanPlusNoise_run kx w v _ s) _ qw qo qs n hw ho hs hn
    ⟨h0.1, no, h0.2.2.1⟩ (max K 0) (fun N _ => le_refl _)
  refine attend_max_sound hr (by simp) (upperSum_append h1 h2 fun N hN => (hid N hN).trans ?_)
  have hw0 := h0.1 N hN
  have hn2 : 0 ≤ n N ^ 2 * qw N := mul_nonneg (sq_nonneg _) hw0
  have ha := mul_nonneg hn2 (h0.2.1 N hN)
  have hb := mul_nonneg hn2 (no N hN)
  have hc := mul_nonneg (mul_nonneg (count_nonneg hn N hN) hw0) (h0.2.2.1 N hN)
  have hK := mul_le_mul_of_nonneg_right (le_max_left K 0) (add_nonneg (add_nonneg ha hb) hc)
  nlinarith [mul_nonneg (le_max_right K 0) hc]

/-- `forward` of `lerp` (a + w (b - a), learned weight w): claims.LERP_FORWARD, lerp² ≤ 3 (a² + w² b² + w² a²). -/
theorem forward_lerp_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "lerp") (x y σ : Exp)
    (rest : List Exp) (μ g : Option Exp) (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: y :: rest) (some ⟨some σ, μ, g⟩) ctx).run s = .ok (ts, s'))
    (qz qa qb qw : ℝ → ℝ) (ha : Upper A r qa x) (hb : Upper A r qb y) (hw : Upper A r qw σ)
    (h0 : Nonneg qa ∧ Nonneg qb ∧ Nonneg qw) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ K * (qa N + qw N * qb N + qw N * qa N)) :
    ∃ m, maxList ts = some m ∧ Upper A r qz m := by
  simp [forwardPrim, hk, nth, need, Claim.present, Claim.exponent, Claim.termValue, ADD_BOUND, GAIN_FORWARD] at h
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
  obtain ⟨na, nb, nw⟩ := h0
  have h₁ := upper_const_mul ha K na
  have h₂ := upper_const_mul (upper_mul hw hb nw nb) K (nonneg_mul nw nb)
  have h₃ := upper_const_mul (upper_mul hw ha nw na) K (nonneg_mul nw na)
  refine ⟨_, rfl, upper_max2 hr (upper_max2 hr (upper_of_val_eq h₁ (by simp)) (upper_of_val_eq h₂ (by simp))
    (q := fun N => max K 0 * qa N + max K 0 * (qw N * qb N)) (fun _ _ => le_rfl))
    (upper_of_val_eq h₃ (by simp)) ?_⟩
  intro N hN
  have hn := add_nonneg (add_nonneg (na N hN) (mul_nonneg (nw N hN) (nb N hN)))
    (mul_nonneg (nw N hN) (na N hN))
  exact (hid N hN).trans ((mul_le_mul_of_nonneg_right (le_max_left K 0) hn).trans_eq (by ring))

end TensorEngine.Rules
