/- Soundness of the model's backward rules, continued: contract, attend, expand, gain, lerp, l2 norm, the
   pass-through ops (bias, act, add, offset). -/
import Mathlib.Probability.Independence.Basic
import TensorEngine.Proofs.RuleCheck.Backward2Basic
import TensorEngine.Proofs.RuleCheck.Delta4Basic
import TensorEngine.Proofs.RuleCheck.Forward2Basic
import TensorEngine.Proofs.RuleCheck.GenRules
import TensorEngine.Rules.Backward

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 2000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- The two-term reading of a sum over `c` terms with prefactor `b`: K (qb n² qm + qb n qy), common part `m`,
    noise `y`. -/
theorem upper_two_term (hr : ∀ a, 0 ≤ r a) {qa qb n qm qy : ℝ → ℝ} {b c m y : Exp} (hb : Upper A r qb b)
    (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r c) (hm : Upper A r qm m) (hy : Upper A r qy y)
    (h0 : Nonneg qb ∧ Nonneg qm ∧ Nonneg qy) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qa N ≤ K * (qb N * n N ^ 2 * qm N + qb N * n N * qy N)) :
    Upper A r qa (((b.add c).add m).max ((b.add (smul 2⁻¹ c)).add y)) := by
  obtain ⟨nb, nm, ny⟩ := h0
  have nn : Nonneg n := count_nonneg hn
  have nn2 : Nonneg (fun N => n N ^ 2) := fun N _ => sq_nonneg _
  refine upper_max2 hr (q1 := fun N => max K 0 * (qb N * n N ^ 2 * qm N))
    (q2 := fun N => max K 0 * (qb N * n N * qy N)) (upper_of_val_eq (upper_const_mul (upper_mul
    (upper_mul hb (upper_count hn) nb nn2) hm (nonneg_mul nb nn2) nm) K (nonneg_mul (nonneg_mul nb nn2) nm))
    (by simp)) (upper_of_val_eq (upper_const_mul (upper_mul (upper_mul hb (upper_count_half hn) nb nn) hy
    (nonneg_mul nb nn) ny) K (nonneg_mul (nonneg_mul nb nn) ny)) (by simp)) (fun N hN => ?_)
  have := hid N hN
  have a1 := mul_nonneg (mul_nonneg (nb N hN) (sq_nonneg (n N))) (nm N hN)
  have a2 := mul_nonneg (mul_nonneg (nb N hN) (nn N hN)) (ny N hN)
  nlinarith [le_max_left K 0, le_max_right K 0]

/-- Aligned reading: a non-negative count exponent `c` and a common part no larger than the noise `y` make the
    second term and the common part's term dominated by `c + y`. -/
theorem upper_aligned (hr : ∀ a, 0 ≤ r a) {qa qb n qm qy : ℝ → ℝ} {b c m y : Exp} (hb : Upper A r qb b)
    (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r c) (hm : Upper A r qm m) (hy : Upper A r qy y)
    (h0 : Nonneg qb ∧ Nonneg qm ∧ Nonneg qy) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qa N ≤ K * (qb N * n N ^ 2 * qm N + qb N * n N * qy N))
    (hc : ∀ x, 0 ≤ get c x) (hmy : ∀ x, get m x ≤ get y x) : Upper A r qa ((b.add c).add y) :=
  upper_mono hr (upper_two_term hr hb hn hm hy h0 K hid) fun x => by
    simp only [get_max, get_add, get_smul]
    exact max_le (by linarith [hmy x]) (by linarith [hc x])

theorem aligned_zero {c e : Exp} (s : Effects) (h : effectiveCount c "aligned" = pure e) (x : String) :
    get e x = 0 := by
  simp [effectiveCount, EQUICORRELATED_SUM, Claim.value] at h
  have := Prod.mk.inj (ok_pure_inj (congrFun h s))
  simp [← this.1]

/-- The branch condition of an aligned read: a non-negative count exponent and a common part `y - eff / 2` at
    most `y` (`eff` is one, by the condition or by `z`). -/
theorem aligned_facts {c eff : Exp} (y : Exp) (z : ∀ x, get eff x = 0) (hc : one.le c = true) :
    (∀ x, 0 ≤ get c x) ∧ ∀ x, get (y.add (smul (-1 / 2) eff)) x ≤ get y x :=
  ⟨fun x => by simpa using (le_true_iff one c).1 hc x, fun x => by simp [z x]⟩

theorem aligned_facts_cond {c eff : Exp} (y : Exp) (hb : (one.le c && eff.le one && one.le eff) = true) :
    (∀ x, 0 ≤ get c x) ∧ ∀ x, get (y.add (smul (-1 / 2) eff)) x ≤ get y x := by
  simp only [Bool.and_eq_true, le_true_iff] at hb
  exact aligned_facts y (fun x => le_antisymm (hb.1.2 x) (hb.2 x)) ((le_true_iff _ _).2 hb.1.1)

theorem run_ite_pure {α : Type} (c : Prop) [Decidable c] (x y : α) (s : Effects) :
    StateT.run (if c then pure x else pure y : RuleM α) s = pure ((if c then x else y), s) := by
  split_ifs <;> rfl

theorem cond3 (c1 c2 c3 : Bool) :
    (if c1 = true then if c2 = true then pure c3 else pure false else pure false : RuleM Bool)
      = pure (c1 && c2 && c3) := by
  cases c1 <;> cases c2 <;> cases c3 <;> rfl

/-- One backward output of a sum read aligned (`s`) or as two terms, as `backward` folds it with `Exp.max`. -/
theorem upper_backward_out (hr : ∀ a, 0 ≤ r a) (s : Bool) {qa qb n qm qy : ℝ → ℝ} {b c m y : Exp}
    (hb : Upper A r qb b) (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r c) (hm : Upper A r qm m)
    (hy : Upper A r qy y) (h0 : Nonneg qb ∧ Nonneg qm ∧ Nonneg qy) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qa N ≤ K * (qb N * n N ^ 2 * qm N + qb N * n N * qy N))
    (hs : s = true → (∀ x, 0 ≤ get c x) ∧ ∀ x, get m x ≤ get y x) :
    ∃ e, (match (if s = true then [(b.add c).add y] else [(b.add c).add m, (b.add (smul 2⁻¹ c)).add y]) with
      | [] => none | e :: es => some (List.foldl Exp.max e es)) = some e ∧ Upper A r qa e := by
  cases s
  · exact ⟨_, by simp, upper_two_term hr hb hn hm hy h0 K hid⟩
  · obtain ⟨hc, hmy⟩ := hs rfl
    exact ⟨_, by simp, upper_aligned hr hb hn hm hy h0 K hid hc hmy⟩

/-- `backward` of a score contraction: claims.CONTRACT_BACKWARD_KEYS to the queries (da_q = Σ_k dS_qk k b_k over the
    nk = N^keys keys) and claims.CONTRACT_BACKWARD_QUERIES to the keys (db_k = Σ_q dS_qk k a_q over the nq = N^queries
    queries): each E[·²] = k² ((Σ dS m)² + Σ dS² s²), read as K (kk n² qg qm + kk n qg qs) over its own count n, with
    the other operand's common part m of the model's scale (other - K_eff/2 over that count, `hmb` / `hma`: the
    coherence assumption) and its noise s of the operand's scale. Where the count is at least one and K_eff is one
    (training: aligned) the rule reads the aligned claim, the first term alone (the second is dominated). -/
theorem backward_contract_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "contract") (a : Assumptions)
    (kc qc effK effQ k g x y : Exp) (hkeys : op.keys = some kc) (hqueries : op.queries = some qc)
    (heffK : effectiveCount kc (if a.gradientScale = "training" then "aligned" else a.valueIndependence) = pure effK)
    (heffQ : effectiveCount qc (if a.gradientScale = "training" then "aligned" else a.valueIndependence) = pure effQ)
    (xr : List Exp) (p : Option ParamScales) (s : Effects) (out : List (Option Exp)) (s' : Effects)
    (h : (backward op (x :: y :: xr) g p (some k) a).run s = .ok (out, s'))
    (qga qgb qg kk nk nq qma qmb qx qy : ℝ → ℝ) (hg : Upper A r qg g) (hkk : Upper A r kk k)
    (hnk : ∀ N : ℝ, 1 ≤ N → nk N = N ^ val A r kc) (hnq : ∀ N : ℝ, 1 ≤ N → nq N = N ^ val A r qc)
    (hmb : Upper A r qmb (y.add ((effK.neg).smul (1 / 2)))) (hy : Upper A r qy y)
    (hma : Upper A r qma (x.add ((effQ.neg).smul (1 / 2)))) (hx : Upper A r qx x)
    (h0 : Nonneg qg ∧ Nonneg kk ∧ Nonneg qma ∧ Nonneg qmb ∧ Nonneg qx ∧ Nonneg qy) (K : ℝ)
    (hida : ∀ N : ℝ, 1 ≤ N → qga N ≤ K * (kk N * nk N ^ 2 * qg N * qmb N + kk N * nk N * qg N * qy N))
    (hidb : ∀ N : ℝ, 1 ≤ N → qgb N ≤ K * (kk N * nq N ^ 2 * qg N * qma N + kk N * nq N * qg N * qx N)) :
    ∃ ma mb, out = [some ma, some mb] ∧ Upper A r qga ma ∧ Upper A r qgb mb := by
  have fix : ∀ (q : ℝ → ℝ) (y eff : Exp), Upper A r q (y.add ((eff.neg).smul (1 / 2))) →
      Upper A r q (y.add (smul (-1 / 2) eff)) := fun q y eff hq =>
    upper_mono hr hq fun x => le_of_eq (by simp; ring)
  have hmb' := fix _ _ _ hmb
  have hbk : Upper A r (fun N => qg N * kk N) ((one.add g).add k) :=
    upper_mono hr (upper_mul hg hkk h0.1 h0.2.1) fun x => le_of_eq (by simp)
  have nbk : Nonneg (fun N => qg N * kk N) := nonneg_mul h0.1 h0.2.1
  have hma' := fix _ _ _ hma
  obtain ⟨ng, nkk, nma, nmb, nx, ny⟩ := h0
  by_cases htr : a.gradientScale = "training"
  · simp only [htr, if_true] at heffK heffQ
    have z := aligned_zero s heffK
    have z' := aligned_zero s heffQ
    simp [backward, hk, htr, heffK, heffQ, hkeys, hqueries, nth, need, maxOf, maxList, Claim.exponent,
      Claim.termValue, CONTRACT_BACKWARD_KEYS, CONTRACT_BACKWARD_QUERIES, CONTRACT_BACKWARD_KEYS_ALIGNED,
      CONTRACT_BACKWARD_QUERIES_ALIGNED, Gen.softmaxVisible, Claim.coef, EQUICORRELATED_SUM] at h
    simp only [run_ite_pure, pure_bind, map_pure] at h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    obtain ⟨ea, e1, u1⟩ := upper_backward_out hr (if one.le kc = true then true else false) hbk hnk hmb' hy
      ⟨nbk, nmb, ny⟩ K (fun N hN => (hida N hN).trans (le_of_eq (by ring))) fun hb =>
      aligned_facts _ z (by simpa using hb)
    obtain ⟨eb, e2, u2⟩ := upper_backward_out hr (if one.le qc = true then true else false) hbk hnq hma' hx
      ⟨nbk, nma, nx⟩ K (fun N hN => (hidb N hN).trans (le_of_eq (by ring))) fun hb =>
      aligned_facts _ z' (by simpa using hb)
    exact ⟨ea, eb, congrArg₂ (fun a b => [a, b]) e1 e2, u1, u2⟩
  · simp only [htr, if_false] at heffK heffQ
    simp [backward, hk, htr, heffK, heffQ, hkeys, hqueries, nth, need, maxOf, maxList, Claim.exponent,
      Claim.termValue, CONTRACT_BACKWARD_KEYS, CONTRACT_BACKWARD_QUERIES, CONTRACT_BACKWARD_KEYS_ALIGNED,
      CONTRACT_BACKWARD_QUERIES_ALIGNED, Gen.softmaxVisible, Claim.coef, EQUICORRELATED_SUM] at h
    simp only [cond3, run_ite_pure, StateT.run_pure, pure_bind, map_pure] at h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    obtain ⟨ea, e1, u1⟩ := upper_backward_out hr (one.le kc && effK.le one && one.le effK) hbk hnk hmb' hy
      ⟨nbk, nmb, ny⟩ K (fun N hN => (hida N hN).trans (le_of_eq (by ring))) (aligned_facts_cond _)
    obtain ⟨eb, e2, u2⟩ := upper_backward_out hr (one.le qc && effQ.le one && one.le effQ) hbk hnq hma' hx
      ⟨nbk, nma, nx⟩ K (fun N hN => (hidb N hN).trans (le_of_eq (by ring))) (aligned_facts_cond _)
    exact ⟨ea, eb, congrArg₂ (fun a b => [a, b]) e1 e2, u1, u2⟩

/-- `backward` of the attention average: claims.ATTEND_BACKWARD_PROBS to the weights (dp_qk = Σ_c g_qc v_kc over
    the D = N^(out - p) value dims: the output has v's dims, so its size over the weights' is the count of value
    dims dp sums over: K (D² qg qvm + D qg qv)) and claims.ATTEND_BACKWARD_VALUES to the values (dv_kc = Σ_q g_qc p_qk
    over the T = N^queries queries that see key k: K (T² qw qgm + T qw qg)), each common part of the model's scale
    (`hvm`, `hgm`: the coherence assumptions); the aligned claims as for the contraction. -/
theorem backward_attend_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "attend") (a : Assumptions)
    (ps qc e1 e2 g w v : Exp) (hps : op.inputSizes[0]? = some ps) (hqueries : op.queries = some qc)
    (he1 : effectiveCount (op.outputSize.sub ps) (if a.gradientScale = "training" then "aligned" else "independent")
      = pure e1)
    (he2 : effectiveCount qc (if a.gradientScale = "training" then "aligned" else a.valueIndependence) = pure e2)
    (xr : List Exp) (p : Option ParamScales) (f : Option Exp) (s : Effects) (out : List (Option Exp)) (s' : Effects)
    (h : (backward op (w :: v :: xr) g p f a).run s = .ok (out, s'))
    (qgp qgv qg qv qvm qw qgm D T : ℝ → ℝ) (hg : Upper A r qg g) (hv : Upper A r qv v)
    (hvm : Upper A r qvm (v.add ((e1.neg).smul (1 / 2)))) (hw : Upper A r qw w)
    (hgm : Upper A r qgm (g.add ((e2.neg).smul (1 / 2))))
    (hD : ∀ N : ℝ, 1 ≤ N → D N = N ^ val A r (op.outputSize.sub ps)) (hT : ∀ N : ℝ, 1 ≤ N → T N = N ^ val A r qc)
    (h0 : Nonneg qg ∧ Nonneg qv ∧ Nonneg qvm ∧ Nonneg qw ∧ Nonneg qgm) (K : ℝ)
    (hidp : ∀ N : ℝ, 1 ≤ N → qgp N ≤ K * (D N ^ 2 * qg N * qvm N + D N * qg N * qv N))
    (hidv : ∀ N : ℝ, 1 ≤ N → qgv N ≤ K * (T N ^ 2 * qw N * qgm N + T N * qw N * qg N)) :
    ∃ mp mv, out = [some mp, some mv] ∧ Upper A r qgp mp ∧ Upper A r qgv mv := by
  have hvm' : Upper A r qvm (v.add (smul (-1 / 2) e1)) := upper_mono hr hvm fun x => le_of_eq (by simp; ring)
  have hgm' : Upper A r qgm (g.add (smul (-1 / 2) e2)) := upper_mono hr hgm fun x => le_of_eq (by simp; ring)
  have hbp : Upper A r qg (one.add g) := upper_mono hr hg fun _ => le_of_eq (by simp)
  have hbw : Upper A r qw (one.add w) := upper_mono hr hw fun x => le_of_eq (by simp)
  obtain ⟨ng, nv, nvm, nw, ngm⟩ := h0
  obtain ⟨ep, e1', u1⟩ := upper_backward_out hr (one.le (op.outputSize.sub ps) && e1.le one && one.le e1) hbp hD
    hvm' hv ⟨ng, nvm, nv⟩ K (fun N hN => (hidp N hN).trans (le_of_eq (by ring))) (aligned_facts_cond _)
  by_cases htr : a.gradientScale = "training"
  · simp only [htr, if_true] at he1 he2
    have z := aligned_zero s he2
    simp [backward, hk, htr, he1, he2, hps, hqueries, nth, need, maxOf, maxList, Claim.exponent, Claim.termValue,
      ATTEND_BACKWARD_PROBS, ATTEND_BACKWARD_VALUES, ATTEND_BACKWARD_PROBS_ALIGNED, ATTEND_BACKWARD_VALUES_ALIGNED,
      Gen.attendSummed, Claim.coef, EQUICORRELATED_SUM] at h
    simp only [cond3, run_ite_pure, StateT.run_pure, pure_bind, map_pure] at h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    obtain ⟨ev, e2', u2⟩ := upper_backward_out hr (if one.le qc = true then true else false) hbw hT hgm' hg
      ⟨nw, ngm, ng⟩ K (fun N hN => (hidv N hN).trans (le_of_eq (by ring))) fun hb =>
      aligned_facts _ z (by simpa using hb)
    exact ⟨ep, ev, congrArg₂ (fun a b => [a, b]) e1' e2', u1, u2⟩
  · simp only [htr, if_false] at he1 he2
    simp [backward, hk, htr, he1, he2, hps, hqueries, nth, need, maxOf, maxList, Claim.exponent, Claim.termValue,
      ATTEND_BACKWARD_PROBS, ATTEND_BACKWARD_VALUES, ATTEND_BACKWARD_PROBS_ALIGNED, ATTEND_BACKWARD_VALUES_ALIGNED,
      Gen.attendSummed, Claim.coef, EQUICORRELATED_SUM] at h
    simp only [cond3, run_ite_pure, StateT.run_pure, pure_bind, map_pure] at h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    obtain ⟨ev, e2', u2⟩ := upper_backward_out hr (one.le qc && e2.le one && one.le e2) hbw hT hgm' hg
      ⟨nw, ngm, ng⟩ K (fun N hN => (hidv N hN).trans (le_of_eq (by ring))) (aligned_facts_cond _)
    exact ⟨ep, ev, congrArg₂ (fun a b => [a, b]) e1' e2', u1, u2⟩

/-- `backward` of `expand` (K = N^copies copies): claims.BROADCAST_BACKWARD_SUM, the gradient sums over the copies,
    E[(Σ dy)²] = K² m² + K s². Where the copies are identical (`initCoherent`) or have a common part at the training
    gradient scale (`copyCommonAt`; underived: always) the copies' gradients are aligned: ≤ K' n² qg; otherwise (at
    init, or no common part: uncorrelated copies): ≤ K' n qg (`hid`, the picked case). -/
theorem backward_expand_sound (op : OpInfo) (hk : op.kind = "expand") (a : Assumptions) (x xin : Exp)
    (hin : op.inputSizes = [xin]) (xs : List Exp) (g : Exp) (p : Option ParamScales) (f : Option Exp) (s : Effects)
    (out : List (Option Exp)) (s' : Effects) (h : (backward op xs g p f a).run s = .ok (out, s'))
    (qgx qg n : ℝ → ℝ) (hg : Upper A r qg g) (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r (op.outputSize.sub xin))
    (h0 : Nonneg qg) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qgx N ≤ K * ((if initCoherent op a = true ∨
      (copyCommonAt a op.outputName = true ∧ a.gradientScale = "training") then n N ^ 2 else n N) * qg N)) :
    ∃ m, out = [some m] ∧ Upper A r qgx m := by
  have nn : Nonneg n := count_nonneg hn
  by_cases hi : initCoherent op a = true
  · simp [backward, hk, hi, hin, nth, need, Claim.exponent, Claim.termValue, BROADCAST_BACKWARD_SUM] at h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    refine ⟨_, rfl, upper_of_val_eq (upper_of_single (upper_mul (upper_count hn) hg (fun N _ => sq_nonneg _) h0) K
      (fun N hN => by simpa [hi] using hid N hN) (nonneg_mul (fun N _ => sq_nonneg _) h0)) (by simp)⟩
  by_cases htr : copyCommonAt a op.outputName = true ∧ a.gradientScale = "training"
  · simp [backward, hk, hi, htr.1, htr.2, hin, nth, need, Claim.exponent, Claim.termValue,
      BROADCAST_BACKWARD_SUM] at h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    refine ⟨_, rfl, upper_of_val_eq (upper_of_single (upper_mul (upper_count hn) hg (fun N _ => sq_nonneg _) h0) K
      (fun N hN => by simpa [hi, htr] using hid N hN) (nonneg_mul (fun N _ => sq_nonneg _) h0)) (by simp)⟩
  · simp [backward, hk, hi, hin, nth, need, Claim.exponent, Claim.termValue, BROADCAST_BACKWARD_SUM] at h
    rw [show (if copyCommonAt a op.outputName = true then (pure (decide (a.gradientScale = "training")) : RuleM Bool)
      else pure false) = pure false by cases hc : copyCommonAt a op.outputName <;> simp_all] at h
    simp at h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    refine ⟨_, rfl, upper_of_val_eq (upper_of_single (upper_mul (upper_count_half hn) hg nn h0) K
      (fun N hN => by simpa [hi, htr] using hid N hN) (nonneg_mul nn h0)) (by simp)⟩

/-- `backward` of a gain: claims.GAIN_BACKWARD, ms(dy w) ≤ hi ms(dy) for w² ≤ hi. -/
theorem backward_gain_sound (op : OpInfo) (hk : op.kind = "gain") (xs : List Exp) (g σ : Exp) (μ gr : Option Exp)
    (f : Option Exp) (a : Assumptions) (s : Effects) (out : List (Option Exp)) (s' : Effects)
    (h : (backward op xs g (some ⟨some σ, μ, gr⟩) f a).run s = .ok (out, s'))
    (qgx qg qw : ℝ → ℝ) (hg : Upper A r qg g) (hw : Upper A r qw σ) (h0 : Nonneg qg ∧ Nonneg qw) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qgx N ≤ K * (qg N * qw N)) : ∃ m, out = [some m] ∧ Upper A r qgx m := by
  simp [backward, hk, nth, need, Claim.exponent, Claim.termValue, GAIN_BACKWARD] at h
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
  exact ⟨_, rfl, upper_of_val_eq (upper_of_single (upper_mul hg hw h0.1 h0.2) K hid (nonneg_mul h0.1 h0.2)) (by simp)⟩

/-- `backward` of `lerp`: claims.LERP_BACKWARD, to the end dy w (qg qw), to the start dy (1 - w), at most
    2 (qg + qg qw): the rule's max(g, g + sigma). -/
theorem backward_lerp_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "lerp") (xs : List Exp) (g σ : Exp)
    (μ gr : Option Exp) (f : Option Exp) (a : Assumptions) (s : Effects) (out : List (Option Exp)) (s' : Effects)
    (h : (backward op xs g (some ⟨some σ, μ, gr⟩) f a).run s = .ok (out, s'))
    (qga qgb qg qw : ℝ → ℝ) (hg : Upper A r qg g) (hw : Upper A r qw σ) (h0 : Nonneg qg ∧ Nonneg qw) (K : ℝ)
    (hida : ∀ N : ℝ, 1 ≤ N → qga N ≤ K * (qg N + qg N * qw N)) (hidb : ∀ N : ℝ, 1 ≤ N → qgb N ≤ K * (qg N * qw N)) :
    ∃ ma mb, out = [some ma, some mb] ∧ Upper A r qga ma ∧ Upper A r qgb mb := by
  simp [backward, hk, nth, need, Claim.exponent, Claim.termValue, LERP_BACKWARD] at h
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
  have hgw := upper_mul hg hw h0.1 h0.2
  refine ⟨_, _, rfl, ?_, upper_of_val_eq (upper_of_single hgw K hidb (nonneg_mul h0.1 h0.2)) (by simp)⟩
  refine upper_max2 hr (upper_const_mul hg K h0.1) (upper_of_val_eq (upper_const_mul hgw K (nonneg_mul h0.1 h0.2))
    (by simp)) (fun N hN => ?_)
  have := hida N hN
  have := h0.1 N hN; have := mul_nonneg (h0.1 N hN) (h0.2 N hN)
  nlinarith [le_max_left K 0, le_max_right K 0]

/-- `backward` of a unit-L2 norm: claims.L2_NORM_BACKWARD, mean(dx²) ≤ mean(u²)/(S + eps) with S = n ms(x)
    (u = gain dy): `hid` qgx · n · qx ≤ K qg qw; the input's mean square and the size enter with negative
    coefficients, so they need LOWER bounds (`hx`, and the exact count n). -/
theorem backward_norm_l2_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "norm")
    (hfb : op.floorBound = false) (hl : op.normKind = "l2")
    (o : Exp) (ho : op.over = some o) (x : Exp) (xr : List Exp) (g σ : Exp) (μ gr : Option Exp) (f : Option Exp)
    (a : Assumptions) (s : Effects) (out : List (Option Exp)) (s' : Effects)
    (h : (backward op (x :: xr) g (some ⟨some σ, μ, gr⟩) f a).run s = .ok (out, s'))
    (qgx qg qw qx n : ℝ → ℝ) (hg : Upper A r qg g) (hw : Upper A r qw σ) (hx : Lower A r qx x)
    (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r o) (h0 : Nonneg qg ∧ Nonneg qw ∧ Nonneg qgx) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qgx N * (n N * qx N) ≤ K * (qg N * qw N)) : ∃ m, out = [some m] ∧ Upper A r qgx m := by
  simp [backward, hk, hfb, hl, ho, nth, need, Claim.exponent, Claim.termValue, L2_NORM_BACKWARD] at h
  norm_num at h
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
  refine ⟨_, rfl, ?_⟩
  obtain ⟨c, hc, hcx⟩ := hx
  obtain ⟨C, hC0, hC⟩ := upper_nonneg_const (upper_mul hg hw h0.1 h0.2.1)
  refine ⟨max K 0 * C / c, fun N hN => ?_⟩
  have hN0 : 0 < N := by linarith
  have hnx : c * N ^ (2 * val A r x) * N ^ val A r o ≤ n N * qx N := by
    rw [hn N hN, mul_comm (N ^ val A r o)]; exact mul_le_mul_of_nonneg_right (hcx N hN) (Real.rpow_nonneg hN0.le _)
  have hpos : 0 < c * N ^ (2 * val A r x) * N ^ val A r o :=
    mul_pos (mul_pos hc (Real.rpow_pos_of_pos hN0 _)) (Real.rpow_pos_of_pos hN0 _)
  have key : qgx N * (c * N ^ (2 * val A r x) * N ^ val A r o) ≤ max K 0 * (C * N ^ (2 * val A r (g.add σ))) := by
    calc qgx N * (c * N ^ (2 * val A r x) * N ^ val A r o) ≤ qgx N * (n N * qx N) :=
          mul_le_mul_of_nonneg_left hnx (h0.2.2 N hN)
      _ ≤ K * (qg N * qw N) := hid N hN
      _ ≤ max K 0 * (qg N * qw N) := mul_le_mul_of_nonneg_right (le_max_left _ _) (mul_nonneg (h0.1 N hN) (h0.2.1 N hN))
      _ ≤ max K 0 * (C * N ^ (2 * val A r (g.add σ))) := mul_le_mul_of_nonneg_left (hC N hN) (le_max_right _ _)
  have hsplit : N ^ (2 * val A r (g.add σ)) = N ^ (2 * val A r (((((one.add g).add σ).add (o.smul (-(1 / 2)))).add
      (x.smul (-1))))) * (N ^ (2 * val A r x) * N ^ val A r o) := by
    rw [← Real.rpow_add hN0, ← Real.rpow_add hN0]; congr 1; simp; push_cast; ring
  rw [hsplit] at key
  have := le_of_mul_le_mul_right (a := c * N ^ (2 * val A r x) * N ^ val A r o) (by
    calc qgx N * (c * N ^ (2 * val A r x) * N ^ val A r o) ≤ _ := key
      _ = (max K 0 * C / c * N ^ (2 * val A r (((((one.add g).add σ).add (o.smul (-(1 / 2)))).add (x.smul (-1))))))
          * (c * N ^ (2 * val A r x) * N ^ val A r o) := by field_simp) hpos
  convert this using 2
  simp

/-- `backward` of the pass-through ops: bias, activation, offset (claims.ADD_BACKWARD, ACT_BACKWARD,
    ACT_SOFTPLUS_BACKWARD, ACT_EXP_BACKWARD: the gradient times a bounded factor, ms ≤ K qg). -/
theorem backward_passthrough_sound (op : OpInfo) (hk : op.kind = "bias" ∨ op.kind = "act" ∨ op.kind = "offset")
    (xs : List Exp) (g : Exp) (p : Option ParamScales) (f : Option Exp) (a : Assumptions) (s : Effects)
    (out : List (Option Exp)) (s' : Effects) (h : (backward op xs g p f a).run s = .ok (out, s'))
    (qgx qg : ℝ → ℝ) (hg : Upper A r qg g) (h0 : Nonneg qg) (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qgx N ≤ K * qg N) :
    ∃ m, out = [some m] ∧ Upper A r qgx m := by
  rcases hk with hk | hk | hk <;>
  · simp [backward, hk, nth, need, Claim.exponent, Claim.termValue, ADD_BACKWARD, ACT_BACKWARD,
      ACT_SOFTPLUS_BACKWARD, ACT_EXP_BACKWARD] at h
    repeat' split at h
    all_goals first
      | (simp [throw, throwThe, MonadExceptOf.throw] at h; done)
      | (obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
         exact ⟨_, rfl, upper_of_val_eq (upper_of_single hg K hid h0) (by simp)⟩)

/-- `backward` of `add`: claims.ADD_BACKWARD to both summands. -/
theorem backward_add_sound (op : OpInfo) (hk : op.kind = "add") (xs : List Exp) (g : Exp) (p : Option ParamScales)
    (f : Option Exp) (a : Assumptions) (s : Effects) (out : List (Option Exp)) (s' : Effects)
    (h : (backward op xs g p f a).run s = .ok (out, s')) (qga qgb qg : ℝ → ℝ) (hg : Upper A r qg g)
    (h0 : Nonneg qg) (K : ℝ) (hida : ∀ N : ℝ, 1 ≤ N → qga N ≤ K * qg N) (hidb : ∀ N : ℝ, 1 ≤ N → qgb N ≤ K * qg N) :
    ∃ ma mb, out = [some ma, some mb] ∧ Upper A r qga ma ∧ Upper A r qgb mb := by
  simp [backward, hk, nth, need, Claim.exponent, Claim.termValue, ADD_BACKWARD] at h
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
  exact ⟨_, _, rfl, upper_of_val_eq (upper_of_single hg K hida h0) (by simp),
    upper_of_val_eq (upper_of_single hg K hidb h0) (by simp)⟩

end TensorEngine.Rules
