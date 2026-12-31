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

/-- `backward` of a score contraction: claims.CONTRACT_BACKWARD_KEYS to the queries (da_q = Σ_k dS_qk k b_k over the
    nk = N^keys keys) and claims.CONTRACT_BACKWARD_QUERIES to the keys (db_k = Σ_q dS_qk k a_q over the nq = N^queries
    queries): each E[·²] = k² ((Σ dS m)² + Σ dS² s²), read as K (kk n² qg qm + kk n qg qs) over its own count n, with
    the other operand's common part m of the model's scale (other - K_eff/2 over that count, `hmb` / `hma`: the
    coherence assumption) and its noise s of the operand's scale. -/
theorem backward_contract_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "contract") (a : Assumptions)
    (kc qc effK effQ k g x y : Exp) (hkeys : op.keys = some kc) (hqueries : op.queries = some qc)
    (heffK : effectiveCount kc (if a.gradientScale = "training" then "aligned" else a.valueIndependence) = pure effK)
    (heffQ : effectiveCount qc (if a.gradientScale = "training" then "aligned" else a.valueIndependence) = pure effQ)
    (xr : List Exp) (p : Option ParamScales) (s : Effects) (out : List (Option Exp)) (s' : Effects)
    (h : (ruleBackward op (x :: y :: xr) g p (some k) a).run s = .ok (out, s'))
    (qga qgb qg kk nk nq qma qmb qx qy : ℝ → ℝ) (hg : Upper A r qg g) (hkk : Upper A r kk k)
    (hnk : ∀ N : ℝ, 1 ≤ N → nk N = N ^ val A r kc) (hnq : ∀ N : ℝ, 1 ≤ N → nq N = N ^ val A r qc)
    (hmb : Upper A r qmb (y.add ((effK.neg).smul (1 / 2)))) (hy : Upper A r qy y)
    (hma : Upper A r qma (x.add ((effQ.neg).smul (1 / 2)))) (hx : Upper A r qx x)
    (h0 : Nonneg qg ∧ Nonneg kk ∧ Nonneg qma ∧ Nonneg qmb ∧ Nonneg qx ∧ Nonneg qy) (K : ℝ)
    (hida : ∀ N : ℝ, 1 ≤ N → qga N ≤ K * (kk N * nk N ^ 2 * qg N * qmb N + kk N * nk N * qg N * qy N))
    (hidb : ∀ N : ℝ, 1 ≤ N → qgb N ≤ K * (kk N * nq N ^ 2 * qg N * qma N + kk N * nq N * qg N * qx N)) :
    ∃ ma mb, out = [some ma, some mb] ∧ Upper A r qga ma ∧ Upper A r qgb mb := by
  by_cases htr : a.gradientScale = "training" <;> simp only [htr, if_true, if_false] at heffK heffQ <;>
  · simp [ruleBackward, hk, htr, heffK, heffQ, hkeys, hqueries, nth, need, maxOf, maxList, Claim.exponent,
      Claim.termValue, CONTRACT_BACKWARD_KEYS, CONTRACT_BACKWARD_QUERIES, Gen.softmaxVisible, Claim.coef,
      EQUICORRELATED_SUM] at h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    obtain ⟨ng, nkk, nma, nmb, nx, ny⟩ := h0
    refine ⟨_, _, rfl, ?_, ?_⟩
    · have nn : Nonneg nk := count_nonneg hnk
      have nn2 : Nonneg (fun N => nk N ^ 2) := fun N _ => sq_nonneg _
      refine upper_max2 hr (q1 := fun N => max K 0 * (kk N * nk N ^ 2 * qg N * qmb N))
        (q2 := fun N => max K 0 * (kk N * nk N * qg N * qy N)) (upper_of_val_eq (upper_const_mul (upper_mul (upper_mul
        (upper_mul hkk (upper_count hnk) nkk nn2) hg (nonneg_mul nkk nn2) ng) hmb (nonneg_mul (nonneg_mul nkk nn2) ng)
        nmb) K (nonneg_mul (nonneg_mul (nonneg_mul nkk nn2) ng) nmb)) (by simp; ring))
        (upper_of_val_eq (upper_const_mul (upper_mul (upper_mul (upper_mul hkk (upper_count_half hnk) nkk nn) hg
        (nonneg_mul nkk nn) ng) hy (nonneg_mul (nonneg_mul nkk nn) ng) ny) K
        (nonneg_mul (nonneg_mul (nonneg_mul nkk nn) ng) ny)) (by simp; ring)) (fun N hN => ?_)
      have := hida N hN
      have a1 := mul_nonneg (mul_nonneg (mul_nonneg (nkk N hN) (sq_nonneg (nk N))) (ng N hN)) (nmb N hN)
      have a2 := mul_nonneg (mul_nonneg (mul_nonneg (nkk N hN) (nn N hN)) (ng N hN)) (ny N hN)
      nlinarith [le_max_left K 0, le_max_right K 0]
    · have nn : Nonneg nq := count_nonneg hnq
      have nn2 : Nonneg (fun N => nq N ^ 2) := fun N _ => sq_nonneg _
      refine upper_max2 hr (q1 := fun N => max K 0 * (kk N * nq N ^ 2 * qg N * qma N))
        (q2 := fun N => max K 0 * (kk N * nq N * qg N * qx N)) (upper_of_val_eq (upper_const_mul (upper_mul (upper_mul
        (upper_mul hkk (upper_count hnq) nkk nn2) hg (nonneg_mul nkk nn2) ng) hma (nonneg_mul (nonneg_mul nkk nn2) ng)
        nma) K (nonneg_mul (nonneg_mul (nonneg_mul nkk nn2) ng) nma)) (by simp; ring))
        (upper_of_val_eq (upper_const_mul (upper_mul (upper_mul (upper_mul hkk (upper_count_half hnq) nkk nn) hg
        (nonneg_mul nkk nn) ng) hx (nonneg_mul (nonneg_mul nkk nn) ng) nx) K
        (nonneg_mul (nonneg_mul (nonneg_mul nkk nn) ng) nx)) (by simp; ring)) (fun N hN => ?_)
      have := hidb N hN
      have a1 := mul_nonneg (mul_nonneg (mul_nonneg (nkk N hN) (sq_nonneg (nq N))) (ng N hN)) (nma N hN)
      have a2 := mul_nonneg (mul_nonneg (mul_nonneg (nkk N hN) (nn N hN)) (ng N hN)) (nx N hN)
      nlinarith [le_max_left K 0, le_max_right K 0]

/-- `backward` of the attention average: claims.ATTEND_BACKWARD_PROBS to the weights (dp_qk = Σ_c g_qc v_kc over
    the D = N^(out - p) value dims: the output has v's dims, so its size over the weights' is the count of value
    dims dp sums over: K (D² qg qvm + D qg qv)) and claims.ATTEND_BACKWARD_VALUES to the values (dv_kc = Σ_q g_qc p_qk
    over the T = N^queries queries that see key k: K (T² qw qgm + T qw qg)), each common part of the model's scale
    (`hvm`, `hgm`: the coherence assumptions). -/
theorem backward_attend_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "attend") (a : Assumptions)
    (ps qc e1 e2 g w v : Exp) (hps : op.inputSizes[0]? = some ps) (hqueries : op.queries = some qc)
    (he1 : effectiveCount (op.outputSize.sub ps) (if a.gradientScale = "training" then "aligned" else "independent")
      = pure e1)
    (he2 : effectiveCount qc (if a.gradientScale = "training" then "aligned" else a.valueIndependence) = pure e2)
    (xr : List Exp) (p : Option ParamScales) (f : Option Exp) (s : Effects) (out : List (Option Exp)) (s' : Effects)
    (h : (ruleBackward op (w :: v :: xr) g p f a).run s = .ok (out, s'))
    (qgp qgv qg qv qvm qw qgm D T : ℝ → ℝ) (hg : Upper A r qg g) (hv : Upper A r qv v)
    (hvm : Upper A r qvm (v.add ((e1.neg).smul (1 / 2)))) (hw : Upper A r qw w)
    (hgm : Upper A r qgm (g.add ((e2.neg).smul (1 / 2))))
    (hD : ∀ N : ℝ, 1 ≤ N → D N = N ^ val A r (op.outputSize.sub ps)) (hT : ∀ N : ℝ, 1 ≤ N → T N = N ^ val A r qc)
    (h0 : Nonneg qg ∧ Nonneg qv ∧ Nonneg qvm ∧ Nonneg qw ∧ Nonneg qgm) (K : ℝ)
    (hidp : ∀ N : ℝ, 1 ≤ N → qgp N ≤ K * (D N ^ 2 * qg N * qvm N + D N * qg N * qv N))
    (hidv : ∀ N : ℝ, 1 ≤ N → qgv N ≤ K * (T N ^ 2 * qw N * qgm N + T N * qw N * qg N)) :
    ∃ mp mv, out = [some mp, some mv] ∧ Upper A r qgp mp ∧ Upper A r qgv mv := by
  by_cases htr : a.gradientScale = "training" <;> simp only [htr, if_true, if_false] at he1 he2 <;>
  · simp [ruleBackward, hk, htr, he1, he2, hps, hqueries, nth, need, maxOf, maxList, Claim.exponent, Claim.termValue,
      ATTEND_BACKWARD_PROBS, ATTEND_BACKWARD_VALUES, Gen.attendSummed, Claim.coef,
      EQUICORRELATED_SUM] at h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    obtain ⟨ng, nv, nvm, nw, ngm⟩ := h0
    have nD : Nonneg D := count_nonneg hD
    have nT : Nonneg T := count_nonneg hT
    have nD2 : Nonneg (fun N => D N ^ 2) := fun N _ => sq_nonneg _
    have nT2 : Nonneg (fun N => T N ^ 2) := fun N _ => sq_nonneg _
    refine ⟨_, _, rfl, ?_, ?_⟩
    · refine upper_max2 hr (q1 := fun N => max K 0 * (D N ^ 2 * qg N * qvm N))
        (q2 := fun N => max K 0 * (D N * qg N * qv N))
        (upper_of_val_eq (upper_const_mul (upper_mul (upper_mul (upper_count hD) hg nD2 ng) hvm (nonneg_mul nD2 ng) nvm)
          K (nonneg_mul (nonneg_mul nD2 ng) nvm)) (by simp; ring))
        (upper_of_val_eq (upper_const_mul (upper_mul (upper_mul (upper_count_half hD) hg nD ng) hv (nonneg_mul nD ng) nv)
          K (nonneg_mul (nonneg_mul nD ng) nv)) (by simp; ring)) (fun N hN => ?_)
      have := hidp N hN
      have a1 := mul_nonneg (mul_nonneg (sq_nonneg (D N)) (ng N hN)) (nvm N hN)
      have a2 := mul_nonneg (mul_nonneg (nD N hN) (ng N hN)) (nv N hN)
      nlinarith [le_max_left K 0, le_max_right K 0]
    · refine upper_max2 hr (q1 := fun N => max K 0 * (T N ^ 2 * qw N * qgm N))
        (q2 := fun N => max K 0 * (T N * qw N * qg N))
        (upper_of_val_eq (upper_const_mul (upper_mul (upper_mul (upper_count hT) hw nT2 nw) hgm (nonneg_mul nT2 nw) ngm)
          K (nonneg_mul (nonneg_mul nT2 nw) ngm)) (by simp; ring))
        (upper_of_val_eq (upper_const_mul (upper_mul (upper_mul (upper_count_half hT) hw nT nw) hg (nonneg_mul nT nw) ng)
          K (nonneg_mul (nonneg_mul nT nw) ng)) (by simp; ring)) (fun N hN => ?_)
      have := hidv N hN
      have a1 := mul_nonneg (mul_nonneg (sq_nonneg (T N)) (nw N hN)) (ngm N hN)
      have a2 := mul_nonneg (mul_nonneg (nT N hN) (nw N hN)) (ng N hN)
      nlinarith [le_max_left K 0, le_max_right K 0]

/-- `backward` of `expand` (K = N^copies copies): claims.BROADCAST_BACKWARD_SUM, the gradient sums over the copies,
    E[(Σ dy)²] = K² m² + K s². Where the copies are identical (`initCoherent`) or have a common part at the training
    gradient scale (`copyCommonAt`; underived: always) the copies' gradients are aligned: ≤ K' n² qg; otherwise (at
    init, or no common part: uncorrelated copies): ≤ K' n qg (`hid`, the picked case). -/
theorem backward_expand_sound (op : OpInfo) (hk : op.kind = "expand") (a : Assumptions) (x xin : Exp)
    (hin : op.inputSizes = [xin]) (xs : List Exp) (g : Exp) (p : Option ParamScales) (f : Option Exp) (s : Effects)
    (out : List (Option Exp)) (s' : Effects) (h : (ruleBackward op xs g p f a).run s = .ok (out, s'))
    (qgx qg n : ℝ → ℝ) (hg : Upper A r qg g) (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r (op.outputSize.sub xin))
    (h0 : Nonneg qg) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qgx N ≤ K * ((if initCoherent op a = true ∨
      (copyCommonAt a op.outputName = true ∧ a.gradientScale = "training") then n N ^ 2 else n N) * qg N)) :
    ∃ m, out = [some m] ∧ Upper A r qgx m := by
  have nn : Nonneg n := count_nonneg hn
  by_cases hi : initCoherent op a = true
  · simp [ruleBackward, hk, hi, hin, nth, need, Claim.exponent, Claim.termValue, BROADCAST_BACKWARD_SUM] at h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    refine ⟨_, rfl, upper_of_val_eq (upper_of_single (upper_mul (upper_count hn) hg (fun N _ => sq_nonneg _) h0) K
      (fun N hN => by simpa [hi] using hid N hN) (nonneg_mul (fun N _ => sq_nonneg _) h0)) (by simp)⟩
  by_cases htr : copyCommonAt a op.outputName = true ∧ a.gradientScale = "training"
  · simp [ruleBackward, hk, hi, htr.1, htr.2, hin, nth, need, Claim.exponent, Claim.termValue,
      BROADCAST_BACKWARD_SUM] at h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    refine ⟨_, rfl, upper_of_val_eq (upper_of_single (upper_mul (upper_count hn) hg (fun N _ => sq_nonneg _) h0) K
      (fun N hN => by simpa [hi, htr] using hid N hN) (nonneg_mul (fun N _ => sq_nonneg _) h0)) (by simp)⟩
  · simp [ruleBackward, hk, hi, hin, nth, need, Claim.exponent, Claim.termValue, BROADCAST_BACKWARD_SUM] at h
    rw [show (if copyCommonAt a op.outputName = true then (pure (decide (a.gradientScale = "training")) : RuleM Bool)
      else pure false) = pure false by cases hc : copyCommonAt a op.outputName <;> simp_all] at h
    simp at h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    refine ⟨_, rfl, upper_of_val_eq (upper_of_single (upper_mul (upper_count_half hn) hg nn h0) K
      (fun N hN => by simpa [hi, htr] using hid N hN) (nonneg_mul nn h0)) (by simp)⟩

/-- `backward` of a gain: claims.GAIN_BACKWARD, ms(dy w) ≤ hi ms(dy) for w² ≤ hi. -/
theorem backward_gain_sound (op : OpInfo) (hk : op.kind = "gain") (xs : List Exp) (g σ : Exp) (μ gr : Option Exp)
    (f : Option Exp) (a : Assumptions) (s : Effects) (out : List (Option Exp)) (s' : Effects)
    (h : (ruleBackward op xs g (some ⟨some σ, μ, gr⟩) f a).run s = .ok (out, s'))
    (qgx qg qw : ℝ → ℝ) (hg : Upper A r qg g) (hw : Upper A r qw σ) (h0 : Nonneg qg ∧ Nonneg qw) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qgx N ≤ K * (qg N * qw N)) : ∃ m, out = [some m] ∧ Upper A r qgx m := by
  simp [ruleBackward, hk, nth, need, Claim.exponent, Claim.termValue, GAIN_BACKWARD] at h
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
  exact ⟨_, rfl, upper_of_val_eq (upper_of_single (upper_mul hg hw h0.1 h0.2) K hid (nonneg_mul h0.1 h0.2)) (by simp)⟩

/-- `backward` of `lerp`: claims.LERP_BACKWARD, to the end dy w (qg qw), to the start dy (1 - w), at most
    2 (qg + qg qw): the rule's max(g, g + sigma). -/
theorem backward_lerp_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "lerp") (xs : List Exp) (g σ : Exp)
    (μ gr : Option Exp) (f : Option Exp) (a : Assumptions) (s : Effects) (out : List (Option Exp)) (s' : Effects)
    (h : (ruleBackward op xs g (some ⟨some σ, μ, gr⟩) f a).run s = .ok (out, s'))
    (qga qgb qg qw : ℝ → ℝ) (hg : Upper A r qg g) (hw : Upper A r qw σ) (h0 : Nonneg qg ∧ Nonneg qw) (K : ℝ)
    (hida : ∀ N : ℝ, 1 ≤ N → qga N ≤ K * (qg N + qg N * qw N)) (hidb : ∀ N : ℝ, 1 ≤ N → qgb N ≤ K * (qg N * qw N)) :
    ∃ ma mb, out = [some ma, some mb] ∧ Upper A r qga ma ∧ Upper A r qgb mb := by
  simp [ruleBackward, hk, nth, need, Claim.exponent, Claim.termValue, GAIN_BACKWARD] at h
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
    (h : (ruleBackward op (x :: xr) g (some ⟨some σ, μ, gr⟩) f a).run s = .ok (out, s'))
    (qgx qg qw qx n : ℝ → ℝ) (hg : Upper A r qg g) (hw : Upper A r qw σ) (hx : Lower A r qx x)
    (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r o) (h0 : Nonneg qg ∧ Nonneg qw ∧ Nonneg qgx) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qgx N * (n N * qx N) ≤ K * (qg N * qw N)) : ∃ m, out = [some m] ∧ Upper A r qgx m := by
  simp [ruleBackward, hk, hfb, hl, ho, nth, need, Claim.exponent, Claim.termValue, L2_NORM_BACKWARD] at h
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
    (out : List (Option Exp)) (s' : Effects) (h : (ruleBackward op xs g p f a).run s = .ok (out, s'))
    (qgx qg : ℝ → ℝ) (hg : Upper A r qg g) (h0 : Nonneg qg) (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qgx N ≤ K * qg N) :
    ∃ m, out = [some m] ∧ Upper A r qgx m := by
  rcases hk with hk | hk | hk <;>
  · simp [ruleBackward, hk, nth, need, Claim.exponent, Claim.termValue, ADD_BACKWARD, ACT_BACKWARD,
      ACT_SOFTPLUS_BACKWARD, ACT_EXP_BACKWARD] at h
    repeat' split at h
    all_goals first
      | (simp [throw, throwThe, MonadExceptOf.throw] at h; done)
      | (obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
         exact ⟨_, rfl, upper_of_val_eq (upper_of_single hg K hid h0) (by simp)⟩)

/-- `backward` of `add`: claims.ADD_BACKWARD to both summands. -/
theorem backward_add_sound (op : OpInfo) (hk : op.kind = "add") (xs : List Exp) (g : Exp) (p : Option ParamScales)
    (f : Option Exp) (a : Assumptions) (s : Effects) (out : List (Option Exp)) (s' : Effects)
    (h : (ruleBackward op xs g p f a).run s = .ok (out, s')) (qga qgb qg : ℝ → ℝ) (hg : Upper A r qg g)
    (h0 : Nonneg qg) (K : ℝ) (hida : ∀ N : ℝ, 1 ≤ N → qga N ≤ K * qg N) (hidb : ∀ N : ℝ, 1 ≤ N → qgb N ≤ K * qg N) :
    ∃ ma mb, out = [some ma, some mb] ∧ Upper A r qga ma ∧ Upper A r qgb mb := by
  simp [ruleBackward, hk, nth, need, Claim.exponent, Claim.termValue, ADD_BACKWARD] at h
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
  exact ⟨_, _, rfl, upper_of_val_eq (upper_of_single hg K hida h0) (by simp),
    upper_of_val_eq (upper_of_single hg K hidb h0) (by simp)⟩

end TensorEngine.Rules
