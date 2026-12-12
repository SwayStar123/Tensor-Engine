/- Local soundness of `position_reduce` at init under `Pre.positionReduceOrthogonal`, not read coherent: the generated
   rule's exponent (x + size/2 + factor: `sumGains size "independent"`, claims.EQUICORRELATED_SUM, `forwardNode_ok`)
   and the executed sum's exact second moment on positions orthogonal in L², E ms(y) = kf² K E ms(x). The
   orthogonality is a precondition only given the node's stated assumptions, which the output's certificate carries. -/
import Mathlib.MeasureTheory.Function.L2Space
import TensorEngine.AbsInt.Law
import TensorEngine.AbsInt.Obligation
import TensorEngine.AbsInt.Pre.Reduce
import TensorEngine.Proofs.RuleCheck.Forward2Basic
import TensorEngine.Proofs.RuleCheck.ScaleRule

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory Pre

variable {Ω : Type*} [MeasurableSpace Ω] {A : Finset String} {r : String → ℝ}

/-- `_prune` keeps the first of two terms equal on every axis. -/
theorem prune_pair {a b : Exp} (h : ∀ x, get a x = get b x) : prune [a, b] = [a] := by
  have hab : pruneBelow a b = true := (pruneBelow_iff a b).mpr ⟨fun x => (h x).le, fun x _ => h x⟩
  have hba : pruneBelow b a = true := (pruneBelow_iff b a).mpr ⟨fun x => (h x).ge, fun x _ => (h x).symm⟩
  simp [prune, show List.range 2 = [0, 1] from rfl, hab, hba]

/-- The rule's output exponent for `position_reduce` not read coherent at init: the input's, plus half the reduced
    count's, plus the multiplier's (an independent sum, claims.EQUICORRELATED_SUM). -/
theorem positionReduce_rule_val {op : OpInfo} {inputs : List ℕ} {p : Option ParamScales} {ctx : Ctx} {x e s k : Exp}
    (hk : op.kind = "position_reduce") (hng : pretrainedShape p = false) (hs : op.size = some s)
    (hf : ctx.factor = some k) (hcoh : initCoherent op ctx.assumptions = false)
    (h : (forwardNode op inputs p ctx).rule [x] = some e) :
    val A r e = val A r x + val A r s / 2 + val A r k := by
  obtain ⟨ts, eff, hrun, -, hm⟩ := forwardNode_ok h
  rw [forward_of_noGrown hng] at hrun
  simp [forwardPrim, hk, hf, hs, hcoh, nth, need, Gen.positionReduceSize, sumGains, effectiveCount, Claim.exponent,
    Claim.termValue, Claims.EQUICORRELATED_SUM, Claim.value, oneTerm] at hrun
  rw [prune_pair (fun a => by norm_num [get_add, get_smul]; ring)] at hrun
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj hrun)
  simp only [List.map_cons, List.map_nil, List.flatMap_cons, List.flatMap_nil, List.append_nil, maxList,
    List.foldl_nil, Option.some.injEq] at hm
  subst hm
  norm_num
  ring

/-- A sum of pairwise orthogonal L² variables has second moment the sum of theirs. -/
theorem integral_sq_sum_orthogonal {μ : Measure Ω} {K : ℕ} {f : Fin K → Ω → ℝ} (hf : ∀ p, MemLp (f p) 2 μ)
    (horth : ∀ p q, p ≠ q → ∫ ω, f p ω * f q ω ∂μ = 0) :
    ∫ ω, (∑ p, f p ω) ^ 2 ∂μ = ∑ p, ∫ ω, f p ω ^ 2 ∂μ := by
  have hint : ∀ p q, Integrable (fun ω => f p ω * f q ω) μ := fun p q => (hf p).integrable_mul (hf q)
  simp only [sq, Finset.sum_mul_sum]
  rw [integral_finsetSum _ fun p _ => integrable_finsetSum _ fun q _ => hint p q]
  refine Finset.sum_congr rfl fun p _ => ?_
  rw [integral_finsetSum _ fun q _ => hint p q, Finset.sum_eq_single p (fun q _ hq => horth p q hq.symm)
    (fun h => absurd (Finset.mem_univ p) h)]

/-- The executed reduction's output mean square at `N`: integrable, and on positions orthogonal in L² of expectation
    E ms(y) = kf² K E ms(x). -/
theorem reduce_ems {μ : Measure Ω} {K od d : ℝ → ℕ} {ix : ∀ N, Fin (K N) × Fin (od N) ≃ Fin (d N)} {kf : ℝ → ℝ}
    {v : ℝ → Ω → ℕ → ℝ} {N : ℝ} (hL2 : ∀ j : Fin (d N), MemLp (fun ω => v N ω j) 2 μ) :
    Integrable (fun ω => ms (od N) (reduceExec K od d ix kf N ω [v N ω])) μ ∧
      ((∀ (i : Fin (od N)) (p q : Fin (K N)), p ≠ q → ∫ ω, v N ω (ix N (p, i)) * v N ω (ix N (q, i)) ∂μ = 0) →
        ems μ od (fun N ω => reduceExec K od d ix kf N ω [v N ω]) N = kf N ^ 2 * (K N * ems μ d v N)) := by
  set Y : Fin (od N) → Ω → ℝ := fun i ω => ∑ p, v N ω (ix N (p, i))
  have hY : ∀ i, MemLp (Y i) 2 μ := fun i => memLp_finsetSum _ fun p _ => hL2 _
  have hval : ∀ ω, ms (od N) (reduceExec K od d ix kf N ω [v N ω]) = (∑ i, kf N ^ 2 * Y i ω ^ 2) / od N :=
    fun ω => by
      rw [ms, Finset.sum_range]
      congr 1
      refine Finset.sum_congr rfl fun i _ => ?_
      simp [reduceExec, Ops.scaleBy, Ops.sumFin_eq_sum, Y, mul_pow, mul_comm]
  have hint : ∀ i, Integrable (fun ω => kf N ^ 2 * Y i ω ^ 2) μ := fun i => (hY i).integrable_sq.const_mul _
  refine ⟨(integrable_finsetSum _ fun i _ => hint i).div_const _ |>.congr
    (Filter.Eventually.of_forall fun ω => (hval ω).symm), fun horth => ?_⟩
  have hS : ∑ i, ∫ ω, Y i ω ^ 2 ∂μ = ∑ j : Fin (d N), ∫ ω, v N ω j ^ 2 ∂μ := by
    simp only [Y]
    rw [Finset.sum_congr rfl fun i _ => integral_sq_sum_orthogonal (fun p => hL2 _) (horth i), Finset.sum_comm,
      ← Fintype.sum_prod_type', ← (ix N).sum_comp (fun j => ∫ ω, v N ω j ^ 2 ∂μ)]
  have hin : ems μ d v N = (∑ j : Fin (d N), ∫ ω, v N ω j ^ 2 ∂μ) / d N := by
    simp only [ems, ms, Finset.sum_range]
    rw [integral_div, integral_finsetSum _ fun l _ => (hL2 l).integrable_sq]
  have hcard : K N * od N = d N := by simpa using Fintype.card_congr (ix N)
  rw [hin]
  simp only [ems]
  rw [integral_congr_ae (Filter.Eventually.of_forall hval), integral_div, integral_finsetSum _ fun i _ => hint i]
  simp only [integral_const_mul, ← Finset.mul_sum, hS]
  rcases Nat.eq_zero_or_pos (d N) with h0 | h0
  · have : IsEmpty (Fin (d N)) := ⟨fun j => by have := j.2; omega⟩
    simp
  have hK : (K N : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.pos_of_mul_pos_right (hcard ▸ h0 : 0 < K N * od N)).ne'
  have ho : (od N : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.pos_of_mul_pos_left (hcard ▸ h0 : 0 < K N * od N)).ne'
  rw [← hcard, Nat.cast_mul]
  field_simp

omit [MeasurableSpace Ω] in
/-- The executed reduction of measurable entries is measurable (any σ-algebra). -/
theorem measurable_reduceExec {m : MeasurableSpace Ω} {K od d : ℝ → ℕ}
    {ix : ∀ N, Fin (K N) × Fin (od N) ≃ Fin (d N)} {kf : ℝ → ℝ} {v : ℝ → Ω → ℕ → ℝ} {N : ℝ}
    (hv : Measurable[m] fun ω (j : Fin (d N)) => v N ω j) :
    Measurable[m] fun ω (i : Fin (od N)) => reduceExec K od d ix kf N ω [v N ω] i := by
  refine measurable_pi_iff.mpr fun i => ?_
  simp only [reduceExec, i.2, dite_true, Ops.scaleBy, Ops.sumFin_eq_sum, Fin.eta, List.headD_cons]
  exact (Finset.measurable_sum _ fun p _ => (measurable_pi_apply (ix N (p, i))).comp hv).mul_const _

/-- **`position_reduce` is sound at init** under `Pre.positionReduceOrthogonal C`: on an input within a certificate of
    exponent `x`, given the node's stated assumptions (positions pairwise orthogonal in L²), the executed reduction is
    within the certificate of the engine's rule (exponent x + size/2 + factor) with the constants `reduceκ C`:
    upper `kHi CK hi`, lower `kLo cK lo` when the input's is declared, threshold `max N0 C.N0`; no law fact, the
    sources the input's. -/
theorem positionReduce_kindSound (C : ReduceConsts) :
    KindSound "position_reduce" (positionReduceOrthogonal (Ω := Ω) C) := by
  intro A r _ asm S n μ ins od hkind
    ⟨d, v, K, ix, kf, s, k, hd, hv, hng, hs, hf, hcoh, hexec, hκ, hlaw, hcK, hkLo, horth, hb⟩ cs c hcs _ hc
  obtain ⟨c0, e, h0, he, -, rfl⟩ := certify_one hd hv hcs hc
  simp only [hv, hexec, List.map_cons, List.map_nil]
  have hval := positionReduce_rule_val (A := A) (r := r) hkind hng hs hf hcoh he
  have hasm0 : (∀ t ∈ (Cert.of e (n.κ [c0]) (n.stated ++ c0.stated).eraseDups (n.law [c0]) (n.deps [c0])).stated,
      asm t) → ∀ t ∈ c0.stated, asm t := fun hasm t ht => hasm t (stated_sub (List.Subset.refl _) t ht)
  refine ⟨fun hasm => ?_, fun hasm => ?_⟩
  · obtain ⟨hi, hh⟩ := h0.1 (hasm0 hasm)
    obtain ⟨-, -, hm⟩ := h0.2 (hasm0 hasm)
    have hL2 : ∀ N : ℝ, 1 ≤ N → c0.N0 ≤ N → ∀ j : Fin (d N), MemLp (fun ω => v N ω j) 2 μ :=
        fun N hN hN0 j =>
      memLp_of_ms (hi N hN hN0) j.2 ((measurable_pi_apply j).comp (hm N hN)).aestronglyMeasurable
    have hor := horth fun t ht => hasm t (List.mem_eraseDups.mpr (List.mem_append_left _ ht))
    have hN0x : ∀ N, (n.κ [c0]).2.2 ≤ N → c0.N0 ≤ N := fun N h => by
      rw [hκ] at h
      exact le_of_max_le_left h
    refine ⟨fun N hN hN0 => (reduce_ems (hL2 N hN (hN0x N hN0))).1, ?_⟩
    simp only [Holds, Cert.of, hκ, reduceκ, hval]
    refine Within.mul hh (fun N => kf N ^ 2 * K N) (fun N => N ^ (2 * val A r k) * N ^ val A r s) (le_max_left _ _)
      rfl lo_map (fun _ => mul_pos hkLo hcK) fun N hN hN0 => ?_
    obtain ⟨hKl, hKu, hkl, hku⟩ := hb N hN ((le_max_right _ _).trans hN0)
    have hN' : 0 < N := by linarith
    refine ⟨by rw [(reduce_ems (hL2 N hN ((le_max_left _ _).trans hN0))).2 (hor N hN ((le_max_right _ _).trans hN0)),
        mul_assoc], by
      rw [← Real.rpow_add hN', ← Real.rpow_add hN']; ring_nf, ems_nonneg μ d v N, Real.rpow_nonneg hN'.le _,
      by positivity, ?_, fun _ => ?_⟩
    · calc kf N ^ 2 * K N ≤ C.kHi * N ^ (2 * val A r k) * (C.CK * N ^ val A r s) :=
            mul_le_mul hku hKu (Nat.cast_nonneg _) ((sq_nonneg _).trans hku)
        _ = _ := by ring
    · calc C.kLo * C.cK * (N ^ (2 * val A r k) * N ^ val A r s)
          = C.kLo * N ^ (2 * val A r k) * (C.cK * N ^ val A r s) := by ring
        _ ≤ _ := mul_le_mul hkl hKl (mul_nonneg hcK.le (Real.rpow_nonneg hN'.le _)) (sq_nonneg _)
  · obtain ⟨-, dd, hm⟩ := h0.2 (hasm0 hasm)
    exact ⟨by rw [hlaw]; exact lawHolds_unknown _ _ _ _ _,
      n.facts_of_outMeas (outMeas_one fun N _ hx => measurable_reduceExec hx) (.cons ⟨dd, hm⟩ .nil)⟩

end TensorEngine.AbsInt
