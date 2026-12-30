/- Local soundness at init of `mul` (claims.MUL_FORWARD, exponent a + b) and `contract` on the rule's coherent
   branch (claims.CONTRACT_SELF_DIAGONAL, a + b + over + factor) under `Pre/Product.lean`, any joint law. Per draw
   ms(out) ≤ K √ms4(a) √ms4(b) (`K = 1`; contract `K = kf² d²`), so `E ms ≤ K √(M_a M_b)` from the
   inputs' effective entry fourth moments. Without them the transfer is UNKNOWN (`needsM4e`): `a = b = X` with `X` a
   scaled Student-t(3) entry (`E X² = 1`, `E X⁴ = ∞`) holds `(0; hi 1)` while `X²` has no mean square. -/
import TensorEngine.AbsInt.Moments
import TensorEngine.AbsInt.Obligation
import TensorEngine.AbsInt.Pre.Product
import TensorEngine.Proofs.RuleCheck.ConcreteRule
import TensorEngine.Proofs.RuleCheck.Forward2Basic

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory Pre

section rule

variable {A : Finset String} {r : String → ℝ} {op : OpInfo} {inputs : List ℕ} {p : Option ParamScales} {ctx : Ctx}
  {x y e : Exp}

/-- The rule's output exponent for `mul` (claims.MUL_FORWARD, or claims.MONOMIAL_EXPONENT): the inputs' sum. -/
theorem mul_rule_val (hk : op.kind = "mul") (hng : pretrainedShape p = false)
    (h : (forwardNode op inputs p ctx).rule [x, y] = some e) : val A r e = val A r x + val A r y := by
  obtain ⟨ts, eff, hrun, -, hm⟩ := forwardNode_ok h
  rw [forward_of_noGrown hng] at hrun
  by_cases hi : ctx.moment = "independent product factors" ∨ ctx.moment = "unread"
  · simp [forwardPrim, hk, nth, need, Claim.exponent, Claim.termValue, Claims.MUL_FORWARD, if_pos hi] at hrun
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj hrun)
    simp [maxList] at hm
    subst hm
    simp
  · simp [forwardPrim, hk, nth, need, Claim.exponent, Claim.termValue, Claims.MONOMIAL_EXPONENT, if_neg hi] at hrun
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj hrun)
    simp [maxList] at hm
    subst hm
    simp

/-- An independent sum over no growing count (the CLT part of a contraction coherent along every contracted dim):
    the one term 0. -/
theorem sumGains_sub_self (o : Exp) : sumGains (o.sub o) "independent" = pure [Exp.one] := by
  rw [show o.sub o = Exp.one by simp [Exp.sub, Exp.combine, Exp.build, Exp.one]]
  exact eq_pure_of_run (pureLike_sumGains _ _ _) (by decide +kernel)

/-- The rule's output exponent for `contract` on its coherent branch (same inputs, or init-coherent along every
    contracted dim: claims.CONTRACT_SELF_DIAGONAL): the inputs' sum, the contracted size and the factor. -/
theorem contract_rule_val (hk : op.kind = "contract") (hng : pretrainedShape p = false) {o k : Exp}
    (hb : op.sameInputs = true ∨ initCoherent op ctx.assumptions = true ∧ coherentSizeOf op ctx.assumptions = o)
    (ho : op.over = some o) (hf : ctx.factor = some k) (h : (forwardNode op inputs p ctx).rule [x, y] = some e) :
    val A r e = val A r x + val A r y + val A r o + val A r k := by
  obtain ⟨ts, eff, hrun, -, hm⟩ := forwardNode_ok h
  rw [forward_of_noGrown hng] at hrun
  cases hs : op.sameInputs
  · obtain ⟨hi, hc⟩ := hb.resolve_left (by simp [hs])
    simp_all [forwardPrim, nth, need, oneTerm, Claim.exponent, Claim.termValue, Claims.CONTRACT_SELF_DIAGONAL,
      sumGains_sub_self]
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj hrun)
    simp only [maxList, List.foldl_nil, Option.some.injEq] at hm
    subst hm
    simp
  · simp_all [forwardPrim, nth, need, Claim.exponent, Claim.termValue, Claims.CONTRACT_SELF_DIAGONAL]
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj hrun)
    simp only [maxList, List.foldl_nil, Option.some.injEq] at hm
    subst hm
    simp

end rule

section analysis

/-- `2xy ≤ t x² + y²/t` for `t > 0`. -/
theorem two_mul_le_amgm {t : ℝ} (ht : 0 < t) (x y : ℝ) : 2 * (x * y) ≤ t * x ^ 2 + y ^ 2 / t := by
  have h : t * x ^ 2 + y ^ 2 / t - 2 * (x * y) = (t * x - y) ^ 2 / t := by
    field_simp
    ring
  linarith [div_nonneg (sq_nonneg (t * x - y)) ht.le]

/-- Below `(t P + Q/t)/2` for every `t > 0` (`P, Q ≥ 0`) is below its minimum `√(P Q)` (at `t = √(Q/P)`). -/
theorem le_sqrt_of_amgm {z P Q : ℝ} (hP : 0 ≤ P) (hQ : 0 ≤ Q) (h : ∀ t, 0 < t → z ≤ (t * P + Q / t) / 2) :
    z ≤ √(P * Q) := by
  rcases hP.lt_or_eq with hP | rfl
  · rcases hQ.lt_or_eq with hQ | rfl
    · obtain ⟨a, ha, rfl⟩ : ∃ a, 0 < a ∧ P = a ^ 2 :=
        ⟨√P, Real.sqrt_pos.mpr hP, (Real.sq_sqrt hP.le).symm⟩
      obtain ⟨b, hb, rfl⟩ : ∃ b, 0 < b ∧ Q = b ^ 2 :=
          ⟨√Q, Real.sqrt_pos.mpr hQ, (Real.sq_sqrt hQ.le).symm⟩
      refine (h (b / a) (div_pos hb ha)).trans_eq ?_
      rw [← mul_pow, Real.sqrt_sq (by positivity)]
      field_simp
      ring
    · by_contra hz
      rw [not_le] at hz
      have := h (z / (P + 1)) (div_pos (by simpa using hz) (by linarith))
      rw [mul_zero, Real.sqrt_zero] at hz
      field_simp at this
      nlinarith
  · by_contra hz
    rw [not_le] at hz
    have := h ((Q + 1) / z) (div_pos (by linarith) (by simpa using hz))
    rw [zero_mul, Real.sqrt_zero] at hz
    field_simp at this
    nlinarith

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}

omit [MeasurableSpace Ω] in
/-- Per score, AM–GM after Cauchy–Schwarz: `(Σ_c a_c b_c)² ≤ (t d Σ_c a_c⁴ + d Σ_c b_c⁴/t)/2`. -/
theorem dot_sq_amgm {d : ℕ} (a b : Fin d → ℝ) {t : ℝ} (ht : 0 < t) :
    (∑ c, a c * b c) ^ 2 ≤ (t * (d * ∑ c, a c ^ 4) + d * (∑ c, b c ^ 4) / t) / 2 := by
  have h4 : ∀ v : Fin d → ℝ, (∑ c, v c ^ 2) ^ 2 ≤ d * ∑ c, v c ^ 4 := fun v => by
    have h := sq_sum_le_card_mul_sum_sq (s := Finset.univ) (f := fun c => v c ^ 2)
    rw [Finset.card_univ, Fintype.card_fin] at h
    exact h.trans_eq (by congr 1; exact Finset.sum_congr rfl fun c _ => by ring)
  have := two_mul_le_amgm ht (∑ c, a c ^ 2) (∑ c, b c ^ 2)
  calc (∑ c, a c * b c) ^ 2 ≤ (∑ c, a c ^ 2) * ∑ c, b c ^ 2 := Finset.sum_mul_sq_le_sq_mul_sq _ _ _
    _ ≤ (t * (∑ c, a c ^ 2) ^ 2 + (∑ c, b c ^ 2) ^ 2 / t) / 2 := by linarith
    _ ≤ _ := by
        gcongr
        · exact h4 a
        · exact h4 b

omit [MeasurableSpace Ω] in
/-- **A contraction's mean square, AM–GM.** Over block layouts, the scores `S_(g,q,k) = kf Σ_c a_(g,q,c) b_(g,k,c)`
    have `ms(S) ≤ kf² d² (t ms4(a) + ms4(b)/t)/2` for `t > 0` (`dot_sq_amgm` per score, each row of `a` read by `Tk`
    scores and each of `b` by `Tq`). -/
theorem contract_ms_amgm {G Tq Tk d dA dB od : ℕ} (ixA : Fin G × Fin Tq × Fin d ≃ Fin dA)
    (ixB : Fin G × Fin Tk × Fin d ≃ Fin dB) (ixO : Fin G × Fin Tq × Fin Tk ≃ Fin od) (kf : ℝ)
        (a b : ℕ → ℝ)
    {t : ℝ} (ht : 0 < t) :
    ms od (contractScores ixA ixB ixO kf a b) ≤ kf ^ 2 * d ^ 2 * (t * ms4 dA a + ms4 dB b / t) / 2 := by
  set A : Fin G × Fin Tq × Fin d → ℝ := fun x => a (ixA x)
  set B : Fin G × Fin Tk × Fin d → ℝ := fun x => b (ixB x)
  have hsum : ∑ i ∈ Finset.range od, contractScores ixA ixB ixO kf a b i ^ 2 =
      ∑ p : Fin G × Fin Tq × Fin Tk, kf ^ 2 * (∑ c, A (p.1, p.2.1, c) * B (p.1, p.2.2, c)) ^ 2 := by
    rw [Finset.sum_range, ← ixO.sum_comp]
    refine Fintype.sum_congr _ _ fun p => ?_
    simp [contractScores, Ops.contract, A, B, mul_pow, mul_comm]
  have hA : ∑ x, A x ^ 4 = ∑ j ∈ Finset.range dA, a j ^ 4 := by
    rw [Finset.sum_range, ← ixA.sum_comp]
  have hB : ∑ x, B x ^ 4 = ∑ j ∈ Finset.range dB, b j ^ 4 := by
    rw [Finset.sum_range, ← ixB.sum_comp]
  have hcA : dA = G * (Tq * d) := by simpa using (Fintype.card_congr ixA).symm
  have hcB : dB = G * (Tk * d) := by simpa using (Fintype.card_congr ixB).symm
  have hcO : od = G * (Tq * Tk) := by simpa using (Fintype.card_congr ixO).symm
  have hα : ∑ p : Fin G × Fin Tq × Fin Tk, ∑ c, A (p.1, p.2.1, c) ^ 4 = Tk * ∑ x, A x ^ 4 := by
    simp only [Fintype.sum_prod_type, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
      Finset.mul_sum]
  have hβ : ∑ p : Fin G × Fin Tq × Fin Tk, ∑ c, B (p.1, p.2.2, c) ^ 4 = Tq * ∑ x, B x ^ 4 := by
    simp only [Fintype.sum_prod_type, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
      Finset.mul_sum]
  have hbound : ∑ p : Fin G × Fin Tq × Fin Tk, kf ^ 2 * (∑ c, A (p.1, p.2.1, c) * B (p.1, p.2.2, c)) ^ 2 ≤
      kf ^ 2 * d * (t * (Tk * ∑ x, A x ^ 4) + Tq * (∑ x, B x ^ 4) / t) / 2 := by
    calc _ ≤ ∑ p : Fin G × Fin Tq × Fin Tk, (kf ^ 2 * t * d / 2 * ∑ c, A (p.1, p.2.1, c) ^ 4 +
          kf ^ 2 * d / (2 * t) * ∑ c, B (p.1, p.2.2, c) ^ 4) :=
          Finset.sum_le_sum fun p _ => (mul_le_mul_of_nonneg_left (dot_sq_amgm _ _ ht) (sq_nonneg _)).trans_eq
            (by field_simp)
      _ = _ := by
          rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, hα, hβ]
          field_simp
  have hSA : 0 ≤ ∑ x, A x ^ 4 := Finset.sum_nonneg fun _ _ => by positivity
  have hSB : 0 ≤ ∑ x, B x ^ 4 := Finset.sum_nonneg fun _ _ => by positivity
  simp only [ms, ms4]
  rw [hsum, ← hA, ← hB]
  rcases Nat.eq_zero_or_pos od with h0 | hpos
  · rw [h0, Nat.cast_zero, div_zero]
    positivity
  have hG : 0 < G := Nat.pos_of_ne_zero fun h => by simp [h] at hcO; omega
  have hq : 0 < Tq := Nat.pos_of_ne_zero fun h => by simp [h] at hcO; omega
  have hk : 0 < Tk := Nat.pos_of_ne_zero fun h => by simp [h] at hcO; omega
  rcases Nat.eq_zero_or_pos d with hd | hd
  · have h0 : ∑ p : Fin G × Fin Tq × Fin Tk, kf ^ 2 * (∑ c, A (p.1, p.2.1, c) * B (p.1, p.2.2, c)) ^ 2 ≤ 0 :=
      hbound.trans_eq (by simp [hd])
    calc _ ≤ (0 : ℝ) := div_nonpos_of_nonpos_of_nonneg h0 (Nat.cast_nonneg _)
      _ ≤ _ := by positivity
  refine (div_le_div_of_nonneg_right hbound (Nat.cast_nonneg _)).trans_eq ?_
  rw [hcA, hcB, hcO]
  push_cast
  field_simp

omit [MeasurableSpace Ω] in
/-- **A contraction's mean square, Cauchy–Schwarz form:** `ms(S) ≤ kf² d² √ms4(a) √ms4(b)` (`contract_ms_amgm`
    at its minimising `t`). -/
theorem contract_ms_le {G Tq Tk d dA dB od : ℕ} (ixA : Fin G × Fin Tq × Fin d ≃ Fin dA)
    (ixB : Fin G × Fin Tk × Fin d ≃ Fin dB) (ixO : Fin G × Fin Tq × Fin Tk ≃ Fin od) (kf : ℝ)
        (a b : ℕ → ℝ) :
    ms od (contractScores ixA ixB ixO kf a b) ≤ kf ^ 2 * d ^ 2 * (√(ms4 dA a) * √(ms4 dB b)) := by
  have hK : 0 ≤ kf ^ 2 * (d : ℝ) ^ 2 := by positivity
  have h := le_sqrt_of_amgm (mul_nonneg hK (ms4_nonneg dA a)) (mul_nonneg hK (ms4_nonneg dB b)) fun t ht =>
    (contract_ms_amgm ixA ixB ixO kf a b ht).trans_eq (by ring)
  rwa [show kf ^ 2 * d ^ 2 * ms4 dA a * (kf ^ 2 * d ^ 2 * ms4 dB b) =
      (kf ^ 2 * d ^ 2) ^ 2 * (ms4 dA a * ms4 dB b) by ring, Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq hK,
    Real.sqrt_mul (ms4_nonneg _ _)] at h

end analysis

section kinds

variable {Ω : Type*} [MeasurableSpace Ω] {A : Finset String} {r : String → ℝ} {asm : String → Prop}
  {S : String → ℝ → MeasurableSpace Ω}

/-- With no entry fourth moment missing, both inputs have one. -/
theorem needsM4e_two {k : String} {ca cb : Cert} (h : needsM4e k [ca, cb] = none) :
    ∃ Ma Mb, ca.m4e = some Ma ∧ cb.m4e = some Mb := by
  unfold needsM4e at h
  split_ifs at h with hall
  simp only [List.all_cons, List.all_nil, Bool.and_true, Bool.and_eq_true] at hall
  exact ⟨_, _, (Option.isSome_iff_exists.mp hall.1).choose_spec, (Option.isSome_iff_exists.mp hall.2).choose_spec⟩

/-- **A product of two inputs within their certificates.** Inputs `va, vb` within `ca, cb` with effective entry
    fourth moments `M_a, M_b`, and an output, a measurable function of them, whose mean square is at most
    `K N √ms4(a) √ms4(b)`, `K N ≤ kc N^(2s)` beyond `N0`: the output holds `(e; hi = kc √(M_a M_b), N0)` for
    `val e = val a + val b + s`, no law fact, the node's sources. -/
theorem product_concF (n : Node Ω) {μ : Measure Ω} {da db od : ℝ → ℕ} {va vb out : ℝ → Ω → ℕ → ℝ}
    {ca cb : Cert}
    {Ma Mb kc s N0 hi : ℝ} {K : ℝ → ℝ} {e : Exp} {st : List String}
    (hca : ConcF A r asm S μ da va ca) (hcb : ConcF A r asm S μ db vb cb) (hMa : ca.m4e = some Ma)
    (hMb : cb.m4e = some Mb)
        (hst : (∀ s ∈ st, asm s) → (∀ s ∈ ca.stated, asm s) ∧ ∀ s ∈ cb.stated, asm s)
    (hout : OutMeas [(da, va), (db, vb)] od out) (hK0 : ∀ N, 0 ≤ K N)
    (hpt : ∀ N : ℝ, 1 ≤ N → ∀ ω,
      ms (od N) (out N ω) ≤ K N * (√(ms4 (da N) (va N ω)) * √(ms4 (db N) (vb N ω))))
    (hK : ∀ N : ℝ, 1 ≤ N → N0 ≤ N → K N ≤ kc * N ^ (2 * s))
    (hval : val A r e = val A r ca.exp + val A r cb.exp + s) (ha0 : ca.N0 ≤ N0) (hb0 : cb.N0 ≤ N0)
    (hhi : hi = kc * √(Ma * Mb)) :
    ConcF A r asm S μ od out (Cert.of e (hi, none, N0) st {} (n.deps [ca, cb])) := by
  have hF : (∀ s ∈ st, asm s) → DepsHold S od out (n.deps [ca, cb]) ∧ VecMeas (fun _ => ‹_›) od out :=
      fun h =>
    n.facts_of_outMeas hout (.cons ⟨((hca.2 (hst h).1).2.1), (hca.2 (hst h).1).2.2⟩
      (.cons ⟨(hcb.2 (hst h).2).2.1, (hcb.2 (hst h).2).2.2⟩ .nil))
  refine ⟨fun h => ?_, fun h => ⟨lawHolds_unknown _ _ _ _ _, (hF h).1, (hF h).2⟩⟩
  obtain ⟨h1, h2⟩ := hst h
  obtain ⟨ia, hca1⟩ := hca.1 h1
  obtain ⟨ib, hcb1⟩ := hcb.1 h2
  obtain ⟨la, -, -⟩ := hca.2 h1
  obtain ⟨lb, -, -⟩ := hcb.2 h2
  have E4a := (m4e_sound ia hca1 la).1 Ma hMa
  have E4b := (m4e_sound ib hcb1 lb).1 Mb hMb
  have key : ∀ N : ℝ, 1 ≤ N → N0 ≤ N → Integrable (fun ω => ms (od N) (out N ω)) μ ∧
      ∫ ω, ms (od N) (out N ω)
          ∂μ ≤ K N * √((∫ ω, ms4 (da N) (va N ω) ∂μ) * ∫ ω, ms4 (db N) (vb N ω) ∂μ) :=
      fun N hN hN0 => by
    obtain ⟨hi, hle⟩ := integral_sqrt_mul_le (fun ω => ms4_nonneg _ _) (fun ω => ms4_nonneg _ _)
      (E4a N hN (ha0.trans hN0)).1 (E4b N hN (hb0.trans hN0)).1
    have hZ : Integrable (fun ω => ms (od N) (out N ω)) μ := (hi.const_mul (K N)).mono'
      (measurable_ms ((hF h).2 N hN)).aestronglyMeasurable (ae_of_all _ fun ω => by
        rw [Real.norm_of_nonneg (ms_nonneg _ _)]
        exact hpt N hN ω)
    refine ⟨hZ, (integral_mono hZ (hi.const_mul _) (hpt N hN)).trans ?_⟩
    rw [integral_const_mul, Real.sqrt_mul (integral_nonneg fun _ => ms4_nonneg _ _)]
    exact mul_le_mul_of_nonneg_left hle (hK0 N)
  refine ⟨fun N hN hN0 => (key N hN hN0).1, fun l hl => by simp [Cert.of] at hl, fun N hN hN0 => ⟨?_, fun l hl => by
    simp [Cert.of] at hl⟩⟩
  obtain ⟨-, Ea⟩ := E4a N hN (ha0.trans hN0)
  obtain ⟨-, Eb⟩ := E4b N hN (hb0.trans hN0)
  have hNp : 0 < N := by linarith
  have hMa0 : 0 ≤ Ma := m4_nonneg (m4e_sound ia hca1 la) hMa
  have hMb0 : 0 ≤ Mb := m4_nonneg (m4e_sound ib hcb1 lb) hMb
  have hkc : 0 ≤ kc * N ^ (2 * s) := (hK0 N).trans (hK N hN hN0)
  set pa := N ^ (2 * val A r ca.exp)
  set pb := N ^ (2 * val A r cb.exp)
  have h4 : ∀ v : ℝ, N ^ (4 * v) = (N ^ (2 * v)) ^ 2 := fun v => by
    rw [← Real.rpow_natCast, ← Real.rpow_mul hNp.le]
    ring_nf
  show ems μ od out N ≤ hi * N ^ (2 * val A r e)
  calc ems μ od out N ≤ K N * √((∫ ω, ms4 (da N) (va N ω) ∂μ) * ∫ ω, ms4 (db N) (vb N ω) ∂μ) :=
      (key N hN hN0).2
    _ ≤ kc * N ^ (2 * s) * √(Ma * pa ^ 2 * (Mb * pb ^ 2)) := by
        rw [← h4, ← h4]
        exact mul_le_mul (hK N hN hN0) (Real.sqrt_le_sqrt (mul_le_mul Ea Eb (integral_nonneg fun _ => ms4_nonneg _ _)
          (by positivity))) (Real.sqrt_nonneg _) hkc
    _ = hi * N ^ (2 * val A r e) := by
        rw [show Ma * pa ^ 2 * (Mb * pb ^ 2) = Ma * Mb * (pa * pb) ^ 2 by ring,
          Real.sqrt_mul (mul_nonneg hMa0 hMb0), Real.sqrt_sq (by positivity), hhi, hval, mul_add, mul_add,
          Real.rpow_add hNp, Real.rpow_add hNp]
        ring

/-- **`mul` is sound at init** (`Pre.mulFourth`): the executed product of two inputs of one size, any joint law,
    holds the engine's exponent a + b (claims.MUL_FORWARD) from above with hi = `√(M_a M_b)` (the inputs' effective
    entry fourth moments, `ms_mul_le`, `product_concF`) beyond the inputs' thresholds; no law fact, the union of
    the sources. -/
theorem mul_kindSound : KindSound "mul" (Pre.mulFourth (Ω := Ω)) := by
  intro A r hr asm S n μ ins od hk ⟨va, vb, hdims, hvals, hng, hex, hκ, hlaw, hmiss⟩ cs c hcs hm hc
  obtain ⟨ca, cb, e, rfl, hca, hcb, hrule, -, rfl⟩ := certify_two hdims hvals hcs hc
  obtain ⟨Ma, Mb, hMa, hMb⟩ := needsM4e_two (hmiss ▸ hm)
  have hexec : (fun N ω => n.exec N ω (ins.vals.map (· N ω))) = fun N ω j => va N ω j * vb N ω j := by
    funext N ω j
    simp [hex, hvals, mulExec, Ops.mulElem]
  rw [hexec, hκ, hlaw]
  refine product_concF n hca hcb hMa hMb stated_two
    (fun N m h => measurable_pi_iff.mpr fun j => ((measurable_pi_apply j).comp (h (od, va) (by simp))).mul
      ((measurable_pi_apply j).comp (h (od, vb) (by simp)))) (fun _ => zero_le_one)
    (fun N _ ω => by simpa using ms_mul_le (od N) (va N ω) (vb N ω)) (K := fun _ => 1) (kc := 1) (s := 0)
    (fun N _ _ => by simp) ?_ (le_max_left _ _) (le_max_right _ _) (by simp [m4Prod, hMa, hMb])
  rw [mul_rule_val hk hng hrule, add_zero]

/-- **`contract` on its coherent branch is sound at init** (`Pre.contractCoherent C`): the executed scores of two
    inputs, any joint law, hold the exponent a + b + over + factor (claims.CONTRACT_SELF_DIAGONAL) from above with
    hi = `kHi Cd² √(M_a M_b)`; no law fact, the union of the sources. No lower constant: `contract_self_lower` bounds
    one diagonal score, not the mean square over all. -/
theorem contract_kindSound (C : ContractConsts) : KindSound "contract" (Pre.contractCoherent C (Ω := Ω)) := by
  intro A r hr asm S n μ ins od hk ⟨G, Tq, Tk, d, dA, dB, ixA, ixB, ixO, kf, va, vb, o, k, hdims, hvals, hng, hb,
    ho, hf, hex, hκ, hlaw, hmiss, hC⟩ cs c hcs hm hc
  obtain ⟨ca, cb, e, rfl, hca, hcb, hrule, -, rfl⟩ := certify_two hdims hvals hcs hc
  obtain ⟨Ma, Mb, hMa, hMb⟩ := needsM4e_two (hmiss ▸ hm)
  have hexec : (fun N ω => n.exec N ω (ins.vals.map (· N ω))) =
      fun N ω => contractExec G Tq Tk d dA dB od ixA ixB ixO kf N ω [va N ω, vb N ω] := by
    funext N ω
    simp [hex, hvals]
  rw [hexec, hκ, hlaw]
  refine product_concF n hca hcb hMa hMb stated_two (fun N m h => measurable_pi_iff.mpr fun j => ?_)
    (fun N => by positivity) (fun N _ ω => contract_ms_le (ixA N) (ixB N) (ixO N) (kf N) _ _)
    (K := fun N => kf N ^ 2 * d N ^ 2) (kc := C.kHi * C.Cd ^ 2) (s := val A r o + val A r k) (fun N hN hN0 => ?_)
    ?_ (le_max_of_le_left (le_max_left _ _)) (le_max_of_le_left (le_max_right _ _)) (by simp [m4Prod, hMa, hMb])
  · have hA := fun x => (measurable_pi_apply (ixA N x)).comp (h (dA, va) (by simp))
    have hB := fun x => (measurable_pi_apply (ixB N x)).comp (h (dB, vb) (by simp))
    simp only [contractExec, contractScores, j.2, ↓reduceDIte, Ops.contract, Ops.dot_eq, List.getD_cons_zero,
      List.getD_cons_succ]
    exact (Finset.measurable_sum _ fun c _ => (hA _).mul (hB _)).mul_const _
  · obtain ⟨hd, hkf⟩ := hC N hN (le_of_max_le_right hN0)
    have hNp : 0 < N := by linarith
    have hd2 : (d N : ℝ) ^ 2 ≤ C.Cd ^ 2 * N ^ (2 * val A r o) := by
      rw [show 2 * val A r o = val A r o * 2 by ring, Real.rpow_mul hNp.le, Real.rpow_two, ← mul_pow]
      exact pow_le_pow_left₀ (Nat.cast_nonneg _) hd 2
    rw [mul_add, Real.rpow_add hNp]
    calc kf N ^ 2 * d N ^ 2 ≤ C.kHi * N ^ (2 * val A r k) * (C.Cd ^ 2 * N ^ (2 * val A r o)) :=
          mul_le_mul hkf hd2 (by positivity) ((sq_nonneg _).trans hkf)
      _ = _ := by ring
  · rw [contract_rule_val hk hng hb ho hf hrule]
    ring

end kinds

end TensorEngine.AbsInt
