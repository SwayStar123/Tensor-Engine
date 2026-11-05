/- Local soundness at init of the products of two inputs under `Pre/Product.lean`: the entrywise product (`mul`,
   claims.MUL_FORWARD, exponent a + b) and the score contraction on the rule's coherent branch (`contract`,
   claims.CONTRACT_SELF_DIAGONAL, exponent a + b + over + factor), any joint law. Per draw the output's mean square is
   at most `K (t ms4(a) + ms4(b)/t)/2` for every `t > 0` (`a² b² ≤ (t a⁴ + b⁴/t)/2` entrywise; for a contraction
   Cauchy–Schwarz per score `S_qk² ≤ kf² ‖a_q‖² ‖b_k‖²` and `‖a_q‖⁴ ≤ d Σ_c a_qc⁴`, `K = kf² d²`), so in expectation
   `E ms ≤ K √(E ms4(a) E ms4(b))`, from above by the inputs' effective entry fourth moments `√(M_a M_b)`. Without
   them the transfer is UNKNOWN (`Pre.needsM4e`): `a = b = X`, `X` a scaled Student-t(3) entry (`E X² = 1`,
   `E X⁴ = ∞`), holds the certificate `(0; hi 1)` while `X²` has no mean square. -/
import TensorEngine.AbsInt.Kinds.AddMore
import TensorEngine.AbsInt.Kinds.OrthWitness
import TensorEngine.AbsInt.Pre.Product

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory Pre

section rule

variable {A : Finset String} {r : String → ℝ} {op : OpInfo} {inputs : List ℕ} {p : Option ParamScales} {ctx : Ctx}
  {x y e : Exp}

/-- The rule's output exponent for `mul` (claims.MUL_FORWARD): the inputs' sum. -/
theorem mul_rule_val (hk : op.kind = "mul") (hng : pretrainedShape p = false)
    (h : (forwardNode op inputs p ctx).rule [x, y] = some e) : val A r e = val A r x + val A r y := by
  obtain ⟨ts, eff, hrun, -, hm⟩ := forwardNode_ok h
  rw [forward_of_noGrown hng] at hrun
  simp [forwardPrim, hk, nth, need, Claim.exponent, Claim.termValue, Claims.MUL_FORWARD] at hrun
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj hrun)
  simp [maxList] at hm
  subst hm
  simp

/-- The rule's output exponent for `contract` on its coherent branch (same inputs or init-coherent:
    claims.CONTRACT_SELF_DIAGONAL): the inputs' sum, the contracted size and the factor. -/
theorem contract_rule_val (hk : op.kind = "contract") (hng : pretrainedShape p = false)
    (hb : op.sameInputs = true ∨ initCoherent op ctx.assumptions = true) {o k : Exp} (ho : op.over = some o)
    (hf : ctx.factor = some k) (h : (forwardNode op inputs p ctx).rule [x, y] = some e) :
    val A r e = val A r x + val A r y + val A r o + val A r k := by
  obtain ⟨ts, eff, hrun, -, hm⟩ := forwardNode_ok h
  rw [forward_of_noGrown hng] at hrun
  cases hs : op.sameInputs <;> cases hi : initCoherent op ctx.assumptions <;>
    simp_all [forwardPrim, nth, need, Claim.exponent, Claim.termValue, Claims.CONTRACT_SELF_DIAGONAL]
  all_goals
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
    · obtain ⟨a, ha, rfl⟩ : ∃ a, 0 < a ∧ P = a ^ 2 := ⟨√P, Real.sqrt_pos.mpr hP, (Real.sq_sqrt hP.le).symm⟩
      obtain ⟨b, hb, rfl⟩ : ∃ b, 0 < b ∧ Q = b ^ 2 := ⟨√Q, Real.sqrt_pos.mpr hQ, (Real.sq_sqrt hQ.le).symm⟩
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

/-- **Cauchy–Schwarz over the draw, as AM–GM.** A nonnegative `Z ≤ K (t X + Y/t)/2` for every `t > 0`, `X, Y ≥ 0`
    integrable of expectations at most `P`, `Q`: `Z` is integrable with `E Z ≤ K √(P Q)`. -/
theorem integral_le_sqrt_of_amgm {Z X Y : Ω → ℝ} {K P Q : ℝ} (hK : 0 ≤ K) (hZ : AEStronglyMeasurable Z μ)
    (hZ0 : ∀ ω, 0 ≤ Z ω) (hX0 : ∀ ω, 0 ≤ X ω) (hY0 : ∀ ω, 0 ≤ Y ω) (hX : Integrable X μ) (hY : Integrable Y μ)
    (hP : ∫ ω, X ω ∂μ ≤ P) (hQ : ∫ ω, Y ω ∂μ ≤ Q) (h : ∀ t, 0 < t → ∀ ω, Z ω ≤ K * (t * X ω + Y ω / t) / 2) :
    Integrable Z μ ∧ ∫ ω, Z ω ∂μ ≤ K * √(P * Q) := by
  have hI : ∀ t, Integrable (fun ω => K * (t * X ω + Y ω / t) / 2) μ := fun t =>
    (((hX.const_mul t).add (hY.div_const t)).const_mul K).div_const 2
  have hZi : Integrable Z μ := (hI 1).mono' hZ (ae_of_all _ fun ω => by
    rw [Real.norm_of_nonneg (hZ0 ω)]
    exact h 1 one_pos ω)
  refine ⟨hZi, ?_⟩
  have hP0 : 0 ≤ P := (integral_nonneg hX0).trans hP
  have hQ0 : 0 ≤ Q := (integral_nonneg hY0).trans hQ
  have hle := le_sqrt_of_amgm (z := ∫ ω, Z ω ∂μ) (mul_nonneg hK hP0) (mul_nonneg hK hQ0) fun t ht => by
    refine (integral_mono hZi (hI t) (h t ht)).trans ?_
    rw [integral_div, integral_const_mul, integral_add (hX.const_mul t) (hY.div_const t), integral_const_mul,
      integral_div]
    have := mul_le_mul_of_nonneg_left hP ht.le
    have := div_le_div_of_nonneg_right hQ ht.le
    have hK' : K * (t * ∫ ω, X ω ∂μ + (∫ ω, Y ω ∂μ) / t) ≤ K * (t * P + Q / t) := by gcongr
    linarith [show K * (t * P + Q / t) = t * (K * P) + K * Q / t by ring]
  rwa [show K * P * (K * Q) = K ^ 2 * (P * Q) by ring, Real.sqrt_mul (sq_nonneg K), Real.sqrt_sq hK] at hle

omit [MeasurableSpace Ω] in
/-- Entrywise AM–GM: `ms(a ⊙ b) ≤ (t ms4(a) + ms4(b)/t)/2` for `t > 0`. -/
theorem ms_mul_amgm (d : ℕ) (a b : ℕ → ℝ) {t : ℝ} (ht : 0 < t) :
    ms d (fun j => a j * b j) ≤ (t * ms4 d a + ms4 d b / t) / 2 := by
  calc ms d (fun j => a j * b j)
      ≤ (∑ j ∈ Finset.range d, (t * a j ^ 4 + b j ^ 4 / t) / 2) / d := by
        refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun j _ => ?_) (Nat.cast_nonneg _)
        have := two_mul_le_amgm ht (a j ^ 2) (b j ^ 2)
        rw [← pow_mul, ← pow_mul] at this
        rw [mul_pow]
        linarith
    _ = _ := by
        rw [← Finset.sum_div, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_div, ms4, ms4]
        ring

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
    (ixB : Fin G × Fin Tk × Fin d ≃ Fin dB) (ixO : Fin G × Fin Tq × Fin Tk ≃ Fin od) (kf : ℝ) (a b : ℕ → ℝ)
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
    fourth moments `M_a, M_b`, integrable `ms4` at every `N ≥ 1`, and an output, a measurable function of them, whose
    mean square is at most `K N (t ms4(a) + ms4(b)/t)/2` for every `t > 0`, `K N ≤ kc N^(2s)` beyond `N0`: the output
    holds `(e; hi = kc √(M_a M_b), N0)` for `val e = val a + val b + s`, no law fact, the node's sources. -/
theorem product_concF (n : Node Ω) {μ : Measure Ω} {da db od : ℝ → ℕ} {va vb out : ℝ → Ω → ℕ → ℝ} {ca cb : Cert}
    {Ma Mb kc s N0 hi : ℝ} {K : ℝ → ℝ} {e : Exp} {st : List String}
    (hca : ConcF A r asm S μ da va ca) (hcb : ConcF A r asm S μ db vb cb) (hMa : ca.m4e = some Ma)
    (hMb : cb.m4e = some Mb) (hst : (∀ s ∈ st, asm s) → (∀ s ∈ ca.stated, asm s) ∧ ∀ s ∈ cb.stated, asm s)
    (hint : ∀ N : ℝ, 1 ≤ N →
      Integrable (fun ω => ms4 (da N) (va N ω)) μ ∧ Integrable (fun ω => ms4 (db N) (vb N ω)) μ)
    (hout : OutMeas [(da, va), (db, vb)] od out) (hK0 : ∀ N, 0 ≤ K N)
    (hpt : ∀ N : ℝ, 1 ≤ N → ∀ t, 0 < t → ∀ ω,
      ms (od N) (out N ω) ≤ K N * (t * ms4 (da N) (va N ω) + ms4 (db N) (vb N ω) / t) / 2)
    (hK : ∀ N : ℝ, 1 ≤ N → N0 ≤ N → K N ≤ kc * N ^ (2 * s))
    (hval : val A r e = val A r ca.exp + val A r cb.exp + s) (ha0 : ca.N0 ≤ N0) (hb0 : cb.N0 ≤ N0)
    (hhi : hi = kc * √(Ma * Mb)) :
    ConcF A r asm S μ od out (Cert.of e (hi, none, N0) st {} (n.deps [ca, cb])) := by
  have hF : (∀ s ∈ st, asm s) → DepsHold S od out (n.deps [ca, cb]) ∧ VecMeas (fun _ => ‹_›) od out := fun h =>
    n.facts_of_outMeas hout (.cons ⟨((hca.2 (hst h).1).2.1), (hca.2 (hst h).1).2.2⟩
      (.cons ⟨(hcb.2 (hst h).2).2.1, (hcb.2 (hst h).2).2.2⟩ .nil))
  refine ⟨fun h => ?_, fun h => ⟨lawHolds_unknown _ _ _ _ _, (hF h).1, (hF h).2⟩⟩
  obtain ⟨h1, h2⟩ := hst h
  have key := fun N (hN : 1 ≤ N) => integral_le_sqrt_of_amgm (hK0 N)
    (measurable_ms ((hF h).2 N hN)).aestronglyMeasurable (fun ω => ms_nonneg _ _) (fun ω => ms4_nonneg _ _)
    (fun ω => ms4_nonneg _ _) (hint N hN).1 (hint N hN).2 le_rfl le_rfl (hpt N hN)
  refine ⟨fun N hN => (key N hN).1, fun l hl => by simp [Cert.of] at hl, fun N hN hN0 => ⟨?_, fun l hl => by
    simp [Cert.of] at hl⟩⟩
  obtain ⟨ia, hca1⟩ := hca.1 h1
  obtain ⟨ib, hcb1⟩ := hcb.1 h2
  obtain ⟨la, -, -⟩ := hca.2 h1
  obtain ⟨lb, -, -⟩ := hcb.2 h2
  obtain ⟨-, Ea⟩ := (m4e_sound ia hca1 la).1 Ma hMa N hN (ha0.trans hN0)
  obtain ⟨-, Eb⟩ := (m4e_sound ib hcb1 lb).1 Mb hMb N hN (hb0.trans hN0)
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
  calc ems μ od out N ≤ K N * √((∫ ω, ms4 (da N) (va N ω) ∂μ) * ∫ ω, ms4 (db N) (vb N ω) ∂μ) := (key N hN).2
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
    entry fourth moments, `ms_mul_amgm`, `product_concF`) beyond the inputs' thresholds; no law fact, the union of
    the sources. -/
theorem mul_kindSound : KindSound "mul" (Pre.mulFourth (Ω := Ω)) := by
  intro A r hr asm S n μ ins od hk ⟨va, vb, hdims, hvals, hng, hex, hκ, hlaw, hmiss, hint⟩ cs c hcs hm hc
  obtain ⟨ca, cb, e, rfl, hca, hcb, hrule, -, rfl⟩ := certify_two hdims hvals hcs hc
  obtain ⟨Ma, Mb, hMa, hMb⟩ := needsM4e_two (hmiss ▸ hm)
  have hexec : (fun N ω => n.exec N ω (ins.vals.map (· N ω))) = fun N ω j => va N ω j * vb N ω j := by
    funext N ω j
    simp [hex, hvals, mulExec, Ops.mulElem]
  rw [hexec, hκ, hlaw]
  refine product_concF n hca hcb hMa hMb stated_two hint
    (fun N m h => measurable_pi_iff.mpr fun j => ((measurable_pi_apply j).comp (h (od, va) (by simp))).mul
      ((measurable_pi_apply j).comp (h (od, vb) (by simp)))) (fun _ => zero_le_one)
    (fun N _ t ht ω => by simpa using ms_mul_amgm (od N) (va N ω) (vb N ω) ht) (K := fun _ => 1) (kc := 1) (s := 0)
    (fun N _ _ => by simp) ?_ (le_max_left _ _) (le_max_right _ _) (by simp [m4Prod, hMa, hMb])
  rw [mul_rule_val hk hng hrule, add_zero]

/-- **`contract` on its coherent branch is sound at init** (`Pre.contractCoherent C`): the executed scores of two
    inputs, any joint law (e.g. both the same tensor), hold the engine's exponent a + b + over + factor
    (claims.CONTRACT_SELF_DIAGONAL) from above with hi = `kHi Cd² √(M_a M_b)` (`contract_ms_amgm`, `product_concF`)
    beyond the inputs' and `C.N0`; no law fact, the union of the sources. The diagonal score's lower bound
    (`contract_self_lower`, `E S_qq² ≥ (kf d s²)²`) is about one score, not the mean square over all, so no lower
    constant is certified. -/
theorem contract_kindSound (C : ContractConsts) : KindSound "contract" (Pre.contractCoherent C (Ω := Ω)) := by
  intro A r hr asm S n μ ins od hk ⟨G, Tq, Tk, d, dA, dB, ixA, ixB, ixO, kf, va, vb, o, k, hdims, hvals, hng, hb,
    ho, hf, hex, hκ, hlaw, hmiss, hint, hC⟩ cs c hcs hm hc
  obtain ⟨ca, cb, e, rfl, hca, hcb, hrule, -, rfl⟩ := certify_two hdims hvals hcs hc
  obtain ⟨Ma, Mb, hMa, hMb⟩ := needsM4e_two (hmiss ▸ hm)
  have hexec : (fun N ω => n.exec N ω (ins.vals.map (· N ω))) =
      fun N ω => contractExec G Tq Tk d dA dB od ixA ixB ixO kf N ω [va N ω, vb N ω] := by
    funext N ω
    simp [hex, hvals]
  rw [hexec, hκ, hlaw]
  refine product_concF n hca hcb hMa hMb stated_two hint (fun N m h => measurable_pi_iff.mpr fun j => ?_)
    (fun N => by positivity) (fun N _ t ht ω => contract_ms_amgm (ixA N) (ixB N) (ixO N) (kf N) _ _ ht)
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

section witness

/-- The deterministic tensor `N` on `⌈N⌉` entries: width¹, exact, entry fourth moment 1, a function of no draw. -/
def widthCert : Cert := ⟨Mlp2.width 1, 1, some 1, 1, [], { m4 := some 1 }, some []⟩

theorem widthCert_conc (asm : String → Prop) (S : String → ℝ → MeasurableSpace WΩ) :
    ConcF wA (fun _ => 1) asm S gaussianEntries wdim (fun N _ _ => N) widthCert := by
  have hd : ∀ N : ℝ, 1 ≤ N → wdim N ≠ 0 := fun N hN => (Nat.ceil_pos.mpr (by linarith)).ne'
  have hv : val wA (fun _ => 1) (Mlp2.width 1) = 1 := by simpa using val_wwidth 1
  refine ⟨fun _ => ⟨fun N hN => ?_, fun l hl => ?_, fun N hN _ => ?_⟩, fun _ => ⟨⟨fun Q hQ N hN _ => ?_, ?_⟩,
    fun _ _ => measurable_const, fun _ _ => measurable_const⟩⟩
  · exact integrable_const _
  · simp only [widthCert, Option.some.injEq] at hl
    simp [← hl]
  · simp [ems, widthCert, ms_const (hd N hN), hv]
  · simp only [widthCert, Option.some.injEq] at hQ
    subst hQ
    have h4 : ms4 (wdim N) (fun _ => N) = N ^ 4 := by
      rw [ms4, Finset.sum_const, Finset.card_range, nsmul_eq_mul]
      field_simp [hd N hN]
    refine ⟨integrable_const _, ?_⟩
    simp only [h4, widthCert, hv, integral_const, probReal_univ, smul_eq_mul, one_mul]
    norm_num
  · intro T hT
    simp [widthCert] at hT

/-- `W_h1`'s output has integrable `ms4` at every `N ≥ 1` (its certificate's `m4` from `N0 = 1`). -/
theorem hidden_ms4 (asm : String → Prop) {N : ℝ} (hN : 1 ≤ N) :
    Integrable (fun ω => ms4 (wdim N) (hidden N ω)) gaussianEntries :=
  (((linOut_conc asm).2 (by simp [linOut])).1.1 12 rfl N hN hN).1

/-- The `mul` witness node: tensor 0 times tensor 1. -/
noncomputable def mulWitness : Node WΩ :=
  { op := ⟨{ kind := "mul" }, [0, 1], none, {}⟩
    exec := mulExec
    κ := fun cs => (m4Prod cs, none, maxN0 cs)
    missingFact := needsM4e "mul" }

/-- **`Pre.mulFourth` is satisfiable with a nonzero exponent**: `W_h1`'s Gaussian output (`linOut`, `m4 = 12`) times
    the width tensor `N` (`widthCert`), no fact missing, certified `(width¹; hi = √12)`. -/
theorem mul_witness (asm : String → Prop) :
    let ins : Inputs WΩ := ⟨[wdim, wdim], [hidden, fun N _ _ => N]⟩
    Pre.mulFourth wA (fun _ => 1) asm witnessSrc mulWitness gaussianEntries ins wdim ∧
      List.Forall₂ (fun t c => ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries t.1 t.2 c)
        (ins.dims.zip ins.vals) [linOut, widthCert] ∧ mulWitness.missingFact [linOut, widthCert] = none ∧
      ∃ c, mulWitness.certify [linOut, widthCert] = some c ∧ val wA (fun _ => 1) c.exp = 1 ∧ c.hi = √12 := by
  intro ins
  refine ⟨⟨_, _, rfl, rfl, rfl, rfl, rfl, rfl, rfl, fun N hN => ⟨hidden_ms4 asm hN, integrable_const _⟩⟩,
    .cons (linOut_conc asm) (.cons (widthCert_conc asm _) .nil), rfl, ?_⟩
  obtain ⟨e, hrule⟩ := Option.isSome_iff_exists.mp
    (show (mulWitness.rule.rule [Exp.one, Mlp2.width 1]).isSome = true by decide +kernel)
  have hf : mulWitness.fresh [linOut, widthCert] = true := by decide
  have hmap : [linOut, widthCert].map (·.exp) = [Exp.one, Mlp2.width 1] := rfl
  refine ⟨_, by rw [Node.certify]; simp only [hf, ↓reduceIte]; rw [hmap, hrule]; rfl, ?_, ?_⟩
  · simpa [Cert.of, val_one, val_wwidth] using mul_rule_val (A := wA) (r := fun _ => 1) rfl rfl hrule
  · simp [Cert.of, mulWitness, m4Prod, Cert.m4e, linOut, widthCert]

/-- The witness layout: one block, one row, `n` coordinates (or keys). -/
def blockLayout (n : ℕ) : Fin 1 × Fin 1 × Fin n ≃ Fin n := (Equiv.uniqueProd _ _).trans (Equiv.uniqueProd _ _)

/-- The witness contraction's constants: `⌈N⌉ ≤ 2 N`, factor 1, from `N = 1`. -/
def contractWConsts : ContractConsts := ⟨2, 1, 1⟩

/-- The `contract` witness node: tensor 0 with itself (same inputs) over its `⌈N⌉` coordinates, factor 1, one
    score. -/
noncomputable def contractWitness : Node WΩ :=
  { op := ⟨{ kind := "contract", over := some (Mlp2.width 1), sameInputs := true }, [0, 0], none,
      { factor := some Exp.one }⟩
    exec := contractExec (fun _ => 1) (fun _ => 1) (fun _ => 1) wdim wdim wdim (fun _ => 1)
      (fun N => blockLayout (wdim N)) (fun N => blockLayout (wdim N)) (fun _ => blockLayout 1) fun _ => 1
    κ := fun cs => (contractWConsts.kHi * contractWConsts.Cd ^ 2 * m4Prod cs, none, max (maxN0 cs) contractWConsts.N0)
    missingFact := needsM4e "contract" }

/-- **`Pre.contractCoherent` is satisfiable with a nonzero exponent**: `W_h1`'s Gaussian output (`linOut`) contracted
    with itself over width coordinates, no fact missing, certified `(width¹; hi = 1 · 2² · √(12 · 12) = 48)`. -/
theorem contract_witness (asm : String → Prop) :
    let ins : Inputs WΩ := ⟨[wdim, wdim], [hidden, hidden]⟩
    Pre.contractCoherent contractWConsts wA (fun _ => 1) asm witnessSrc contractWitness gaussianEntries ins
        (fun _ => 1) ∧
      List.Forall₂ (fun t c => ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries t.1 t.2 c)
        (ins.dims.zip ins.vals) [linOut, linOut] ∧ contractWitness.missingFact [linOut, linOut] = none ∧
      ∃ c, contractWitness.certify [linOut, linOut] = some c ∧ val wA (fun _ => 1) c.exp = 1 ∧ c.hi = 48 := by
  intro ins
  refine ⟨⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, rfl, rfl, rfl, Or.inl rfl, rfl, rfl, rfl, rfl, rfl, rfl,
    fun N hN => ⟨hidden_ms4 asm hN, hidden_ms4 asm hN⟩, fun N hN _ => ⟨?_, by simp [contractWConsts, val_one]⟩⟩,
    .cons (linOut_conc asm) (.cons (linOut_conc asm) .nil), rfl, ?_⟩
  · simp only [contractWConsts, val_wwidth, Rat.cast_one, Real.rpow_one]
    linarith [Nat.ceil_lt_add_one (by linarith : (0 : ℝ) ≤ N)]
  obtain ⟨e, hrule⟩ := Option.isSome_iff_exists.mp
    (show (contractWitness.rule.rule [Exp.one, Exp.one]).isSome = true by decide +kernel)
  have hf : contractWitness.fresh [linOut, linOut] = true := by decide
  have hmap : [linOut, linOut].map (·.exp) = [Exp.one, Exp.one] := rfl
  refine ⟨_, by rw [Node.certify]; simp only [hf, ↓reduceIte]; rw [hmap, hrule]; rfl, ?_, ?_⟩
  · simpa [Cert.of, val_one, val_wwidth] using contract_rule_val (A := wA) (r := fun _ => 1) rfl rfl (Or.inl rfl) rfl
      rfl hrule
  · simp [Cert.of, contractWitness, contractWConsts, m4Prod, Cert.m4e, linOut]
    norm_num

end witness

end TensorEngine.AbsInt
