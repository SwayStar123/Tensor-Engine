/- Local soundness of an RMS or unit-L2 norm at init under `Pre.normEpsDominated`. Per position
   Σ_j out_j² = Σ_j g_j² x_j² / (T + eps) (T = Σ x², or its mean for rms), so ms(out) ≤ gHi N^(2γ) / c (c = D for
   l2, else 1) on every draw. Lower bound, from the input's certificate only: t/(t + eps) ≥ t/(2A) − t²/(4A²)
   (eps ≤ A) at A = c B / E ms(x), B ≥ E ms4(x), gives E ms(out) ≥ gLo N^(2γ) lo² / (4 c M), where the certificate
   puts eps below c E ms(x) (`normLo`). No law fact. -/
import TensorEngine.AbsInt.Kinds.OrthWitness
import TensorEngine.AbsInt.Moments
import TensorEngine.AbsInt.Pre.Norm

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory ProbabilityTheory Pre

variable {Ω : Type*} [MeasurableSpace Ω] {A : Finset String} {r : String → ℝ}

/-- The quadratic minorant of the eps factor: `t/(2A) − t²/(4A²) ≤ t/(t + eps)` for `t ≥ 0`, `0 ≤ eps ≤ A`. -/
theorem eps_factor_lower {t eps a : ℝ} (ht : 0 ≤ t) (he : 0 ≤ eps) (ha : 0 < a) (hea : eps ≤ a) :
    t / (2 * a) - t ^ 2 / (4 * a ^ 2) ≤ t / (t + eps) := by
  rcases eq_or_lt_of_le (add_nonneg ht he) with h0 | hpos
  · obtain rfl : t = 0 := by linarith
    simp
  have key : (2 * a * t - t ^ 2) * (t + eps) ≤ 4 * a ^ 2 * t := by
    rcases le_or_gt t (2 * a) with h2 | h2
    · nlinarith [mul_nonneg (mul_nonneg ht (sub_nonneg.2 h2)) (sub_nonneg.2 hea), mul_nonneg ht (sq_nonneg (t - a / 2)),
        mul_nonneg ht (sq_nonneg a)]
    · nlinarith [mul_nonneg (mul_nonneg ht (sub_nonneg.2 h2.le)) (add_nonneg ht he), mul_nonneg ht (sq_nonneg a)]
  rw [le_div_iff₀ hpos, show (t / (2 * a) - t ^ 2 / (4 * a ^ 2)) * (t + eps)
    = (2 * a * t - t ^ 2) * (t + eps) / (4 * a ^ 2) by field_simp; ring, div_le_iff₀ (by positivity)]
  linarith

/-- The factor between a position's sum of squares and the statistic its norm divides by: `D` (l2) or 1 (rms). -/
noncomputable def normScale (l2 : Bool) (n : ℕ) : ℝ := if l2 then n else 1

theorem normScale_pos (l2 : Bool) {n : ℕ} (hn : 0 < n) : 0 < normScale l2 n := by
  unfold normScale
  split_ifs
  exacts [Nat.cast_pos.mpr hn, one_pos]

/-- A normalised entry's square: `g_j² y_j² / (T + eps)`, `T = c Σ y² / n` the statistic (`normScale`). -/
theorem normOp_sq (l2 : Bool) {n : ℕ} {eps : ℝ} (he : 0 ≤ eps) (g y : Fin n → ℝ) (j : Fin n) :
    normOp l2 eps g y j ^ 2 = g j ^ 2 * y j ^ 2 / (normScale l2 n * (∑ k, y k ^ 2) / n + eps) := by
  have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.pos_iff_ne_zero.mp (Nat.lt_of_le_of_lt (Nat.zero_le _) j.2))
  have hS : 0 ≤ ∑ k, y k ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
  cases l2 with
  | false =>
    simp only [normOp, normScale, Bool.false_eq_true, ↓reduceIte, Ops.rmsnormGain_apply, Ops.meanSquare_eq, one_mul]
    rw [mul_pow, div_pow, Real.sq_sqrt (by positivity)]
    ring
  | true =>
    simp only [normOp, normScale, ↓reduceIte, Ops.l2normGain_apply]
    rw [mul_div_cancel_left₀ _ hn, mul_pow, div_pow, Real.sq_sqrt (by positivity)]
    ring

/-- **One position's norm**, gain entries' squares within `[glo, ghi]`: `Σ out² ≤ ghi n / c`, and
    `glo (n/c) (T/(2A) − T²/(4A²)) ≤ Σ out²` for `0 ≤ eps ≤ A` (`eps_factor_lower`), `T = c Σ y² / n`. -/
theorem norm_position_bounds (l2 : Bool) {n : ℕ} (hn : 0 < n) {eps glo ghi a : ℝ} (he : 0 ≤ eps) (ha : 0 < a)
    (hea : eps ≤ a) (hglo : 0 ≤ glo) {g y : Fin n → ℝ} (hg : ∀ j, glo ≤ g j ^ 2 ∧ g j ^ 2 ≤ ghi) :
    ∑ j, normOp l2 eps g y j ^ 2 ≤ ghi * n / normScale l2 n ∧
      glo * (n / normScale l2 n) * (normScale l2 n * (∑ k, y k ^ 2) / n / (2 * a) -
        (normScale l2 n * (∑ k, y k ^ 2) / n) ^ 2 / (4 * a ^ 2)) ≤ ∑ j, normOp l2 eps g y j ^ 2 := by
  set c := normScale l2 n
  set S := ∑ k, y k ^ 2
  set T := c * S / n
  have hc := normScale_pos l2 hn
  have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have hS : 0 ≤ S := Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hT : 0 ≤ T := by positivity
  have hs : 0 ≤ T + eps := by positivity
  have hghi : 0 ≤ ghi := (sq_nonneg _).trans (hg ⟨0, hn⟩).2
  have hsum : ∑ j, normOp l2 eps g y j ^ 2 = (∑ j, g j ^ 2 * y j ^ 2) / (T + eps) := by
    rw [Finset.sum_div]
    exact Finset.sum_congr rfl fun j _ => normOp_sq l2 he g y j
  have hG : glo * S ≤ ∑ j, g j ^ 2 * y j ^ 2 ∧ ∑ j, g j ^ 2 * y j ^ 2 ≤ ghi * S := by
    simp only [S, Finset.mul_sum]
    exact ⟨Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_right (hg j).1 (sq_nonneg _),
      Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_right (hg j).2 (sq_nonneg _)⟩
  have hc0 := hc.ne'
  have hn0 := hn'.ne'
  have hSc : S * c = n * T := by
    simp only [T]
    field_simp
  have hST : S = n / c * T := by rw [div_mul_eq_mul_div, eq_div_iff hc0, hSc]
  rw [hsum]
  refine ⟨(div_le_div_of_nonneg_right hG.2 hs).trans ?_, ?_⟩
  · rcases eq_or_lt_of_le hs with h0 | hpos
    · rw [← h0, div_zero]
      positivity
    rw [div_le_div_iff₀ hpos hc, mul_assoc, hSc]
    nlinarith [mul_nonneg (mul_nonneg hghi hn'.le) he]
  · refine le_trans ?_ (div_le_div_of_nonneg_right hG.1 hs)
    rw [hST, mul_div_assoc, mul_div_assoc, mul_assoc glo]
    exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (eps_factor_lower hT he ha hea)
      (div_nonneg hn'.le hc.le)) hglo

omit [MeasurableSpace Ω] in
/-- **The norm over positions**, the gain's squared entries within `[glo, ghi]`, the output nonempty:
    `ms(out) ≤ ghi / c` and `glo (ms(x)/(2A) − c ms4(x)/(4A²)) ≤ ms(out)` for `0 ≤ eps ≤ A`, `c = normScale l2 D`
    (`norm_position_bounds` per position, and `(Σ_j x_qj²)² ≤ D Σ_j x_qj⁴`). -/
theorem norm_ms_bounds (l2 : Bool) {P D d : ℝ → ℕ} {ix : ∀ N, Fin (P N) × Fin (D N) ≃ Fin (d N)} {eps : ℝ}
    {g : ℝ → ℕ → ℝ} {N : ℝ} {ω : Ω} (x : ℕ → ℝ) (hd : 0 < d N) {glo ghi a : ℝ} (he : 0 ≤ eps) (ha : 0 < a)
    (hea : eps ≤ a) (hglo : 0 ≤ glo) (hg : ∀ j < D N, glo ≤ g N j ^ 2 ∧ g N j ^ 2 ≤ ghi) :
    ms (d N) (normExec l2 ix eps g N ω [x]) ≤ ghi / normScale l2 (D N) ∧
      glo * (ms (d N) x / (2 * a) - normScale l2 (D N) * ms4 (d N) x / (4 * a ^ 2)) ≤
        ms (d N) (normExec l2 ix eps g N ω [x]) := by
  have hPD : (P N : ℝ) * D N = d N := by exact_mod_cast (by simpa using Fintype.card_congr (ix N))
  have hd' : (0 : ℝ) < d N := Nat.cast_pos.mpr hd
  have hD : 0 < D N := Nat.pos_of_ne_zero fun h => by rw [h, Nat.cast_zero, mul_zero] at hPD; linarith
  have hD' : (0 : ℝ) < D N := Nat.cast_pos.mpr hD
  have hP : (P N : ℝ) ≠ 0 := fun h => by rw [h, zero_mul] at hPD; linarith
  have hc := normScale_pos l2 hD
  set c := normScale l2 (D N)
  set y : Fin (P N) → Fin (D N) → ℝ := fun q j => x (ix N (q, j))
  have hout : ∑ i ∈ Finset.range (d N), normExec l2 ix eps g N ω [x] i ^ 2 =
      ∑ q, ∑ j, normOp l2 eps (fun j => g N j) (y q) j ^ 2 := by
    rw [Finset.sum_range, ← Equiv.sum_comp (ix N), Fintype.sum_prod_type]
    simp [normExec, y]
  have hx : ∀ k, ∑ i ∈ Finset.range (d N), x i ^ k = ∑ q, ∑ j, y q j ^ k := fun k => by
    rw [Finset.sum_range, ← sum_member (ix N)]
  have hpos := fun q => norm_position_bounds l2 hD he ha hea hglo (g := fun j => g N j) (y := y q)
    fun j => hg j j.2
  simp only [ms, ms4]
  rw [hout, hx 2, hx 4]
  constructor
  · calc (∑ q, ∑ j, normOp l2 eps (fun j => g N j) (y q) j ^ 2) / d N ≤ (∑ _q : Fin (P N), ghi * D N / c) / d N :=
          div_le_div_of_nonneg_right (Finset.sum_le_sum fun q _ => (hpos q).1) hd'.le
      _ = ghi / c := by
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, ← hPD]
        field_simp
  have hq : ∀ q, glo * ((∑ j, y q j ^ 2) / (2 * a) - c * (∑ j, y q j ^ 4) / (4 * a ^ 2)) ≤
      ∑ j, normOp l2 eps (fun j => g N j) (y q) j ^ 2 := fun q => by
    refine le_trans ?_ (hpos q).2
    set S := ∑ j, y q j ^ 2
    have hcs : S ^ 2 ≤ D N * ∑ j, y q j ^ 4 := by
      have h := sq_sum_le_card_mul_sum_sq (s := Finset.univ) (f := fun j => y q j ^ 2)
      simp only [Finset.card_univ, Fintype.card_fin, ← pow_mul] at h
      exact h
    have e : glo * (D N / c) * (c * S / D N / (2 * a) - (c * S / D N) ^ 2 / (4 * a ^ 2)) =
        glo * (S / (2 * a) - c / D N * S ^ 2 / (4 * a ^ 2)) := by
      field_simp
    rw [e]
    refine mul_le_mul_of_nonneg_left (sub_le_sub_left (div_le_div_of_nonneg_right ?_ (by positivity)) _) hglo
    rw [div_mul_eq_mul_div, div_le_iff₀ hD']
    nlinarith [mul_le_mul_of_nonneg_left hcs hc.le]
  calc glo * ((∑ q, ∑ j, y q j ^ 2) / d N / (2 * a) - c * ((∑ q, ∑ j, y q j ^ 4) / d N) / (4 * a ^ 2))
      = (∑ q, glo * ((∑ j, y q j ^ 2) / (2 * a) - c * (∑ j, y q j ^ 4) / (4 * a ^ 2))) / d N := by
        rw [← Finset.mul_sum, Finset.sum_sub_distrib, ← Finset.sum_div, ← Finset.sum_div, ← Finset.mul_sum]
        ring
    _ ≤ _ := div_le_div_of_nonneg_right (Finset.sum_le_sum fun q _ => hq q) hd'.le

/-- The rule's output exponent for an RMS or unit-L2 norm: its gain's γ (claims.RMS_NORM_OUTPUT), minus size/2 for
    l2 (claims.L2_NORM_OUTPUT). -/
theorem norm_rule_val {op : OpInfo} (hk : op.kind = "norm") {l2 : Bool}
    (hl : op.normKind = if l2 then "l2" else "rms") {o : Exp} (ho : op.over = some o) {js : List ℕ}
    {p : Option ParamScales} {γ x e : Exp} {ctx : Ctx} (hng : pretrainedShape p = false)
    (hγ : (p = none ∧ γ = Exp.one) ∨ ∃ mu gr, p = some ⟨some γ, mu, gr⟩)
    (h : (forwardNode op js p ctx).rule [x] = some e) :
    val A r e = val A r γ - if l2 then val A r o / 2 else 0 := by
  obtain ⟨ts, eff, hrun, -, hm⟩ := forwardNode_ok h
  rw [forward_of_noGrown hng] at hrun
  have hrs : Gen.forwardRules op.kind = some Gen.norm := by rw [hk]; rfl
  rcases hγ with ⟨rfl, rfl⟩ | ⟨mu, gr, rfl⟩ <;> cases l2 <;>
    simp [forwardPrim_gen hrs, RuleSet.runForward, Gen.normOutput, Gen.normGain, Gen.normL2Shift,
      Gen.normL2Length, hl, ho, nth, need, Claim.exponent, Claim.termValue, Claims.RMS_NORM_OUTPUT,
      Claims.L2_NORM_OUTPUT, StateT.run] at hrun <;> norm_num at hrun <;>
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj hrun) <;>
    simp only [maxList, List.foldl_nil, Option.some.injEq] at hm <;> subst hm <;> simp <;> ring

omit [MeasurableSpace Ω] in
/-- The norm's output is measurable where its input is (any σ-algebra). -/
theorem measurable_normExec {mΩ : MeasurableSpace Ω} (l2 : Bool) {P D d : ℝ → ℕ}
    {ix : ∀ N, Fin (P N) × Fin (D N) ≃ Fin (d N)} {eps : ℝ} {g : ℝ → ℕ → ℝ} {x : ℝ → Ω → ℕ → ℝ} {N : ℝ}
    (hx : Measurable[mΩ] fun ω (l : Fin (d N)) => x N ω l) :
    Measurable[mΩ] fun ω (i : Fin (d N)) => normExec l2 ix eps g N ω [x N ω] i := by
  refine measurable_pi_iff.mpr fun i => ?_
  have hc : ∀ j, Measurable[mΩ] fun ω => x N ω (ix N (((ix N).symm i).1, j)) := fun j =>
    (measurable_pi_apply (ix N (((ix N).symm i).1, j))).comp hx
  have hS : Measurable[mΩ] fun ω => ∑ j, x N ω (ix N (((ix N).symm i).1, j)) ^ 2 :=
    Finset.measurable_sum _ fun j _ => (hc j).pow_const 2
  simp only [normExec, i.2, dite_true, List.headD_cons, normOp]
  cases l2
  · simp only [Bool.false_eq_true, ↓reduceIte, Ops.rmsnormGain_apply, Ops.meanSquare_eq]
    exact ((hc _).div (Real.continuous_sqrt.measurable.comp ((hS.div_const _).add_const _))).mul_const _
  · simp only [↓reduceIte, Ops.l2normGain_apply]
    exact ((hc _).div (Real.continuous_sqrt.measurable.comp (hS.add_const _))).mul_const _

/-- **The expected lower bound from moments**: if `Y ≥ glo (X/(2A) − c X4/(4A²))` pointwise for every
    `A ≥ eps` (`A > 0`), with `E X4 ≤ B`, `(E X)² ≤ B`, `0 < E X` and `eps ≤ c E X`, then
    `glo (E X)² / (4 c B) ≤ E Y` (at `A = c B / E X`). -/
theorem moment_lower {μ : Measure Ω} [IsProbabilityMeasure μ] {X X4 Y : Ω → ℝ} {glo cc eps B : ℝ}
    (hX : Integrable X μ) (hX4 : Integrable X4 μ) (hY : Integrable Y μ) (hglo : 0 ≤ glo) (hcc : 0 < cc)
    (hpt : ∀ a, 0 < a → eps ≤ a → ∀ ω, glo * (X ω / (2 * a) - cc * X4 ω / (4 * a ^ 2)) ≤ Y ω)
    (hB4 : ∫ ω, X4 ω ∂μ ≤ B) (hB2 : (∫ ω, X ω ∂μ) ^ 2 ≤ B) (hm : 0 < ∫ ω, X ω ∂μ)
    (heps : eps ≤ cc * ∫ ω, X ω ∂μ) :
    glo * (∫ ω, X ω ∂μ) ^ 2 / (4 * cc * B) ≤ ∫ ω, Y ω ∂μ := by
  set m := ∫ ω, X ω ∂μ
  have hB : 0 < B := (pow_pos hm 2).trans_le hB2
  have ha : 0 < cc * B / m := by positivity
  have hea : eps ≤ cc * B / m := heps.trans (by rw [le_div_iff₀ hm]; nlinarith)
  have hint : ∫ ω, glo * (X ω / (2 * (cc * B / m)) - cc * X4 ω / (4 * (cc * B / m) ^ 2)) ∂μ
      = glo * (m / (2 * (cc * B / m)) - cc * (∫ ω, X4 ω ∂μ) / (4 * (cc * B / m) ^ 2)) := by
    rw [integral_const_mul, integral_sub (hX.div_const _) ((hX4.const_mul _).div_const _), integral_div,
      integral_div, integral_const_mul]
  calc glo * m ^ 2 / (4 * cc * B) = glo * (m / (2 * (cc * B / m)) - cc * B / (4 * (cc * B / m) ^ 2)) := by
        field_simp
        ring
    _ ≤ glo * (m / (2 * (cc * B / m)) - cc * (∫ ω, X4 ω ∂μ) / (4 * (cc * B / m) ^ 2)) := by
        gcongr
    _ = _ := hint.symm
    _ ≤ ∫ ω, Y ω ∂μ := integral_mono (((hX.div_const _).sub ((hX4.const_mul _).div_const _)).const_mul _) hY
        (hpt _ ha hea)

/-- `epsBeyond`'s threshold is sound: beyond it, `eps ≤ k N^t`. -/
theorem epsBeyond_le {eps k t T N : ℝ} (he : 0 ≤ eps) (hk : 0 < k) (hT : epsBeyond eps k t = some T) (hN : 1 ≤ N)
    (hTN : T ≤ N) : eps ≤ k * N ^ t := by
  unfold epsBeyond at hT
  split_ifs at hT with ht h0
  · obtain rfl := Option.some.inj hT
    have hq : 0 ≤ eps / k := div_nonneg he hk.le
    have h : eps / k ≤ N ^ t := calc
      eps / k = ((eps / k) ^ (1 / t)) ^ t := by rw [← Real.rpow_mul hq, one_div_mul_cancel ht.ne', Real.rpow_one]
      _ ≤ N ^ t := Real.rpow_le_rpow (by positivity) hTN ht.le
    rwa [div_le_iff₀ hk, mul_comm] at h
  · rcases h0 with rfl | ⟨rfl, hle⟩
    · exact mul_nonneg hk.le (Real.rpow_nonneg (by linarith) _)
    · simpa using hle

/-- What a lower constant of `normLo` rests on: the input's lower constant and effective m4, and its threshold. -/
theorem normLo_eq_some {C : NormConsts} {l2 : Bool} {eps : ℝ} {o : Exp} {c : Cert} {a T : ℝ}
    (h : normLo C l2 eps o A r c = some (a, T)) : ∃ l M, c.lo = some l ∧ c.m4e = some M ∧
      epsBeyond eps (l * if l2 then C.cD else 1) (2 * val A r c.exp + if l2 then val A r o else 0) = some T ∧
      a = C.gLo * l ^ 2 / (4 * M) / (if l2 then C.CD else 1) := by
  obtain ⟨l, hl, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨M, hM, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨T', hT, h⟩ := Option.map_eq_some_iff.mp h
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj h
  exact ⟨l, M, hl, hM, hT, rfl⟩

/-- **An RMS or unit-L2 norm at init is locally sound** under `Pre.normEpsDominated C l2`: on an input within a
    certificate, the executed norm is within the certificate of the engine's generated forward rule (γ, minus size/2
    for l2) with the constants `normκ C l2 eps o`: upper `gHi` (`gHi / cD`), lower `normLo`; no law fact, its
    sources the input's. -/
theorem norm_kindSound (C : NormConsts) (l2 : Bool) : KindSound "norm" (normEpsDominated (Ω := Ω) C l2) := by
  intro A r _ asm S n μ ins od hk hpre cs c hcs _ hc
  obtain ⟨d, v, γ, o, P, D, ix, eps, g, hd, hv, hod, hng, hγ, hl, ho, hexec, hκ, hlaw, hμ, he, hgLo, hcD, hb⟩ :=
    hpre
  subst hod
  have := hμ
  obtain ⟨cx, e, ⟨hcx, hfx⟩, he', -, rfl⟩ := certify_one hd hv hcs hc
  have hval := norm_rule_val (A := A) (r := r) hk hl ho hng hγ he'
  simp only [hv, hexec, List.map_cons, List.map_nil]
  have hasm0 : (∀ t ∈ (Cert.of e (n.κ [cx]) (n.stated ++ cx.stated).eraseDups (n.law [cx]) (n.deps [cx])).stated,
      asm t) → ∀ t ∈ cx.stated, asm t := fun hasm t ht => hasm t (stated_sub (List.Subset.refl _) t ht)
  refine ⟨fun hasm => ?_, fun hasm => ?_⟩
  swap
  · obtain ⟨-, hxdeps, hxm⟩ := hfx (hasm0 hasm)
    exact ⟨by simp only [Cert.of, hlaw]; exact lawHolds_unknown _ _ _ _ _,
      n.facts_of_outMeas (outMeas_one fun N m hx => measurable_normExec l2 hx)
        (List.Forall₂.cons ⟨hxdeps, hxm⟩ List.Forall₂.nil)⟩
  obtain ⟨hxint, hxhold⟩ := hcx (hasm0 hasm)
  obtain ⟨hxlaw, -, hxm⟩ := hfx (hasm0 hasm)
  have hx4 := m4e_sound hxint hxhold hxlaw
  set ξ := val A r cx.exp with hξ
  set out : ℝ → (Ω → ℕ → ℝ) := fun N ω => normExec l2 ix eps g N ω [v N ω]
  have hmeas : ∀ N : ℝ, 1 ≤ N → Measurable fun ω => ms (od N) (out N ω) := fun N hN =>
    measurable_ms (measurable_normExec l2 (hxm N hN))
  -- integrable at every `N ≥ 1`: bounded by the gain's squares
  have hint : ∀ N : ℝ, 1 ≤ N → Integrable (fun ω => ms (od N) (out N ω)) μ := fun N hN => by
    rcases Nat.eq_zero_or_pos (od N) with h0 | hpos
    · exact (integrable_const 0).congr (Filter.Eventually.of_forall fun ω => by simp [ms, h0])
    set G := ∑ j ∈ Finset.range (D N), g N j ^ 2
    refine Integrable.of_mem_Icc 0 (G / normScale l2 (D N)) (hmeas N hN).aemeasurable
      (Filter.Eventually.of_forall fun ω => ⟨ms_nonneg _ _, ?_⟩)
    exact (norm_ms_bounds (ix := ix) (ω := ω) l2 (v N ω) hpos he (by linarith : (0 : ℝ) < eps + 1)
      (by linarith) le_rfl fun j hj => ⟨sq_nonneg _, Finset.single_le_sum (f := fun j => g N j ^ 2)
        (fun _ _ => sq_nonneg _) (Finset.mem_range.mpr hj)⟩).1
  refine ⟨fun N hN _ => hint N hN, ?_, fun N hN hN0 => ?_⟩
  · -- the lower constant is positive
    simp only [Cert.of, hκ, normκ]
    intro lo hlo
    obtain ⟨⟨a, T⟩, hp, rfl⟩ := Option.map_eq_some_iff.mp hlo
    obtain ⟨l, M, hl0, hM, -, rfl⟩ := normLo_eq_some hp
    dsimp only
    set N := max (max cx.N0 C.N0) 1
    have hN : 1 ≤ N := le_max_right _ _
    have hN' : 0 < N := by linarith
    have hNx : cx.N0 ≤ N := (le_max_left _ _).trans (le_max_left _ _)
    obtain ⟨hpos, -, hDb⟩ := hb N hN ((le_max_right _ _).trans (le_max_left _ _))
    obtain ⟨hi4, hE4⟩ := hx4.1 M hM N hN hNx
    obtain ⟨hi2, hE2⟩ := ms_sq_of_m4 (hxm N hN) hi4 hE4
    have hl := hxhold.1 l hl0
    have hm := (hxhold.2 N hN hNx).2 l hl0
    have hJ := integral_mul_sq_le (a := fun _ => (1 : ℝ)) (b := fun ω => ms (od N) (v N ω)) (fun _ => zero_le_one)
      (fun _ => ms_nonneg _ _) (integrable_const 1) (measurable_ms (hxm N hN)).aestronglyMeasurable
      (by simpa using hi2)
    simp only [one_mul, integral_const, probReal_univ, smul_eq_mul] at hJ
    have hP : 0 < N ^ (2 * ξ) := Real.rpow_pos_of_pos hN' _
    have hM0 : 0 < M * N ^ (4 * ξ) := by
      have : (l * N ^ (2 * ξ)) ^ 2 ≤ M * N ^ (4 * ξ) :=
        (pow_le_pow_left₀ (by positivity) hm 2).trans (hJ.trans hE2)
      exact (by positivity : 0 < (l * N ^ (2 * ξ)) ^ 2).trans_le this
    have hM : 0 < M := pos_of_mul_pos_left hM0 (Real.rpow_pos_of_pos hN' _).le
    cases l2
    · simp only [Bool.false_eq_true, ↓reduceIte, div_one]
      positivity
    · obtain ⟨hcD', hDu⟩ := hDb rfl
      have hCD : 0 < C.CD := by
        have hcD0 := hcD rfl
        have hpo : 0 < N ^ val A r o := Real.rpow_pos_of_pos hN' _
        nlinarith
      simp only [↓reduceIte]
      positivity
  simp only [Cert.of, hκ, normκ] at hN0 ⊢
  have hN0' := (le_max_left _ _).trans hN0
  obtain ⟨hpos, hg, hDb⟩ := hb N hN ((le_max_right _ _).trans hN0')
  have hNx : cx.N0 ≤ N := (le_max_left _ _).trans hN0'
  have hN' : 0 < N := by linarith
  have hD : 0 < D N := Nat.pos_of_ne_zero fun h => by
    have := Fintype.card_congr (ix N)
    simp [h] at this
    omega
  have hcc := normScale_pos l2 hD
  set cc := normScale l2 (D N)
  have hPγ : 0 < N ^ (2 * val A r γ) := Real.rpow_pos_of_pos hN' _
  have hgHi : C.gLo ≤ C.gHi := le_of_mul_le_mul_right ((hg 0 hD).1.trans (hg 0 hD).2) hPγ
  have hbd := fun a (ha : 0 < a) (hea : eps ≤ a) ω => norm_ms_bounds (ix := ix) (ω := ω) l2 (v N ω) hpos he ha hea
    (by positivity : 0 ≤ C.gLo * N ^ (2 * val A r γ)) hg
  have hU : ems μ od out N ≤ C.gHi * N ^ (2 * val A r γ) / cc :=
    (integral_mono (hint N hN) (integrable_const _) fun ω => (hbd (eps + 1) (by linarith) (by linarith) ω).1).trans
      (by simp [cc])
  have hscale : N ^ (2 * val A r e) * (if l2 then N ^ val A r o else 1) = N ^ (2 * val A r γ) := by
    rw [hval]
    split_ifs
    · rw [← Real.rpow_add hN']
      ring_nf
    · simp
  refine ⟨?_, fun lo hlo => ?_⟩
  · cases l2
    · simp only [Bool.false_eq_true, ↓reduceIte, mul_one] at hscale ⊢
      rw [hscale]
      simpa [cc, normScale] using hU
    · simp only [↓reduceIte] at hscale ⊢
      obtain ⟨hDl, -⟩ := hDb rfl
      have hpo : 0 < N ^ val A r o := Real.rpow_pos_of_pos hN' _
      refine hU.trans ?_
      rw [div_le_iff₀ hcc, ← hscale]
      calc C.gHi * (N ^ (2 * val A r e) * N ^ val A r o)
          = C.gHi / C.cD * N ^ (2 * val A r e) * (C.cD * N ^ val A r o) := by
            field_simp [(hcD rfl).ne']
        _ ≤ _ := mul_le_mul_of_nonneg_left hDl (by
            have := hcD rfl
            have : 0 ≤ C.gHi := (hgLo.le).trans hgHi
            positivity)
  obtain ⟨⟨a, T⟩, hp, rfl⟩ := Option.map_eq_some_iff.mp hlo
  obtain ⟨l, M, hl0, hM, hT, rfl⟩ := normLo_eq_some hp
  have hTN : T ≤ N := by simpa [hp] using (le_max_right _ _).trans hN0
  rw [← hξ] at hT
  dsimp only
  obtain ⟨hi4, hE4⟩ := hx4.1 M hM N hN hNx
  obtain ⟨hi2, hE2⟩ := ms_sq_of_m4 (hxm N hN) hi4 hE4
  have hl := hxhold.1 l hl0
  have hm := (hxhold.2 N hN hNx).2 l hl0
  have hJ := integral_mul_sq_le (a := fun _ => (1 : ℝ)) (b := fun ω => ms (od N) (v N ω)) (fun _ => zero_le_one)
    (fun _ => ms_nonneg _ _) (integrable_const 1) (measurable_ms (hxm N hN)).aestronglyMeasurable
    (by simpa using hi2)
  simp only [one_mul, integral_const, probReal_univ, smul_eq_mul] at hJ
  have hP : 0 < N ^ (2 * ξ) := Real.rpow_pos_of_pos hN' _
  have h4 : N ^ (4 * ξ) = (N ^ (2 * ξ)) ^ 2 := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul hN'.le]
    ring_nf
  have hm0 : 0 < ems μ od v N := (by positivity : 0 < l * N ^ (2 * ξ)).trans_le hm
  -- eps below the statistic, from the certificate's threshold
  have hk : 0 < l * if l2 then C.cD else 1 := by
    cases l2
    · simpa using hxhold.1 l hl0
    · simpa using mul_pos (hxhold.1 l hl0) (hcD rfl)
  have hepsx : eps ≤ cc * ems μ od v N := by
    refine (epsBeyond_le he hk hT hN hTN).trans ?_
    cases l2
    · simpa [cc, normScale] using hm
    · obtain ⟨hDl, -⟩ := hDb rfl
      have := hcD rfl
      simp only [↓reduceIte, cc, normScale]
      rw [Real.rpow_add hN']
      calc l * C.cD * (N ^ (2 * ξ) * N ^ val A r o) = (l * N ^ (2 * ξ)) * (C.cD * N ^ val A r o) := by ring
        _ ≤ ems μ od v N * D N := mul_le_mul hm hDl (by positivity) hm0.le
        _ = _ := mul_comm _ _
  have hML := moment_lower (X := fun ω => ms (od N) (v N ω)) (X4 := fun ω => ms4 (od N) (v N ω))
    (Y := fun ω => ms (od N) (out N ω)) (hxint N hN hNx) hi4 (hint N hN) (by positivity) hcc
    (fun a ha hea ω => (hbd a ha hea ω).2) hE4 (hJ.trans hE2) hm0
    (by simpa [ems] using hepsx)
  have hM0 : 0 < M := by
    have : (l * N ^ (2 * ξ)) ^ 2 ≤ M * N ^ (4 * ξ) :=
      (pow_le_pow_left₀ (by positivity) hm 2).trans (hJ.trans hE2)
    rw [h4] at this
    nlinarith [pow_pos hP 2, pow_pos hl 2]
  have hL : C.gLo * N ^ (2 * val A r γ) * l ^ 2 / (4 * cc * M) ≤ ems μ od out N := by
    refine le_trans ?_ hML
    rw [h4, div_le_div_iff₀ (by positivity) (by positivity)]
    have hsq : (l * N ^ (2 * ξ)) ^ 2 ≤ (∫ ω, ms (od N) (v N ω) ∂μ) ^ 2 := pow_le_pow_left₀ (by positivity) hm 2
    have hk : 0 ≤ C.gLo * N ^ (2 * val A r γ) * (4 * cc * M) := by positivity
    calc C.gLo * N ^ (2 * val A r γ) * l ^ 2 * (4 * cc * (M * (N ^ (2 * ξ)) ^ 2))
        = C.gLo * N ^ (2 * val A r γ) * (4 * cc * M) * (l * N ^ (2 * ξ)) ^ 2 := by ring
      _ ≤ C.gLo * N ^ (2 * val A r γ) * (4 * cc * M) * (∫ ω, ms (od N) (v N ω) ∂μ) ^ 2 :=
          mul_le_mul_of_nonneg_left hsq hk
      _ = _ := by ring
  refine le_trans ?_ hL
  cases l2
  · simp only [Bool.false_eq_true, ↓reduceIte, mul_one] at hscale
    simp only [Bool.false_eq_true, ↓reduceIte, div_one, hscale, cc, normScale]
    exact le_of_eq (by ring)
  · simp only [↓reduceIte] at hscale ⊢
    obtain ⟨-, hDu⟩ := hDb rfl
    have hccD : cc = D N := by simp [cc, normScale]
    rw [← hccD] at hDu
    have hpo : 0 < N ^ val A r o := Real.rpow_pos_of_pos hN' _
    have hCD : 0 < C.CD := pos_of_mul_pos_left (hcc.trans_le hDu) hpo.le
    have hPe : 0 < N ^ (2 * val A r e) := Real.rpow_pos_of_pos hN' _
    rw [← hscale]
    calc C.gLo * l ^ 2 / (4 * M) / C.CD * N ^ (2 * val A r e)
        = C.gLo * l ^ 2 * (N ^ (2 * val A r e) * N ^ val A r o) / (4 * M * (C.CD * N ^ val A r o)) := by
          field_simp
      _ ≤ C.gLo * l ^ 2 * (N ^ (2 * val A r e) * N ^ val A r o) / (4 * M * cc) :=
          div_le_div_of_nonneg_left (by positivity) (by positivity)
            (mul_le_mul_of_nonneg_left hDu (by positivity))
      _ = _ := by ring

/-! ### Non-vacuity -/

/-- A unit-L2 norm `ln` over width entries (gain init 1), reading tensor 0. -/
def normWitnessOp : FOp :=
  ⟨{ kind := "norm", fn := "-", paramName := some "ln", paramFanOut := Mlp2.width 1, normKind := "l2",
     over := some (Mlp2.width 1), inputSizes := [Mlp2.width 1], outputSize := Mlp2.width 1, outputName := "ln" }, [0],
   some { sigma := some Exp.one, mu := some Exp.one, grown := some Exp.one },
   { assumptions := Mlp2.assumptions, exact := some Exp.one }⟩

/-- The witness's constants: gain 1, `D = ⌈N⌉ ∈ [1, 2] N`, from `N = 1`. -/
def normWitnessConsts : NormConsts := ⟨1, 1, 1, 2, 1⟩

/-- `normWitnessOp` executed over one position of `⌈N⌉` entries, eps 1/2, gain 1. -/
noncomputable def normWitness : Node (ℕ × ℕ → ℝ) where
  op := normWitnessOp
  exec := normExec (P := fun _ => 1) (D := wdim) true (fun _ => finProdFinEquiv.trans (finCongr (one_mul _))) (1 / 2)
    fun _ _ => 1
  κ := normκ normWitnessConsts true (1 / 2) (Mlp2.width 1) wA (fun _ => 1)

/-- **`normEpsDominated` is satisfiable on a growing ray**, two-sided: on `normWitness` (eps = 1/2 > 0) and `W_h1`'s
    fresh Gaussian output (`hidden`, within `linOut`: lower constant 1, m4 12, exponent 0) the precondition holds,
    and the rule certifies the output (exponent width^(-1/2)) with lower constant `1 · 1² / (4 · 12) / 2 = 1/96`,
    eps below the input's `cD l N^(0 + 1)` beyond `1/2` (`normLo`). -/
theorem norm_witness (asm : String → Prop) :
    normEpsDominated normWitnessConsts true wA (fun _ => 1) asm witnessSrc normWitness gaussianEntries
        ⟨[wdim], [hidden]⟩ wdim ∧
      ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries wdim hidden linOut ∧
      ∃ c, normWitness.certify [linOut] = some c ∧ c.lo = some (1 / 96) := by
  refine ⟨⟨_, _, Exp.one, Mlp2.width 1, fun _ => 1, wdim, _, 1 / 2, fun _ _ => 1, rfl, rfl, rfl, rfl,
    Or.inr ⟨_, _, rfl⟩, rfl, rfl, rfl, rfl, rfl, inferInstance, by norm_num, one_pos, fun _ => one_pos,
    fun N hN _ => ?_⟩, linOut_conc asm, ?_⟩
  · obtain ⟨h0, hlo, hhi⟩ := ceil_bounds hN
    simp only [normWitnessConsts, val_one, val_wwidth, mul_zero, Real.rpow_zero, Rat.cast_one, Real.rpow_one,
      one_pow, mul_one, le_refl, and_self, implies_true, forall_const]
    exact ⟨h0, trivial, hlo, hhi⟩
  · have : ((forwardNode normWitnessOp.op normWitnessOp.inputs normWitnessOp.p
        normWitnessOp.ctx).rule [Exp.one]).isSome = true := by decide +kernel
    obtain ⟨e, he⟩ := Option.isSome_iff_exists.mp this
    have hfr : normWitness.fresh [linOut] = true := rfl
    refine ⟨_, by simp only [Node.certify, hfr, ↓reduceIte]; exact congrArg (Option.map _) he, ?_⟩
    simp [Cert.of, normWitness, normκ, normLo, epsBeyond, normWitnessConsts, linOut, Cert.m4e, val_one,
      val_wwidth]
    norm_num

end TensorEngine.AbsInt
