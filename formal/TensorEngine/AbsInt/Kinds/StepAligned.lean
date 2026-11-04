/- Local soundness at step t of a linear op whose update is aligned with its unchanged input, under
   `Pre.linearStepOuter`: the init part from `Kinds/Linear.lean`; the change `kf U x0` has, row by row by
   Cauchy–Schwarz, `ms(Δy) ≤ kf² n_in² ms(x0) ms(U)`, with equality for an outer product `U = δ x0ᵀ`; Cauchy–Schwarz
   in expectation with the declared fourth moment of `U` and the input's kurtosis gives the engine's shared channel
   `mu + gain + factor + x` with the aligned gain (fan_in) from above, and the input's lower spread from both sides
   for the outer product. -/
import TensorEngine.AbsInt.Pre.StepAligned
import TensorEngine.AbsInt.Kinds.StepLinear

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory Pre

variable {Ω : Type*} [MeasurableSpace Ω] {A : Finset String} {r : String → ℝ} {asm : String → Prop}

/-- A sum over `range d` is `d` times its mean. -/
theorem mul_sum_div (d : ℕ) (f : ℕ → ℝ) : (d : ℝ) * ((∑ j ∈ Finset.range d, f j) / d) = ∑ j ∈ Finset.range d, f j := by
  rcases Nat.eq_zero_or_pos d with rfl | hd
  · simp
  · exact mul_div_cancel₀ _ (by positivity)

/-- Row-major reindexing of `range (m n)`. -/
theorem sum_range_mul (m n : ℕ) (f : ℕ → ℝ) :
    ∑ j ∈ Finset.range (m * n), f j = ∑ i ∈ Finset.range m, ∑ l ∈ Finset.range n, f (i * n + l) := by
  induction m with
  | zero => simp
  | succ m ih => rw [Nat.succ_mul, Finset.sum_range_add, ih, Finset.sum_range_succ]

omit [MeasurableSpace Ω] in
theorem updateMs_nonneg (U : Update Ω) (p : String) (N : ℝ) (ω : Ω) : 0 ≤ updateMs U p N ω :=
  div_nonneg (Finset.sum_nonneg fun _ _ => by positivity) (Nat.cast_nonneg _)

/-- Cauchy–Schwarz in expectation for nonnegative `L²` functions. -/
theorem integral_mul_le_sqrt {μ : Measure Ω} {f g : Ω → ℝ} (hf0 : ∀ ω, 0 ≤ f ω) (hg0 : ∀ ω, 0 ≤ g ω)
    (hf : MemLp f 2 μ) (hg : MemLp g 2 μ) :
    ∫ ω, f ω * g ω ∂μ ≤ √(∫ ω, f ω ^ 2 ∂μ) * √(∫ ω, g ω ^ 2 ∂μ) := by
  have := integral_mul_le_Lp_mul_Lq_of_nonneg Real.HolderConjugate.two_two (ae_of_all _ hf0) (ae_of_all _ hg0)
    (by simpa using hf) (by simpa using hg)
  simpa [Real.sqrt_eq_rpow, Real.rpow_two] using this

omit [MeasurableSpace Ω] in
/-- Jensen per entry: the update's mean square squared is at most its fourth moment. -/
theorem updateMs_sq_le (U : Update Ω) (p : String) (N : ℝ) (ω : Ω) :
    updateMs U p N ω ^ 2 ≤ (∑ j ∈ Finset.range (U.size p N), |U.val p N ω j| ^ 4) / U.size p N := by
  rcases Nat.eq_zero_or_pos (U.size p N) with h | h
  · simp [updateMs, h]
  have hs : (0 : ℝ) < U.size p N := by exact_mod_cast h
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.range (U.size p N)) (fun j => |U.val p N ω j| ^ 2) fun _ => 1
  simp only [mul_one, one_pow, Finset.sum_const, Finset.card_range, nsmul_eq_mul, ← pow_mul] at hcs
  rw [updateMs, div_pow, div_le_div_iff₀ (by positivity) hs]
  nlinarith

omit [MeasurableSpace Ω] in
/-- The executed linear op's output mean square, as row sums. -/
theorem linearExec_ms (od n : ℝ → ℕ) (kf : ℝ → ℝ) (R : ℝ → Ω → ℕ → ℕ → ℝ) (N : ℝ) (ω : Ω) (x : ℕ → ℝ) :
    ms (od N) (linearExec od n kf R N ω [x]) =
      kf N ^ 2 * (∑ i ∈ Finset.range (od N), (∑ l ∈ Finset.range (n N), R N ω i l * x l) ^ 2) / od N := by
  rw [ms, Finset.mul_sum]
  congr 1
  refine Finset.sum_congr rfl fun i hi => ?_
  simp only [linearExec, Finset.mem_range.mp hi, dite_true, Ops.linear_apply, List.headD_cons]
  rw [Fin.sum_univ_eq_sum_range (fun l => R N ω i l * x l)]
  ring

omit [MeasurableSpace Ω] in
/-- **The update's action on the input it is aligned with.** With `U` of `od · n` entries, the change
    `linearExec (updateRows U)` on `x` has `ms ≤ kf² n² ms(x) ms(U)` (Cauchy–Schwarz per row), with equality when
    `U_il = δ_i x_l`. -/
theorem update_action_ms {U : Update Ω} {p : String} {od n : ℝ → ℕ} {kf : ℝ → ℝ} {N : ℝ} (ω : Ω) (x : ℕ → ℝ)
    (hsize : U.size p N = od N * n N) (hod : 0 < od N) :
    ms (od N) (linearExec od n kf (updateRows U p n) N ω [x]) ≤
        kf N ^ 2 * (n N : ℝ) ^ 2 * (ms (n N) x * updateMs U p N ω) ∧
      ((∃ δ : ℕ → ℝ, ∀ i l, i < od N → l < n N → updateRows U p n N ω i l = δ i * x l) →
        ms (od N) (linearExec od n kf (updateRows U p n) N ω [x]) =
          kf N ^ 2 * (n N : ℝ) ^ 2 * (ms (n N) x * updateMs U p N ω)) := by
  set R := updateRows U p n N ω
  have hU : ((od N : ℝ) * n N) * updateMs U p N ω =
      ∑ i ∈ Finset.range (od N), ∑ l ∈ Finset.range (n N), R i l ^ 2 := by
    rw [updateMs, hsize, ← Nat.cast_mul, mul_sum_div, sum_range_mul]
    simp only [sq_abs, R, updateRows]
  have hod' : (od N : ℝ) ≠ 0 := by positivity
  have hQ : kf N ^ 2 * (n N : ℝ) ^ 2 * (ms (n N) x * updateMs U p N ω) = kf N ^ 2 *
      (∑ i ∈ Finset.range (od N), (∑ l ∈ Finset.range (n N), R i l ^ 2) * ∑ l ∈ Finset.range (n N), x l ^ 2) /
        od N := by
    rw [← Finset.sum_mul, ← hU, ← mul_sum_div (n N) fun l => x l ^ 2, ← ms.eq_1]
    field_simp
  rw [linearExec_ms, hQ]
  refine ⟨by gcongr with i hi; exact Finset.sum_mul_sq_le_sq_mul_sq _ _ _, fun ⟨δ, hδ⟩ => ?_⟩
  congr 2
  refine Finset.sum_congr rfl fun i hi => ?_
  have h1 : ∑ l ∈ Finset.range (n N), R i l * x l = δ i * ∑ l ∈ Finset.range (n N), x l ^ 2 := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun l hl => by
      rw [hδ i l (Finset.mem_range.mp hi) (Finset.mem_range.mp hl)]
      ring
  have h2 : ∑ l ∈ Finset.range (n N), R i l ^ 2 = δ i ^ 2 * ∑ l ∈ Finset.range (n N), x l ^ 2 := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun l hl => by
      rw [hδ i l (Finset.mem_range.mp hi) (Finset.mem_range.mp hl)]
      ring
  rw [h1, h2]
  ring

/-- **A linear op with an aligned update at step t**, on an unchanged input `x0` (`Pre.linearStepOuter`): the change
    `kf U x0` has `E ms(Δy) ≤ kf² n_in² E[ms(x0) ms(U)] ≤ kf² n_in² √(E ms(x0)²) √(E dmom₄(U))
    ≤ kf² n_in² √(K C4) E ms(x0) N^(2 val mu)` for any update with its declared fourth moment, so the shared channel
    `mu + gu + k + x` bounds it from above when `val fan_in ≤ val gu`. For the outer product `U = δ x0ᵀ` the first
    inequality is an equality, so with the aligned gain and the input's lower spread it is two-sided. -/
theorem linear_step_aligned_kindSound (C : LinearConsts) (CΔ : OuterConsts) (two : Bool) :
    StepKindSound "linear" (Pre.linearStepOuter (Ω := Ω) C CΔ two) := by
  rintro A r hr asm d n μ U ins od hkind ⟨j, t, σ, m, g, p, k, st, rk, gu, pg, kf, W, C4, rfl, hpre, hvt, hp, hpn, hf,
    hord, -, hd4, hst, hrk, hug, hpg, hexec, hexT, hκΔ, hgu, htwo, hb⟩ hU - cs c hcs hm hc
  obtain ⟨c0, f, ch, rfl, h0, -, -, he, rfl⟩ := stepCertify_one hcs hm hc
  have hinit := step_init (linear_init_kindSound C A r hr asm n.toNode μ _ od hkind hpre) h0 he
  refine ⟨by simpa using hinit, ?_⟩
  have hlive : n.live = some p := by simp [StepNode.live, hp, hpn]
  obtain ⟨-, tS, tL, tP, tG, de, hdc, rfl⟩ := changeNode_some he
  rw [hp] at hdc
  simp only [List.map_cons, List.map_nil, StepCert.val] at hdc
  obtain ⟨hmem, hzero⟩ := linear_step_channels hkind hst hrk hug hf hpg hdc
  show DConc A r asm μ ⟨od, fun N ω => n.exec N ω [t.v0 N ω], fun N ω => n.execT U N ω [t.vt N ω]⟩ _
  rw [hexec, hexT, hvt, hκΔ, hord]
  simp only [linearOuterκΔ]
  set vf := val A r (fans n.op.op).1
  have hv0 : 2 * val A r ((m.add (gu.add k)).add c0.1.exp) =
      2 * val A r m + 2 * val A r gu + 2 * val A r k + 2 * val A r c0.1.exp := by simp; ring
  refine dconc_shared hr hmem (E := 2 * val A r k + vf + vf + 2 * val A r c0.1.exp + 2 * val A r m)
    (by rw [hv0]; linarith) (fun h => ?_) fun hasm => ?_
  · split_ifs at h with h1 h2
    · obtain ⟨hS, hL, hP, hG⟩ : c0.2.chans.1 = none ∧ c0.2.chans.2.1 = none ∧ c0.2.chans.2.2.1 = none ∧
          c0.2.chans.2.2.2 = none := by
        simpa [DCert.changed, and_assoc] using StepNode.unchanged_of_twoSided hlive h1
      obtain ⟨h1, h2', h3, h4⟩ := hzero hS hL hP hG
      exact ⟨h1, h2', h3, h4, by rw [hv0]; linarith [(htwo h2).1]⟩
    all_goals simp at h
  simp only [linear_step_dmom]
  set Y : ℝ → Ω → ℕ → ℝ := fun N ω => linearExec od t.dim kf (updateRows U p t.dim) N ω [t.v0 N ω]
  obtain ⟨hxint, hxhold⟩ := h0 fun s hs => hasm s (stated_sub (List.subset_append_left _ _) s hs)
  obtain ⟨d', v', _, _, _, _, _, _, _, hd', hv', -, -, -, -, -, -, hprob, -, -, -, hrows, -⟩ := hpre
  simp only [List.cons.injEq, and_true] at hd' hv'
  subst hd' hv'
  -- the change against `kf² n² E[ms(x0) ms(U)]`, integrable
  have key : ∀ N : ℝ, 1 ≤ N → CΔ.N0 ≤ N → Integrable (fun ω => ms (od N) (Y N ω)) μ ∧
      ∫ ω, ms (od N) (Y N ω) ∂μ ≤
        kf N ^ 2 * (t.dim N : ℝ) ^ 2 * (√(CΔ.K * C4) * ems μ t.dim t.v0 N * N ^ (2 * val A r m)) ∧
      (two → CΔ.bx * ems μ t.dim t.v0 N * ∫ ω, updateMs U p N ω ∂μ ≤
          ∫ ω, ms (t.dim N) (t.v0 N ω) * updateMs U p N ω ∂μ ∧
        ∫ ω, ms (od N) (Y N ω) ∂μ =
          kf N ^ 2 * (t.dim N : ℝ) ^ 2 * ∫ ω, ms (t.dim N) (t.v0 N ω) * updateMs U p N ω ∂μ) := by
    intro N hN hN0
    obtain ⟨hod, hsize, hmeas, -, -, hx2i, hK, hlow⟩ := hb N hN hN0
    obtain ⟨hU4i, hU4⟩ := hU p 4 m C4 hd4 N hN
    have hNp : 0 < N := by linarith
    have hUn := updateMs_nonneg U p N
    have hUm : AEStronglyMeasurable (updateMs U p N) μ := by
      have : updateMs U p N = fun ω => (∑ j ∈ Finset.range (U.size p N), U.val p N ω j ^ 2) * (U.size p N : ℝ)⁻¹ :=
        funext fun ω => by simp only [updateMs, sq_abs, div_eq_mul_inv]
      rw [this]
      exact (Finset.aestronglyMeasurable_fun_sum _ fun j _ => (hmeas j).pow 2).mul_const _
    have hU2i : Integrable (fun ω => updateMs U p N ω ^ 2) μ :=
      hU4i.mono' (hUm.pow 2) (Filter.Eventually.of_forall fun ω => by
        rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
        exact updateMs_sq_le U p N ω)
    have hU2 : MemLp (updateMs U p N) 2 μ := (memLp_two_iff_integrable_sq hUm).mpr hU2i
    have hUi' : Integrable (updateMs U p N) μ := hU2.integrable one_le_two
    have hxm : AEStronglyMeasurable (fun ω => ms (t.dim N) (t.v0 N ω)) μ := (hxint N hN).aestronglyMeasurable
    have hx2 : MemLp (fun ω => ms (t.dim N) (t.v0 N ω)) 2 μ := (memLp_two_iff_integrable_sq hxm).mpr hx2i
    have hP : Integrable (fun ω => ms (t.dim N) (t.v0 N ω) * updateMs U p N ω) μ :=
      ((hx2i.add hU2i).div_const 2).mono' (hxm.mul hUm) (Filter.Eventually.of_forall fun ω => by
        rw [Real.norm_eq_abs, abs_of_nonneg (mul_nonneg (ms_nonneg _ _) (hUn ω)), Pi.add_apply]
        nlinarith [two_mul_le_add_sq (ms (t.dim N) (t.v0 N ω)) (updateMs U p N ω)])
    have hle := fun ω => (update_action_ms (kf := kf) ω (t.v0 N ω) hsize hod).1
    have hYm : AEStronglyMeasurable (fun ω => ms (od N) (Y N ω)) μ := by
      simp only [Y, linearExec_ms, updateRows]
      have hx : ∀ l ∈ Finset.range (t.dim N), AEStronglyMeasurable (fun ω => t.v0 N ω l) μ := fun l hl =>
        ((hrows N hN).1 ⟨l, Finset.mem_range.mp hl⟩).aestronglyMeasurable
      simp only [div_eq_mul_inv]
      refine ((Finset.aestronglyMeasurable_fun_sum _ fun i _ => ?_).const_mul _).mul_const _
      exact (Finset.aestronglyMeasurable_fun_sum _ fun l hl => (hmeas _).mul (hx l hl)).pow 2
    have hY : Integrable (fun ω => ms (od N) (Y N ω)) μ :=
      (hP.const_mul (kf N ^ 2 * (t.dim N : ℝ) ^ 2)).mono' hYm (Filter.Eventually.of_forall fun ω => by
        rw [Real.norm_eq_abs, abs_of_nonneg (ms_nonneg _ _)]
        exact hle ω)
    -- Cauchy–Schwarz, the input's kurtosis and the update's fourth moment
    have hb2 : ∫ ω, updateMs U p N ω ^ 2 ∂μ ≤ C4 * N ^ (2 * val A r m) * N ^ (2 * val A r m) := by
      have h4 : ((4 : ℕ) : ℝ) * val A r m = 2 * val A r m + 2 * val A r m := by push_cast; ring
      rw [mul_assoc, ← Real.rpow_add hNp, ← h4]
      exact (integral_mono hU2i hU4i (updateMs_sq_le U p N)).trans hU4
    set M := ems μ t.dim t.v0 N
    have hM : 0 ≤ M := ems_nonneg μ t.dim t.v0 N
    have hE : 0 < N ^ (2 * val A r m) := Real.rpow_pos_of_pos hNp _
    have hC4 : 0 ≤ C4 := by
      have := (integral_nonneg fun ω => sq_nonneg (updateMs U p N ω)).trans hb2
      exact nonneg_of_mul_nonneg_left (by simpa [mul_assoc] using this) (mul_pos hE hE)
    have hsx : √(∫ ω, ms (t.dim N) (t.v0 N ω) ^ 2 ∂μ) ≤ √CΔ.K * M := by
      rw [← Real.sqrt_sq hM, ← Real.sqrt_mul' _ (sq_nonneg M)]
      exact Real.sqrt_le_sqrt hK
    have hsU : √(∫ ω, updateMs U p N ω ^ 2 ∂μ) ≤ √C4 * N ^ (2 * val A r m) := by
      rw [← Real.sqrt_mul_self hE.le, ← Real.sqrt_mul hC4, ← mul_assoc]
      exact Real.sqrt_le_sqrt hb2
    have hPB : ∫ ω, ms (t.dim N) (t.v0 N ω) * updateMs U p N ω ∂μ ≤
        √(CΔ.K * C4) * M * N ^ (2 * val A r m) := by
      rw [Real.sqrt_mul' _ hC4]
      calc _ ≤ _ := integral_mul_le_sqrt (fun ω => ms_nonneg _ _) hUn hx2 hU2
        _ ≤ √CΔ.K * M * (√C4 * N ^ (2 * val A r m)) :=
          mul_le_mul hsx hsU (Real.sqrt_nonneg _) (mul_nonneg (Real.sqrt_nonneg _) hM)
        _ = _ := by ring
    refine ⟨hY, ?_, fun h2 => ?_⟩
    · calc ∫ ω, ms (od N) (Y N ω) ∂μ
          ≤ ∫ ω, kf N ^ 2 * (t.dim N : ℝ) ^ 2 * (ms (t.dim N) (t.v0 N ω) * updateMs U p N ω) ∂μ :=
            integral_mono hY (hP.const_mul _) hle
        _ ≤ _ := by
          rw [integral_const_mul]
          exact mul_le_mul_of_nonneg_left hPB (by positivity)
    obtain ⟨-, -, hxb, ⟨δ, hδ⟩, -⟩ := hlow h2
    refine ⟨?_, ?_⟩
    · rw [← integral_const_mul]
      exact integral_mono_ae (hUi'.const_mul _) hP (hxb.mono fun ω h => mul_le_mul_of_nonneg_right h (hUn ω))
    · rw [← integral_const_mul]
      exact integral_congr_ae (Filter.Eventually.of_forall fun ω =>
        (update_action_ms (kf := kf) ω (t.v0 N ω) hsize hod).2 ⟨δ ω, hδ ω⟩)
  refine ⟨fun N hN hN0 => (key N hN (max_le_iff.mp hN0).2).1, fun l hl => ?_, fun N hN hN0 => ?_⟩
  · split_ifs at hl with h1 h2
    obtain ⟨l0, hl0, rfl⟩ := Option.map_eq_some_iff.mp hl
    obtain ⟨-, ha, hkLo, hbx, hsLo⟩ := htwo h2
    have := hxhold.1 l0 hl0
    positivity
  rw [max_le_iff] at hN0
  obtain ⟨-, -, -, hnhi, hkhi, -, -, hlow⟩ := hb N hN hN0.2
  obtain ⟨hxhi, hxlo⟩ := hxhold.2 N hN hN0.1
  obtain ⟨-, hYle, hYeq⟩ := key N hN hN0.2
  have hNp : 0 < N := by linarith
  set M := ems μ t.dim t.v0 N
  set I := ∫ ω, updateMs U p N ω ∂μ
  have hM : 0 ≤ M := ems_nonneg μ t.dim t.v0 N
  have hhi : 0 ≤ c0.1.hi := hxhold.hi_nonneg fun N => ems_nonneg μ t.dim t.v0 N
  -- the executed change's scale `N^(2k + 2f + 2x + 2m)`
  have hQ : N ^ (2 * val A r k) * N ^ vf * N ^ vf * N ^ (2 * val A r c0.1.exp) * N ^ (2 * val A r m) =
      N ^ (2 * val A r k + vf + vf + 2 * val A r c0.1.exp + 2 * val A r m) := by
    rw [Real.rpow_add hNp, Real.rpow_add hNp, Real.rpow_add hNp, Real.rpow_add hNp]
  beta_reduce
  rw [← hQ]
  refine ⟨?_, fun l hl => ?_⟩
  · have h1 : kf N ^ 2 * (t.dim N : ℝ) ^ 2 ≤ CΔ.kHi * N ^ (2 * val A r k) * (CΔ.b * N ^ vf) ^ 2 :=
      mul_le_mul hkhi (pow_le_pow_left₀ (Nat.cast_nonneg _) hnhi 2) (sq_nonneg _) ((sq_nonneg _).trans hkhi)
    have h2 : √(CΔ.K * C4) * M * N ^ (2 * val A r m) ≤
        √(CΔ.K * C4) * (c0.1.hi * N ^ (2 * val A r c0.1.exp)) * N ^ (2 * val A r m) :=
      mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hxhi (Real.sqrt_nonneg _)) (by positivity)
    calc _ ≤ kf N ^ 2 * (t.dim N : ℝ) ^ 2 * (√(CΔ.K * C4) * M * N ^ (2 * val A r m)) := hYle
      _ ≤ CΔ.kHi * N ^ (2 * val A r k) * (CΔ.b * N ^ vf) ^ 2 *
          (√(CΔ.K * C4) * (c0.1.hi * N ^ (2 * val A r c0.1.exp)) * N ^ (2 * val A r m)) :=
        mul_le_mul h1 h2 (by positivity) ((by positivity : (0 : ℝ) ≤ kf N ^ 2 * (t.dim N : ℝ) ^ 2).trans h1)
      _ = _ := by ring
  split_ifs at hl with h1 h2
  obtain ⟨l0, hl0, rfl⟩ := Option.map_eq_some_iff.mp hl
  obtain ⟨-, ha, hkLo, hbx, hsLo⟩ := htwo h2
  obtain ⟨hnlo, hklo, -, -, hUlo⟩ := hlow h2
  obtain ⟨hPlo, hYeq⟩ := hYeq h2
  have hl0p := hxhold.1 l0 hl0
  have h1' : CΔ.kLo * N ^ (2 * val A r k) * (CΔ.a * N ^ vf) ^ 2 ≤ kf N ^ 2 * (t.dim N : ℝ) ^ 2 :=
    mul_le_mul hklo (pow_le_pow_left₀ (by positivity) hnlo 2) (by positivity) (sq_nonneg _)
  have h2' : CΔ.bx * (l0 * N ^ (2 * val A r c0.1.exp)) * (CΔ.sLo * N ^ (2 * val A r m)) ≤ CΔ.bx * M * I :=
    mul_le_mul (mul_le_mul_of_nonneg_left (hxlo l0 hl0) hbx.le) hUlo (by positivity) (mul_nonneg hbx.le hM)
  calc CΔ.kLo * CΔ.a ^ 2 * CΔ.bx * CΔ.sLo * l0 * (N ^ (2 * val A r k) * N ^ vf * N ^ vf *
        N ^ (2 * val A r c0.1.exp) * N ^ (2 * val A r m))
      = CΔ.kLo * N ^ (2 * val A r k) * (CΔ.a * N ^ vf) ^ 2 *
          (CΔ.bx * (l0 * N ^ (2 * val A r c0.1.exp)) * (CΔ.sLo * N ^ (2 * val A r m))) := by ring
    _ ≤ kf N ^ 2 * (t.dim N : ℝ) ^ 2 * (CΔ.bx * M * I) :=
        mul_le_mul h1' h2' (by positivity) (by positivity)
    _ ≤ _ := by
        rw [hYeq]
        exact mul_le_mul_of_nonneg_left hPlo (by positivity)

end TensorEngine.AbsInt
