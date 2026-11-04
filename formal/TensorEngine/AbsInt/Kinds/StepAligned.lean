/- Local soundness at step t of a linear op whose update is aligned with its unchanged input, under
   `Pre.linearStepOuter`: the init part from `Kinds/Linear.lean`; the change `kf U x0` has, row by row by
   Cauchy–Schwarz, `ms(Δy) ≤ kf² n_in² ms(x0) ms(U)`, with equality for an outer product `U = δ x0ᵀ`; the declared
   second moment of `U` and the input's spread give the engine's shared channel `mu + gain + factor + x` with the
   aligned gain (fan_in) from above, and from both sides for the outer product. -/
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
    `kf U x0` has `E ms(Δy) ≤ kf² n_in² E[ms(x0) ms(U)] ≤ kf² n_in² Bx E ms(x0) C_U N^(2 val mu)` for any update with
    its declared second moment (`C_U`, exponent the node's `mu`; `UpdateDecl.MomentSat`), so the engine's shared
    channel `mu + gu + k + x` bounds it from above when `val fan_in ≤ val gu` (constant `kHi b² Bx hi_x C_U`,
    threshold `max N0_x CΔ.N0`). For SGD's rank-one outer product `U = δ x0ᵀ` the first inequality is an equality,
    so with the aligned gain (`val gu = val fan_in`), a lower bound on `E ms(U)` and the input's lower spread it is
    two-sided (lower `kLo a² bx sLo lo_x`) when the input's change certificate is unchanged. Not covered: an input
    that changed, or a lower bound for `U = Σ_s δ_s x_sᵀ` with inputs `x_s ≠ x0` (the upper bound covers any `U`). -/
theorem linear_step_aligned_kindSound (C CΔ : LinearConsts) (bx Bx : ℝ) (two : Bool) :
    StepKindSound "linear" (Pre.linearStepOuter (Ω := Ω) C CΔ bx Bx two) := by
  rintro A r hr asm d n μ U ins od hkind ⟨j, t, σ, m, g, p, k, st, rk, gu, pg, kf, W, rfl, hpre, hvt, hp, hpn, hf,
    hord, hneeds, hst, hrk, hug, hpg, hexec, hexT, hκΔ, hBx, hgu, htwo, hb⟩ hU - cs c hcs hm hc
  obtain ⟨c0, f, ch, rfl, h0, -, -, he, rfl⟩ := stepCertify_one hcs hm hc
  have hinit := step_init (linear_init_kindSound C A r hr asm n.toNode μ _ od hkind hpre) h0 he
  refine ⟨by simpa using hinit, ?_⟩
  have hlive : n.live = some p := by simp [StepNode.live, hp, hpn]
  obtain ⟨CU, hdecl⟩ : ∃ CU, d.moment p 2 = some (m, CU) := by
    cases hd : d.moment p 2 with
    | none =>
      simp only [StepNode.missing, hlive, hneeds, hd, Option.bind_some] at hm
      split_ifs at hm
    | some eC =>
      obtain ⟨e, CU⟩ := eC
      simp only [StepNode.missing, hlive, hneeds, hd, hp, Option.bind_some] at hm
      split_ifs at hm with h1 h2
      exact ⟨CU, by simp_all⟩
  obtain ⟨-, tS, tL, tP, tG, de, hdc, rfl⟩ := changeNode_some he
  rw [hp] at hdc
  simp only [List.map_cons, List.map_nil, StepCert.val] at hdc
  obtain ⟨hmem, hzero⟩ := linear_step_channels hkind hst hrk hug hf hpg hdc
  have hun : n.twoSided d [c0] = true → c0.2.changed = false := fun h => by
    cases hc0 : c0.2.changed
    · rfl
    · simp [StepNode.twoSided, hlive, hc0] at h
  set e0 := (m.add (gu.add k)).add c0.1.exp
  obtain ⟨eS, heS⟩ : ∃ eS, maxList tS = some eS := Option.isSome_iff_exists.mp (by
    cases tS with
    | nil => simp at hmem
    | cons _ _ => rfl)
  show DConc A r asm μ ⟨od, fun N ω => n.exec N ω [t.v0 N ω], fun N ω => n.execT U N ω [t.vt N ω]⟩ _
  rw [hexec, hexT, hvt, hκΔ, hord]
  simp only [linearOuterκΔ, hdecl, Option.map_some, Option.getD_some]
  set Y : ℝ → Ω → ℕ → ℝ := fun N ω => linearExec od t.dim kf (updateRows U p t.dim) N ω [t.v0 N ω]
  have hdm : ∀ N, dmom 2 ⟨od, fun N ω => linearExec od t.dim kf W N ω [t.v0 N ω], fun N ω => linearExec od t.dim kf
      (fun N ω i l => W N ω i l + updateRows U p t.dim N ω i l) N ω [t.v0 N ω]⟩ N = fun ω => ms (od N) (Y N ω) :=
    fun N => funext fun ω => by
      simp only [dmom, ms, sq_abs, Y]
      congr 1
      refine Finset.sum_congr rfl fun i hi => ?_
      simp only [linearExec, Finset.mem_range.mp hi, dite_true, Ops.linear_apply, List.headD_cons, add_mul,
        Finset.sum_add_distrib]
      ring
  intro hasm
  obtain ⟨hxint, hxhold⟩ := h0 fun s hs => hasm s (by simp [List.mem_eraseDups, hs])
  obtain ⟨d', v', _, _, _, _, _, _, _, hd', hv', -, -, -, -, -, -, -, -, -, -, hrows, -⟩ := hpre
  simp only [List.cons.injEq, and_true] at hd' hv'
  subst hd' hv'
  -- the change against `Q = kf² n² ms(x0) ms(U)`, integrable
  have key : ∀ N : ℝ, 1 ≤ N → CΔ.N0 ≤ N → Integrable (fun ω => ms (od N) (Y N ω)) μ ∧
      ∫ ω, ms (od N) (Y N ω) ∂μ ≤ kf N ^ 2 * (t.dim N : ℝ) ^ 2 * (Bx * ems μ t.dim t.v0 N * ∫ ω, updateMs U p N ω ∂μ) ∧
      (two → bx * ems μ t.dim t.v0 N * ∫ ω, updateMs U p N ω ∂μ ≤ ∫ ω, ms (t.dim N) (t.v0 N ω) * updateMs U p N ω ∂μ ∧
        ∫ ω, ms (od N) (Y N ω) ∂μ =
          kf N ^ 2 * (t.dim N : ℝ) ^ 2 * ∫ ω, ms (t.dim N) (t.v0 N ω) * updateMs U p N ω ∂μ) := by
    intro N hN hN0
    obtain ⟨hod, hsize, hmeas, -, -, hxB, hlow⟩ := hb N hN hN0
    obtain ⟨hUi, -⟩ := hU p 2 m CU hdecl N hN
    have hUi' : Integrable (updateMs U p N) μ := hUi
    have hUn := updateMs_nonneg U p N
    have hP : Integrable (fun ω => ms (t.dim N) (t.v0 N ω) * updateMs U p N ω) μ :=
      (hUi'.const_mul (Bx * ems μ t.dim t.v0 N)).mono' ((hxint N hN).aestronglyMeasurable.mul hUi'.aestronglyMeasurable)
        (hxB.mono fun ω h => by
          rw [Real.norm_eq_abs, abs_of_nonneg (mul_nonneg (ms_nonneg _ _) (hUn ω))]
          exact mul_le_mul_of_nonneg_right h (hUn ω))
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
    have hPB : ∫ ω, ms (t.dim N) (t.v0 N ω) * updateMs U p N ω ∂μ ≤
        Bx * ems μ t.dim t.v0 N * ∫ ω, updateMs U p N ω ∂μ := by
      rw [← integral_const_mul]
      exact integral_mono_ae hP (hUi'.const_mul _) (hxB.mono fun ω h => mul_le_mul_of_nonneg_right h (hUn ω))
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
  refine ⟨fun N hN hN0 => by rw [hdm]; exact (key N hN (max_le_iff.mp hN0).2).1, fun l hl => ?_, fun N hN hN0 => ?_⟩
  · split_ifs at hl with h1 h2
    obtain ⟨l0, hl0, rfl⟩ := Option.map_eq_some_iff.mp hl
    obtain ⟨-, ha, hkLo, hbx, hsLo⟩ := htwo h2
    have := hxhold.1 l0 hl0
    positivity
  rw [max_le_iff] at hN0
  obtain ⟨-, -, -, hnhi, hkhi, -, hlow⟩ := hb N hN hN0.2
  obtain ⟨hxhi, hxlo⟩ := hxhold.2 N hN hN0.1
  obtain ⟨-, hYle, hYeq⟩ := key N hN hN0.2
  have hUle : ∫ ω, updateMs U p N ω ∂μ ≤ CU * N ^ (2 * val A r m) := by
    simpa [updateMs] using (hU p 2 m CU hdecl N hN).2
  rw [hdm]
  have hNp : 0 < N := by linarith
  set vf := val A r (fans n.op.op).1
  set M := ems μ t.dim t.v0 N
  set I := ∫ ω, updateMs U p N ω ∂μ
  have hM : 0 ≤ M := ems_nonneg μ t.dim t.v0 N
  have hI : 0 ≤ I := integral_nonneg (updateMs_nonneg U p N)
  have hhi : 0 ≤ c0.1.hi := hxhold.hi_nonneg fun N => ems_nonneg μ t.dim t.v0 N
  have hv0 : val A r e0 = val A r m + val A r gu + val A r k + val A r c0.1.exp := by simp [e0]; ring
  -- the executed change's scale `N^(2k + 2f + 2x + 2m)`
  have hQ : N ^ (2 * val A r k) * N ^ vf * N ^ vf * N ^ (2 * val A r c0.1.exp) * N ^ (2 * val A r m) =
      N ^ (2 * val A r k + vf + vf + 2 * val A r c0.1.exp + 2 * val A r m) := by
    rw [Real.rpow_add hNp, Real.rpow_add hNp, Real.rpow_add hNp, Real.rpow_add hNp]
  refine ⟨?_, fun l hl => ?_⟩
  · have h1 : kf N ^ 2 * (t.dim N : ℝ) ^ 2 ≤ CΔ.kHi * N ^ (2 * val A r k) * (CΔ.b * N ^ vf) ^ 2 :=
      mul_le_mul hkhi (pow_le_pow_left₀ (Nat.cast_nonneg _) hnhi 2) (sq_nonneg _) ((sq_nonneg _).trans hkhi)
    have h2 : Bx * M * I ≤ Bx * (c0.1.hi * N ^ (2 * val A r c0.1.exp)) * (CU * N ^ (2 * val A r m)) :=
      mul_le_mul (mul_le_mul_of_nonneg_left hxhi hBx) hUle hI (mul_nonneg hBx (by positivity))
    have hup : ∫ ω, ms (od N) (Y N ω) ∂μ ≤ CΔ.kHi * CΔ.b ^ 2 * Bx * c0.1.hi * CU *
        N ^ (2 * val A r k + vf + vf + 2 * val A r c0.1.exp + 2 * val A r m) := by
      rw [← hQ]
      calc _ ≤ kf N ^ 2 * (t.dim N : ℝ) ^ 2 * (Bx * M * I) := hYle
        _ ≤ CΔ.kHi * N ^ (2 * val A r k) * (CΔ.b * N ^ vf) ^ 2 *
            (Bx * (c0.1.hi * N ^ (2 * val A r c0.1.exp)) * (CU * N ^ (2 * val A r m))) :=
          mul_le_mul h1 h2 (by positivity) ((by positivity : (0 : ℝ) ≤ kf N ^ 2 * (t.dim N : ℝ) ^ 2).trans h1)
        _ = _ := by ring
    have hH : 0 ≤ CΔ.kHi * CΔ.b ^ 2 * Bx * c0.1.hi * CU :=
      nonneg_of_mul_nonneg_left ((integral_nonneg fun ω => ms_nonneg _ _).trans hup) (Real.rpow_pos_of_pos hNp _)
    have hQe : N ^ (2 * val A r k + vf + vf + 2 * val A r c0.1.exp + 2 * val A r m) ≤ N ^ ((2 : ℕ) * val A r e0) :=
      Real.rpow_le_rpow_of_exponent_le hN (by push_cast; rw [hv0]; linarith)
    have hS : N ^ ((2 : ℕ) * val A r e0) ≤ N ^ ((2 : ℕ) * val A r eS) :=
      Real.rpow_le_rpow_of_exponent_le hN (mul_le_mul_of_nonneg_left (val_le_maxList A r hr heS e0 hmem)
        (by norm_num))
    refine hup.trans (mul_le_mul_of_nonneg_left (hQe.trans (hS.trans ?_)) hH)
    exact chanSum_ge_shared (A := A) (r := r) (c := ⟨(maxList tS, maxList tL, maxList tP, maxList tG), 2, 0, none, 0,
      []⟩) heS hNp.le
  split_ifs at hl with h1 h2
  obtain ⟨l0, hl0, rfl⟩ := Option.map_eq_some_iff.mp hl
  obtain ⟨hgu2, ha, hkLo, hbx, hsLo⟩ := htwo h2
  obtain ⟨hnlo, hklo, -, -, hUlo⟩ := hlow h2
  obtain ⟨hPlo, hYeq⟩ := hYeq h2
  obtain ⟨hS, hL, hP, hG⟩ : c0.2.chans.1 = none ∧ c0.2.chans.2.1 = none ∧ c0.2.chans.2.2.1 = none ∧
      c0.2.chans.2.2.2 = none := by
    simpa [DCert.changed, and_assoc] using hun h1
  obtain ⟨rfl, rfl, rfl, rfl⟩ := hzero hS hL hP hG
  have hcs : ∀ hi lo N0 st, chanSum A r ⟨(maxList [e0], maxList [], maxList [], maxList []), 2, hi, lo, N0, st⟩ N =
      N ^ (2 * val A r k + vf + vf + 2 * val A r c0.1.exp + 2 * val A r m) := fun _ _ _ _ => by
    simp only [chanSum, maxList, List.foldl_nil, List.filterMap_cons, id, List.filterMap_nil, List.map_cons,
      List.map_nil, List.sum_cons, List.sum_nil, add_zero]
    congr 1
    push_cast
    rw [hv0]
    linarith
  rw [hcs, ← hQ]
  have hl0p := hxhold.1 l0 hl0
  have h1' : CΔ.kLo * N ^ (2 * val A r k) * (CΔ.a * N ^ vf) ^ 2 ≤ kf N ^ 2 * (t.dim N : ℝ) ^ 2 :=
    mul_le_mul hklo (pow_le_pow_left₀ (by positivity) hnlo 2) (by positivity) (sq_nonneg _)
  have h2' : bx * (l0 * N ^ (2 * val A r c0.1.exp)) * (CΔ.sLo * N ^ (2 * val A r m)) ≤ bx * M * I :=
    mul_le_mul (mul_le_mul_of_nonneg_left (hxlo l0 hl0) hbx.le) hUlo (by positivity) (mul_nonneg hbx.le hM)
  calc CΔ.kLo * CΔ.a ^ 2 * bx * CΔ.sLo * l0 * (N ^ (2 * val A r k) * N ^ vf * N ^ vf *
        N ^ (2 * val A r c0.1.exp) * N ^ (2 * val A r m))
      = CΔ.kLo * N ^ (2 * val A r k) * (CΔ.a * N ^ vf) ^ 2 *
          (bx * (l0 * N ^ (2 * val A r c0.1.exp)) * (CΔ.sLo * N ^ (2 * val A r m))) := by ring
    _ ≤ kf N ^ 2 * (t.dim N : ℝ) ^ 2 * (bx * M * I) :=
        mul_le_mul h1' h2' (by positivity) (by positivity)
    _ ≤ _ := by
        rw [hYeq]
        exact mul_le_mul_of_nonneg_left hPlo (by positivity)

end TensorEngine.AbsInt
