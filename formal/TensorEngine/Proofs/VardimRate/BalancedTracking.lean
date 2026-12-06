import TensorEngine.Proofs.VardimRate.BalancedBias
import TensorEngine.Proofs.VardimRate.BalancedConcentration
import TensorEngine.Proofs.VardimRate.Summability

open Filter MeasureTheory Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal

open VardimRate ProgramsModes

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (S : Spec C)
    {T p pψ : ℕ} {L Lψ R : ℝ} {ψ : (Fin T → ℝ) → ℝ} {pf : ℕ} {Lf : ℝ} {f : (Fin (T + T) → ℝ) → ℝ}

/-- The rate `K ν^(-s)` in the extended reals. -/
theorem ofReal_mul_zpow_neg {K ν : ℝ} (hK : 0 ≤ K) (hν : 0 < ν) (s : ℕ) :
    ENNReal.ofReal (K * ν ^ (-(s : ℤ))) = ENNReal.ofReal K * ((ENNReal.ofReal ν)⁻¹) ^ s := by
  rw [ENNReal.ofReal_mul hK, zpow_neg, zpow_natCast, ← inv_pow, ENNReal.ofReal_pow (inv_nonneg.mpr hν.le),
    ENNReal.ofReal_inv_of_pos hν]

/-- P72 Theorem 1(1) for jointly pseudo-Lipschitz feedback, rank-free: a class average of a test reading the
    moments tracks its moving limit uniformly over a balanced box. -/
theorem vardim_feedback_balanced_rate (P : FeedbackPLProgram S T L p) (hf : Limits.PseudoLipschitz f Lf pf)
    (hR : 1 ≤ R) (c : C) {ε : ℝ} (hε : 0 < ε) (s : ℕ) :
    ∃ K : ℝ, 0 ≤ K ∧ ∀ n : C → ℕ, Balanced n R (minDim n) →
      law S n {W | ε ≤ |classAverage S T c n f W - S.classRowLimit T (minimumRatios n) c f|} ≤
        ENNReal.ofReal (K * (minDim n : ℝ) ^ (-(s : ℤ))) := by
  obtain ⟨K, hK, htail⟩ := feedback_balanced_centered_rate S P hf hR c (half_pos hε) s
  obtain ⟨N₀, hbias⟩ := feedback_balanced_mean_bias S P hf hR c (half_pos hε)
  let D : ℝ := (max 1 N₀ : ℕ)
  have hD : 0 ≤ D := Nat.cast_nonneg _
  refine ⟨K + D ^ s, add_nonneg hK (pow_nonneg hD s), fun n hbox => ?_⟩
  let a := (minDim n : ℝ) ^ (-(s : ℤ))
  have ha : 0 ≤ a := zpow_nonneg (Nat.cast_nonneg _) _
  by_cases hlarge : N₀ ≤ minDim n
  · have hb := hbias n hbox hlarge
    refine (measure_mono ?_).trans ((htail n (minDim n) hbox).trans ?_)
    · intro W hW
      let A := classAverage S T c n f
      let ℓ := S.classRowLimit T (minimumRatios n) c f
      let m := ∫ W', A W' ∂law S n
      change ε ≤ |A W - ℓ| at hW
      change ε / 2 ≤ |A W - m|
      change |m - ℓ| < ε / 2 at hb
      linarith [abs_sub_le (A W) m ℓ]
    · apply ENNReal.ofReal_le_ofReal
      exact mul_le_mul_of_nonneg_right (le_add_of_nonneg_right (pow_nonneg hD s)) ha
  · have hND : (minDim n : ℝ) ≤ D := by
      change (minDim n : ℝ) ≤ ((max 1 N₀ : ℕ) : ℝ)
      exact_mod_cast (le_trans (lt_of_not_ge hlarge).le (le_max_right 1 N₀))
    have hNpos : (0 : ℝ) < minDim n := zero_lt_one.trans_le hbox.one_le
    have hinv : a = ((minDim n : ℝ) ^ s)⁻¹ := by
      dsimp only [a]
      rw [zpow_neg, zpow_natCast]
    refine prob_le_one.trans (ENNReal.one_le_ofReal.mpr ?_)
    calc
      1 = (minDim n : ℝ) ^ s * a := by
        rw [hinv, mul_inv_cancel₀ (pow_pos hNpos s).ne']
      _ ≤ D ^ s * a := mul_le_mul_of_nonneg_right (pow_le_pow_left₀ hNpos.le hND s) ha
      _ ≤ (K + D ^ s) * a := mul_le_mul_of_nonneg_right (le_add_of_nonneg_left hK) ha

/-- P72 Theorem 1(3) for feedback programs: complete convergence to the moving limit along every box schedule
    with summable inverse minimum powers. -/
theorem vardim_feedback_balanced_complete (P : FeedbackPLProgram S T L p) (hf : Limits.PseudoLipschitz f Lf pf)
    (hR : 1 ≤ R) (c : C) (n : ℕ → C → ℕ) (hbox : ∀ m, Balanced (n m) R (minDim (n m))) {s : ℕ}
    (hs : (∑' m, ((minDim (n m) : ℝ≥0∞)⁻¹) ^ s) ≠ ∞) {ε : ℝ} (hε : 0 < ε) :
    (∑' m, law S (n m)
      {W | ε ≤ |classAverage S T c (n m) f W - S.classRowLimit T (minimumRatios (n m)) c f|}) ≠ ⊤ := by
  obtain ⟨K, hK, htail⟩ := vardim_feedback_balanced_rate S P hf hR c hε s
  refine tsum_ne_top_of_mul_bound (K := ENNReal.ofReal K) ENNReal.ofReal_ne_top hs fun m => ?_
  have hpos : (0 : ℝ) < minDim (n m) := zero_lt_one.trans_le (hbox m).one_le
  simpa only [ofReal_mul_zpow_neg hK hpos, ENNReal.ofReal_natCast] using htail (n m) (hbox m)

/-- P72 Theorem 1(3) for feedback programs: under every coupling, a.s. tracking of the moving limit along those
    schedules. -/
theorem vardim_feedback_as_of_summable (P : FeedbackPLProgram S T L p) (hf : Limits.PseudoLipschitz f Lf pf)
    (hR : 1 ≤ R) (c : C) (n : ℕ → C → ℕ) (hbox : ∀ m, Balanced (n m) R (minDim (n m))) {s : ℕ}
    (hs : (∑' m, ((minDim (n m) : ℝ≥0∞)⁻¹) ^ s) ≠ ∞)
    {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ m, Ω → WIdx S (n m) → ℝ)
    (hW : ∀ m, Measurable (W m)) (hlaw : ∀ m, μ.map (W m) = law S (n m)) :
    ∀ᵐ ω ∂μ, Tendsto (fun m => classAverage S T c (n m) f (W m ω) -
      S.classRowLimit T (minimumRatios (n m)) c f) atTop (𝓝 0) := by
  refine ProgramsAS.ae_tendsto_of_summable (μ := fun m => law S (n m))
    (X := fun m w => classAverage S T c (n m) f w - S.classRowLimit T (minimumRatios (n m)) c f)
    (c := 0) ?_ μ W hW hlaw
  intro ε hε
  simpa only [sub_zero] using vardim_feedback_balanced_complete S P hf hR c n hbox hs hε

/-- P72 Proposition 19 for feedback programs: with one experiment per box profile under any coupling, a.s. the
    class average tracks its moving limit uniformly in the minimum width. -/
theorem vardim_feedback_as_balanced_profiles (P : FeedbackPLProgram S T L p) (hf : Limits.PseudoLipschitz f Lf pf)
    (hR : 1 ≤ R) (c : C) {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    (W : ∀ n : {n : C → ℕ // Balanced n R (minDim n)}, Ω → WIdx S n.val → ℝ)
    (hW : ∀ n, Measurable (W n)) (hlaw : ∀ n, μ.map (W n) = law S n.val) :
    ∀ᵐ ω ∂μ, ∀ ε > (0 : ℝ), ∃ N : ℕ, ∀ n : {n : C → ℕ // Balanced n R (minDim n)}, N ≤ minDim n.val →
      |classAverage S T c n.val f (W n ω) - S.classRowLimit T (minimumRatios n.val) c f| < ε := by
  let error (n : C → ℕ) (w : WIdx S n → ℝ) := |classAverage S T c n f w - S.classRowLimit T (minimumRatios n) c f|
  refine ae_uniform_of_balanced_tails hR μ (fun n ω => error n.val (W n ω)) fun ε hε => ?_
  obtain ⟨K, hK, htail⟩ := vardim_feedback_balanced_rate S P hf hR c hε (Fintype.card C + 1)
  refine ⟨ENNReal.ofReal K, ENNReal.ofReal_ne_top, fun n => ?_⟩
  have hpos : (0 : ℝ) < minDim n.val := zero_lt_one.trans_le n.property.one_le
  refine ((Measure.le_map_apply (hW n).aemeasurable {w | ε ≤ error n.val w}).trans_eq (by rw [hlaw n])).trans ?_
  simpa only [ofReal_mul_zpow_neg hK hpos, ENNReal.ofReal_natCast] using htail n.val n.property

omit [Nonempty C] [DecidableEq C] in
/-- Ratios `n_c / w → ρ_c > 0` eventually put the schedule in a box whose minimum is at least `a w`. -/
theorem eventually_balanced_minDim [Nonempty C] {ρ : C → ℝ} (hρ : ∀ c, 0 < ρ c) {n : ℕ → C → ℕ} {w : ℕ → ℝ}
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / w m) atTop (𝓝 (ρ c))) :
    ∃ R a : ℝ, 0 < a ∧ ∀ᶠ m in atTop, Balanced (n m) R (minDim (n m)) ∧ 0 < w m ∧ a * w m ≤ minDim (n m) := by
  obtain ⟨lo, _, hlo⟩ := Finset.exists_min_image Finset.univ ρ Finset.univ_nonempty
  obtain ⟨hi, _, hhi⟩ := Finset.exists_max_image Finset.univ ρ Finset.univ_nonempty
  have hlohi : ρ lo ≤ ρ hi := hhi lo (Finset.mem_univ _)
  refine ⟨4 * ρ hi / ρ lo, ρ lo / 2, half_pos (hρ lo), ?_⟩
  have hev : ∀ᶠ m in atTop, ∀ c, (n m c : ℝ) / w m ∈ Set.Ioo (ρ c / 2) (2 * ρ c) :=
    eventually_all.2 fun c => (hn c).eventually (Ioo_mem_nhds (by linarith [hρ c]) (by linarith [hρ c]))
  filter_upwards [hev] with m h
  obtain ⟨c₀, _, hc₀⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty (n m)
  have hmin : (minDim (n m) : ℝ) = n m c₀ := congrArg Nat.cast hc₀
  -- A positive ratio forces a positive denominator.
  have hw : 0 < w m := by
    by_contra! hw
    linarith [(h c₀).1, hρ c₀, div_nonpos_of_nonneg_of_nonpos (Nat.cast_nonneg (n m c₀)) hw]
  have hlow (c : C) : ρ c / 2 * w m < n m c := (lt_div_iff₀ hw).1 (h c).1
  have ha : ρ lo / 2 * w m ≤ minDim (n m) := by
    rw [hmin]
    refine le_trans (mul_le_mul_of_nonneg_right ?_ hw.le) (hlow c₀).le
    linarith [hlo c₀ (Finset.mem_univ _)]
  have hpos : 0 < n m c₀ := by exact_mod_cast (mul_pos (half_pos (hρ c₀)) hw).trans (hlow c₀)
  refine ⟨⟨?_, ?_, fun c => ?_, fun c => ?_⟩, hw, ha⟩
  · rw [hmin]
    exact_mod_cast hpos
  · rw [le_div_iff₀ (hρ lo)]
    linarith [hρ lo]
  · exact_mod_cast (Finset.inf'_le (n m) (Finset.mem_univ c) : minDim (n m) ≤ n m c)
  · calc
      (n m c : ℝ) ≤ 2 * ρ hi * w m := ((div_lt_iff₀ hw).1 (h c).2).le.trans
        (mul_le_mul_of_nonneg_right (by linarith [hhi c (Finset.mem_univ _)]) hw.le)
      _ = 4 * ρ hi / ρ lo * (ρ lo / 2 * w m) := by
        field_simp [(hρ lo).ne']
        ring
      _ ≤ _ := mul_le_mul_of_nonneg_left ha (div_pos (by linarith [hρ lo]) (hρ lo)).le

/-- A3a for feedback programs, rank-free: along a schedule with ratios `n_c / w → ρ_c > 0` and summable `w^(-s)`,
    complete convergence to the limit at ρ (TP3 [A:356-399] beyond proportional widths). -/
theorem vardim_feedback_complete_of_ratio (P : FeedbackPLProgram S T L p) (hf : Limits.PseudoLipschitz f Lf pf)
    (c : C) {ρ : C → ℝ} (hρ : ∀ c, 0 < ρ c) (n : ℕ → C → ℕ) {w : ℕ → ℝ}
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / w m) atTop (𝓝 (ρ c))) {s : ℕ}
    (hs : (∑' m, ((ENNReal.ofReal (w m))⁻¹) ^ s) ≠ ∞) {ε : ℝ} (hε : 0 < ε) :
    (∑' m, law S (n m) {W | ε ≤ |classAverage S T c (n m) f W - S.classRowLimit T ρ c f|}) ≠ ⊤ := by
  obtain ⟨R, a, ha, hev⟩ := eventually_balanced_minDim hρ hn
  obtain ⟨m₀, hm₀⟩ := hev.exists
  have hR : 1 ≤ R := hm₀.1.R_one_le
  obtain ⟨K, hK, htail⟩ := vardim_feedback_balanced_rate S P hf hR c (half_pos hε) s
  -- The limit at the ratios to `w` tends to the limit at ρ.
  have hlim : Tendsto (fun m => S.classRowLimit T (fun d => (n m d : ℝ) / w m) c f) atTop
      (𝓝 (S.classRowLimit T ρ c f)) := (P.classRowLimit_continuousAt hf c hρ).tendsto.comp (tendsto_pi_nhds.2 hn)
  obtain ⟨N, hN⟩ := eventually_atTop.1 (hev.and (hlim.eventually (Metric.ball_mem_nhds _ (half_pos hε))))
  let bad (m : ℕ) := law S (n m) {W | ε ≤ |classAverage S T c (n m) f W - S.classRowLimit T ρ c f|}
  have hbound (m : ℕ) : bad (m + N) ≤
      (ENNReal.ofReal K * ENNReal.ofReal a⁻¹ ^ s) * ((ENNReal.ofReal (w (m + N)))⁻¹) ^ s := by
    obtain ⟨⟨hbal, hw, haw⟩, hball⟩ := hN (m + N) (Nat.le_add_left N m)
    have hmin : (0 : ℝ) < minDim (n (m + N)) := zero_lt_one.trans_le hbal.one_le
    -- Only the ratios enter the limit, so the moving limit is the limit at the ratios to `w`.
    have hr : minimumRatios (n (m + N)) = fun d => w (m + N) / minDim (n (m + N)) * ((n (m + N) d : ℝ) / w (m + N)) :=
      funext fun d => by
        simp only [minimumRatios]
        field_simp [hw.ne', hmin.ne']
    have hmove : |S.classRowLimit T (minimumRatios (n (m + N))) c f - S.classRowLimit T ρ c f| < ε / 2 := by
      rw [hr, S.classRowLimit_smul (div_pos hw hmin).ne', ← Real.dist_eq]
      exact hball
    have hinv : ((minDim (n (m + N)) : ℝ≥0∞))⁻¹ ≤ ENNReal.ofReal a⁻¹ * (ENNReal.ofReal (w (m + N)))⁻¹ := by
      rw [← ENNReal.ofReal_natCast, ← ENNReal.ofReal_inv_of_pos hmin, ← ENNReal.ofReal_inv_of_pos hw,
        ← ENNReal.ofReal_mul (inv_nonneg.2 ha.le), ← mul_inv]
      exact ENNReal.ofReal_le_ofReal (inv_anti₀ (mul_pos ha hw) haw)
    calc
      bad (m + N) ≤ law S (n (m + N)) {W | ε / 2 ≤
          |classAverage S T c (n (m + N)) f W - S.classRowLimit T (minimumRatios (n (m + N))) c f|} :=
        measure_mono fun W hW => by
          change ε ≤ |_ - _| at hW
          change ε / 2 ≤ |_ - _|
          linarith [abs_sub_le (classAverage S T c (n (m + N)) f W)
            (S.classRowLimit T (minimumRatios (n (m + N))) c f) (S.classRowLimit T ρ c f)]
      _ ≤ ENNReal.ofReal K * ((minDim (n (m + N)) : ℝ≥0∞)⁻¹) ^ s :=
        (htail _ hbal).trans_eq (by rw [ofReal_mul_zpow_neg hK hmin, ENNReal.ofReal_natCast])
      _ ≤ ENNReal.ofReal K * (ENNReal.ofReal a⁻¹ * (ENNReal.ofReal (w (m + N)))⁻¹) ^ s := by gcongr
      _ = _ := by rw [mul_pow, mul_assoc]
  -- The finitely many early profiles do not affect summability.
  change (∑' m, bad m) ≠ ⊤
  rw [← ENNReal.summable.sum_add_tsum_nat_add' (k := N)]
  refine ENNReal.add_ne_top.2 ⟨ENNReal.sum_ne_top.2 fun m _ => measure_ne_top _ _, ?_⟩
  exact tsum_ne_top_of_mul_bound (ENNReal.mul_ne_top ENNReal.ofReal_ne_top (ENNReal.pow_ne_top ENNReal.ofReal_ne_top))
    (ne_top_of_le_ne_top hs (ENNReal.tsum_comp_le_tsum_of_injective (add_left_injective N) _)) hbound

/-- A3a for feedback programs: under every coupling, a.s. convergence to the limit at ρ along those schedules. -/
theorem vardim_feedback_as_of_ratio (P : FeedbackPLProgram S T L p) (hf : Limits.PseudoLipschitz f Lf pf)
    (c : C) {ρ : C → ℝ} (hρ : ∀ c, 0 < ρ c) (n : ℕ → C → ℕ) {w : ℕ → ℝ}
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / w m) atTop (𝓝 (ρ c))) {s : ℕ}
    (hs : (∑' m, ((ENNReal.ofReal (w m))⁻¹) ^ s) ≠ ∞)
    {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ m, Ω → WIdx S (n m) → ℝ)
    (hW : ∀ m, Measurable (W m)) (hlaw : ∀ m, μ.map (W m) = law S (n m)) :
    ∀ᵐ ω ∂μ, Tendsto (fun m => classAverage S T c (n m) f (W m ω)) atTop (𝓝 (S.classRowLimit T ρ c f)) :=
  ProgramsAS.ae_tendsto_of_summable (X := fun m w => classAverage S T c (n m) f w)
    (fun _ hε => vardim_feedback_complete_of_ratio S P hf c hρ n hn hs hε) μ W hW hlaw

/-! ### Moment-free programs: the history test of the program without its moment maps -/

omit [Fintype C] [Nonempty C] in
/-- A moment-free program's executed average is the class average of the history test without moment maps. -/
theorem PLProgram.classAverage_dropMoments (P : PLProgram S T L p) (n : C → ℕ) (c : C)
    (W : WIdx S.dropMoments n → ℝ) :
    classAverage S.dropMoments T c n (fun v => ψ fun t => v (Fin.natAdd T t)) W = executedAverage S n c ψ W := by
  calc
    _ = empiricalAverage S.dropMoments n (execute S.dropMoments n W T) c ψ := by
      simp only [classAverage, empiricalAverage, classRows, Fin.append_right]
    _ = _ := congrArg (fun G : Fin T → ℕ → ℝ => empiricalAverage S n G c ψ)
      (execute_dropMoments S P.momentFree n W le_rfl)

omit [Fintype C] [Nonempty C] in
/-- A moment-free program's limit is the class-row limit of the history test without moment maps. -/
theorem PLProgram.classRowLimit_dropMoments (P : PLProgram S T L p) (ρ : C → ℝ) (c : C) :
    S.dropMoments.classRowLimit T ρ c (fun v => ψ fun t => v (Fin.natAdd T t)) = S.realLimit ρ c ψ := by
  unfold Spec.classRowLimit
  simp only [Fin.append_right]
  exact S.realLimit_congr_input ρ _ _ (fun i hi u => by
    change S.σ i * S.φ i _ u = S.σ i * S.φ i 0 u
    rw [P.momentFree i hi _ 0]) c ψ

/-- P72 Theorem 1(1) uniformly tracks the moving expectation of a fixed same-class pseudo-Lipschitz test. -/
theorem vardim_balanced_rate (P : PLProgram S T L p) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
    (hR : 1 ≤ R) (c : C) {ε : ℝ} (hε : 0 < ε) (s : ℕ) :
    ∃ K : ℝ, 0 ≤ K ∧ ∀ n : C → ℕ,
      Balanced n R (minDim n) →
      law S n {W | ε ≤ |executedAverage S n c ψ W - S.realLimit (minimumRatios n) c ψ|} ≤
        ENNReal.ofReal (K * (minDim n : ℝ) ^ (-(s : ℤ))) := by
  have h := vardim_feedback_balanced_rate S.dropMoments P.dropMoments
    (pseudoLipschitz_comp_natAdd hψ.abs_const (abs_nonneg Lψ)) hR c hε s
  simp only [P.classAverage_dropMoments, P.classRowLimit_dropMoments] at h
  exact h

/-- P72 Theorem 1(3) gives complete convergence to the moving expectation of a fixed same-class pseudo-Lipschitz test. -/
theorem vardim_balanced_complete (P : PLProgram S T L p) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
    (hR : 1 ≤ R) (c : C) (n : ℕ → C → ℕ) (hbox : ∀ m, Balanced (n m) R (minDim (n m))) {s : ℕ}
    (hs : (∑' m, ((minDim (n m) : ℝ≥0∞)⁻¹) ^ s) ≠ ∞) {ε : ℝ} (hε : 0 < ε) :
    (∑' m, law S (n m)
      {W | ε ≤ |executedAverage S (n m) c ψ W - S.realLimit (minimumRatios (n m)) c ψ|}) ≠ ⊤ := by
  have h := vardim_feedback_balanced_complete S.dropMoments P.dropMoments
    (pseudoLipschitz_comp_natAdd hψ.abs_const (abs_nonneg Lψ)) hR c n hbox hs hε
  simp only [P.classAverage_dropMoments, P.classRowLimit_dropMoments] at h
  exact h

/-- P72 Theorem 1(3) gives a.s. tracking of the moving expectation of a fixed same-class pseudo-Lipschitz test. -/
theorem vardim_balanced_as_of_summable (P : PLProgram S T L p) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
    (hR : 1 ≤ R) (c : C) (n : ℕ → C → ℕ) (hbox : ∀ m, Balanced (n m) R (minDim (n m))) {s : ℕ}
    (hs : (∑' m, ((minDim (n m) : ℝ≥0∞)⁻¹) ^ s) ≠ ∞)
    {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ m, Ω → WIdx S (n m) → ℝ)
    (hW : ∀ m, Measurable (W m)) (hlaw : ∀ m, μ.map (W m) = law S (n m)) :
    ∀ᵐ ω ∂μ, Tendsto (fun m => executedAverage S (n m) c ψ (W m ω) -
      S.realLimit (minimumRatios (n m)) c ψ) atTop (𝓝 0) := by
  filter_upwards [vardim_feedback_as_of_summable S.dropMoments P.dropMoments
    (pseudoLipschitz_comp_natAdd hψ.abs_const (abs_nonneg Lψ)) hR c n hbox hs μ W hW hlaw] with ω h
  exact h.congr fun m =>
    congrArg₂ (· - ·) (P.classAverage_dropMoments _ _ _ _) (P.classRowLimit_dropMoments _ _ _)

#print axioms vardim_feedback_balanced_rate
#print axioms vardim_feedback_balanced_complete
#print axioms vardim_feedback_as_of_summable
#print axioms vardim_feedback_as_balanced_profiles
#print axioms vardim_feedback_complete_of_ratio
#print axioms vardim_feedback_as_of_ratio
#print axioms vardim_balanced_rate
#print axioms vardim_balanced_complete
#print axioms vardim_balanced_as_of_summable

end TensorEngine.VardimReal
