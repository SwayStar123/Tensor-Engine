import TensorEngine.Proofs.VardimRate.BalancedBias
import TensorEngine.Proofs.VardimRate.BalancedConcentration
import TensorEngine.Proofs.VardimRate.Summability

open Filter MeasureTheory Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal

open VardimRate ProgramsModes

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (S : Spec C)
    {T p pψ : ℕ} {L Lψ R : ℝ} {ψ : (Fin T → ℝ) → ℝ}
    {pf : ℕ} {Lf : ℝ} {f : (Fin (T + T) → ℝ) → ℝ}

/-- P72 Theorem 1(1) for jointly pseudo-Lipschitz feedback, rank-free: a class average of a test reading the
    moments tracks its moving limit uniformly over a balanced box. -/
theorem vardim_feedback_balanced_rate (P : FeedbackPLProgram S T L p) (hf : Limits.PseudoLipschitz f Lf pf)
    (c : C) {ε : ℝ} (hε : 0 < ε) (s : ℕ) :
    ∃ K : ℝ, 0 ≤ K ∧ ∀ n : C → ℕ, Balanced n R (minDim n) →
      law S n {W | ε ≤ |classAverage S T c n f W - S.classRowLimit T (minimumRatios n) c f|} ≤
        ENNReal.ofReal (K * (minDim n : ℝ) ^ (-(s : ℤ))) := by
  by_cases hR : 1 ≤ R
  swap
  · exact ⟨0, le_rfl, fun n hn => absurd hn.R_one_le hR⟩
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

omit [DecidableEq C] in
/-- A box rate of order s sums along every box schedule with Σ (min n)⁻ˢ < ∞. -/
theorem tsum_ne_top_of_box_rate {bad : (C → ℕ) → ℝ≥0∞} {K : ℝ} (hK : 0 ≤ K) {s : ℕ}
    (h : ∀ n, Balanced n R (minDim n) → bad n ≤ ENNReal.ofReal (K * (minDim n : ℝ) ^ (-(s : ℤ))))
    (n : ℕ → C → ℕ) (hbox : ∀ m, Balanced (n m) R (minDim (n m)))
    (hs : (∑' m, ((minDim (n m) : ℝ≥0∞)⁻¹) ^ s) ≠ ∞) : (∑' m, bad (n m)) ≠ ⊤ :=
  tsum_ne_top_of_mul_bound ENNReal.ofReal_ne_top hs fun m => by
    simpa only [ofReal_mul_zpow_neg hK (zero_lt_one.trans_le (hbox m).one_le), ENNReal.ofReal_natCast] using
      h _ (hbox m)

omit [DecidableEq C] in
/-- A box rate of order s at every tolerance gives a.s. convergence to 0 under every coupling of a box schedule with
    Σ (min n)⁻ˢ < ∞. -/
theorem ae_tendsto_of_box_rate {X : ∀ n : C → ℕ, (WIdx S n → ℝ) → ℝ} {s : ℕ}
    (h : ∀ ε > 0, ∃ K : ℝ, 0 ≤ K ∧ ∀ n, Balanced n R (minDim n) →
      law S n {W | ε ≤ |X n W|} ≤ ENNReal.ofReal (K * (minDim n : ℝ) ^ (-(s : ℤ))))
    (n : ℕ → C → ℕ) (hbox : ∀ m, Balanced (n m) R (minDim (n m)))
    (hs : (∑' m, ((minDim (n m) : ℝ≥0∞)⁻¹) ^ s) ≠ ∞)
    {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ m, Ω → WIdx S (n m) → ℝ)
    (hW : ∀ m, Measurable (W m)) (hlaw : ∀ m, μ.map (W m) = law S (n m)) :
    ∀ᵐ ω ∂μ, Tendsto (fun m => X (n m) (W m ω)) atTop (𝓝 0) :=
  ProgramsAS.ae_tendsto_of_summable (μ := fun m => law S (n m)) (X := fun m => X (n m)) (fun ε hε => by
    obtain ⟨K, hK, hb⟩ := h ε hε
    simpa only [sub_zero] using tsum_ne_top_of_box_rate hK hb n hbox hs) μ W hW hlaw

/-- P72 Theorem 1(3) for feedback programs: complete convergence to the moving limit along every box schedule
    with summable inverse minimum powers. -/
theorem vardim_feedback_balanced_complete (P : FeedbackPLProgram S T L p) (hf : Limits.PseudoLipschitz f Lf pf)
    (c : C) (n : ℕ → C → ℕ) (hbox : ∀ m, Balanced (n m) R (minDim (n m))) {s : ℕ}
    (hs : (∑' m, ((minDim (n m) : ℝ≥0∞)⁻¹) ^ s) ≠ ∞) {ε : ℝ} (hε : 0 < ε) :
    (∑' m, law S (n m)
      {W | ε ≤ |classAverage S T c (n m) f W - S.classRowLimit T (minimumRatios (n m)) c f|}) ≠ ⊤ := by
  obtain ⟨K, hK, htail⟩ := vardim_feedback_balanced_rate S P hf c hε s
  exact tsum_ne_top_of_box_rate (bad := fun n => law S n
    {W | ε ≤ |classAverage S T c n f W - S.classRowLimit T (minimumRatios n) c f|}) hK htail n hbox hs

/-- P72 Theorem 1(3) for feedback programs: under every coupling, a.s. tracking of the moving limit along those
    schedules. -/
theorem vardim_feedback_as_of_summable (P : FeedbackPLProgram S T L p) (hf : Limits.PseudoLipschitz f Lf pf)
    (c : C) (n : ℕ → C → ℕ) (hbox : ∀ m, Balanced (n m) R (minDim (n m))) {s : ℕ}
    (hs : (∑' m, ((minDim (n m) : ℝ≥0∞)⁻¹) ^ s) ≠ ∞)
    {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ m, Ω → WIdx S (n m) → ℝ)
    (hW : ∀ m, Measurable (W m)) (hlaw : ∀ m, μ.map (W m) = law S (n m)) :
    ∀ᵐ ω ∂μ, Tendsto (fun m => classAverage S T c (n m) f (W m ω) -
      S.classRowLimit T (minimumRatios (n m)) c f) atTop (𝓝 0) :=
  ae_tendsto_of_box_rate S (X := fun n W => classAverage S T c n f W - S.classRowLimit T (minimumRatios n) c f)
    (fun _ hε => vardim_feedback_balanced_rate S P hf c hε s) n hbox hs μ W hW hlaw

/-- P72 Proposition 19 for feedback programs: with one experiment per box profile under any coupling, a.s. the
    class average tracks its moving limit uniformly in the minimum width. -/
theorem vardim_feedback_as_balanced_profiles (P : FeedbackPLProgram S T L p) (hf : Limits.PseudoLipschitz f Lf pf)
    (hR : 1 ≤ R) (c : C) {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    (W : ∀ n : {n : C → ℕ // Balanced n R (minDim n)}, Ω → WIdx S n.val → ℝ)
    (hW : ∀ n, Measurable (W n)) (hlaw : ∀ n, μ.map (W n) = law S n.val) :
    ∀ᵐ ω ∂μ, ∀ ε > (0 : ℝ), ∃ N : ℕ, ∀ n : {n : C → ℕ // Balanced n R (minDim n)},
      N ≤ minDim n.val →
        |classAverage S T c n.val f (W n ω) - S.classRowLimit T (minimumRatios n.val) c f| < ε := by
  let error (n : C → ℕ) (w : WIdx S n → ℝ) :=
    |classAverage S T c n f w - S.classRowLimit T (minimumRatios n) c f|
  refine ae_uniform_of_profile_tails (balanced_profile_sum R hR _ (Nat.lt_succ_self _)) μ
    (fun n ω => error n.val (W n ω)) fun ε hε => ?_
  obtain ⟨K, hK, htail⟩ := vardim_feedback_balanced_rate S P hf c hε (Fintype.card C + 1)
  refine ⟨ENNReal.ofReal K, ENNReal.ofReal_ne_top, fun n => ?_⟩
  have hpos : (0 : ℝ) < minDim n.val := zero_lt_one.trans_le n.property.one_le
  refine ((Measure.le_map_apply (hW n).aemeasurable {w | ε ≤ error n.val w}).trans_eq (by rw [hlaw n])).trans ?_
  simpa only [ofReal_mul_zpow_neg hK hpos, ENNReal.ofReal_natCast] using htail n.val n.property

/-- Finitely many early terms do not affect summability. -/
theorem tsum_ne_top_of_eventually_le {a b : ℕ → ℝ≥0∞} (ha : ∀ m, a m ≠ ∞) (hab : ∀ᶠ m in atTop, a m ≤ b m)
    (hb : ∑' m, b m ≠ ∞) : ∑' m, a m ≠ ∞ := by
  obtain ⟨N, hN⟩ := eventually_atTop.1 hab
  rw [← ENNReal.summable.sum_add_tsum_nat_add' (k := N)]
  refine ENNReal.add_ne_top.2 ⟨ENNReal.sum_ne_top.2 fun m _ => ha m, ?_⟩
  exact ne_top_of_le_ne_top hb ((ENNReal.tsum_le_tsum fun m => hN (m + N) (Nat.le_add_left N m)).trans
    (ENNReal.tsum_comp_le_tsum_of_injective (add_left_injective N) _))

omit [DecidableEq C] in
/-- Tails of order s in the minimum width are tails of order s in any normaliser w with eventually a w ≤ min n. -/
theorem tail_le_of_minDim {n : ℕ → C → ℕ} {w : ℕ → ℝ} {bad : ℕ → ℝ≥0∞} {K a : ℝ} (hK : 0 ≤ K) (ha : 0 < a)
    {s : ℕ} (h : ∀ᶠ m in atTop, 0 < w m ∧ a * w m ≤ minDim (n m) ∧
      bad m ≤ ENNReal.ofReal (K * (minDim (n m) : ℝ) ^ (-(s : ℤ)))) :
    ∃ K' : ℝ≥0∞, K' ≠ ∞ ∧ ∀ᶠ m in atTop, bad m ≤ K' * ((ENNReal.ofReal (w m))⁻¹) ^ s := by
  refine ⟨ENNReal.ofReal K * ENNReal.ofReal a⁻¹ ^ s,
    ENNReal.mul_ne_top ENNReal.ofReal_ne_top (ENNReal.pow_ne_top ENNReal.ofReal_ne_top), ?_⟩
  filter_upwards [h] with m ⟨hw, haw, hb⟩
  have hmin : (0 : ℝ) < minDim (n m) := (mul_pos ha hw).trans_le haw
  have hinv : ((minDim (n m) : ℝ≥0∞))⁻¹ ≤ ENNReal.ofReal a⁻¹ * (ENNReal.ofReal (w m))⁻¹ := by
    rw [← ENNReal.ofReal_natCast, ← ENNReal.ofReal_inv_of_pos hmin, ← ENNReal.ofReal_inv_of_pos hw,
      ← ENNReal.ofReal_mul (inv_nonneg.2 ha.le), ← mul_inv]
    exact ENNReal.ofReal_le_ofReal (inv_anti₀ (mul_pos ha hw) haw)
  calc
    _ ≤ ENNReal.ofReal K * ((minDim (n m) : ℝ≥0∞)⁻¹) ^ s :=
      hb.trans_eq (by rw [ofReal_mul_zpow_neg hK hmin, ENNReal.ofReal_natCast])
    _ ≤ ENNReal.ofReal K * (ENNReal.ofReal a⁻¹ * (ENNReal.ofReal (w m))⁻¹) ^ s := by gcongr
    _ = _ := by rw [mul_pow, mul_assoc]

/-- Along ratios `n_c / w → ρ_c > 0`, the limit at the profile's own ratios tends to the limit at ρ. -/
theorem classRowLimit_minimumRatios_tendsto (P : FeedbackPLProgram S T L p) (hf : Limits.PseudoLipschitz f Lf pf)
    (c : C) {ρ : C → ℝ} (hρ : ∀ c, 0 < ρ c) (n : ℕ → C → ℕ) {w : ℕ → ℝ}
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / w m) atTop (𝓝 (ρ c))) :
    Tendsto (fun m => S.classRowLimit T (minimumRatios (n m)) c f) atTop (𝓝 (S.classRowLimit T ρ c f)) := by
  obtain ⟨R, a, -, hev⟩ := eventually_balanced_minDim hρ hn
  refine ((P.classRowLimit_continuousAt hf c hρ).tendsto.comp (tendsto_pi_nhds.2 hn)).congr' ?_
  filter_upwards [hev] with m ⟨hbal, hw, _⟩
  have hmin : (0 : ℝ) < minDim (n m) := zero_lt_one.trans_le hbal.one_le
  -- Only the ratios enter the limit, so the limit at the ratios to `w` is the moving limit.
  have hr : minimumRatios (n m) = fun d => w m / minDim (n m) * ((n m d : ℝ) / w m) :=
    funext fun d => by
      simp only [minimumRatios]
      field_simp [hw.ne', hmin.ne']
  rw [Function.comp_apply, hr, S.classRowLimit_smul (div_pos hw hmin).ne']

/-- Along ratios `n_c / w → ρ_c > 0`, deviations from the limit at ρ are eventually `O(w^(-s))` at every order. -/
theorem feedback_ratio_tail (P : FeedbackPLProgram S T L p) (hf : Limits.PseudoLipschitz f Lf pf)
    (c : C) {ρ : C → ℝ} (hρ : ∀ c, 0 < ρ c) (n : ℕ → C → ℕ) {w : ℕ → ℝ}
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / w m) atTop (𝓝 (ρ c))) {ε : ℝ} (hε : 0 < ε) (s : ℕ) :
    ∃ K : ℝ≥0∞, K ≠ ∞ ∧ ∀ᶠ m in atTop,
      law S (n m) {W | ε ≤ |classAverage S T c (n m) f W - S.classRowLimit T ρ c f|} ≤
        K * ((ENNReal.ofReal (w m))⁻¹) ^ s := by
  obtain ⟨R, a, ha, hev⟩ := eventually_balanced_minDim hρ hn
  obtain ⟨K, hK, htail⟩ := vardim_feedback_balanced_rate S P hf c (half_pos hε) s
  refine tail_le_of_minDim (n := n) hK ha ?_
  filter_upwards [hev, (classRowLimit_minimumRatios_tendsto S P hf c hρ n hn).eventually
    (Metric.ball_mem_nhds _ (half_pos hε))] with m ⟨hbal, hw, haw⟩ hmove
  rw [Real.dist_eq] at hmove
  refine ⟨hw, haw, (measure_mono fun W hW => ?_).trans (htail _ hbal)⟩
  change ε ≤ |_ - _| at hW
  change ε / 2 ≤ |_ - _|
  linarith [abs_sub_le (classAverage S T c (n m) f W) (S.classRowLimit T (minimumRatios (n m)) c f)
    (S.classRowLimit T ρ c f)]

/-- A3a for feedback programs, rank-free: along a schedule with ratios `n_c / w → ρ_c > 0` and summable `w^(-s)`,
    complete convergence to the limit at ρ (TP3 [A:356-399] beyond proportional widths). -/
theorem vardim_feedback_complete_of_ratio (P : FeedbackPLProgram S T L p) (hf : Limits.PseudoLipschitz f Lf pf)
    (c : C) {ρ : C → ℝ} (hρ : ∀ c, 0 < ρ c) (n : ℕ → C → ℕ) {w : ℕ → ℝ}
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / w m) atTop (𝓝 (ρ c))) {s : ℕ}
    (hs : (∑' m, ((ENNReal.ofReal (w m))⁻¹) ^ s) ≠ ∞) {ε : ℝ} (hε : 0 < ε) :
    (∑' m, law S (n m) {W | ε ≤ |classAverage S T c (n m) f W - S.classRowLimit T ρ c f|}) ≠ ⊤ := by
  obtain ⟨K, hK, htail⟩ := feedback_ratio_tail S P hf c hρ n hn hε s
  refine tsum_ne_top_of_eventually_le (fun m => measure_ne_top _ _) htail ?_
  rw [ENNReal.tsum_mul_left]
  exact ENNReal.mul_ne_top hK hs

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
    (c : C) {ε : ℝ} (hε : 0 < ε) (s : ℕ) :
    ∃ K : ℝ, 0 ≤ K ∧ ∀ n : C → ℕ,
      Balanced n R (minDim n) →
      law S n {W | ε ≤ |executedAverage S n c ψ W - S.realLimit (minimumRatios n) c ψ|} ≤
        ENNReal.ofReal (K * (minDim n : ℝ) ^ (-(s : ℤ))) := by
  have h := vardim_feedback_balanced_rate (R := R) S.dropMoments P.dropMoments
    (pseudoLipschitz_comp_natAdd hψ.abs_const (abs_nonneg Lψ)) c hε s
  simp only [P.classAverage_dropMoments, P.classRowLimit_dropMoments] at h
  exact h

/-- P72 Theorem 1(3): complete convergence to the moving expectation of a fixed same-class pseudo-Lipschitz test. -/
theorem vardim_balanced_complete (P : PLProgram S T L p) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
    (c : C) (n : ℕ → C → ℕ) (hbox : ∀ m, Balanced (n m) R (minDim (n m))) {s : ℕ}
    (hs : (∑' m, ((minDim (n m) : ℝ≥0∞)⁻¹) ^ s) ≠ ∞) {ε : ℝ} (hε : 0 < ε) :
    (∑' m, law S (n m)
      {W | ε ≤ |executedAverage S (n m) c ψ W - S.realLimit (minimumRatios (n m)) c ψ|}) ≠ ⊤ := by
  have h := vardim_feedback_balanced_complete S.dropMoments P.dropMoments
    (pseudoLipschitz_comp_natAdd hψ.abs_const (abs_nonneg Lψ)) c n hbox hs hε
  simp only [P.classAverage_dropMoments, P.classRowLimit_dropMoments] at h
  exact h

/-- P72 Theorem 1(3) gives a.s. tracking of the moving expectation of a fixed same-class pseudo-Lipschitz test. -/
theorem vardim_balanced_as_of_summable (P : PLProgram S T L p) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
    (c : C) (n : ℕ → C → ℕ) (hbox : ∀ m, Balanced (n m) R (minDim (n m))) {s : ℕ}
    (hs : (∑' m, ((minDim (n m) : ℝ≥0∞)⁻¹) ^ s) ≠ ∞)
    {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ m, Ω → WIdx S (n m) → ℝ)
    (hW : ∀ m, Measurable (W m)) (hlaw : ∀ m, μ.map (W m) = law S (n m)) :
    ∀ᵐ ω ∂μ, Tendsto (fun m => executedAverage S (n m) c ψ (W m ω) -
      S.realLimit (minimumRatios (n m)) c ψ) atTop (𝓝 0) := by
  filter_upwards [vardim_feedback_as_of_summable S.dropMoments P.dropMoments
    (pseudoLipschitz_comp_natAdd hψ.abs_const (abs_nonneg Lψ)) c n hbox hs μ W hW hlaw] with ω h
  exact h.congr fun m =>
    congrArg₂ (· - ·) (P.classAverage_dropMoments _ _ _ _) (P.classRowLimit_dropMoments _ _ _)

#print axioms vardim_feedback_balanced_rate
#print axioms tsum_ne_top_of_box_rate
#print axioms ae_tendsto_of_box_rate
#print axioms tail_le_of_minDim
#print axioms vardim_feedback_balanced_complete
#print axioms vardim_feedback_as_of_summable
#print axioms vardim_feedback_as_balanced_profiles
#print axioms feedback_ratio_tail
#print axioms vardim_feedback_complete_of_ratio
#print axioms vardim_feedback_as_of_ratio
#print axioms vardim_balanced_rate
#print axioms vardim_balanced_complete
#print axioms vardim_balanced_as_of_summable

end TensorEngine.VardimReal
