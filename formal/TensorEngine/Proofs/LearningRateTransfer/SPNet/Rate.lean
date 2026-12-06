/- Fixed-T smallest-argmin rate for the executed SP MLP (all groups trained, one shared lr), and the
   absence of a positive learning rate that every measurable argmin selector converges to. -/
import TensorEngine.Proofs.LearningRateTransfer.MeasurableArgmin
import TensorEngine.Proofs.LearningRateTransfer.SPNet.Events
import TensorEngine.Proofs.LearningRateTransfer.SPNet.Executed
import TensorEngine.Proofs.LearningRateTransfer.SPNet.Trajectory

open MeasureTheory Set Filter Topology Finset

noncomputable section

namespace TensorEngine.LearningRateTransfer.SPNet

variable {φ d : ℝ → ℝ}

open Programs

/-- One constant dominating the trajectory's smallness and error constants. -/
def ctlConst (φ d : ℝ → ℝ) (T : ℕ) : ℝ := max (smallConst φ d T) (errConst φ d T) + 1

/-- The explicit D_T(y) of the rate. -/
def rateConst (φ d : ℝ → ℝ) (T : ℕ) (y : ℝ) : ℝ :=
  512 * (window φ d) + 16 * ctlConst φ d T ^ 2 * (|y| + 1) ^ 2 + 109 / 4
    + 16 * (window φ d) ^ 2 * (kernelProbConst φ) + 16 * ctlConst φ d T ^ 2

lemma ctlConst_pos (T : ℕ) : 0 < ctlConst φ d T := by
  have : 0 < smallConst φ d T := widthFloor_pos.trans_le (le_max_left _ _)
  unfold ctlConst
  linarith [le_max_left (smallConst φ d T) (errConst φ d T)]

variable {n : ℕ}

lemma step_zero (y : ℝ) (θ : Par n) : step φ d y 0 θ = θ := by
  cases θ
  simp [step, disp]

lemma resid_eq_zero_of_le {y η : ℝ} {θ : Par n} {s t : ℕ} (hs : resid φ d y η s θ = 0) (hst : s ≤ t) :
    resid φ d y η t θ = 0 := by
  induction t, hst using Nat.le_induction with
  | base => exact hs
  | succ t _ ih => exact resid_succ_of_eq_zero y η t θ ih

/-- A zero residual after T steps from a nonzero start is created at some step. -/
lemma exists_first_zero {y η : ℝ} {θ : Par n} {T : ℕ} (h0 : resid φ d y η 0 θ ≠ 0) (hT : resid φ d y η T θ = 0) :
    ∃ s < T, resid φ d y η s θ ≠ 0 ∧ resid φ d y η (s + 1) θ = 0 := by
  by_contra h
  push Not at h
  have : ∀ s ≤ T, resid φ d y η s θ ≠ 0 := by
    intro s hs
    induction s with
    | zero => exact h0
    | succ s ih => exact h s (by omega) (ih (by omega))
  exact this T le_rfl hT

/-- Deterministic core: on the good event the smallest minimiser of the T-step loss on [0, η̄] is
    within e/K of 1/(nK) after scaling by n. -/
theorem min_argmin_close (hφ : Regular φ d) {T : ℕ} (hT : 1 ≤ T) (hn : 0 < n) {y ηbar e R : ℝ} (θ : Par n)
    (he1 : e ≤ 1) (hR : 0 ≤ R) (hA : Stab.OpNormLe θ.A 8) (hv : ∑ i, θ.v i ^ 2 ≤ 2)
    (hv4 : (n : ℝ) * ∑ i, θ.v i ^ 4 ≤ 4) (hr0 : out φ θ ≠ y) (hr : |out φ θ - y| ≤ R)
    (hsmall : smallConst φ d T * (1 + R) ≤ Real.sqrt n)
    (herr : errConst φ d T * (1 + R) / Real.sqrt n ≤ e / 2)
    (hker : |kernel φ d θ / n - (K φ d)| ≤ e / (2 * (window φ d))) (hwin : (window φ d) / n ≤ ηbar)
    {L : ℝ → ℝ} (hL : ∀ η, L η = resid φ d y η T θ ^ 2 / 2) {m : ℝ} (hm : IsArgminOn L 0 ηbar m)
    (hmin : ∀ η, IsArgminOn L 0 ηbar η → m ≤ η) :
    |n * m - 1 / (K φ d)| ≤ e / (K φ d) := by
  have hK := K_pos hφ
  have hB := window_pos hφ
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  set B := (window φ d) with hBdef
  set r0 := out φ θ - y with hr0def
  have hr0' : r0 ≠ 0 := sub_ne_zero.2 hr0
  have hres0 (η : ℝ) : resid φ d y η 0 θ = r0 := rfl
  have hBK : B * (K φ d) = 2 := by rw [hBdef, window]; field_simp
  have hker4 : |kernel φ d θ / n - (K φ d)| ≤ (K φ d) / 4 := hker.trans (by
    rw [hBdef, window, div_le_div_iff₀ (by positivity) (by norm_num)]
    field_simp
    nlinarith)
  have hstep (κ : ℝ) (hκ : κ ∈ Icc 0 B) (s : ℕ) (hs : s < T) :
      |resid φ d y (κ / n) (s + 1) θ - resid φ d y (κ / n) s θ * (1 - κ * kernel φ d θ / n)|
        ≤ |resid φ d y (κ / n) s θ| * (e / 2) :=
    (resid_step_bound hφ hn y T hR θ hA hv hv4 hker4 hr hsmall (herr.trans (by linarith)) hκ hs).trans
      (mul_le_mul_of_nonneg_left herr (abs_nonneg _))
  -- a zero of the first-step residual in [0, B]
  have hcont : ContinuousOn (fun κ : ℝ => r0 * resid φ d y (κ / n) 1 θ) (Icc 0 B) :=
    (continuous_const.mul ((continuous_resid hφ y 1 θ).comp (continuous_id.div_const _))).continuousOn
  have hg0 : 0 ≤ r0 * resid φ d y (0 / n) 1 θ := by
    rw [zero_div]
    change 0 ≤ r0 * (out φ ((step φ d y 0)^[1] θ) - y)
    rw [Function.iterate_one, step_zero]
    exact mul_self_nonneg r0
  have hgB : r0 * resid φ d y (B / n) 1 θ ≤ 0 := by
    have h := hstep B ⟨hB.le, le_rfl⟩ 0 (by omega)
    rw [hres0] at h
    have hlow : (K φ d) - e / (2 * B) ≤ kernel φ d θ / n := by linarith [(abs_le.1 hker).1]
    have hfac : 1 - B * kernel φ d θ / n ≤ -1 + e / 2 := by
      have : B * ((K φ d) - e / (2 * B)) ≤ B * (kernel φ d θ / n) := mul_le_mul_of_nonneg_left hlow hB.le
      rw [mul_sub, hBK, mul_div_assoc'] at this
      have hBe : B * e / (2 * B) = e / 2 := by field_simp
      rw [hBe] at this
      rw [mul_div_assoc]
      linarith
    have hprod : r0 * resid φ d y (B / n) 1 θ ≤ r0 ^ 2 * (1 - B * kernel φ d θ / n) + r0 ^ 2 * (e / 2) := by
      simp only [zero_add] at h
      have h1 := le_abs_self (r0 * (resid φ d y (B / n) 1 θ - r0 * (1 - B * kernel φ d θ / n)))
      rw [abs_mul] at h1
      have h2 := mul_le_mul_of_nonneg_left h (abs_nonneg r0)
      have hsq : |r0| * (|r0| * (e / 2)) = r0 ^ 2 * (e / 2) := by rw [← mul_assoc, ← sq, sq_abs]
      nlinarith [h1, h2, hsq]
    nlinarith [sq_nonneg r0, mul_le_mul_of_nonneg_left hfac (sq_nonneg r0)]
  obtain ⟨κ0, hκ0, hz⟩ := intermediate_value_Icc' hB.le hcont ⟨hgB, by simpa using hg0⟩
  have hz1 : resid φ d y (κ0 / n) 1 θ = 0 := by
    rcases mul_eq_zero.1 hz with h | h
    · exact absurd h hr0'
    · exact h
  have hzT : resid φ d y (κ0 / n) T θ = 0 := resid_eq_zero_of_le hz1 hT
  -- the smallest minimiser is a zero below κ0 / n
  have hη0 : κ0 / n ∈ Icc 0 ηbar :=
    ⟨div_nonneg hκ0.1 hnR.le, (div_le_div_of_nonneg_right hκ0.2 hnR.le).trans hwin⟩
  have harg0 : IsArgminOn L 0 ηbar (κ0 / n) := by
    refine ⟨hη0, fun η _ => ?_⟩
    rw [hL, hL, hzT]
    have := sq_nonneg (resid φ d y η T θ)
    linarith
  have hmle := hmin _ harg0
  have hLm : L m = 0 := le_antisymm (by simpa [hL, hzT] using hm.2 _ hη0) (by rw [hL]; positivity)
  have hzm : resid φ d y m T θ = 0 := by
    rw [hL] at hLm
    exact pow_eq_zero_iff (n := 2) (by norm_num) |>.1 (by linarith)
  set κ := (n : ℝ) * m with hκdef
  have hκ : κ ∈ Icc 0 B := by
    refine ⟨mul_nonneg hnR.le hm.1.1, ?_⟩
    have := mul_le_mul_of_nonneg_left hmle hnR.le
    rw [mul_div_cancel₀ _ hnR.ne'] at this
    exact this.trans hκ0.2
  have hmκ : m = κ / n := by rw [hκdef]; field_simp
  rw [hmκ] at hzm
  obtain ⟨s, hs, hrs, hrs1⟩ := exists_first_zero (by rw [hres0]; exact hr0') hzm
  have h := hstep κ hκ s hs
  rw [hrs1, zero_sub, abs_neg, abs_mul] at h
  have hfac : |1 - κ * kernel φ d θ / n| ≤ e / 2 := le_of_mul_le_mul_left h (abs_pos.2 hrs)
  have hker' : κ * |kernel φ d θ / n - (K φ d)| ≤ e / 2 := by
    calc κ * |kernel φ d θ / n - (K φ d)| ≤ B * (e / (2 * B)) :=
          mul_le_mul hκ.2 hker (abs_nonneg _) hB.le
      _ = e / 2 := by field_simp
  have hclose : |1 - κ * (K φ d)| ≤ e := by
    have : 1 - κ * (K φ d) = (1 - κ * kernel φ d θ / n) + κ * (kernel φ d θ / n - (K φ d)) := by ring
    rw [this]
    calc _ ≤ |1 - κ * kernel φ d θ / n| + |κ * (kernel φ d θ / n - (K φ d))| := abs_add_le _ _
      _ ≤ e / 2 + e / 2 := by
          rw [abs_mul, abs_of_nonneg hκ.1]
          exact add_le_add hfac hker'
      _ = e := by ring
  have : n * m - 1 / (K φ d) = -(1 - κ * (K φ d)) / (K φ d) := by
    rw [hκdef]
    field_simp
    ring
  rw [this, abs_div, abs_neg, abs_of_pos hK]
  exact div_le_div_of_nonneg_right hclose hK.le

/-- The ratio bound of the main theorem is at least 1 outside the asymptotic regime. -/
lemma one_le_rate_of_not_regime (hφ : Regular φ d) {T : ℕ} {y e : ℝ} (hn : 0 < n) (he : 0 < e) (he2 : e ≤ 1 / 2)
    (h : ¬ (1024 * (window φ d) ≤ n * e ∧ 4 * ctlConst φ d T * (|y| + 1) ≤ e * Real.sqrt n)) :
    1 ≤ rateConst φ d T y / (n * e ^ 2) := by
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  have hB := window_pos hφ
  have hC := ctlConst_pos (φ := φ) (d := d) T
  have hrest : 0 ≤ 109 / 4 + 16 * (window φ d) ^ 2 * (kernelProbConst φ)
      + 16 * ctlConst φ d T ^ 2 := by
    have := kernelProbConst_nonneg (φ := φ)
    positivity
  rw [le_div_iff₀ (by positivity), one_mul]
  rcases not_and_or.1 h with h | h
  · push Not at h
    have : (n : ℝ) * e ^ 2 ≤ 512 * (window φ d) := by nlinarith
    unfold rateConst
    nlinarith [sq_nonneg (ctlConst φ d T * (|y| + 1))]
  · push Not at h
    have hs := Real.sq_sqrt hnR.le
    have : (n : ℝ) * e ^ 2 ≤ 16 * ctlConst φ d T ^ 2 * (|y| + 1) ^ 2 := by
      have h0 : 0 ≤ e * Real.sqrt n := by positivity
      nlinarith [mul_self_le_mul_self h0 h.le]
    unfold rateConst
    nlinarith

/-- Tail bound for the scaled smallest argmin. -/
theorem min_argmin_rate_bound (hφ : Regular φ d) {T : ℕ} (hT : 1 ≤ T) (y : ℝ) {ηbar : ℝ} (hηbar : 0 < ηbar)
    (hn : 2 / ((K φ d) * ηbar) ≤ n) {δ : ℝ} (hδ : 0 < δ) :
    matsLaw 3 n {Ws | δ < |n * minArgmin (genxLoss φ d y T n) 0 ηbar Ws - 1 / (K φ d)|}
      ≤ ENNReal.ofReal (rateConst φ d T y / (n * min ((K φ d) * δ) (1 / 2) ^ 2)) := by
  have hK := K_pos hφ
  have hB := window_pos hφ
  set e := min ((K φ d) * δ) (1 / 2) with hedef
  have he : 0 < e := lt_min (mul_pos hK hδ) (by norm_num)
  have he2 : e ≤ 1 / 2 := min_le_right _ _
  have heK : e ≤ (K φ d) * δ := min_le_left _ _
  have hnR : (0 : ℝ) < n := lt_of_lt_of_le (by positivity) hn
  have hn0 : 0 < n := by exact_mod_cast hnR
  have hwin : (window φ d) / n ≤ ηbar := by
    rw [window, div_div, div_le_iff₀ (by positivity)]
    rw [div_le_iff₀ (by positivity)] at hn
    linarith
  set C := ctlConst φ d T with hCdef
  have hC : 0 < C := ctlConst_pos T
  have hSC : smallConst φ d T ≤ C := by
    rw [hCdef, ctlConst]
    linarith [le_max_left (smallConst φ d T) (errConst φ d T)]
  have hEC : errConst φ d T ≤ C := by
    rw [hCdef, ctlConst]
    linarith [le_max_right (smallConst φ d T) (errConst φ d T)]
  by_cases hreg : 1024 * (window φ d) ≤ n * e ∧ 4 * C * (|y| + 1) ≤ e * Real.sqrt n
  swap
  · exact prob_le_one.trans (ENNReal.one_le_ofReal.2 (one_le_rate_of_not_regime hφ hn0 he he2 hreg))
  obtain ⟨hreg1, hreg2⟩ := hreg
  have hsq := Real.sqrt_pos.2 hnR
  set s0 := e * Real.sqrt n / (4 * C) with hs0
  have hs0pos : 0 < s0 := by positivity
  set R := e * Real.sqrt n / (2 * C) - 1 with hRdef
  have h1R : 1 + R = e * Real.sqrt n / (2 * C) := by ring
  have hy1 : |y| + 1 ≤ s0 := by rw [hs0, le_div_iff₀ (by positivity)]; linarith
  have hR : 0 ≤ R := by
    have : 2 * s0 = 1 + R := by rw [h1R, hs0]; field_simp; ring
    linarith [abs_nonneg y]
  -- op norm, v², v⁴, kernel LLN, zero features, atom of the readout, readout tail
  let bad : Set (Idx 3 n → ℝ) :=
    {Ws | ¬ Stab.OpNormLe (init Ws).A 8} ∪ {Ws | 2 < ∑ i, (init Ws).v i ^ 2} ∪
      {Ws | 4 < (n : ℝ) * ∑ i, (init Ws).v i ^ 4} ∪
      {Ws | e / (4 * (window φ d)) ≤ |(∑ i, φ (pre φ (init Ws) i) ^ 2
        + (∑ i, bpre φ d (init Ws) i ^ 2) * ∑ j, feat φ (init Ws) j ^ 2) / n - (K φ d)|} ∪
      {Ws | ∑ i, φ (pre φ (init Ws) i) ^ 2 = 0} ∪
      {Ws | out φ (init Ws) = y ∧ ∑ i, φ (pre φ (init Ws) i) ^ 2 ≠ 0} ∪
      {Ws | s0 ≤ |out φ (init Ws)|}
  have hsub : {Ws | δ < |n * minArgmin (genxLoss φ d y T n) 0 ηbar Ws - 1 / (K φ d)|} ⊆ bad := by
    intro Ws hWs
    by_contra hgood
    simp only [bad, Set.mem_union, Set.mem_ofPred_eq, not_or, not_lt, not_le, not_and, not_not] at hgood
    obtain ⟨⟨⟨⟨⟨⟨hA, hv⟩, hv4⟩, hker⟩, hz⟩, hatom⟩, hF⟩ := hgood
    set θ := init Ws
    have hcont := continuous_genxLoss hφ y T n
    have hL (η : ℝ) : genxLoss φ d y T n Ws η = resid φ d y η T θ ^ 2 / 2 := genxLoss_eq hn0 y T Ws η
    have hb := bin_sq_le hφ θ hA (ν := √2) (by rw [Real.sq_sqrt zero_le_two]; exact hv)
    rw [Real.sq_sqrt zero_le_two] at hb
    have hker' : |kernel φ d θ / n - (K φ d)| ≤ e / (2 * (window φ d)) := by
      have hsplit : kernel φ d θ / n - (K φ d) = ((∑ i, φ (pre φ θ i) ^ 2
          + (∑ i, bpre φ d θ i ^ 2) * ∑ j, feat φ θ j ^ 2) / n - (K φ d)) + (∑ j, bin φ d θ j ^ 2) / n := by
        unfold kernel
        ring
      have hbn : (∑ j, bin φ d θ j ^ 2) / n ≤ e / (4 * (window φ d)) := by
        rw [div_le_div_iff₀ hnR (by positivity)]
        nlinarith
      rw [hsplit]
      calc _ ≤ _ + |(∑ j, bin φ d θ j ^ 2) / n| := abs_add_le _ _
        _ ≤ e / (4 * (window φ d)) + e / (4 * (window φ d)) :=
            add_le_add hker.le (by rw [abs_of_nonneg (by positivity)]; exact hbn)
        _ = e / (2 * (window φ d)) := by field_simp; ring
    have hr0 : out φ θ ≠ y := fun h => hz (hatom h)
    have hr : |out φ θ - y| ≤ R := by
      have : 2 * s0 = 1 + R := by rw [h1R, hs0]; field_simp; ring
      calc |out φ θ - y| ≤ |out φ θ| + |y| := abs_sub _ _
        _ ≤ R := by linarith
    have hsmall : smallConst φ d T * (1 + R) ≤ Real.sqrt n := by
      calc smallConst φ d T * (1 + R) ≤ C * (1 + R) :=
            mul_le_mul_of_nonneg_right hSC (by linarith)
        _ = e / 2 * Real.sqrt n := by rw [h1R]; field_simp
        _ ≤ Real.sqrt n := by nlinarith
    have herr : errConst φ d T * (1 + R) / Real.sqrt n ≤ e / 2 := by
      rw [div_le_iff₀ hsq]
      calc errConst φ d T * (1 + R) ≤ C * (1 + R) :=
            mul_le_mul_of_nonneg_right hEC (by linarith)
        _ = e / 2 * Real.sqrt n := by rw [h1R]; field_simp
    have hclose := min_argmin_close hφ hT hn0 θ (by linarith) hR hA hv hv4 hr0 hr hsmall herr hker' hwin
      hL (minArgmin_isArgmin hηbar.le hcont Ws) (fun η hη => minArgmin_le hηbar.le hcont Ws hη)
    have : e / (K φ d) ≤ δ := by rw [div_le_iff₀ hK]; linarith
    exact absurd (hclose.trans this) (not_le.2 hWs)
  have hbound : matsLaw 3 n bad ≤ ENNReal.ofReal (1 / n) + ENNReal.ofReal (3 / n) + ENNReal.ofReal (105 / n)
      + ENNReal.ofReal ((kernelProbConst φ) / (n * (e / (4 * (window φ d))) ^ 2))
      + 0 + 0 + ENNReal.ofReal (1 / s0 ^ 2) := by
    refine (measure_union_le _ _).trans (add_le_add ?_ (prob_out hφ hn0 hs0pos))
    refine (measure_union_le _ _).trans (add_le_add ?_ (prob_out_atom hφ hn0 y).le)
    refine (measure_union_le _ _).trans (add_le_add ?_ (prob_features_zero hφ hn0).le)
    refine (measure_union_le _ _).trans (add_le_add ?_ (prob_kernel hφ hn0 (by positivity)))
    refine (measure_union_le _ _).trans (add_le_add ?_ (prob_v4 hn0))
    exact (measure_union_le _ _).trans (add_le_add (prob_op hn0) (prob_v2 hn0))
  refine (measure_mono hsub).trans (hbound.trans ?_)
  have hk := kernelProbConst_nonneg (φ := φ)
  simp only [add_zero]
  repeat rw [← ENNReal.ofReal_add (by positivity) (by positivity)]
  apply ENNReal.ofReal_le_ofReal
  have he4 : e ^ 2 ≤ 1 / 4 := by nlinarith
  have hsum : 1 / (n : ℝ) + 3 / n + 105 / n ≤ 109 / 4 / (n * e ^ 2) := by
    rw [← add_div, ← add_div, div_le_div_iff₀ hnR (by positivity)]
    nlinarith
  have hker : (kernelProbConst φ) / (n * (e / (4 * (window φ d))) ^ 2)
      = 16 * (window φ d) ^ 2 * (kernelProbConst φ) / (n * e ^ 2) := by field_simp; ring
  have hout : 1 / s0 ^ 2 = 16 * C ^ 2 / (n * e ^ 2) := by
    rw [hs0, div_pow, mul_pow, Real.sq_sqrt hnR.le]
    field_simp
    ring
  rw [hker, hout]
  have hlead : 0 ≤ (512 * (window φ d) + 16 * C ^ 2 * (|y| + 1) ^ 2) / (n * e ^ 2) := by positivity
  unfold rateConst
  rw [← hCdef]
  simp only [add_div] at hsum hlead ⊢
  linarith

/-- The smallest executed SP argmin is measurable and satisfies the finite-width rate. -/
theorem sp_min_argmin_rate :
    ∀ (φ d : ℝ → ℝ), Regular φ d →
    ∀ T : ℕ, 1 ≤ T → ∀ y ηbar : ℝ, 0 < ηbar → ∀ n : ℕ,
      Measurable (minArgmin (genxLoss φ d y T n) 0 ηbar) ∧
      (∀ Ws, IsArgminOn (genxLoss φ d y T n Ws) 0 ηbar
        (minArgmin (genxLoss φ d y T n) 0 ηbar Ws)) ∧
      (∀ Ws η, IsArgminOn (genxLoss φ d y T n Ws) 0 ηbar η →
        minArgmin (genxLoss φ d y T n) 0 ηbar Ws ≤ η) ∧
      0 < K φ d ∧
      (2 / (K φ d * ηbar) ≤ n → ∀ δ : ℝ, 0 < δ →
        matsLaw 3 n {Ws | δ < |n * minArgmin (genxLoss φ d y T n)
          0 ηbar Ws - 1 / K φ d|}
          ≤ ENNReal.ofReal (rateConst φ d T y
            / (n * min (K φ d * δ) (1 / 2) ^ 2))) := by
  intro φ d hφ T hT y ηbar hηbar n
  have hc := continuous_genxLoss hφ y T n
  exact ⟨measurable_minArgmin hηbar.le hc, minArgmin_isArgmin hηbar.le hc,
    fun Ws _ h => minArgmin_le hηbar.le hc Ws h, K_pos hφ,
    fun hn _ hδ => min_argmin_rate_bound hφ hT y hηbar hn hδ⟩

/-- The measurable smallest minimiser converges to zero in probability. -/
theorem minArgmin_cvp_zero (hφ : Regular φ d) {T : ℕ} (hT : 1 ≤ T) (y : ℝ) {ηbar : ℝ} (hηbar : 0 < ηbar) :
    CvP (fun n => matsLaw 3 n) (fun n => minArgmin (genxLoss φ d y T n) 0 ηbar) 0 := by
  intro ε hε
  have hK := K_pos hφ
  set a := min ((K φ d) * 1) (1 / 2) ^ 2
  have ha : 0 < a := by positivity
  have hlim : Tendsto (fun n : ℕ => ENNReal.ofReal (rateConst φ d T y / (n * a))) atTop (𝓝 0) := by
    have := (tendsto_const_div_atTop_nhds_zero_nat (rateConst φ d T y / a))
    simpa [div_div, mul_comm] using ENNReal.tendsto_ofReal this
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hlim
    (Eventually.of_forall fun _ => zero_le) ?_
  have hlarge : ∀ᶠ n : ℕ in atTop, 2 / ((K φ d) * ηbar) ≤ n ∧ 1 / (K φ d) + 1 < n * ε := by
    have h1 := tendsto_natCast_atTop_atTop.eventually_ge_atTop (2 / ((K φ d) * ηbar))
    have h2 := (tendsto_natCast_atTop_atTop.atTop_mul_const hε).eventually_gt_atTop (1 / (K φ d) + 1)
    exact h1.and h2
  filter_upwards [hlarge] with n hn
  refine (measure_mono fun Ws hWs => ?_).trans (min_argmin_rate_bound hφ hT y hηbar hn.1 one_pos)
  have hcont := continuous_genxLoss hφ y T n
  have h0 := (minArgmin_isArgmin hηbar.le hcont Ws).1.1
  change ε ≤ |minArgmin (genxLoss φ d y T n) 0 ηbar Ws - 0| at hWs
  rw [sub_zero, abs_of_nonneg h0] at hWs
  change 1 < |n * minArgmin (genxLoss φ d y T n) 0 ηbar Ws - 1 / (K φ d)|
  have hnn : (0 : ℝ) ≤ n := Nat.cast_nonneg n
  have := mul_le_mul_of_nonneg_left hWs hnn
  rw [abs_of_pos (by linarith)]
  linarith [hn.2]

/-- **No uniform transfer.** No positive learning rate is the in-probability limit of every measurable argmin
    selector of the executed SP loss on [0, η̄]. -/
theorem sp_no_uniform_transfer :
    ∀ (φ d : ℝ → ℝ), Regular φ d →
    ∀ T : ℕ, 1 ≤ T → ∀ y ηbar : ℝ, 0 < ηbar →
      ¬ ∃ ηstar > 0, ∀ eta : ∀ n, (Idx 3 n → ℝ) → ℝ, (∀ n, Measurable (eta n)) →
        (∀ n Ws, IsArgminOn (genxLoss φ d y T n Ws) 0 ηbar (eta n Ws)) →
        CvP (fun n => matsLaw 3 n) eta ηstar := by
  intro φ d hφ T hT y ηbar hηbar
  rintro ⟨ηstar, hpos, h⟩
  have hstar := h (fun n => minArgmin (genxLoss φ d y T n) 0 ηbar)
    (fun n => measurable_minArgmin hηbar.le (continuous_genxLoss hφ y T n))
    (fun n Ws => minArgmin_isArgmin hηbar.le (continuous_genxLoss hφ y T n) Ws)
  exact hpos.ne' (CvP.unique hstar (minArgmin_cvp_zero hφ hT y hηbar))

end TensorEngine.LearningRateTransfer.SPNet

#print axioms TensorEngine.LearningRateTransfer.SPNet.sp_min_argmin_rate
#print axioms TensorEngine.LearningRateTransfer.SPNet.sp_no_uniform_transfer
