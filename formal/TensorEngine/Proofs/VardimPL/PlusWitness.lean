/- A witness for real-ratio convergence (`netsor_plus_master_vardim_real_feedback_pl`) with genuine moment feedback of
   degree 3 at real ratios: `feedbackSpec` runs A·tanh 1 twice, reads moment 1 (the class mean fourth power of u_0, a
   moment map of degree 3 and of no lower degree; limit α_1 = 3 tanh⁴ 1 at every ratio) and feeds it alone through a
   fresh Bᵀ. Its class-false Z_2 is N(0, 9 (ρ_true / ρ_false) tanh⁸ 1): the energy and the fourth moment (a degree-3
   test) depend on the ratio, so (ρ_false, ρ_true) = (√2, 1) and (1, 1) give different limits. On `altWidths`, whose
   ratio alternates between 1 and 2, the energy tracks its moving limit a.s. (`feedbackSpec_alternating_as`). The ratio
   enters only through the transposed matrix: the feedback scalar α_1 does not depend on it. -/
import TensorEngine.Proofs.VardimRate.BalancedTracking

open MeasureTheory ProbabilityTheory Finset Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal

open Programs

/-- Fourth-moment feedback through a fresh matrix: A·tanh 1 twice, then Bᵀ applied to the constant vector μ_1,
    where moment 1 is the class-true mean fourth power of u_0. -/
def feedbackSpec : Spec Bool where
  M := 2
  source := fun _ => false
  target := fun _ => true
  mat := fun k => if k = 2 then 1 else 0
  tr := fun k => decide (k = 2)
  σ := fun _ => 1
  φ := fun k μ _ => if h : 1 < k then μ ⟨1, h⟩ else Real.tanh 1
  ψ := fun _ _ u => ∑ j, u j ^ 4
  momentClass := fun _ => true

/-- Σ_j u_j⁴ of the history part of a joint argument is pseudo-Lipschitz of degree 3. -/
theorem pseudoLipschitz_sum_pow_four (b : ℕ) :
    Limits.PseudoLipschitz (fun v : Fin (b + b) → ℝ => ∑ j : Fin b, v (Fin.natAdd b j) ^ 4) b 3 := fun v v' => by
  set s := 1 + ‖v‖ + ‖v'‖
  have hpt (j : Fin b) : |v (Fin.natAdd b j) ^ 4 - v' (Fin.natAdd b j) ^ 4| ≤ s ^ 3 * ‖v - v'‖ := by
    have h1 := norm_le_pi_norm v (Fin.natAdd b j)
    have h2 := norm_le_pi_norm v' (Fin.natAdd b j)
    have h3 := norm_le_pi_norm (v - v') (Fin.natAdd b j)
    simp only [Real.norm_eq_abs, Pi.sub_apply] at h1 h2 h3
    set x := v (Fin.natAdd b j)
    set y := v' (Fin.natAdd b j)
    have hs : |x| + |y| ≤ s := by linarith
    have hs2 := pow_le_pow_left₀ (by positivity) hs 2
    have hq : x ^ 2 + y ^ 2 ≤ s ^ 2 := by
      nlinarith [sq_abs x, sq_abs y, mul_nonneg (abs_nonneg x) (abs_nonneg y)]
    have hxy : |(x + y) * (x ^ 2 + y ^ 2)| ≤ s ^ 3 := by
      rw [abs_mul, abs_of_nonneg (by positivity : (0 : ℝ) ≤ x ^ 2 + y ^ 2), show s ^ 3 = s * s ^ 2 by ring]
      exact mul_le_mul ((abs_add_le x y).trans hs) hq (by positivity) (by linarith [abs_nonneg x, abs_nonneg y])
    rw [show x ^ 4 - y ^ 4 = (x - y) * ((x + y) * (x ^ 2 + y ^ 2)) by ring, abs_mul, mul_comm (s ^ 3)]
    exact mul_le_mul h3 hxy (abs_nonneg _) (norm_nonneg _)
  calc |∑ j : Fin b, v (Fin.natAdd b j) ^ 4 - ∑ j : Fin b, v' (Fin.natAdd b j) ^ 4|
      ≤ ∑ j : Fin b, |v (Fin.natAdd b j) ^ 4 - v' (Fin.natAdd b j) ^ 4| := by
        rw [← sum_sub_distrib]
        exact abs_sum_le_sum_abs _ _
    _ ≤ ∑ _j : Fin b, s ^ 3 * ‖v - v'‖ := sum_le_sum fun j _ => hpt j
    _ = _ := by
        rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
        ring

/-- The inputs read moment 1 alone or nothing; the moment maps Σ_j u_j⁴ are of degree 3. -/
theorem feedbackSpec_feedback (T : ℕ) : FeedbackPLProgram feedbackSpec T T 3 := by
  refine ⟨T.cast_nonneg, fun k hk => ?_, fun b hb => ?_⟩
  · have hT : |(1 : ℝ)| ≤ T := by
      rw [abs_one]
      exact_mod_cast Nat.one_le_of_lt hk
    by_cases h : 1 < k
    · simp only [feedbackSpec, one_mul, h, dite_true]
      exact (Programs.pseudoLipschitz_coord (Fin.castAdd k ⟨1, h⟩)).mono hT (Nat.zero_le 3)
    · simp only [feedbackSpec, one_mul, h, dite_false]
      intro v v'
      rw [sub_self, abs_zero]
      positivity
  · have hbT : |(b : ℝ)| ≤ T := by
      rw [abs_of_nonneg b.cast_nonneg]
      exact_mod_cast hb.le
    exact (pseudoLipschitz_sum_pow_four b).mono hbT le_rfl

/-- The moment map of moment 1, u_0⁴, is pseudo-Lipschitz of no degree below 3. -/
theorem feedbackSpec_not_degree_two : ¬ ∃ L : ℝ, FeedbackPLProgram feedbackSpec 3 L 2 := by
  rintro ⟨L, P⟩
  have hL := P.L_nonneg
  have ht : (0 : ℝ) < 4 * L + 1 := by linarith
  set w : Fin (1 + 1) → ℝ := fun _ => 4 * L + 1
  have hn : ‖w‖ ≤ 4 * L + 1 := (pi_norm_le_iff_of_nonneg ht.le).2 fun _ => by
    rw [Real.norm_eq_abs, abs_of_pos ht]
  have h := P.moment_pl 1 (by norm_num) w 0
  simp only [feedbackSpec, Fin.sum_univ_one, Pi.zero_apply, sub_zero, norm_zero, add_zero, ne_eq,
    OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, w] at h
  have hw : L * (1 + ‖w‖) ^ 2 * ‖w‖ ≤ L * (2 * (4 * L + 1)) ^ 2 * (4 * L + 1) := by
    gcongr
    all_goals linarith
  rw [abs_of_nonneg (by positivity)] at h
  nlinarith [h.trans hw, pow_pos ht 3]

/-- Input 2 genuinely reads moment 1. -/
theorem feedbackSpec_reads_moment : feedbackSpec.φ 2 (fun _ => 0) 0 ≠ feedbackSpec.φ 2 (fun _ => 1) 0 := by
  simp [feedbackSpec]

/-- Up to instruction 0 the frozen `feedbackSpec` runs the stage recursion of `tanhSpec`. -/
private theorem feedbackSpec_stage_one (ρ : Bool → ℝ) (β : ℕ → ℝ) :
    (feedbackSpec.freeze β).stage ρ 1 = tanhSpec.stage ρ 1 := by
  simp only [Spec.stage, Stage.step]
  congr 1
  · funext i j
    by_cases h : (i = 0 ∧ j ≤ 0) ∨ (j = 0 ∧ i ≤ 0)
    · obtain ⟨rfl, rfl⟩ : i = 0 ∧ j = 0 := by omega
      simp [Stage.input, Spec.rowInput, Spec.freeze, Spec.sameClass, Spec.hatScale, Spec.inputClass, feedbackSpec,
        tanhSpec]
    · simp only [h, ite_false]

/-- α_1 = E H⁴ = 3 tanh⁴ 1 for H ~ N(0, tanh² 1), at every positive ratio. -/
private theorem feedbackSpec_alpha_one (ρ : Bool → ℝ) (hρ : ∀ c, 0 < ρ c) :
    feedbackSpec.alpha ρ 1 = 3 * Real.tanh 1 ^ 4 := by
  have hi : ∫ x, x ^ 4 ∂gaussianReal 0 (Real.tanh 1 ^ 2).toNNReal = 3 * Real.tanh 1 ^ 4 := by
    rw [Limits.integral_pow_four_gaussianReal, Real.coe_toNNReal _ (sq_nonneg _)]
    ring
  rw [Spec.alpha.eq_1, ← hi, ← tanh_expect_one ρ hρ _ (continuous_pow 4), Spec.realLimit, Stage.expect,
    feedbackSpec_stage_one]
  congr 1
  funext h
  unfold Spec.realRow
  rw [feedbackSpec_stage_one]
  simp [Spec.row, Spec.freeze, feedbackSpec, Spec.outputClass]
  rfl

/-- Z_2 has no correction (B has no reverse use) and hat variance (ρ_true / ρ_false) α_1², so a class-false test
    g(u_2) has limit E g(N(0, (ρ_true / ρ_false) α_1²)). -/
private theorem feedbackSpec_limit (ρ : Bool → ℝ) (hρ : ∀ c, 0 < ρ c) {g : ℝ → ℝ} (hg : Continuous g) :
    (feedbackSpec.freeze (feedbackSpec.alpha ρ)).realLimit (T := 3) ρ false (fun u => g (u 2)) =
      ∫ x, g x ∂gaussianReal 0 (ρ true / ρ false * feedbackSpec.alpha ρ 1 ^ 2).toNNReal := by
  set S := feedbackSpec.freeze (feedbackSpec.alpha ρ)
  have hcoef : (S.stage ρ 2).coefVec S ρ 2 = 0 := by
    have hb : (S.stage ρ 2).cross S 2 = 0 := funext fun i => by
      fin_cases i
      all_goals simp [Stage.cross, Spec.reverse, S, Spec.freeze, feedbackSpec]
    rw [Stage.coefVec, hb, Matrix.mulVec_zero, smul_zero]
  have hrow : ∀ h : EuclideanSpace ℝ (Fin 3), S.realRow ρ 3 false h 2 = h 2 := fun h => by
    have ho : S.outputClass (2 : Fin 3) = false := by simp [Spec.outputClass, S, Spec.freeze, feedbackSpec]
    simp only [Spec.realRow, ho, ↓reduceIte]
    change S.row _ _ 3 (Fin.last 2) = _
    rw [Spec.row, Fin.snoc_last]
    simp [Spec.stage_succ_coef, hcoef, padHats]
  have hcov : (S.stage ρ 3).hatCov 3 2 2 = ρ true / ρ false * feedbackSpec.alpha ρ 1 ^ 2 := by
    change (S.stage ρ (2 + 1)).cov 2 2 = _
    rw [S.stage_succ_cov_new ρ 2 (Or.inl ⟨rfl, le_rfl⟩)]
    simp [Stage.expect, Stage.input, Spec.rowInput, Spec.sameClass, Spec.hatScale, Spec.inputClass, S, Spec.freeze,
      feedbackSpec, sq]
  have hmp := measurePreserving_eval_multivariateGaussian (μ := 0) (i := 2)
    (S.stage_posSemidef ρ ((feedbackSpec_feedback 3).freeze_pl _) hρ (k := 3) le_rfl)
  have hm := integral_map (μ := multivariateGaussian 0 ((S.stage ρ 3).hatCov 3)) hmp.measurable.aemeasurable
    (f := g) hg.aestronglyMeasurable
  simp only [hmp.map_eq, WithLp.ofLp_zero, Pi.zero_apply] at hm
  simp only [Spec.realLimit, hrow]
  rw [← hcov, ← hm]

/-- The class-false energy limit of Z_2 is 9 (ρ_true / ρ_false) tanh⁸ 1. -/
theorem feedbackSpec_energy_limit (ρ : Bool → ℝ) (hρ : ∀ c, 0 < ρ c) :
    (feedbackSpec.freeze (feedbackSpec.alpha ρ)).realLimit ρ false (fun u : Fin 3 → ℝ => u 2 * u 2) =
      9 * (ρ true / ρ false) * Real.tanh 1 ^ 8 := by
  rw [feedbackSpec_limit ρ hρ (g := fun x => x * x) (by fun_prop), feedbackSpec_alpha_one ρ hρ]
  simp only [← sq]
  rw [integral_sq_gaussianReal_zero, Real.coe_toNNReal _ (mul_nonneg (div_pos (hρ true) (hρ false)).le (sq_nonneg _))]
  ring

/-- **Degree-3 moment feedback at real ratios.** At any positive ratios (ρ_false, ρ_true), moment 1 of `feedbackSpec`
    converges to 3 tanh⁴ 1, the class-false energy of Z_2 to 9 (ρ_true / ρ_false) tanh⁸ 1, and its fourth moment
    (a degree-3 test) to 243 (ρ_true / ρ_false)² tanh¹⁶ 1 in every Lʳ. -/
theorem moment_feedback_real_ratio_instance (ρ : Bool → ℝ) (hρ : ∀ c, 0 < ρ c) (n : ℕ → Bool → ℕ)
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (𝓝 (ρ c))) :
    CvP (fun m => law feedbackSpec (n m)) (fun m W => outMoment feedbackSpec (n m) W 1) (3 * Real.tanh 1 ^ 4) ∧
    CvP (fun m => law feedbackSpec (n m))
      (fun m W => empiricalAverage feedbackSpec (n m) (execute feedbackSpec (n m) W 3) false fun u => u 2 ^ 2)
      (9 * (ρ true / ρ false) * Real.tanh 1 ^ 8) ∧
    ∀ r : ℕ, 1 ≤ r → Tendsto (fun m => ∫ W,
      |empiricalAverage feedbackSpec (n m) (execute feedbackSpec (n m) W 3) false (fun u => u 2 ^ 4) -
        243 * (ρ true / ρ false) ^ 2 * Real.tanh 1 ^ 16| ^ r ∂law feedbackSpec (n m)) atTop (𝓝 0) := by
  set v := 9 * (ρ true / ρ false) * Real.tanh 1 ^ 8
  have hv : 0 ≤ v := mul_nonneg (mul_nonneg (by norm_num) (div_pos (hρ true) (hρ false)).le) (by positivity)
  have hσ : ρ true / ρ false * feedbackSpec.alpha ρ 1 ^ 2 = v := by
    rw [feedbackSpec_alpha_one ρ hρ]
    ring
  have hP := feedbackSpec_feedback 3
  have hE := netsor_plus_master_vardim_real_feedback_pl feedbackSpec hP ρ hρ false _
    (pseudoLipschitz_mul_coord 2 2) n hn
  have hF := netsor_plus_master_vardim_real_feedback_pl feedbackSpec hP ρ hρ false _
    (pseudoLipschitz_mul_coord 2 2).sq n hn
  have h2 : (fun u : Fin 3 → ℝ => u 2 ^ 2) = fun u => u 2 * u 2 := funext fun u => sq _
  have h4 : (fun u : Fin 3 → ℝ => u 2 ^ 4) = fun u => (u 2 * u 2) ^ 2 := funext fun u => by ring
  have hlE :
      (feedbackSpec.freeze (feedbackSpec.alpha ρ)).realLimit ρ false (fun u : Fin 3 → ℝ => u 2 * u 2) = v :=
    feedbackSpec_energy_limit ρ hρ
  have hlF : (feedbackSpec.freeze (feedbackSpec.alpha ρ)).realLimit ρ false
      (fun u : Fin 3 → ℝ => (u 2 * u 2) ^ 2) = 3 * v ^ 2 := by
    rw [feedbackSpec_limit ρ hρ (g := fun x => (x * x) ^ 2) (by fun_prop), hσ]
    have hx : (fun x : ℝ => (x * x) ^ 2) = fun x => x ^ 4 := funext fun x => by ring
    rw [hx, Limits.integral_pow_four_gaussianReal, Real.coe_toNNReal _ hv]
  refine ⟨(hE.2.1 1 (by norm_num)).congr_lim (feedbackSpec_alpha_one ρ hρ), ?_, fun r hr => ?_⟩
  · rw [h2, ← hlE]
    exact hE.1
  · rw [h4, show 243 * (ρ true / ρ false) ^ 2 * Real.tanh 1 ^ 16 = 3 * v ^ 2 by ring, ← hlF]
    exact ((hF.2.2 r hr).1).2

/-- The two ratio vectors (ρ_false, ρ_true) = (√2, 1) and (1, 1) give different, positive energy limits. -/
theorem moment_feedback_ratio_sensitive :
    0 < 9 * (tanhRatio true / tanhRatio false) * Real.tanh 1 ^ 8 ∧
      9 * (tanhRatio true / tanhRatio false) * Real.tanh 1 ^ 8 ≠ 9 * ((1 : ℝ) / 1) * Real.tanh 1 ^ 8 := by
  have ht : 0 < Real.tanh 1 := by
    rw [Real.tanh_eq_sinh_div_cosh]
    exact div_pos (Real.sinh_pos_iff.2 one_pos) (Real.cosh_pos 1)
  have hs : Real.sqrt 2 ≠ 1 := by
    rw [Ne, Real.sqrt_eq_one]
    norm_num
  refine ⟨mul_pos (mul_pos (by norm_num) (div_pos (tanhRatio_pos true) (tanhRatio_pos false))) (pow_pos ht 8),
    fun h => hs ?_⟩
  have h' := mul_left_cancel₀ (by norm_num : (9 : ℝ) ≠ 0) (mul_right_cancel₀ (pow_pos ht 8).ne' h)
  simp only [tanhRatio, ite_true, Bool.false_eq_true, ite_false, div_one] at h'
  rw [one_div, inv_eq_one] at h'
  exact h'

/-- A balanced schedule whose ratio does not converge: n_false = m + 1, n_true alternates between m + 1 and
    2 (m + 1). -/
def altWidths (m : ℕ) : Bool → ℕ := fun c => if c then (m + 1) * (1 + m % 2) else m + 1

theorem minDim_altWidths (m : ℕ) : minDim (altWidths m) = m + 1 := by
  refine le_antisymm (Finset.inf'_le (altWidths m) (Finset.mem_univ false)) (Finset.le_inf' _ _ fun c _ => ?_)
  cases c
  · exact le_rfl
  · exact Nat.le_mul_of_pos_right _ (by omega)

/-- **Feedback tracking beyond proportional widths.** On `altWidths`, whose ratio n_true / n_false alternates
    between 1 and 2, the class-false energy of `feedbackSpec` (degree-3 moment feedback) tracks its moving limit
    9 (1 + m mod 2) tanh⁸ 1 a.s. under every coupling. -/
theorem feedbackSpec_alternating_as {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    (W : ∀ m, Ω → WIdx feedbackSpec (altWidths m) → ℝ) (hW : ∀ m, Measurable (W m))
    (hlaw : ∀ m, μ.map (W m) = law feedbackSpec (altWidths m)) :
    ∀ᵐ ω ∂μ, Tendsto (fun m => empiricalAverage feedbackSpec (altWidths m)
      (execute feedbackSpec (altWidths m) (W m ω) 3) false (fun u => u 2 * u 2) -
        9 * (1 + m % 2 : ℕ) * Real.tanh 1 ^ 8) atTop (𝓝 0) := by
  have hbal (m : ℕ) : Balanced (altWidths m) 2 (minDim (altWidths m)) := by
    have h2 : m % 2 ≤ 1 := Nat.lt_succ_iff.1 (Nat.mod_lt m two_pos)
    rw [minDim_altWidths]
    refine ⟨by simp, by norm_num, fun c => ?_, fun c => ?_⟩ <;> cases c <;> simp only [altWidths] <;> push_cast
    all_goals nlinarith [(Nat.cast_nonneg m : (0 : ℝ) ≤ m), (by exact_mod_cast h2 : ((m % 2 : ℕ) : ℝ) ≤ 1)]
  have hs : (∑' m, ((minDim (altWidths m) : ℝ≥0∞)⁻¹) ^ 2) ≠ ∞ := by
    simpa only [minDim_altWidths, Nat.cast_add_one, one_div, ENNReal.inv_pow] using
      Rate.tsum_inv_sq_ne_top ENNReal.one_ne_top
  have hf := pseudoLipschitz_comp_natAdd (pseudoLipschitz_mul_coord (2 : Fin 3) 2) zero_le_one
  filter_upwards [vardim_feedback_as_of_summable feedbackSpec (feedbackSpec_feedback 3) hf false
    altWidths hbal hs μ W hW hlaw] with ω h
  refine h.congr fun m => congrArg₂ (· - ·) rfl ?_
  have hmin : (minDim (altWidths m) : ℝ) = m + 1 := by rw [minDim_altWidths, Nat.cast_add_one]
  have hρ : ∀ c, 0 < VardimRate.minimumRatios (altWidths m) c := fun c =>
    div_pos (Nat.cast_pos.2 ((hbal m).pos c)) (zero_lt_one.trans_le (hbal m).one_le)
  unfold Spec.classRowLimit
  simp only [Fin.append_right]
  rw [feedbackSpec_energy_limit _ hρ]
  simp only [VardimRate.minimumRatios, hmin, altWidths, ite_true, Bool.false_eq_true, ite_false]
  field_simp
  push_cast
  ring

#print axioms pseudoLipschitz_sum_pow_four
#print axioms feedbackSpec_feedback
#print axioms feedbackSpec_not_degree_two
#print axioms feedbackSpec_reads_moment
#print axioms moment_feedback_real_ratio_instance
#print axioms moment_feedback_ratio_sensitive
#print axioms feedbackSpec_energy_limit
#print axioms feedbackSpec_alternating_as

end TensorEngine.VardimReal
