/- A witness for P71 Theorem 1 with genuine moment feedback at real ratios: `feedbackSpec` runs A·tanh 1 twice, reads
   moment 1 (the class mean square of u_0, limit α_1 = tanh² 1 at every ratio) and feeds it alone through a fresh
   Bᵀ. Its class-false Z_2 is N(0, (ρ_true / ρ_false) tanh⁴ 1): the energy and the fourth moment (a degree-3 test)
   depend on the ratio, so (ρ_false, ρ_true) = (√2, 1) and (1, 1) give different limits. -/
import TensorEngine.Proofs.VardimPL.PlusMaster
import TensorEngine.Proofs.Limits.Gaussian

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.VardimReal

open Programs

/-- Mean-square moment feedback through a fresh matrix: A·tanh 1 twice, then Bᵀ applied to the constant vector μ_1,
    where moment 1 is the class-true mean square of u_0. -/
def feedbackSpec : Spec Bool where
  M := 2
  source := fun _ => false
  target := fun _ => true
  mat := fun k => if k = 2 then 1 else 0
  tr := fun k => decide (k = 2)
  σ := fun _ => 1
  φ := fun k μ _ => if h : 1 < k then μ ⟨1, h⟩ else Real.tanh 1
  ψ := fun _ _ u => ∑ j, u j ^ 2
  momentClass := fun _ => true

/-- The input reads moment 1 alone (`InputFeedback`), the moment is a mean square (`MomentFeedback`). -/
theorem feedbackSpec_feedback (T : ℕ) : FeedbackProgram feedbackSpec T 1 := by
  refine ⟨zero_le_one, fun k _ μ μ' u v => ?_, fun _ _ => momentFeedback_sum_sq⟩
  have hu := sum_nonneg fun j (_ : j ∈ univ) => abs_nonneg (u j - v j)
  have hμ := sum_nonneg fun b (_ : b ∈ univ) => abs_nonneg (μ b - μ' b)
  have h1 := sum_nonneg fun b (_ : b ∈ univ) => abs_nonneg (μ b)
  have h2 := sum_nonneg fun b (_ : b ∈ univ) => abs_nonneg (μ' b)
  have h3 := sum_nonneg fun j (_ : j ∈ univ) => abs_nonneg (v j)
  simp only [feedbackSpec, one_mul]
  split_ifs with h
  · have hs := single_le_sum (f := fun b => |μ b - μ' b|) (fun b _ => abs_nonneg _) (mem_univ ⟨1, h⟩)
    nlinarith [mul_nonneg (add_nonneg (add_nonneg h1 h2) h3) hμ, mul_nonneg (add_nonneg h1 h2) hu]
  · rw [sub_self, abs_zero]
    positivity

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

/-- α_1 = E H² = tanh² 1 for H ~ N(0, tanh² 1), at every positive ratio. -/
private theorem feedbackSpec_alpha_one (ρ : Bool → ℝ) (hρ : ∀ c, 0 < ρ c) :
    feedbackSpec.alpha ρ 1 = Real.tanh 1 ^ 2 := by
  have hi : ∫ x, x ^ 2 ∂gaussianReal 0 (Real.tanh 1 ^ 2).toNNReal = Real.tanh 1 ^ 2 := by
    rw [integral_sq_gaussianReal_zero, Real.coe_toNNReal _ (sq_nonneg _)]
  rw [Spec.alpha.eq_1, ← hi, ← tanh_expect_one ρ hρ _ (continuous_pow 2), Spec.realLimit, Stage.expect,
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
    (S.stage_posSemidef ρ ((feedbackSpec_feedback 3).toPL.freeze_pl _) hρ (k := 3) le_rfl)
  have hm := integral_map (μ := multivariateGaussian 0 ((S.stage ρ 3).hatCov 3)) hmp.measurable.aemeasurable
    (f := g) hg.aestronglyMeasurable
  simp only [hmp.map_eq, WithLp.ofLp_zero, Pi.zero_apply] at hm
  simp only [Spec.realLimit, hrow]
  rw [← hcov, ← hm]

/-- **Mean-square moment feedback at real ratios, every degree.** At any positive ratios (ρ_false, ρ_true), moment 1
    of `feedbackSpec` converges to tanh² 1, the class-false energy of Z_2 to (ρ_true / ρ_false) tanh⁴ 1, and its
    fourth moment (a degree-3 test) to 3 (ρ_true / ρ_false)² tanh⁸ 1 in every Lʳ. -/
theorem moment_feedback_real_ratio_instance (ρ : Bool → ℝ) (hρ : ∀ c, 0 < ρ c) (n : ℕ → Bool → ℕ)
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (𝓝 (ρ c))) :
    CvP (fun m => law feedbackSpec (n m)) (fun m W => outMoment feedbackSpec (n m) W 1) (Real.tanh 1 ^ 2) ∧
    CvP (fun m => law feedbackSpec (n m))
      (fun m W => empiricalAverage feedbackSpec (n m) (execute feedbackSpec (n m) W 3) false fun u => u 2 ^ 2)
      (ρ true / ρ false * Real.tanh 1 ^ 4) ∧
    ∀ r : ℕ, 1 ≤ r → Tendsto (fun m => ∫ W, |empiricalAverage feedbackSpec (n m) (execute feedbackSpec (n m) W 3)
      false (fun u => u 2 ^ 4) - 3 * (ρ true / ρ false) ^ 2 * Real.tanh 1 ^ 8| ^ r ∂law feedbackSpec (n m))
      atTop (𝓝 0) := by
  have hv : 0 ≤ ρ true / ρ false * Real.tanh 1 ^ 4 := mul_nonneg (div_pos (hρ true) (hρ false)).le (by positivity)
  have hσ : ρ true / ρ false * feedbackSpec.alpha ρ 1 ^ 2 = ρ true / ρ false * Real.tanh 1 ^ 4 := by
    rw [feedbackSpec_alpha_one ρ hρ]
    ring
  have hP := (feedbackSpec_feedback 3).toPL
  have hE := netsor_plus_master_vardim_real_feedback_pl feedbackSpec hP ρ hρ false _
    (pseudoLipschitz_mul_coord 2 2) n hn
  have hF := netsor_plus_master_vardim_real_feedback_pl feedbackSpec hP ρ hρ false _
    (pseudoLipschitz_mul_coord 2 2).sq n hn
  have h2 : (fun u : Fin 3 → ℝ => u 2 ^ 2) = fun u => u 2 * u 2 := funext fun u => sq _
  have h4 : (fun u : Fin 3 → ℝ => u 2 ^ 4) = fun u => (u 2 * u 2) ^ 2 := funext fun u => by ring
  have hlE : (feedbackSpec.freeze (feedbackSpec.alpha ρ)).realLimit ρ false (fun u : Fin 3 → ℝ => u 2 * u 2) =
      ρ true / ρ false * Real.tanh 1 ^ 4 := by
    rw [feedbackSpec_limit ρ hρ (g := fun x => x * x) (by fun_prop), hσ]
    simp only [← sq]
    rw [integral_sq_gaussianReal_zero, Real.coe_toNNReal _ hv]
  have hlF : (feedbackSpec.freeze (feedbackSpec.alpha ρ)).realLimit ρ false
      (fun u : Fin 3 → ℝ => (u 2 * u 2) ^ 2) = 3 * (ρ true / ρ false * Real.tanh 1 ^ 4) ^ 2 := by
    rw [feedbackSpec_limit ρ hρ (g := fun x => (x * x) ^ 2) (by fun_prop), hσ]
    have hx : (fun x : ℝ => (x * x) ^ 2) = fun x => x ^ 4 := funext fun x => by ring
    rw [hx, Limits.integral_pow_four_gaussianReal, Real.coe_toNNReal _ hv]
  refine ⟨(hE.2.1 1 (by norm_num)).congr_lim (feedbackSpec_alpha_one ρ hρ), ?_, fun r hr => ?_⟩
  · rw [h2, ← hlE]
    exact hE.1
  · rw [h4, show 3 * (ρ true / ρ false) ^ 2 * Real.tanh 1 ^ 8 = 3 * (ρ true / ρ false * Real.tanh 1 ^ 4) ^ 2 by ring,
      ← hlF]
    exact ((hF.2.2 r hr).1).2

/-- The two ratio vectors (ρ_false, ρ_true) = (√2, 1) and (1, 1) give different, positive energy limits. -/
theorem moment_feedback_ratio_sensitive :
    0 < tanhRatio true / tanhRatio false * Real.tanh 1 ^ 4 ∧
      tanhRatio true / tanhRatio false * Real.tanh 1 ^ 4 ≠ (1 : ℝ) / 1 * Real.tanh 1 ^ 4 := by
  have ht : 0 < Real.tanh 1 := by
    rw [Real.tanh_eq_sinh_div_cosh]
    exact div_pos (Real.sinh_pos_iff.2 one_pos) (Real.cosh_pos 1)
  have hs : Real.sqrt 2 ≠ 1 := by
    rw [Ne, Real.sqrt_eq_one]
    norm_num
  refine ⟨mul_pos (div_pos (tanhRatio_pos true) (tanhRatio_pos false)) (pow_pos ht 4), fun h => hs ?_⟩
  have h' := mul_right_cancel₀ (pow_pos ht 4).ne' h
  simp only [tanhRatio, ite_true, Bool.false_eq_true, ite_false, div_one] at h'
  rw [one_div, inv_eq_one] at h'
  exact h'

#print axioms feedbackSpec_feedback
#print axioms feedbackSpec_reads_moment
#print axioms moment_feedback_real_ratio_instance
#print axioms moment_feedback_ratio_sensitive

end TensorEngine.VardimReal
