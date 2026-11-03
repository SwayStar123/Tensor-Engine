/- p7c §9 witnesses of the pseudo-Lipschitz real-ratio master theorem at the irrational ratios (√2, 1): the
   SwiGLU-type program and its GEGLU-type twin (`gluSpec` with SiLU, GELU), both pseudo-Lipschitz and not Lipschitz,
   with product tests. Their limits are nondegenerate: the energy of `h³ = Wᵀ(f(h⁰) ⊙ h¹)` is
   (ρ_true / ρ_false) E[f(g)²] > 0, g ~ N(0, 1). -/
import TensorEngine.Proofs.Gelu.Pointwise
import TensorEngine.Proofs.VardimPL.Master
import TensorEngine.Proofs.VardimPL.Witness

open Filter Topology MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.VardimReal

open Programs Ops

/-- The GEGLU-type program: activation GELU. -/
abbrev gegluSpec : Spec Bool := gluSpec fun x => gelu x

private theorem gelu_lipschitz_two (x y : ℝ) : |gelu x - gelu y| ≤ 2 * |x - y| :=
  (Gelu.gelu_lipschitz x y).trans (mul_le_mul_of_nonneg_right (by norm_num) (abs_nonneg _))

/-- The GEGLU program is pseudo-Lipschitz with `L = 2`, degree 1. -/
theorem gegluSpec_pl : PLProgram gegluSpec 5 2 1 :=
  gluSpec_pl Gelu.abs_gelu_le gelu_lipschitz_two

/-- The GEGLU program is not Lipschitz for any constant: `GELU t = t Φ(t) ≥ t / 2` for `t ≥ 0`. -/
theorem gegluSpec_not_lipschitz (L : ℝ) : ¬ LipschitzProgram gegluSpec 5 L :=
  gluSpec_not_lipschitz (fun t ht => by
    have hΦ : 1 / 2 ≤ normCdf t := Gelu.normCdf_zero ▸ Gelu.strictMono_normCdf.monotone ht
    rw [Gelu.gelu_eq]
    nlinarith) L

section Limit

variable {f : ℝ → ℝ} (hb : ∀ x, |f x| ≤ |x|) (hl : ∀ x y, |f x - f y| ≤ 2 * |x - y|) {ρ : Bool → ℝ}
  (hρ : ∀ c, 0 < ρ c)

include hb hl hρ

/-- The hats `h⁰, h¹` of `W 1, V 1` are independent standard normals. -/
private theorem stage_two_hatCov : ((gluSpec f).stage ρ 2).hatCov 2 = 1 := by
  ext i j
  rw [Stage.hatCov, Matrix.of_apply, (gluSpec f).stage_cov_eq ρ (gluSpec_pl hb hl) hρ (by norm_num) i.isLt j.isLt]
  fin_cases i <;> fin_cases j <;>
    simp [Spec.sameClass, Spec.hatScale, Spec.inputClass, Stage.expect, Stage.input, Spec.rowInput, gluSpec,
      gluGate, (hρ false).ne']

/-- Stage-3 expectations of functions of `h⁰, h¹` factor over two independent standard normals. -/
private theorem expect_three {F₀ F₁ : ℝ → ℝ} (h₀ : Continuous F₀) (h₁ : Continuous F₁) :
    ((gluSpec f).stage ρ 3).expect 3 (fun h => F₀ (h 0) * F₁ (h 1)) =
      (∫ x, F₀ x ∂gaussianReal 0 1) * ∫ x, F₁ x ∂gaussianReal 0 1 := by
  have hc : Continuous fun h : EuclideanSpace ℝ (Fin 2) => F₀ (padHats h 0) * F₁ (padHats h 1) := by
    simp only [padHats, Nat.ofNat_pos, Nat.one_lt_ofNat, dite_true]
    fun_prop
  rw [(gluSpec f).expect_stage_of_le ρ ((gluSpec_pl hb hl).mono (by norm_num)) hρ (k := 2) (by norm_num) _
    (fun h h' hh => by rw [hh 0 (by norm_num), hh 1 (by norm_num)]) hc.aestronglyMeasurable, Stage.expect,
    stage_two_hatCov hb hl hρ, multivariateGaussian_zero_one, ← map_pi_eq_stdGaussian,
    integral_map (by fun_prop) hc.aestronglyMeasurable]
  simp only [padHats]
  rw [← integral_prod_mul, ← (measurePreserving_finTwoArrow (gaussianReal 0 1)).integral_comp']
  rfl

omit hb hl hρ in
/-- `h¹ = V 1` has no reverse history, so no correction. -/
private theorem coef_one : ((gluSpec f).stage ρ 3).coef 1 0 = 0 := by
  have hb : ((gluSpec f).stage ρ 1).cross (gluSpec f) 1 = 0 := funext fun i => by
    fin_cases i
    simp [Stage.cross, Spec.reverse, gluSpec]
  rw [(gluSpec f).stage_coef_of_le ρ (k := 2) (by norm_num) (by norm_num), Spec.stage_succ_coef]
  simp [Stage.coefVec, hb]

omit hb hl hρ in
/-- The input of `h³` is `X₃ = f(h⁰) h¹`. -/
private theorem input_three (h : ℕ → ℝ) : ((gluSpec f).stage ρ 3).input (gluSpec f) 3 3 h = f (h 0) * h 1 := by
  simp [Stage.input, Spec.rowInput, Spec.row, coef_one (ρ := ρ)]
  simp [Spec.outputClass, Spec.inputClass, gluSpec, gluGate, Fin.snoc]

/-- The reverse history of `h³` is `h⁰ = W 1`, whose cross moment E[ĥ⁰ f(ĥ⁰) ĥ¹] vanishes: no correction. -/
private theorem coefVec_three : ((gluSpec f).stage ρ 3).coefVec (gluSpec f) ρ 3 = 0 := by
  have hc : Continuous f :=
    (LipschitzWith.of_dist_le_mul (K := 2) fun x y => by simpa [Real.dist_eq] using hl x y).continuous
  have hb : ((gluSpec f).stage ρ 3).cross (gluSpec f) 3 = 0 := funext fun i => by
    fin_cases i
    · simp only [Stage.cross, input_three, ← mul_assoc]
      rw [expect_three hb hl hρ (F₀ := fun x => x * f x) (F₁ := fun x => x)
        (continuous_id.mul hc) continuous_id]
      simp
    all_goals simp [Stage.cross, Spec.reverse, gluSpec]
  simp [Stage.coefVec, hb]

/-- The class-false energy of `h³ = Wᵀ(f(h⁰) ⊙ h¹)` is its hat variance `t₃ E[X₃²]`, `t₃ = ρ_true / ρ_false`. -/
theorem gluSpec_realLimit :
    (gluSpec f).realLimit (T := 5) ρ false (fun u => u 3 * u 3) =
      ρ true / ρ false * ∫ x, f x ^ 2 ∂gaussianReal 0 1 := by
  have hc : Continuous f :=
    (LipschitzWith.of_dist_le_mul (K := 2) fun x y => by simpa [Real.dist_eq] using hl x y).continuous
  have hS := (gluSpec f).stage_posSemidef ρ (gluSpec_pl hb hl) hρ le_rfl
  have hrow : ∀ h : EuclideanSpace ℝ (Fin 5), (gluSpec f).realRow ρ 5 false h 3 = h 3 := fun h => by
    simp [Spec.realRow, Spec.row, (gluSpec f).stage_coef_of_le ρ (k := 4) (by norm_num : 4 ≤ 5)
      (by norm_num : 3 < 4), Spec.stage_succ_coef, coefVec_three hb hl hρ]
    simp [Spec.outputClass, gluSpec, Fin.snoc, padHats]
  have hcov : ((gluSpec f).stage ρ 5).hatCov 5 3 3 = ρ true / ρ false * ∫ x, f x ^ 2 ∂gaussianReal 0 1 := by
    rw [Stage.hatCov, Matrix.of_apply, (gluSpec f).stage_cov_of_le ρ (k := 4) (by norm_num) (by norm_num)
      (by norm_num)]
    change ((gluSpec f).stage ρ (3 + 1)).cov 3 3 = _
    rw [Spec.stage_succ_cov_new _ _ 3 (Or.inl ⟨rfl, le_rfl⟩)]
    simp_rw [input_three, show ∀ x y : ℝ, f x * y * (f x * y) = f x ^ 2 * y ^ 2 from fun _ _ => by ring]
    rw [expect_three hb hl hρ (F₀ := fun x => f x ^ 2) (F₁ := fun x => x ^ 2) (hc.pow 2)
      (continuous_pow 2),
      integral_sq_gaussianReal_zero]
    simp [Spec.sameClass, Spec.hatScale, Spec.inputClass, gluSpec]
  have hmp := measurePreserving_eval_multivariateGaussian (μ := 0) hS (i := 3)
  simp only [Spec.realLimit, hrow, ← sq]
  rw [← integral_map hmp.measurable.aemeasurable (continuous_pow 2).aestronglyMeasurable, hmp.map_eq]
  simp only [WithLp.ofLp_zero, Pi.zero_apply]
  rw [integral_sq_gaussianReal_zero, Real.coe_toNNReal _ hS.diag_nonneg, ← hcov]

end Limit

/-- At (√2, 1) the energy of `h³` is E[f(g)²] / √2 > 0 when `f` vanishes only at 0, and √2 times larger at
    (1, 1): the limit is nondegenerate and depends on the real ratios. -/
theorem gluSpec_real_ratio_limit {f : ℝ → ℝ} (hb : ∀ x, |f x| ≤ |x|) (hl : ∀ x y, |f x - f y| ≤ 2 * |x - y|)
    (hz : ∀ x ≠ 0, f x ≠ 0) :
    (gluSpec f).realLimit (T := 5) tanhRatio false (fun u => u 3 * u 3) =
        (∫ x, f x ^ 2 ∂gaussianReal 0 1) / Real.sqrt 2 ∧
      0 < (gluSpec f).realLimit (T := 5) tanhRatio false (fun u => u 3 * u 3) ∧
      (gluSpec f).realLimit (T := 5) (fun _ => 1) false (fun u => u 3 * u 3) =
        Real.sqrt 2 * (gluSpec f).realLimit (T := 5) tanhRatio false (fun u => u 3 * u 3) := by
  have hc : Continuous f :=
    (LipschitzWith.of_dist_le_mul (K := 2) fun x y => by simpa [Real.dist_eq] using hl x y).continuous
  have hint : Integrable (fun x => f x ^ 2) (gaussianReal 0 1) := by
    refine ((memLp_id_gaussianReal 2).integrable_sq).mono ?_ (.of_forall fun x => ?_)
    · exact (hc.pow 2).aestronglyMeasurable
    · simp only [Real.norm_eq_abs, id, abs_pow, sq_abs]
      exact sq_le_sq.2 (hb x)
  have hpos : 0 < ∫ x, f x ^ 2 ∂gaussianReal 0 1 := by
    rw [integral_pos_iff_support_of_nonneg (fun x => sq_nonneg _) hint]
    refine lt_of_lt_of_le ?_ (measure_mono fun x (hx : x ∈ ({0} : Set ℝ)ᶜ) => pow_ne_zero 2 (hz x hx))
    rw [measure_compl (measurableSet_singleton 0) (measure_ne_top _ _),
      gaussianReal_absolutelyContinuous 0 one_ne_zero (Real.volume_singleton), measure_univ]
    simp
  have hlim := gluSpec_realLimit hb hl tanhRatio_pos
  simp only [tanhRatio, ite_true, Bool.false_eq_true, ite_false] at hlim
  refine ⟨by rw [hlim, one_div_mul_eq_div], by rw [hlim]; positivity, ?_⟩
  rw [gluSpec_realLimit hb hl fun _ => one_pos, hlim]
  field_simp

/-- At the ratios (√2, 1) the SwiGLU-type program's class average of `u_j u_l` (the energy for `j = l`) converges
    in probability to its real-ratio limit, continuous in the ratios. -/
theorem swiglu_real_pl_instance (c : Bool) (j l : Fin 5) (n : ℕ → Bool → ℕ)
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (𝓝 (tanhRatio c))) :
    CvP (fun m => law swigluSpec (n m))
        (fun m W => empiricalAverage swigluSpec (n m) (execute swigluSpec (n m) W 5) c fun u => u j * u l)
        (swigluSpec.realLimit tanhRatio c fun u => u j * u l) ∧
      ContinuousAt (fun ρ => swigluSpec.realLimit ρ c fun u => u j * u l) tanhRatio :=
  netsor_master_vardim_real_pl swigluSpec swigluSpec_pl c _ (pseudoLipschitz_mul_coord j l) tanhRatio tanhRatio_pos
    n hn

/-- The SwiGLU limit of `h³`'s energy at (√2, 1) is E[SiLU(g)²] / √2 > 0, and √2 times larger at (1, 1). -/
theorem swiglu_real_pl_limit :
    swigluSpec.realLimit (T := 5) tanhRatio false (fun u => u 3 * u 3) =
        (∫ x, silu x ^ 2 ∂gaussianReal 0 1) / Real.sqrt 2 ∧
      0 < swigluSpec.realLimit (T := 5) tanhRatio false (fun u => u 3 * u 3) ∧
      swigluSpec.realLimit (T := 5) (fun _ => 1) false (fun u => u 3 * u 3) =
        Real.sqrt 2 * swigluSpec.realLimit (T := 5) tanhRatio false (fun u => u 3 * u 3) :=
  gluSpec_real_ratio_limit (fun x => (abs_silu_facts x).1) silu_lipschitz_two fun x hx => by
    rw [silu_real]
    exact mul_ne_zero hx (Real.sigmoid_pos x).ne'

/-- The same for the GEGLU-type program. -/
theorem geglu_real_pl_instance (c : Bool) (j l : Fin 5) (n : ℕ → Bool → ℕ)
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (𝓝 (tanhRatio c))) :
    CvP (fun m => law gegluSpec (n m))
        (fun m W => empiricalAverage gegluSpec (n m) (execute gegluSpec (n m) W 5) c fun u => u j * u l)
        (gegluSpec.realLimit tanhRatio c fun u => u j * u l) ∧
      ContinuousAt (fun ρ => gegluSpec.realLimit ρ c fun u => u j * u l) tanhRatio :=
  netsor_master_vardim_real_pl gegluSpec gegluSpec_pl c _ (pseudoLipschitz_mul_coord j l) tanhRatio tanhRatio_pos
    n hn

/-- The GEGLU limit of `h³`'s energy at (√2, 1) is E[GELU(g)²] / √2 > 0, and √2 times larger at (1, 1). -/
theorem geglu_real_pl_limit :
    gegluSpec.realLimit (T := 5) tanhRatio false (fun u => u 3 * u 3) =
        (∫ x, gelu x ^ 2 ∂gaussianReal 0 1) / Real.sqrt 2 ∧
      0 < gegluSpec.realLimit (T := 5) tanhRatio false (fun u => u 3 * u 3) ∧
      gegluSpec.realLimit (T := 5) (fun _ => 1) false (fun u => u 3 * u 3) =
        Real.sqrt 2 * gegluSpec.realLimit (T := 5) tanhRatio false (fun u => u 3 * u 3) :=
  gluSpec_real_ratio_limit Gelu.abs_gelu_le gelu_lipschitz_two fun x hx => by
      rw [Gelu.gelu_eq]
      exact mul_ne_zero hx (Gelu.normCdf_pos x).ne'

#print axioms gegluSpec_pl
#print axioms gegluSpec_not_lipschitz
#print axioms gluSpec_realLimit
#print axioms gluSpec_real_ratio_limit
#print axioms swiglu_real_pl_instance
#print axioms swiglu_real_pl_limit
#print axioms geglu_real_pl_instance
#print axioms geglu_real_pl_limit

end TensorEngine.VardimReal
