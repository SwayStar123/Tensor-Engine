/- The sign of the heat-flow derivative and the smooth product inequality (P76 (4.5), smooth case).

   Stein's identity for T ~ N(0, R) applied to Φ = P α_i turns E[P θ_i] into E[P(½ Σ_j R_ij α_i α_j − α_i²)]
   (`integral_flowP_mul_theta`, using R_ii = 1), so F' = ½ E[P αᵀ(R − 2I)α] ≤ 0 when R ⪯ 2I, and
   E Π √g_i(T_i) = F(1) ≤ F(0) = Π (E g_i(N))^{1/2} (`prodIneq_smooth`). -/
import TensorEngine.Proofs.Programs.Measurable.Flow
import TensorEngine.Proofs.Programs.Measurable.GaussStein

open MeasureTheory ProbabilityTheory Real Filter Matrix

noncomputable section

namespace TensorEngine.Programs.Measurable

variable {n : ℕ} {R : Matrix (Fin n) (Fin n) ℝ} {K m : ℝ}

/-- αᵀRα ≤ 2|α|² when R ⪯ 2I. -/
lemma quad_le_two {R : Matrix (Fin n) (Fin n) ℝ} (h2 : ((2 : ℝ) • 1 - R).PosSemidef) (v : Fin n → ℝ) :
    ∑ i, ∑ j, R i j * v i * v j ≤ 2 * ∑ i, v i ^ 2 := by
  have h := h2.dotProduct_mulVec_nonneg v
  simp only [star_trivial, dotProduct, mulVec, Matrix.sub_apply, Matrix.smul_apply, one_apply, smul_eq_mul,
    mul_ite, mul_one, mul_zero, sub_mul, ite_mul, zero_mul, Finset.sum_sub_distrib, Finset.sum_ite_eq,
    Finset.mem_univ, ite_true, Finset.mul_sum, mul_sub] at h
  have hs : ∑ i, ∑ j, R i j * v i * v j = ∑ i, ∑ j, v i * (R i j * v j) :=
    Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
  have h2v : ∑ x, v x * (2 * v x) = ∑ i, 2 * v i ^ 2 := Finset.sum_congr rfl fun i _ => by ring
  rw [hs, Finset.mul_sum, ← h2v]
  linarith

variable {g g' g'' : Fin n → ℝ → ℝ}
  (hg : ∀ i, C2Bounded (g i) (g' i) (g'' i) K) (hm : 0 < m) (hgm : ∀ i x, m ≤ g i x)
include hg hm hgm

/-- Stein's identity for Φ = P α_i: E[P θ_i] = E[P(½ Σ_j R_ij α_i α_j − α_i²)] (R ⪰ 0, R_ii = 1, 0 < t). -/
lemma integral_flowP_mul_theta (hR : R.PosSemidef) (hdiag : ∀ i, R i i = 1) {t : ℝ} (ht0 : 0 < t)
    (ht1 : t ≤ 1) (i : Fin n) :
    ∫ T, flowP g t T * flowTheta (g i) (g' i) (g'' i) t (T i) ∂multivariateGaussian 0 R =
      ∫ T, flowP g t T * (∑ j, R i j * flowA (g i) (g' i) t (T i) * flowA (g j) (g' j) t (T j) / 2 -
        flowA (g i) (g' i) t (T i) ^ 2) ∂multivariateGaussian 0 R := by
  set μ := multivariateGaussian (0 : EuclideanSpace ℝ (Fin n)) R
  set P := flowP g t
  set U := fun l y => √(heatV (g l) t y)
  set α := fun l y => flowA (g l) (g' l) t y
  set X := fun y => heatV (g'' i) t y / heatV (g i) t y
  set dα := fun y => √t * (heatV (g'' i) t y / (2 * heatV (g i) t y) - 2 * α i y ^ 2)
  have hK : 0 ≤ K := (hg i).nonneg
  set a := K / (2 * m)
  have ha : 0 ≤ a := by positivity
  have hst : √t ≤ 1 := sqrt_le_one.mpr ht1
  have hst0 : 0 < √t := sqrt_pos.mpr ht0
  have hα : ∀ l y, |α l y| ≤ a := fun l y => abs_flowA_le (hg l) hm (hgm l) t y
  have hX : ∀ y, |X y| ≤ K / m := abs_heatV''_div_le (hg i) hm (hgm i) t
  have hP0 : ∀ T, 0 ≤ P T := flowP_nonneg t
  have hP1 : ∀ T, P T ≤ √K ^ n := flowP_le hg t
  have hPc : Continuous P := continuous_flowP hg t
  have hαc : ∀ l, Continuous (α l) := fun l => continuous_flowA (hg l) hm (hgm l) t
  have hXc : Continuous X := (continuous_heatV_y (hg i).c2 (hg i).b2 t).div
    (continuous_heatV_y (hg i).continuous (hg i).b0 t) fun y => (heatV_pos (hg i) hm (hgm i) t y).ne'
  -- Φ = P α_i, its derivative, and the partials
  set Φ' : EuclideanSpace ℝ (Fin n) → EuclideanSpace ℝ (Fin n) →L[ℝ] ℝ := fun T =>
    P T • (dα (T i) • EuclideanSpace.proj i) + α i (T i) • ∑ l, (∏ k ∈ Finset.univ.erase l, U k (T k)) •
      ((√t * α l (T l) * U l (T l)) • EuclideanSpace.proj l)
  have hproj : ∀ l (T : EuclideanSpace ℝ (Fin n)), HasFDerivAt (fun T : EuclideanSpace ℝ (Fin n) => T l)
      (EuclideanSpace.proj (𝕜 := ℝ) l) T := fun l T => by
    rw [← EuclideanSpace.coe_proj ℝ]
    exact (EuclideanSpace.proj (𝕜 := ℝ) (ι := Fin n) l).hasFDerivAt
  have hΦ : ∀ T, HasFDerivAt (fun T : EuclideanSpace ℝ (Fin n) => P T * α i (T i)) (Φ' T) T := fun T => by
    have hU : ∀ l ∈ Finset.univ, HasFDerivAt (fun T : EuclideanSpace ℝ (Fin n) => U l (T l))
        ((√t * α l (T l) * U l (T l)) • EuclideanSpace.proj (𝕜 := ℝ) l) T := fun l _ =>
      HasDerivAt.comp_hasFDerivAt (h₂ := U l) T (hasDerivAt_sqrt_heatV_y (hg l) hm (hgm l) t (T l)) (hproj l T)
    exact (HasFDerivAt.finsetProd hU).mul (HasDerivAt.comp_hasFDerivAt (h₂ := α i) T
      (hasDerivAt_flowA_y (hg i) hm (hgm i) t (T i)) (hproj i T))
  have hev : ∀ T j, Φ' T (EuclideanSpace.single j 1) =
      (if i = j then P T * dα (T i) else 0) + √t * α i (T i) * α j (T j) * P T := fun T j => by
    simp [Φ', PiLp.single_apply, Finset.sum_ite_eq']
    rw [show P T = (∏ x ∈ Finset.univ.erase j, U x (T x)) * U j (T j) from
      (Finset.prod_erase_mul _ _ (Finset.mem_univ j)).symm]
    ring
  -- bounds for Stein's identity
  have hdα : ∀ y, |dα y| ≤ a + 2 * a ^ 2 := fun y => by
    have h1 : |heatV (g'' i) t y / (2 * heatV (g i) t y)| ≤ a := by
      have hV := heatV_pos (hg i) hm (hgm i) t y
      rw [abs_div, abs_of_pos (by positivity : 0 < 2 * heatV (g i) t y)]
      exact div_le_div₀ hK (abs_heatV_le (hg i).b2 t y) (by positivity)
        (by linarith [le_heatV (hg i).continuous.measurable (hg i).b0 (hgm i) t y])
    have h2 : |2 * α i y ^ 2| ≤ 2 * a ^ 2 := by
      rw [abs_mul, abs_two, abs_pow]
      gcongr
      exact hα i y
    simp only [dα]
    rw [abs_mul, abs_of_pos hst0]
    calc √t * |_| ≤ 1 * (a + 2 * a ^ 2) :=
          mul_le_mul hst ((abs_sub _ _).trans (add_le_add h1 h2)) (abs_nonneg _) zero_le_one
      _ = a + 2 * a ^ 2 := one_mul _
  set C := √K ^ n * (a + 3 * a ^ 2)
  have hKn : 0 ≤ √K ^ n := by positivity
  have hbΦ : ∀ T, |P T * α i (T i)| ≤ C := fun T => by
    rw [abs_mul, abs_of_nonneg (hP0 T)]
    calc P T * |α i (T i)| ≤ √K ^ n * a := mul_le_mul (hP1 T) (hα i _) (abs_nonneg _) hKn
      _ ≤ C := mul_le_mul_of_nonneg_left (by nlinarith) hKn
  have hbΦ' : ∀ T j, |Φ' T (EuclideanSpace.single j 1)| ≤ C := fun T j => by
    rw [hev]
    have h1 : |(if i = j then P T * dα (T i) else 0)| ≤ √K ^ n * (a + 2 * a ^ 2) := by
      split_ifs
      · rw [abs_mul, abs_of_nonneg (hP0 T)]
        exact mul_le_mul (hP1 T) (hdα _) (abs_nonneg _) hKn
      · simp only [abs_zero]
        positivity
    have h2 : |√t * α i (T i) * α j (T j) * P T| ≤ √K ^ n * a ^ 2 := by
      rw [abs_mul, abs_mul, abs_mul, abs_of_pos hst0, abs_of_nonneg (hP0 T)]
      have := mul_le_mul (hα i (T i)) (hα j (T j)) (abs_nonneg _) ha
      have h3 : √t * |α i (T i)| * |α j (T j)| ≤ a ^ 2 := by nlinarith [abs_nonneg (α i (T i))]
      calc _ ≤ a ^ 2 * √K ^ n := mul_le_mul h3 (hP1 T) (hP0 T) (by positivity)
        _ = √K ^ n * a ^ 2 := mul_comm _ _
    calc _ ≤ √K ^ n * (a + 2 * a ^ 2) + √K ^ n * a ^ 2 := (abs_add_le _ _).trans (add_le_add h1 h2)
      _ = C := by ring
  have hstein := stein_multivariateGaussian hR i hΦ hbΦ hbΦ'
  -- integrability of the three pieces
  have hTint : Integrable (fun T : EuclideanSpace ℝ (Fin n) => ‖T‖) μ := IsGaussian.integrable_id.norm
  have hcoord : Continuous fun T : EuclideanSpace ℝ (Fin n) => T i := (EuclideanSpace.proj i).continuous
  have hI1 : Integrable (fun T : EuclideanSpace ℝ (Fin n) => T i * (P T * α i (T i))) μ :=
    (hTint.mul_const C).mono' ((hcoord.mul (hPc.mul ((hαc i).comp hcoord))).aestronglyMeasurable)
      (Eventually.of_forall fun T => by
        rw [Real.norm_eq_abs, abs_mul]
        exact mul_le_mul (PiLp.norm_apply_le T i) (hbΦ T) (abs_nonneg _) (norm_nonneg _))
  have hI2 : Integrable (fun T : EuclideanSpace ℝ (Fin n) => P T * X (T i)) μ :=
    Integrable.of_bound (hPc.mul (hXc.comp hcoord)).aestronglyMeasurable (√K ^ n * (K / m))
      (Eventually.of_forall fun T => by
        rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (hP0 T)]
        exact mul_le_mul (hP1 T) (hX _) (abs_nonneg _) hKn)
  have hevc : ∀ j, Continuous fun T => Φ' T (EuclideanSpace.single j 1) := fun j => by
    simp_rw [hev]
    refine Continuous.add ?_ (by fun_prop)
    split_ifs
    · exact hPc.mul ((continuous_const.mul (((continuous_heatV_y (hg i).c2 (hg i).b2 t).div
        (continuous_const.mul (continuous_heatV_y (hg i).continuous (hg i).b0 t)) fun y =>
          (mul_pos two_pos (heatV_pos (hg i) hm (hgm i) t y)).ne').sub
        (continuous_const.mul ((hαc i).pow 2)))).comp hcoord)
    · exact continuous_const
  have hI3 : ∀ j, Integrable (fun T => Φ' T (EuclideanSpace.single j 1)) μ := fun j =>
    Integrable.of_bound (hevc j).aestronglyMeasurable C
      (Eventually.of_forall fun T => (Real.norm_eq_abs _).trans_le (hbΦ' T j))
  -- the two sides as the same combination of integrals
  have hθ : ∀ T : EuclideanSpace ℝ (Fin n), P T * flowTheta (g i) (g' i) (g'' i) t (T i) =
      1 / (2 * √t) * (T i * (P T * α i (T i))) - 1 / 4 * (P T * X (T i)) := fun T => by
    have hV := heatV_pos (hg i) hm (hgm i) t (T i)
    simp only [flowTheta, X, α]
    field_simp
  have hpt : ∀ T : EuclideanSpace ℝ (Fin n),
      P T * (∑ j, R i j * α i (T i) * α j (T j) / 2 - α i (T i) ^ 2) =
        1 / (2 * √t) * ∑ j, R i j * Φ' T (EuclideanSpace.single j 1) - 1 / 4 * (P T * X (T i)) := fun T => by
    have hV := heatV_pos (hg i) hm (hgm i) t (T i)
    simp_rw [hev, mul_add, Finset.sum_add_distrib, mul_ite, mul_zero, Finset.sum_ite_eq, Finset.mem_univ,
      ite_true, hdiag]
    set S := ∑ x, R i x * α i (T i) * α x (T x)
    rw [← Finset.sum_div, show ∑ x, R i x * (√t * α i (T i) * α x (T x) * P T) = √t * P T * S by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun x _ => by ring]
    simp only [dα, X]
    field_simp
    ring
  rw [integral_congr_ae (Eventually.of_forall hθ), integral_congr_ae (Eventually.of_forall hpt)]
  rw [integral_sub (hI1.const_mul _) (hI2.const_mul _), integral_sub ((integrable_finsetSum _ fun j _ =>
    (hI3 j).const_mul _).const_mul _) (hI2.const_mul _), integral_const_mul, integral_const_mul,
    integral_const_mul, integral_finsetSum _ fun j _ => (hI3 j).const_mul _, hstein]
  simp_rw [integral_const_mul]
  rfl

/-- F'(t) ≤ 0 on (0, 1): E[P Σ_i θ_i] = E[P(½ αᵀRα − |α|²)] ≤ 0. -/
lemma flowF_deriv_nonpos (hR : R.PosSemidef) (hdiag : ∀ i, R i i = 1) (h2 : ((2 : ℝ) • 1 - R).PosSemidef)
    {t : ℝ} (ht0 : 0 < t) (ht1 : t < 1) :
    ∫ T, flowP g t T * ∑ i, flowTheta (g i) (g' i) (g'' i) t (T i) ∂multivariateGaussian 0 R ≤ 0 := by
  set μ := multivariateGaussian (0 : EuclideanSpace ℝ (Fin n)) R
  set α := fun l y => flowA (g l) (g' l) t y
  set a := K / (2 * m)
  set c := a / (2 * √t)
  have hP0 := flowP_nonneg (g := g) t
  have hP1 := flowP_le hg t
  have hPc := continuous_flowP hg t
  have hKn : 0 ≤ √K ^ n := by positivity
  have hcoord : ∀ i, Continuous fun T : EuclideanSpace ℝ (Fin n) => T i := fun i => (EuclideanSpace.proj i).continuous
  have hTint : Integrable (fun T : EuclideanSpace ℝ (Fin n) => ‖T‖) μ := IsGaussian.integrable_id.norm
  have hIθ : ∀ i, Integrable (fun T => flowP g t T * flowTheta (g i) (g' i) (g'' i) t (T i)) μ := fun i =>
    (((hTint.mul_const c).add (integrable_const (K / m / 4))).const_mul (√K ^ n)).mono'
      (hPc.mul ((continuous_flowTheta (hg i) hm (hgm i) t).comp (hcoord i))).aestronglyMeasurable
      (Eventually.of_forall fun T => by
        have hK := (hg i).nonneg
        have hc : 0 ≤ c := by positivity
        rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (hP0 T)]
        refine mul_le_mul (hP1 T) ((abs_flowTheta_le (hg i) hm (hgm i) ht0 le_rfl (T i)).trans ?_) (abs_nonneg _)
          hKn
        show _ ≤ ‖T‖ * c + K / m / 4
        gcongr
        exact PiLp.norm_apply_le T i)
  have hαc : ∀ l, Continuous fun T : EuclideanSpace ℝ (Fin n) => α l (T l) := fun l =>
    (continuous_flowA (hg l) hm (hgm l) t).comp (hcoord l)
  have hIq : ∀ i, Integrable (fun T => flowP g t T *
      (∑ j, R i j * α i (T i) * α j (T j) / 2 - α i (T i) ^ 2)) μ := fun i => by
    have hcq : Continuous fun T : EuclideanSpace ℝ (Fin n) =>
        flowP g t T * (∑ j, R i j * α i (T i) * α j (T j) / 2 - α i (T i) ^ 2) :=
      hPc.mul ((continuous_finsetSum _ fun j _ => ((continuous_const.mul (hαc i)).mul (hαc j)).div_const 2).sub
        ((hαc i).pow 2))
    refine Integrable.of_bound hcq.aestronglyMeasurable (√K ^ n * (∑ j, |R i j| * a ^ 2 / 2 + a ^ 2))
      (Eventually.of_forall fun T => by
        have hα : ∀ l y, |α l y| ≤ a := fun l y => abs_flowA_le (hg l) hm (hgm l) t y
        have ha : 0 ≤ a := (abs_nonneg _).trans (hα i 0)
        rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (hP0 T)]
        refine mul_le_mul (hP1 T) ((abs_sub _ _).trans (add_le_add ((Finset.abs_sum_le_sum_abs _ _).trans
          (Finset.sum_le_sum fun j _ => ?_)) ?_)) (abs_nonneg _) hKn
        · rw [abs_div, abs_two, abs_mul, abs_mul]
          have := mul_le_mul (hα i (T i)) (hα j (T j)) (abs_nonneg _) ha
          have := mul_le_mul_of_nonneg_left this (abs_nonneg (R i j))
          linarith [show |R i j| * a ^ 2 = |R i j| * (a * a) by ring]
        · rw [abs_pow]
          exact pow_le_pow_left₀ (abs_nonneg _) (hα i (T i)) 2)
  calc ∫ T, flowP g t T * ∑ i, flowTheta (g i) (g' i) (g'' i) t (T i) ∂μ
      = ∑ i, ∫ T, flowP g t T * flowTheta (g i) (g' i) (g'' i) t (T i) ∂μ := by
        simp_rw [Finset.mul_sum]
        exact integral_finsetSum _ fun i _ => hIθ i
    _ = ∑ i, ∫ T, flowP g t T * (∑ j, R i j * α i (T i) * α j (T j) / 2 - α i (T i) ^ 2) ∂μ :=
        Finset.sum_congr rfl fun i _ => integral_flowP_mul_theta hg hm hgm hR hdiag ht0 ht1.le i
    _ = ∫ T, ∑ i, flowP g t T * (∑ j, R i j * α i (T i) * α j (T j) / 2 - α i (T i) ^ 2) ∂μ :=
        (integral_finsetSum _ fun i _ => hIq i).symm
    _ ≤ 0 := integral_nonpos fun T => by
        rw [← Finset.mul_sum]
        refine mul_nonpos_of_nonneg_of_nonpos (hP0 T) ?_
        rw [Finset.sum_sub_distrib]
        have hq := quad_le_two h2 fun l => α l (T l)
        have : ∑ i, ∑ j, R i j * α i (T i) * α j (T j) / 2 = (∑ i, ∑ j, R i j * α i (T i) * α j (T j)) / 2 := by
          rw [Finset.sum_div]
          exact Finset.sum_congr rfl fun i _ => (Finset.sum_div _ _ _).symm
        rw [this]
        linarith

/-- P76 (4.5), smooth case: E Π_i √g_i(T_i) ≤ Π_i (E g_i(N))^{1/2} for T ~ N(0, R), R_ii = 1, R ⪯ 2I, and g_i of
class C² with g_i ≥ m > 0 and g_i, g_i', g_i'' bounded. -/
theorem prodIneq_smooth (hR : R.PosSemidef) (hdiag : ∀ i, R i i = 1) (h2 : ((2 : ℝ) • 1 - R).PosSemidef) :
    ∫ T, ∏ i, √(g i (T i)) ∂multivariateGaussian 0 R ≤ ∏ i, √(∫ x, g i x ∂gaussianReal 0 1) := by
  rw [← flowF_one, ← flowF_zero (R := R)]
  have hanti : AntitoneOn (flowF R g) (Set.Icc 0 1) := by
    refine antitoneOn_of_deriv_nonpos (convex_Icc 0 1) (continuous_flowF hg).continuousOn ?_ ?_
    · rw [interior_Icc]
      exact fun t ht => (hasDerivAt_flowF hg hm hgm ht.1 ht.2).differentiableAt.differentiableWithinAt
    · rw [interior_Icc]
      intro t ht
      rw [(hasDerivAt_flowF hg hm hgm ht.1 ht.2).deriv]
      exact flowF_deriv_nonpos hg hm hgm hR hdiag h2 ht.1 ht.2
  exact hanti (Set.left_mem_Icc.2 zero_le_one) (Set.right_mem_Icc.2 zero_le_one) zero_le_one

end TensorEngine.Programs.Measurable
