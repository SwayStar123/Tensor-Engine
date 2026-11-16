/- The heat-flow proof of the Gaussian product inequality (4.5), smooth case (P76 §4).

   For T ~ N(0, R) with R_ii = 1, R ⪯ 2I, and g_i of class C² with g_i ≥ m > 0 and g_i, g_i', g_i'' bounded,
   F(t) = E Π_i √V_i(t, T_i), V_i(t, y) = E g_i(√t y + √(1−t) N), satisfies F' = ½ E[Π_i √V_i · αᵀ(R − 2I)α] ≤ 0 with
   α_i = ∂_y V_i/(2√t V_i) (Stein's identity for T), so E Π √g_i(T_i) = F(1) ≤ F(0) = Π (E g_i(N))^{1/2}
   (`prodIneq_smooth`). -/
import Mathlib.Probability.Distributions.Gaussian.Multivariate
import TensorEngine.Proofs.Programs.Measurable.Heat

open MeasureTheory ProbabilityTheory Real Filter Metric Matrix

noncomputable section

namespace TensorEngine.Programs.Measurable

variable {g g' g'' : ℝ → ℝ} {K m : ℝ}

/-- Continuous bounded g: y ↦ V(t, y) is continuous. -/
lemma continuous_heatV_y {f : ℝ → ℝ} (hf : Continuous f) (hb : ∀ x, |f x| ≤ K) (t : ℝ) :
    Continuous (heatV f t) :=
  continuous_of_dominated (bound := fun _ => K)
    (fun y => (hf.comp (by fun_prop)).aestronglyMeasurable)
    (fun y => Eventually.of_forall fun z => (Real.norm_eq_abs _).trans_le (hb _)) (integrable_const K)
    (Eventually.of_forall fun z => hf.comp (by fun_prop))

/-- The log-derivative weight α(t, y) = V[g'](t, y)/(2V[g](t, y)). -/
def flowA (g g' : ℝ → ℝ) (t y : ℝ) : ℝ := heatV g' t y / (2 * heatV g t y)

/-- The time log-derivative θ(t, y) = ∂_t V/(2V) = yα/(2√t) − V[g'']/(4V). -/
def flowTheta (g g' g'' : ℝ → ℝ) (t y : ℝ) : ℝ := y * flowA g g' t y / (2 * √t) - heatV g'' t y / (4 * heatV g t y)

section OneDim

variable (hg : C2Bounded g g' g'' K) (hm : 0 < m) (hgm : ∀ x, m ≤ g x)
include hg hm hgm

lemma heatV_pos (t y : ℝ) : 0 < heatV g t y := hm.trans_le (le_heatV hg.continuous.measurable hg.b0 hgm t y)

/-- ∂_y √V = √t α √V. -/
lemma hasDerivAt_sqrt_heatV_y (t y : ℝ) :
    HasDerivAt (fun y => √(heatV g t y)) (√t * flowA g g' t y * √(heatV g t y)) y := by
  have hV := heatV_pos hg hm hgm t y
  refine ((hasDerivAt_heatV_y hg.d1 hg.continuous' hg.b0 hg.b1 t y).sqrt hV.ne').congr_deriv ?_
  have hs0 := sqrt_pos.mpr hV
  simp only [flowA]
  field_simp
  rw [sq_sqrt hV.le]

/-- ∂_y α = √t (V[g'']/(2V) − 2α²). -/
lemma hasDerivAt_flowA_y (t y : ℝ) :
    HasDerivAt (flowA g g' t) (√t * (heatV g'' t y / (2 * heatV g t y) - 2 * flowA g g' t y ^ 2)) y := by
  have hV := heatV_pos hg hm hgm t y
  have hW := hasDerivAt_heatV_y hg.d2 hg.c2 hg.b1 hg.b2 t y
  have hV' := (hasDerivAt_heatV_y hg.d1 hg.continuous' hg.b0 hg.b1 t y).const_mul 2
  refine (hW.div hV' (by positivity)).congr_deriv ?_
  simp only [flowA]
  field_simp

/-- ∂_t √V = √V θ for 0 < t < 1. -/
lemma hasDerivAt_sqrt_heatV_t {t : ℝ} (ht0 : 0 < t) (ht1 : t < 1) (y : ℝ) :
    HasDerivAt (fun s => √(heatV g s y)) (√(heatV g t y) * flowTheta g g' g'' t y) t := by
  have hV := heatV_pos hg hm hgm t y
  refine ((hasDerivAt_heatV_t hg ht0 ht1 y).sqrt hV.ne').congr_deriv ?_
  have hs0 := sqrt_pos.mpr hV
  have ht := sqrt_pos.mpr ht0
  simp only [flowTheta, flowA]
  field_simp
  rw [sq_sqrt hV.le]
  ring

omit hm hgm in
lemma sqrt_heatV_le (t y : ℝ) : √(heatV g t y) ≤ √K :=
  sqrt_le_sqrt ((le_abs_self _).trans (abs_heatV_le hg.b0 t y))

lemma abs_flowA_le (t y : ℝ) : |flowA g g' t y| ≤ K / (2 * m) := by
  have hV := heatV_pos hg hm hgm t y
  rw [flowA, abs_div, abs_of_pos (by positivity : 0 < 2 * heatV g t y)]
  exact div_le_div₀ hg.nonneg (abs_heatV_le hg.b1 t y) (by positivity)
    (by linarith [le_heatV hg.continuous.measurable hg.b0 hgm t y])

lemma abs_heatV''_div_le (t y : ℝ) : |heatV g'' t y / heatV g t y| ≤ K / m := by
  have hV := heatV_pos hg hm hgm t y
  rw [abs_div, abs_of_pos hV]
  exact div_le_div₀ hg.nonneg (abs_heatV_le hg.b2 t y) hm (le_heatV hg.continuous.measurable hg.b0 hgm t y)

lemma continuous_flowA (t : ℝ) : Continuous (flowA g g' t) :=
  (continuous_heatV_y hg.continuous' hg.b1 t).div (continuous_const.mul (continuous_heatV_y hg.continuous hg.b0 t))
    fun y => (mul_pos two_pos (heatV_pos hg hm hgm t y)).ne'

lemma continuous_flowTheta (t : ℝ) : Continuous (flowTheta g g' g'' t) :=
  ((continuous_id.mul (continuous_flowA hg hm hgm t)).div_const _).sub
    ((continuous_heatV_y hg.c2 hg.b2 t).div (continuous_const.mul (continuous_heatV_y hg.continuous hg.b0 t))
      fun y => (mul_pos four_pos (heatV_pos hg hm hgm t y)).ne')

/-- |θ(s, y)| ≤ |y| K/(2m)/(2√t) + K/(4m) for 0 < t ≤ s. -/
lemma abs_flowTheta_le {t s : ℝ} (ht : 0 < t) (hts : t ≤ s) (y : ℝ) :
    |flowTheta g g' g'' s y| ≤ |y| * (K / (2 * m) / (2 * √t)) + K / m / 4 := by
  have hst : 0 < 2 * √t := mul_pos two_pos (sqrt_pos.mpr ht)
  have hss : 2 * √t ≤ 2 * √s := by gcongr
  have hα := abs_flowA_le hg hm hgm s y
  rw [flowTheta]
  refine (abs_sub _ _).trans (add_le_add ?_ ?_)
  · rw [abs_div, abs_mul, abs_of_pos (hst.trans_le hss), mul_div_assoc]
    exact mul_le_mul_of_nonneg_left (div_le_div₀ ((abs_nonneg _).trans hα) hα hst hss) (abs_nonneg y)
  · rw [div_mul_eq_div_div_swap, abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 4)]
    exact div_le_div_of_nonneg_right (abs_heatV''_div_le hg hm hgm s y) (by norm_num)

end OneDim

section Flow

variable {n : ℕ} {R : Matrix (Fin n) (Fin n) ℝ} {g g' g'' : Fin n → ℝ → ℝ}

/-- P(t, T) = Π_l √V_l(t, T_l). -/
def flowP (g : Fin n → ℝ → ℝ) (t : ℝ) (T : EuclideanSpace ℝ (Fin n)) : ℝ := ∏ l, √(heatV (g l) t (T l))

/-- The flow F(t) = E P(t, T), T ~ N(0, R). -/
def flowF (R : Matrix (Fin n) (Fin n) ℝ) (g : Fin n → ℝ → ℝ) (t : ℝ) : ℝ :=
  ∫ T, flowP g t T ∂multivariateGaussian 0 R

variable (hg : ∀ i, C2Bounded (g i) (g' i) (g'' i) K) (hm : 0 < m) (hgm : ∀ i x, m ≤ g i x)
include hg hm hgm

omit hg hm hgm in
lemma flowP_nonneg (t : ℝ) (T : EuclideanSpace ℝ (Fin n)) : 0 ≤ flowP g t T :=
  Finset.prod_nonneg fun _ _ => sqrt_nonneg _

omit hm hgm in
lemma flowP_le (t : ℝ) (T : EuclideanSpace ℝ (Fin n)) : flowP g t T ≤ √K ^ n := by
  rw [flowP, ← Fin.prod_const]
  exact Finset.prod_le_prod₀ (fun _ _ => sqrt_nonneg _) fun l _ => sqrt_heatV_le (hg l) t _

omit hm hgm in
lemma continuous_flowP (t : ℝ) : Continuous (flowP g t) :=
  continuous_finsetProd _ fun l _ =>
    ((continuous_heatV_y (hg l).continuous (hg l).b0 t).comp (EuclideanSpace.proj l).continuous).sqrt

omit hg hm hgm in
lemma flowF_zero : flowF R g 0 = ∏ i, √(∫ x, g i x ∂gaussianReal 0 1) := by
  simp [flowF, flowP, heatV_zero]

omit hg hm hgm in
lemma flowF_one : flowF R g 1 = ∫ T, ∏ i, √(g i (T i)) ∂multivariateGaussian 0 R := by
  simp [flowF, flowP, heatV_one]

omit hm hgm in
lemma continuous_flowF : Continuous (flowF R g) :=
  continuous_of_dominated (bound := fun _ => √K ^ n)
    (fun t => (continuous_flowP hg t).aestronglyMeasurable)
    (fun t => Eventually.of_forall fun T => by
      rw [Real.norm_eq_abs, abs_of_nonneg (flowP_nonneg t T)]
      exact flowP_le hg t T)
    (integrable_const _)
    (Eventually.of_forall fun T => continuous_finsetProd _ fun l _ =>
      (continuous_heatV_t (hg l).continuous (hg l).b0 _).sqrt)

/-- For 0 < t < 1, F'(t) = E[P(t, T) Σ_i θ_i(t, T_i)]. -/
lemma hasDerivAt_flowF {t : ℝ} (ht0 : 0 < t) (ht1 : t < 1) :
    HasDerivAt (flowF R g)
      (∫ T, flowP g t T * ∑ i, flowTheta (g i) (g' i) (g'' i) t (T i) ∂multivariateGaussian 0 R) t := by
  set μ := multivariateGaussian (0 : EuclideanSpace ℝ (Fin n)) R
  set ε := min t (1 - t) / 2
  have hε : 0 < ε := by positivity
  have hε1 : ε ≤ t / 2 := by
    simp only [ε]
    linarith [min_le_left t (1 - t)]
  have hε2 : ε ≤ (1 - t) / 2 := by
    simp only [ε]
    linarith [min_le_right t (1 - t)]
  have hball : ∀ s ∈ ball t ε, t / 2 < s ∧ s < 1 := fun s hs => by
    rw [mem_ball, Real.dist_eq, abs_lt] at hs
    constructor <;> linarith
  set c := K / (2 * m) / (2 * √(t / 2))
  -- |θ_i(s, y)| ≤ |y| c + K/(4m) on the ball
  have hθ : ∀ s ∈ ball t ε, ∀ i y, |flowTheta (g i) (g' i) (g'' i) s y| ≤ |y| * c + K / m / 4 :=
    fun s hs i y => abs_flowTheta_le (hg i) hm (hgm i) (half_pos ht0) (hball s hs).1.le y
  have hderiv : ∀ T, ∀ s ∈ ball t ε, HasDerivAt (fun s => flowP g s T)
      (flowP g s T * ∑ i, flowTheta (g i) (g' i) (g'' i) s (T i)) s := by
    intro T s hs
    obtain ⟨hs0, hs1⟩ := hball s hs
    refine (HasDerivAt.fun_finsetProd fun i _ =>
      hasDerivAt_sqrt_heatV_t (hg i) hm (hgm i) (by linarith) hs1 (T i)).congr_deriv ?_
    rw [flowP, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [smul_eq_mul, ← mul_assoc, Finset.prod_erase_mul _ _ (Finset.mem_univ i)]
  have hTint : Integrable (fun T : EuclideanSpace ℝ (Fin n) => ‖T‖) μ := IsGaussian.integrable_id.norm
  have h := hasDerivAt_integral_of_dominated_loc_of_deriv_le (μ := μ) (x₀ := t)
    (F := fun s T => flowP g s T) (F' := fun s T => flowP g s T * ∑ i, flowTheta (g i) (g' i) (g'' i) s (T i))
    (bound := fun T => √K ^ n * (n * (‖T‖ * c + K / m / 4))) (ball_mem_nhds t hε)
    (Eventually.of_forall fun s => (continuous_flowP hg s).aestronglyMeasurable)
    (Integrable.of_bound (continuous_flowP hg t).aestronglyMeasurable (√K ^ n)
      (Eventually.of_forall fun T => by
        rw [Real.norm_eq_abs, abs_of_nonneg (flowP_nonneg t T)]
        exact flowP_le hg t T))
    ((continuous_flowP hg t).mul (continuous_finsetSum _ fun i _ =>
      (continuous_flowTheta (hg i) hm (hgm i) t).comp (EuclideanSpace.proj i).continuous)).aestronglyMeasurable
    (Eventually.of_forall fun T s hs => by
      rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (flowP_nonneg s T)]
      refine mul_le_mul (flowP_le hg s T) ?_ (abs_nonneg _) (by positivity)
      refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
      calc ∑ i, |flowTheta (g i) (g' i) (g'' i) s (T i)| ≤ ∑ _i : Fin n, (‖T‖ * c + K / m / 4) :=
            Finset.sum_le_sum fun i _ => (hθ s hs i (T i)).trans (by
              have hK := (hg i).nonneg
              have hc : 0 ≤ c := by positivity
              gcongr
              exact PiLp.norm_apply_le T i)
        _ = n * (‖T‖ * c + K / m / 4) := by
          rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul])
    (((hTint.mul_const c).add (integrable_const _)).const_mul _ |>.const_mul _)
    (Eventually.of_forall fun T s hs => hderiv T s hs)
  exact h.2

end Flow

end TensorEngine.Programs.Measurable
