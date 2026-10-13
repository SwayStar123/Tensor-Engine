/- Lemmas behind the readout certificates (`tensor_engine/claims/coefficient_certificates.py`: `_readout_coefficient`):
   * `relu_shift_tail_lower`: for a ~ N(0, v), L >= 0: E[min(L, max(a, 0))] (= E[1[a > 0] min(L, a)]) >= L (1 - Φ(L / √v)):
     the Gaussian tail that the Φ atom brackets (`atomOk (.cdf m)`);
   * `gaussian_regression`: for jointly Gaussian centred (X, Y), E[X g(Y)] = (Cov(X, Y) / Var Y) E[Y g(Y)] (Z = X - βY is
     independent of Y, Mathlib's `HasGaussianLaw.indepFun_of_covariance_eq_zero`), and `gaussian_regression_prod`: the
     same with a function A of an independent factor entering g (Fubini over A);
   * `adam_step_lower`: the Adam first step ψ(g) = g / (|g| + ε) has g ψ(g) >= |g| - ε, `adam_step_half`: |ψ(g)| >= 1/2 where
     |g| >= ε and g ≠ 0. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.MeasureTheory.Measure.MeasureSpaceDef
import Mathlib.Probability.CDF
import Mathlib.Probability.Distributions.Gaussian.HasGaussianLaw.Independence
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.FunProp

open MeasureTheory ProbabilityTheory Set

namespace TensorEngine.Coefficients

theorem relu_shift_tail_lower (v L : ℝ) (hv : 0 < v) (hL : 0 ≤ L) :
    L * (1 - cdf (gaussianReal 0 1) (L / Real.sqrt v)) ≤
      ∫ a, min L (max a 0) ∂(gaussianReal 0 v.toNNReal) := by
  have hc : 0 < Real.sqrt v := Real.sqrt_pos.2 hv
  have hmap : gaussianReal 0 v.toNNReal = (gaussianReal 0 1).map (fun z => Real.sqrt v * z) := by
    rw [gaussianReal_map_const_mul]
    congr 1
    · simp
    · ext
      simp [Real.sq_sqrt hv.le, hv.le]
  have hmeas : Measurable (fun z : ℝ => Real.sqrt v * z) := by fun_prop
  have hmeas2 : AEStronglyMeasurable (fun a : ℝ => min L (max a 0)) ((gaussianReal 0 1).map (fun z => Real.sqrt v * z)) := by
    exact (by fun_prop : Measurable (fun a : ℝ => min L (max a 0))).aestronglyMeasurable
  rw [hmap, integral_map hmeas.aemeasurable hmeas2]
  -- the indicator of {z > L / sqrt v}
  have hS : MeasurableSet (Ioi (L / Real.sqrt v)) := measurableSet_Ioi
  have hpt : ∀ z : ℝ, (Ioi (L / Real.sqrt v)).indicator (fun _ => L) z ≤ min L (max (Real.sqrt v * z) 0) := by
    intro z
    by_cases hz : z ∈ Ioi (L / Real.sqrt v)
    · rw [indicator_of_mem hz]
      have : L < Real.sqrt v * z := by
        have := (div_lt_iff₀ hc).1 hz
        linarith [mul_comm z (Real.sqrt v)]
      exact le_min le_rfl (le_max_of_le_left this.le)
    · rw [indicator_of_notMem hz]
      exact le_min hL (le_max_right _ _)
  have hint : Integrable (fun z : ℝ => min L (max (Real.sqrt v * z) 0)) (gaussianReal 0 1) := by
    refine Integrable.mono' (integrable_const L) (by fun_prop : Measurable _).aestronglyMeasurable ?_
    refine Filter.Eventually.of_forall fun z => ?_
    rw [Real.norm_eq_abs, abs_of_nonneg (le_min hL (le_max_right _ _))]
    exact min_le_left _ _
  calc L * (1 - cdf (gaussianReal 0 1) (L / Real.sqrt v))
      = ∫ z, (Ioi (L / Real.sqrt v)).indicator (fun _ => L) z ∂(gaussianReal 0 1) := by
        have hm : (gaussianReal 0 1).real (Ioi (L / Real.sqrt v)) = 1 - cdf (gaussianReal 0 1) (L / Real.sqrt v) := by
          rw [cdf_eq_real, ← compl_Iic, measureReal_compl measurableSet_Iic]
          simp
        rw [integral_indicator_const _ hS, smul_eq_mul, hm, mul_comm]
    _ ≤ ∫ z, min L (max (Real.sqrt v * z) 0) ∂(gaussianReal 0 1) :=
        integral_mono ((integrable_const L).indicator hS) hint hpt



variable {Ω : Type*} {mΩ : MeasurableSpace Ω} {P : Measure Ω}

/-- Gaussian regression: for jointly Gaussian centred (X, Y) with Var Y > 0 and a measurable g with the integrability
below, E[X g(Y)] = (Cov(X, Y) / Var Y) E[Y g(Y)]. -/
theorem gaussian_regression [IsProbabilityMeasure P] {X Y : Ω → ℝ}
    (hXY : HasGaussianLaw (fun ω => (X ω, Y ω)) P) (hX : P[X] = 0) (hY : P[Y] = 0) (hvar : 0 < Var[Y; P])
    (g : ℝ → ℝ) (hg : Measurable g)
    (hgi : Integrable (fun ω => g (Y ω)) P)
    (hXg : Integrable (fun ω => X ω * g (Y ω)) P) (hYg : Integrable (fun ω => Y ω * g (Y ω)) P) :
    ∫ ω, X ω * g (Y ω) ∂P = cov[X, Y; P] / Var[Y; P] * ∫ ω, Y ω * g (Y ω) ∂P := by
  have hX2 : MemLp X 2 P := hXY.fst.memLp_two
  have hY2 : MemLp Y 2 P := hXY.snd.memLp_two
  set β : ℝ := cov[X, Y; P] / Var[Y; P] with hβ
  have hZ2 : MemLp (fun ω => X ω - β * Y ω) 2 P := hX2.sub (hY2.const_mul β)
  have hZY : HasGaussianLaw (fun ω => (X ω - β * Y ω, Y ω)) P := by
    have h := hXY.map_fun (((ContinuousLinearMap.fst ℝ ℝ ℝ) - β • (ContinuousLinearMap.snd ℝ ℝ ℝ)).prod
      (ContinuousLinearMap.snd ℝ ℝ ℝ))
    simpa using h
  have hcov : cov[fun ω => X ω - β * Y ω, Y; P] = 0 := by
    rw [covariance_fun_sub_left hX2 (hY2.const_mul β) hY2, covariance_const_mul_left,
      covariance_self hY2.aemeasurable, hβ]
    field_simp
    ring
  have hind := hZY.indepFun_of_covariance_eq_zero hcov
  have hind' : IndepFun (fun ω => X ω - β * Y ω) (fun ω => g (Y ω)) P :=
    hind.comp measurable_id hg
  have hZint : P[fun ω => X ω - β * Y ω] = 0 := by
    rw [integral_sub (hX2.integrable one_le_two) ((hY2.integrable one_le_two).const_mul β), integral_const_mul]
    simp [hX, hY]
  have h1 : ∫ ω, (X ω - β * Y ω) * g (Y ω) ∂P = 0 := by
    rw [hind'.integral_fun_mul_eq_mul_integral hZ2.aestronglyMeasurable (hgi.aestronglyMeasurable)]
    rw [hZint, zero_mul]
  have h2 : ∫ ω, (X ω - β * Y ω) * g (Y ω) ∂P = ∫ ω, X ω * g (Y ω) ∂P - β * ∫ ω, Y ω * g (Y ω) ∂P := by
    simp_rw [sub_mul, mul_assoc]
    rw [integral_sub hXg (hYg.const_mul β), integral_const_mul]
  linarith

/-- Regression with an independent variable: on a product space, (X, Y) jointly Gaussian on the first factor and A a
function of the second, E[X g(A, Y)] = (Cov(X, Y) / Var Y) E[Y g(A, Y)] (Fubini over A, the regression for each a). -/
theorem gaussian_regression_prod {Ω₁ Ω₂ α : Type*} [MeasurableSpace Ω₁] [MeasurableSpace Ω₂] [MeasurableSpace α]
    {P₁ : Measure Ω₁} {P₂ : Measure Ω₂} [IsProbabilityMeasure P₁] [IsProbabilityMeasure P₂]
    {X Y : Ω₁ → ℝ} {A : Ω₂ → α}
    (hXY : HasGaussianLaw (fun ω => (X ω, Y ω)) P₁) (hX : P₁[X] = 0) (hY : P₁[Y] = 0)
    (hvar : 0 < Var[Y; P₁])
    (g : α → ℝ → ℝ) (hg : Measurable (fun p : α × ℝ => g p.1 p.2))
    (hgi : Integrable (fun ω : Ω₁ × Ω₂ => g (A ω.2) (Y ω.1)) (P₁.prod P₂))
    (hXg : Integrable (fun ω : Ω₁ × Ω₂ => X ω.1 * g (A ω.2) (Y ω.1)) (P₁.prod P₂))
    (hYg : Integrable (fun ω : Ω₁ × Ω₂ => Y ω.1 * g (A ω.2) (Y ω.1)) (P₁.prod P₂)) :
    ∫ ω, X ω.1 * g (A ω.2) (Y ω.1) ∂(P₁.prod P₂) =
      cov[X, Y; P₁] / Var[Y; P₁] * ∫ ω, Y ω.1 * g (A ω.2) (Y ω.1) ∂(P₁.prod P₂) := by
  rw [integral_prod_symm _ hXg, integral_prod_symm _ hYg, ← integral_const_mul]
  refine integral_congr_ae ?_
  filter_upwards [hgi.prod_left_ae, hXg.prod_left_ae, hYg.prod_left_ae] with b h1 h2 h3
  exact gaussian_regression hXY hX hY hvar (g (A b)) (hg.comp (Measurable.prodMk measurable_const measurable_id))
    h1 h2 h3

/-- The Adam step on a gradient entry g (first step: psi(g) = g / (|g| + eps)): g psi(g) >= |g| - eps. -/
theorem adam_step_lower (g ε : ℝ) (hε : 0 ≤ ε) : |g| - ε ≤ g * (g / (|g| + ε)) := by
  rcases eq_or_lt_of_le (add_nonneg (abs_nonneg g) hε) with h | h
  · rw [← h, div_zero, mul_zero]
    linarith [abs_nonneg g]
  · rw [← mul_div_assoc, le_div_iff₀ h]
    nlinarith [sq_abs g, abs_nonneg g]

/-- Where the gradient entry is at least eps (and nonzero), the Adam step has |psi| >= 1/2. -/
theorem adam_step_half (g ε : ℝ) (hε : 0 ≤ ε) (hg : 0 < |g|) (h : ε ≤ |g|) : 1 / 2 ≤ |g / (|g| + ε)| := by
  have hpos : 0 < |g| + ε := by linarith
  rw [abs_div, abs_of_pos hpos, le_div_iff₀ hpos]
  linarith

end TensorEngine.Coefficients
