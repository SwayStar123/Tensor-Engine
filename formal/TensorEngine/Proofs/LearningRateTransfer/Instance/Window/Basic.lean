import TensorEngine.Proofs.LearningRateTransfer.Instance.Window.Spec
import TensorEngine.Proofs.LearningRateTransfer.Instance.Window.Check.Program
import TensorEngine.Proofs.Programs.Stein

/-! Helpers shared by the analysis files of the order-one window: facts about tanh, d, erf, Gaussian expectations
of affine arguments, Stein's identity with quadratic growth, and the erf mixture (constants, derivatives, bounds). -/

open MeasureTheory ProbabilityTheory Set
open TensorEngine.Ops

noncomputable section

namespace TensorEngine.LearningRateTransfer.Instance.Window

/-! ### tanh and d -/

lemma d_neg (x : ℝ) : d (-x) = d x := by
  simp only [d, Real.tanh_neg, neg_sq]

lemma abs_d_le (x : ℝ) : |d x| ≤ 1 := by
  rw [abs_of_nonneg (d_bounds x).1]
  exact (d_bounds x).2

lemma abs_tanh_le_one (x : ℝ) : |Real.tanh x| ≤ 1 :=
  (Real.abs_tanh_lt_one x).le

/-- |d′| ≤ 2 for d′ = −2 tanh · d. -/
lemma abs_d1_le (x : ℝ) : |-2 * Real.tanh x * d x| ≤ 2 := by
  rw [abs_mul, abs_mul, abs_of_nonneg (d_bounds x).1]
  have := mul_le_mul (abs_tanh_le_one x) (d_bounds x).2 (d_bounds x).1 zero_le_one
  norm_num
  linarith

lemma tanh_nonneg {x : ℝ} (hx : 0 ≤ x) : 0 ≤ Real.tanh x := by
  rw [Real.tanh_eq_sinh_div_cosh]
  exact div_nonneg (Real.sinh_nonneg_iff.mpr hx) (Real.cosh_pos x).le

/-- |2y| e^{−y²} ≤ 1. -/
lemma abs_two_mul_exp_le (y : ℝ) : |2 * y| * Real.exp (-y ^ 2) ≤ 1 := by
  have he := Real.add_one_le_exp (y ^ 2)
  have hy : |2 * y| ≤ Real.exp (y ^ 2) := by
    rw [abs_le]
    constructor <;> nlinarith [sq_nonneg (y + 1), sq_nonneg (y - 1)]
  calc |2 * y| * Real.exp (-y ^ 2) ≤ Real.exp (y ^ 2) * Real.exp (-y ^ 2) :=
        mul_le_mul_of_nonneg_right hy (Real.exp_pos _).le
    _ = 1 := by rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]

/-! ### erf -/

lemma continuous_erf : Continuous fun x : ℝ => (ScalarErf.erf x : ℝ) :=
  continuous_iff_continuousAt.2 fun x => (Check.hasDerivAt_erf x).continuousAt

lemma abs_erf_le_one (x : ℝ) : |(ScalarErf.erf x : ℝ)| ≤ 1 := by
  rw [erf_real, abs_le]
  constructor <;> linarith [Gelu.normCdf_nonneg (Real.sqrt 2 * x), Gelu.normCdf_le_one (Real.sqrt 2 * x)]

/-- (erf(k x))′ = (2k/√π) e^{−k²x²}. -/
lemma hasDerivAt_erf_mul (k x : ℝ) :
    HasDerivAt (fun x => (ScalarErf.erf (k * x) : ℝ)) (2 * k / Real.sqrt Real.pi * Real.exp (-(k ^ 2 * x ^ 2))) x := by
  convert (Check.hasDerivAt_erf (k * x)).comp x ((hasDerivAt_id' x).const_mul k) using 1
  · rfl
  · simp only [Check.RJ.erf1]
    rw [mul_pow]
    ring

/-- (e^{−k²x²})′ = −2k²x e^{−k²x²}. -/
lemma hasDerivAt_gauss (k x : ℝ) :
    HasDerivAt (fun x => Real.exp (-(k ^ 2 * x ^ 2))) (-(2 * k ^ 2 * x) * Real.exp (-(k ^ 2 * x ^ 2))) x := by
  convert (((hasDerivAt_pow 2 x).const_mul (k ^ 2)).fun_neg).exp using 1
  ring

/-! ### Gaussian expectations of affine arguments -/

lemma integrable_id_gaussian : Integrable (fun z : ℝ => z) γ :=
  (memLp_id_gaussianReal (μ := 0) (v := 1) 2).integrable one_le_two

lemma hasDerivAt_affine {f f' : ℝ → ℝ} (hf : ∀ x, HasDerivAt f (f' x) x) (μ s z : ℝ) :
    HasDerivAt (fun z => f (μ + s * z)) (s * f' (μ + s * z)) z := by
  convert (hf (μ + s * z)).comp z (((hasDerivAt_id z).const_mul s).const_add μ) using 1
  · rfl
  · ring

/-- The reflection z ↦ −z leaves the standard Gaussian invariant. -/
lemma integral_reflect {f g : ℝ → ℝ} (h : ∀ z, f (-z) = g z) : ∫ z, f z ∂γ = ∫ z, g z ∂γ := by
  rw [← gamma_reflection.integral_comp measurableEmbedding_neg f]
  exact integral_congr_ae (Filter.Eventually.of_forall h)

lemma poly_bound {a B x : ℝ} (hB : 0 ≤ B) (h : |a| ≤ B * (1 + |x|)) : |a| ≤ B * (1 + |x|) ^ 2 :=
  h.trans (by nlinarith [abs_nonneg x, mul_nonneg hB (abs_nonneg x)])

lemma const_bound {a B x : ℝ} (hB : 0 ≤ B) (h : |a| ≤ B) : |a| ≤ B * (1 + |x|) ^ 2 :=
  poly_bound hB (h.trans (le_mul_of_one_le_right hB (by linarith [abs_nonneg x])))

/-- Stein's identity for functions of quadratic growth. -/
lemma stein {f f' : ℝ → ℝ} (hf : ∀ x, HasDerivAt f (f' x) x) {C : ℝ}
    (hfb : ∀ x, |f x| ≤ C * (1 + |x|) ^ 2) (hf'b : ∀ x, |f' x| ≤ C * (1 + |x|) ^ 2) :
    ∫ x, x * f x ∂γ = ∫ x, f' x ∂γ := by
  simpa using TensorEngine.Programs.stein_gaussianReal 1 hf hfb hf'b

/-! ### The erf mixture -/

/-- The mixture facts used: positive weights summing to one, κ_j > 1/2, and Σ w_j κ_j^r < 1 for r = 1, 2, 3. -/
lemma mix_facts :
    (∀ j, 0 < (mixW j : ℝ)) ∧ (∀ j, 1 / 2 < (mixK j : ℝ)) ∧ ∑ j, (mixW j : ℝ) = 1 ∧
      ∑ j, (mixW j : ℝ) * mixK j < 1 ∧ ∑ j, (mixW j : ℝ) * mixK j ^ 2 < 1 ∧
      ∑ j, (mixW j : ℝ) * mixK j ^ 3 < 1 := by
  refine ⟨fun j => ?_, fun j => ?_, ?_, ?_, ?_, ?_⟩
  · fin_cases j <;> norm_num [mixW]
  · fin_cases j <;> norm_num [mixK]
  all_goals simp only [Fin.sum_univ_three, mixW, mixK]
  all_goals norm_num

lemma mixK_pos (j : Fin 3) : 0 < (mixK j : ℝ) := by
  linarith [mix_facts.2.1 j]

/-- 8/5 < √π. -/
lemma sqrt_pi_gt : 8 / 5 < Real.sqrt Real.pi := by
  rw [Real.lt_sqrt (by norm_num)]
  linarith [Real.pi_gt_three]

lemma mixR_ge_one {v : ℝ} (hv : 0 ≤ v) (j : Fin 3) : 1 ≤ mixR j v := by
  unfold mixR
  nlinarith [sq_nonneg (mixK j : ℝ)]

lemma mixR_pos (j : Fin 3) {v : ℝ} (hv : 0 ≤ v) : 0 < mixR j v :=
  zero_lt_one.trans_le (mixR_ge_one hv j)

lemma innerV_nonneg {b : ℝ} (hb : 0 ≤ b) (s u : ℝ) : 0 ≤ innerV b s u := by
  unfold innerV
  positivity

/-- d̃′. -/
def dT1 (x : ℝ) : ℝ :=
  ∑ j, 2 * (mixW j : ℝ) * mixK j / Real.sqrt Real.pi * (-(2 * (mixK j : ℝ) ^ 2 * x) *
    Real.exp (-((mixK j : ℝ) ^ 2 * x ^ 2)))

lemma hasDerivAt_phiT (x : ℝ) : HasDerivAt phiT (dT x) x := by
  convert HasDerivAt.fun_sum (u := Finset.univ) fun j _ => (hasDerivAt_erf_mul (mixK j) x).const_mul (mixW j : ℝ)
    using 1
  · funext y
    simp [phiT]
  · simp only [dT]
    refine Finset.sum_congr rfl fun j _ => ?_
    ring

lemma hasDerivAt_dT (x : ℝ) : HasDerivAt dT (dT1 x) x :=
  HasDerivAt.fun_sum fun j _ => (hasDerivAt_gauss (mixK j) x).const_mul _

lemma continuous_phiT : Continuous phiT :=
  continuous_iff_continuousAt.2 fun x => (hasDerivAt_phiT x).continuousAt

lemma continuous_dT : Continuous dT :=
  continuous_iff_continuousAt.2 fun x => (hasDerivAt_dT x).continuousAt

/-- A termwise bound |t_j| ≤ b_j bounds the sum Σ (2 w_j κ_j / √π) t_j. -/
lemma abs_mix_sum_le (t : Fin 3 → ℝ) (b : Fin 3 → ℝ) (ht : ∀ j, |t j| ≤ b j) :
    |∑ j, 2 * (mixW j : ℝ) * mixK j / Real.sqrt Real.pi * t j| ≤
      ∑ j, 2 * (mixW j : ℝ) * mixK j / Real.sqrt Real.pi * b j := by
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => ?_)
  have hc : 0 ≤ 2 * (mixW j : ℝ) * mixK j / Real.sqrt Real.pi := by
    have := mix_facts.1 j
    have := mixK_pos j
    positivity
  rw [abs_mul, abs_of_nonneg hc]
  exact mul_le_mul_of_nonneg_left (ht j) hc

/-- Σ (2 w_j κ_j / √π) c κ_j^r ≤ 2c/√π when Σ w_j κ_j^{r+1} < 1. -/
lemma mix_sum_le {r : ℕ} {c : ℝ} (hc : 0 ≤ c) (hr : ∑ j, (mixW j : ℝ) * mixK j ^ (r + 1) < 1) :
    ∑ j, 2 * (mixW j : ℝ) * mixK j / Real.sqrt Real.pi * (c * mixK j ^ r) ≤ 2 * c / Real.sqrt Real.pi := by
  have he : ∑ j, 2 * (mixW j : ℝ) * mixK j / Real.sqrt Real.pi * (c * mixK j ^ r) =
      2 * c / Real.sqrt Real.pi * ∑ j, (mixW j : ℝ) * mixK j ^ (r + 1) := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    ring
  rw [he]
  exact mul_le_of_le_one_right (by positivity) hr.le

lemma abs_dT1_le (x : ℝ) : |dT1 x| ≤ 5 / 4 := by
  refine (abs_mix_sum_le _ (fun j => 1 * mixK j ^ 1) fun j => ?_).trans ?_
  · have hk := (mixK_pos j).le
    have h := abs_two_mul_exp_le (mixK j * x)
    rw [mul_pow] at h
    rw [abs_mul, abs_neg, abs_of_pos (Real.exp_pos _)]
    calc |2 * (mixK j : ℝ) ^ 2 * x| * Real.exp (-((mixK j : ℝ) ^ 2 * x ^ 2)) =
          mixK j * (|2 * (mixK j * x)| * Real.exp (-((mixK j : ℝ) ^ 2 * x ^ 2))) := by
          rw [show 2 * (mixK j : ℝ) ^ 2 * x = mixK j * (2 * (mixK j * x)) by ring, abs_mul, abs_of_nonneg hk]
          ring
      _ ≤ 1 * mixK j ^ 1 := by nlinarith
  · refine (mix_sum_le zero_le_one mix_facts.2.2.2.2.1).trans ?_
    rw [div_le_iff₀ (Real.sqrt_pos.mpr Real.pi_pos)]
    linarith [sqrt_pi_gt]

end TensorEngine.LearningRateTransfer.Instance.Window
