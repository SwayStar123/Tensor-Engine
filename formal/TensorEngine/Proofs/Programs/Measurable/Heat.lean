/- The Gaussian interpolation V(t, y) = E g(√t y + √(1−t) N) behind the heat-flow proof of the Gaussian product
   inequality.

   For g of class C² with g, g', g'' bounded: ∂_y V = √t V[g'] (`hasDerivAt_heatV_y`) and, for 0 < t < 1,
   ∂_t V = y/(2√t) V[g'] − V[g'']/2 (`hasDerivAt_heatV_t`, differentiating under E and Stein's identity in N). V is
   continuous in t, V(0, y) = E g(N), V(1, y) = g(y). -/
import TensorEngine.Proofs.Programs.Stein

open MeasureTheory ProbabilityTheory Real Filter Metric

noncomputable section

namespace TensorEngine.Programs.Measurable

/-- The Gaussian interpolation V(t, y) = E g(√t y + √(1−t) N), N ~ N(0, 1). -/
def heatV (g : ℝ → ℝ) (t y : ℝ) : ℝ := ∫ z, g (√t * y + √(1 - t) * z) ∂gaussianReal 0 1

/-- g is twice differentiable with derivatives g', g'' (g'' continuous), all bounded by K. -/
structure C2Bounded (g g' g'' : ℝ → ℝ) (K : ℝ) : Prop where
  d1 : ∀ x, HasDerivAt g (g' x) x
  d2 : ∀ x, HasDerivAt g' (g'' x) x
  b0 : ∀ x, |g x| ≤ K
  b1 : ∀ x, |g' x| ≤ K
  b2 : ∀ x, |g'' x| ≤ K
  c2 : Continuous g''

variable {g g' g'' : ℝ → ℝ} {K : ℝ}

namespace C2Bounded

variable (hg : C2Bounded g g' g'' K)
include hg

lemma continuous : Continuous g := continuous_iff_continuousAt.2 fun x => (hg.d1 x).continuousAt

lemma continuous' : Continuous g' := continuous_iff_continuousAt.2 fun x => (hg.d2 x).continuousAt

lemma nonneg : 0 ≤ K := (abs_nonneg _).trans (hg.b0 0)

end C2Bounded

lemma integrable_comp_affine {f : ℝ → ℝ} (hf : Measurable f) {K : ℝ} (hb : ∀ x, |f x| ≤ K) (a b : ℝ) :
    Integrable (fun z => f (a + b * z)) (gaussianReal 0 1) :=
  Integrable.of_bound (hf.comp (by fun_prop)).aestronglyMeasurable K
    (Eventually.of_forall fun z => (Real.norm_eq_abs _).trans_le (hb _))

lemma integrable_abs_gaussian : Integrable (fun z : ℝ => |z|) (gaussianReal 0 1) :=
  ((Limits.integrable_one_add_abs_pow 1 1).sub (integrable_const 1)).congr
    (Eventually.of_forall fun z => by simp)

lemma abs_heatV_le {f : ℝ → ℝ} (hb : ∀ x, |f x| ≤ K) (t y : ℝ) : |heatV f t y| ≤ K := by
  unfold heatV
  simpa using norm_integral_le_of_norm_le_const (μ := gaussianReal 0 1)
    (Eventually.of_forall fun z => (Real.norm_eq_abs _).trans_le (hb (√t * y + √(1 - t) * z)))

lemma le_heatV {f : ℝ → ℝ} (hf : Measurable f) (hb : ∀ x, |f x| ≤ K) {m : ℝ} (hm : ∀ x, m ≤ f x) (t y : ℝ) :
    m ≤ heatV f t y := by
  have h := integral_mono (integrable_const m) (integrable_comp_affine hf hb (√t * y) (√(1 - t)))
    fun z => hm (√t * y + √(1 - t) * z)
  unfold heatV
  simpa using h

lemma heatV_zero (f : ℝ → ℝ) (y : ℝ) : heatV f 0 y = ∫ z, f z ∂gaussianReal 0 1 := by
  simp [heatV]

lemma heatV_one (f : ℝ → ℝ) (y : ℝ) : heatV f 1 y = f y := by
  simp [heatV]

/-- t ↦ V(t, y) is continuous for continuous bounded g. -/
lemma continuous_heatV_t {f : ℝ → ℝ} (hf : Continuous f) (hb : ∀ x, |f x| ≤ K) (y : ℝ) :
    Continuous fun t => heatV f t y :=
  continuous_of_dominated (bound := fun _ => K)
    (fun t => (hf.comp (by fun_prop)).aestronglyMeasurable)
    (fun t => Eventually.of_forall fun z => (Real.norm_eq_abs _).trans_le (hb _)) (integrable_const K)
    (Eventually.of_forall fun z => hf.comp (by fun_prop))

/-- ∂_y V(t, y) = √t V[g'](t, y). -/
lemma hasDerivAt_heatV_y {f f' : ℝ → ℝ} (hd : ∀ x, HasDerivAt f (f' x) x) (hf' : Continuous f')
    (hb : ∀ x, |f x| ≤ K) (hb' : ∀ x, |f' x| ≤ K) (t y : ℝ) :
    HasDerivAt (heatV f t) (√t * heatV f' t y) y := by
  have hf : Continuous f := continuous_iff_continuousAt.2 fun x => (hd x).continuousAt
  have hdz : ∀ z x, HasDerivAt (fun x => f (√t * x + √(1 - t) * z)) (f' (√t * x + √(1 - t) * z) * √t) x :=
    fun z x => (hd _).comp x (((hasDerivAt_id x).const_mul √t).add_const _ |>.congr_deriv (by simp))
  have h := hasDerivAt_integral_of_dominated_loc_of_deriv_le (μ := gaussianReal 0 1) (x₀ := y)
    (F := fun x z => f (√t * x + √(1 - t) * z)) (F' := fun x z => f' (√t * x + √(1 - t) * z) * √t)
    (bound := fun _ => K * √t) Filter.univ_mem
    (Eventually.of_forall fun x => (hf.comp (by fun_prop)).aestronglyMeasurable)
    (integrable_comp_affine hf.measurable hb _ _)
    ((hf'.comp (by fun_prop)).mul continuous_const).aestronglyMeasurable
    (Eventually.of_forall fun z x _ => by
      rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (sqrt_nonneg t)]
      exact mul_le_mul_of_nonneg_right (hb' _) (sqrt_nonneg t))
    (integrable_const _) (Eventually.of_forall fun z x _ => hdz z x)
  refine h.2.congr_deriv ?_
  rw [integral_mul_const, heatV, mul_comm]

/-- Stein in N: E[N g'(a + bN)] = b E[g''(a + bN)]. -/
lemma integral_mul_comp_affine (hg : C2Bounded g g' g'' K) (a : ℝ) {b : ℝ} (hb0 : 0 ≤ b) (hb1 : b ≤ 1) :
    ∫ z, z * g' (a + b * z) ∂gaussianReal 0 1 = b * ∫ z, g'' (a + b * z) ∂gaussianReal 0 1 := by
  have h := stein_gaussianReal 1 (f := fun z => g' (a + b * z)) (f' := fun z => g'' (a + b * z) * b)
    (fun z => (hg.d2 _).comp z (((hasDerivAt_id z).const_mul b).const_add a |>.congr_deriv (by simp)))
    (C := K) (q := 0) (fun z => by simpa using hg.b1 _)
    (fun z => by
      rw [pow_zero, mul_one, abs_mul, abs_of_nonneg hb0]
      nlinarith [hg.b2 (a + b * z), abs_nonneg (g'' (a + b * z))])
  rw [h, NNReal.coe_one, one_mul, integral_mul_const, mul_comm]

/-- ∂_t V(t, y) = y/(2√t) V[g'](t, y) − V[g''](t, y)/2 for 0 < t < 1. -/
lemma hasDerivAt_heatV_t (hg : C2Bounded g g' g'' K) {t : ℝ} (ht0 : 0 < t) (ht1 : t < 1) (y : ℝ) :
    HasDerivAt (fun s => heatV g s y) (y / (2 * √t) * heatV g' t y - heatV g'' t y / 2) t := by
  have hK := hg.nonneg
  set ε := min t (1 - t) / 2
  have hε : 0 < ε := by positivity
  have hε1 : ε ≤ t / 2 := by
    simp only [ε]
    linarith [min_le_left t (1 - t)]
  have hε2 : ε ≤ (1 - t) / 2 := by
    simp only [ε]
    linarith [min_le_right t (1 - t)]
  have hball : ∀ s ∈ ball t ε, t / 2 < s ∧ (1 - t) / 2 < 1 - s := fun s hs => by
    rw [mem_ball, Real.dist_eq, abs_lt] at hs
    constructor <;> linarith
  set c₁ := 1 / (2 * √(t / 2))
  set c₂ := 1 / (2 * √((1 - t) / 2))
  -- the inner map s ↦ √s y + √(1−s) z
  have hin : ∀ z s, 0 < s → s < 1 → HasDerivAt (fun s => √s * y + √(1 - s) * z)
      (y / (2 * √s) - z / (2 * √(1 - s))) s := fun z s hs0 hs1 => by
    have h1 := (hasDerivAt_sqrt hs0.ne').mul_const y
    have h2 := ((hasDerivAt_sqrt (by linarith : (1 - s) ≠ 0)).comp s ((hasDerivAt_id s).const_sub 1)).mul_const z
    exact (h1.add h2).congr_deriv (by ring)
  set F' := fun s z => g' (√s * y + √(1 - s) * z) * (y / (2 * √s) - z / (2 * √(1 - s)))
  have h := hasDerivAt_integral_of_dominated_loc_of_deriv_le (μ := gaussianReal 0 1) (x₀ := t)
    (F := fun s z => g (√s * y + √(1 - s) * z)) (F' := F')
    (bound := fun z => K * (|y| * c₁ + |z| * c₂)) (ball_mem_nhds t hε)
    (Eventually.of_forall fun s => (hg.continuous.comp (by fun_prop)).aestronglyMeasurable)
    (integrable_comp_affine hg.continuous.measurable hg.b0 _ _)
    ((hg.continuous'.comp (by fun_prop)).mul (by fun_prop)).aestronglyMeasurable
    (Eventually.of_forall fun z s hs => by
      obtain ⟨hs1, hs2⟩ := hball s hs
      have hs0 : 0 < s := by linarith
      have hc1 : 1 / (2 * √s) ≤ c₁ :=
        one_div_le_one_div_of_le (mul_pos two_pos (sqrt_pos.mpr (half_pos ht0))) (by gcongr)
      have hc2 : 1 / (2 * √(1 - s)) ≤ c₂ :=
        one_div_le_one_div_of_le (mul_pos two_pos (sqrt_pos.mpr (by linarith))) (by gcongr)
      rw [Real.norm_eq_abs, abs_mul]
      refine mul_le_mul (hg.b1 _) ?_ (abs_nonneg _) hK
      refine (abs_sub _ _).trans (add_le_add ?_ ?_)
      · rw [abs_div, abs_of_pos (mul_pos two_pos (sqrt_pos.mpr hs0)), div_eq_mul_one_div]
        exact mul_le_mul_of_nonneg_left hc1 (abs_nonneg y)
      · rw [abs_div, abs_of_pos (mul_pos two_pos (sqrt_pos.mpr (by linarith))), div_eq_mul_one_div]
        exact mul_le_mul_of_nonneg_left hc2 (abs_nonneg z))
    (((integrable_const (|y| * c₁)).add (integrable_abs_gaussian.mul_const c₂)).const_mul K)
    (Eventually.of_forall fun z s hs => by
      obtain ⟨hs1, hs2⟩ := hball s hs
      exact (hg.d1 _).comp s (hin z s (by linarith) (by linarith)))
  refine h.2.congr_deriv ?_
  -- split the derivative and apply Stein to the z-part
  have hb0 : 0 ≤ √(1 - t) := sqrt_nonneg _
  have hb1 : √(1 - t) ≤ 1 := sqrt_le_one.mpr (by linarith)
  have hbne : √(1 - t) ≠ 0 := (sqrt_pos.mpr (by linarith)).ne'
  have hI1 := integrable_comp_affine hg.continuous'.measurable hg.b1 (√t * y) (√(1 - t))
  have hI2 : Integrable (fun z => z * g' (√t * y + √(1 - t) * z)) (gaussianReal 0 1) :=
    ((Limits.integrable_one_add_abs_pow 1 1).mul_const K).mono'
      (measurable_id.mul (hg.continuous'.measurable.comp (by fun_prop))).aestronglyMeasurable
      (Eventually.of_forall fun z => by
        rw [Real.norm_eq_abs, abs_mul, pow_one]
        exact mul_le_mul (by linarith [abs_nonneg z]) (hg.b1 _) (abs_nonneg _) (by positivity))
  have hsplit : F' t = fun z => y / (2 * √t) * g' (√t * y + √(1 - t) * z) -
      1 / (2 * √(1 - t)) * (z * g' (√t * y + √(1 - t) * z)) := by
    ext z
    simp only [F']
    ring
  rw [hsplit, integral_sub (hI1.const_mul _) (hI2.const_mul _), integral_const_mul, integral_const_mul,
    integral_mul_comp_affine hg _ hb0 hb1]
  simp only [heatV]
  field_simp

end TensorEngine.Programs.Measurable
