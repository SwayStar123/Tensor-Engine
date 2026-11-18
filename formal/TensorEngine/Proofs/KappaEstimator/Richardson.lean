/- richardson_step_bound and particle_bias_weights: tp.kappa's step and particle extrapolations. -/
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Analysis.Matrix.MeasurableSpace
import Mathlib.Probability.IdentDistrib
import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Analysis.Normed.Group.InfiniteSum

open MeasureTheory ProbabilityTheory

namespace TensorEngine
namespace KappaEstimator

private lemma richardson_term_bound (a : ℝ) (j : ℕ) :
    |a * ((1 / 4 : ℝ) ^ j - 1) / 3| ≤ |a| / 3 := by
  have hp0 : 0 ≤ (1 / 4 : ℝ) ^ j := pow_nonneg (by norm_num) j
  have hp1 : (1 / 4 : ℝ) ^ j ≤ 1 := pow_le_one₀ (by norm_num) (by norm_num)
  have hp : |(1 / 4 : ℝ) ^ j - 1| ≤ 1 := by
    apply abs_le.mpr
    constructor <;> linarith
  rw [abs_div, abs_mul, abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 3)]
  exact div_le_div_of_nonneg_right
    (by simpa only [mul_one] using mul_le_mul_of_nonneg_left hp (abs_nonneg a))
    (by norm_num)

private lemma richardson_series_control (x : ℕ → ℝ) (r : ℝ)
    (hr0 : 0 ≤ r) (hr1 : r < 1) (hx : ∀ j, |x j| ≤ |x 0| * r ^ j)
    (f : ℕ → ℝ) (hf : ∀ j, |f j| ≤ |x j| / 3) :
    Summable f ∧ |∑' j, f (j + 1)| ≤ |x 0| * (r / (1 - r)) / 3 := by
  have hgeo := hasSum_geometric_of_lt_one hr0 hr1
  have hbound (j : ℕ) : |f j| ≤ (|x 0| / 3) * r ^ j := by
    calc
      |f j| ≤ |x j| / 3 := hf j
      _ ≤ (|x 0| * r ^ j) / 3 := div_le_div_of_nonneg_right (hx j) (by norm_num)
      _ = (|x 0| / 3) * r ^ j := by ring
  constructor
  · exact (hgeo.mul_left (|x 0| / 3)).summable.of_norm_bounded
      (fun j => by simpa only [Real.norm_eq_abs] using hbound j)
  · have htail : |∑' j, f (j + 1)| ≤ (|x 0| * r / 3) * (1 - r)⁻¹ := by
      change ‖∑' j, f (j + 1)‖ ≤ (|x 0| * r / 3) * (1 - r)⁻¹
      apply tsum_of_norm_bounded (hgeo.mul_left (|x 0| * r / 3))
      intro j
      rw [Real.norm_eq_abs]
      calc
        |f (j + 1)| ≤ (|x 0| / 3) * r ^ (j + 1) := hbound (j + 1)
        _ = (|x 0| * r / 3) * r ^ j := by
          rw [pow_succ]
          ring
    calc
      |∑' j, f (j + 1)| ≤ (|x 0| * r / 3) * (1 - r)⁻¹ := htail
      _ = |x 0| * (r / (1 - r)) / 3 := by ring

theorem richardson_step_bound :
  ∀ (κ ρ : ℝ) (x : ℕ → ℝ), 0 ≤ ρ → ρ ^ 2 < 3 / 7 → (∀ j, |x j| ≤ ρ ^ (2 * j) * |x 0|) →
    let q : ℝ := ρ ^ 2 / (1 - ρ ^ 2)
    let κh : ℝ := κ + ∑' j, x j
    let κh2 : ℝ := κ + ∑' j, x j * (1 / 4) ^ (j + 1)
    let T : ℝ := (κh2 - κh) / 3
    let rem : ℝ := (4 * κh2 - κh) / 3 - κ
    Summable x ∧ T = ∑' j, x j * ((1 / 4) ^ (j + 1) - 1) / 3 ∧ rem = ∑' j, x j * ((1 / 4) ^ j - 1) / 3 ∧
      |x 0| * (1 / 4 - q / 3) ≤ |T| ∧ |rem| ≤ |x 0| * q / 3 ∧
      ∀ t : ℝ, |T| ≤ t → |rem| ≤ 4 * q * t / (3 - 4 * q) := by
  intro κ ρ x _hρ hρ2 hx q κh κh2 T rem
  let r : ℝ := ρ ^ 2
  have hr0 : 0 ≤ r := sq_nonneg ρ
  have hr1 : r < 1 := by
    dsimp [r]
    linarith
  have hx' (j : ℕ) : |x j| ≤ |x 0| * r ^ j := by
    calc
      |x j| ≤ ρ ^ (2 * j) * |x 0| := hx j
      _ = |x 0| * r ^ j := by
        rw [pow_mul]
        exact mul_comm _ _
  have hs : Summable x :=
    ((summable_geometric_of_lt_one hr0 hr1).mul_left |x 0|).of_norm_bounded
      (fun j => by simpa only [Real.norm_eq_abs] using hx' j)
  have hw : Summable (fun j => x j * (1 / 4 : ℝ) ^ (j + 1)) := by
    apply ((summable_geometric_of_lt_one hr0 hr1).mul_left |x 0|).of_norm_bounded
    intro j
    rw [Real.norm_eq_abs, abs_mul,
      abs_of_nonneg (pow_nonneg (by norm_num : (0 : ℝ) ≤ 1 / 4) (j + 1))]
    calc
      |x j| * (1 / 4 : ℝ) ^ (j + 1) ≤ |x j| * 1 :=
        mul_le_mul_of_nonneg_left (pow_le_one₀ (by norm_num) (by norm_num)) (abs_nonneg _)
      _ = |x j| := mul_one _
      _ ≤ |x 0| * r ^ j := hx' j
  let f : ℕ → ℝ := fun j => x j * ((1 / 4) ^ (j + 1) - 1) / 3
  let g : ℕ → ℝ := fun j => x j * ((1 / 4) ^ j - 1) / 3
  obtain ⟨hf, hftail⟩ := richardson_series_control x r hr0 hr1 hx' f
    (fun j => richardson_term_bound (x j) (j + 1))
  obtain ⟨hg, hgtail⟩ := richardson_series_control x r hr0 hr1 hx' g
    (fun j => richardson_term_bound (x j) j)
  change |∑' j, f (j + 1)| ≤ |x 0| * q / 3 at hftail
  change |∑' j, g (j + 1)| ≤ |x 0| * q / 3 at hgtail
  have hT : T = ∑' j, f j := by
    change ((κ + ∑' j, x j * (1 / 4 : ℝ) ^ (j + 1)) - (κ + ∑' j, x j)) / 3 = _
    calc
      _ = ((∑' j, x j * (1 / 4 : ℝ) ^ (j + 1)) - ∑' j, x j) / 3 := by ring
      _ = (∑' j, (x j * (1 / 4 : ℝ) ^ (j + 1) - x j)) / 3 := by rw [hw.tsum_sub hs]
      _ = ∑' j, f j := by
        rw [← tsum_div_const]
        apply tsum_congr
        intro j
        dsimp [f]
        ring
  have hrem : rem = ∑' j, g j := by
    change (4 * (κ + ∑' j, x j * (1 / 4 : ℝ) ^ (j + 1)) - (κ + ∑' j, x j)) / 3 - κ = _
    calc
      _ = (4 * (∑' j, x j * (1 / 4 : ℝ) ^ (j + 1)) - ∑' j, x j) / 3 := by ring
      _ = (∑' j, (4 * (x j * (1 / 4 : ℝ) ^ (j + 1)) - x j)) / 3 := by
        rw [(hw.mul_left 4).tsum_sub hs, tsum_mul_left]
      _ = ∑' j, g j := by
        rw [← tsum_div_const]
        apply tsum_congr
        intro j
        dsimp [g]
        rw [pow_succ]
        ring
  have hf0 : f 0 = -x 0 / 4 := by norm_num [f] <;> ring
  have hg0 : g 0 = 0 := by norm_num [g]
  have hhead : T = -x 0 / 4 + ∑' j, f (j + 1) := by
    rw [hT, hf.tsum_eq_zero_add, hf0]
  have hremtail : rem = ∑' j, g (j + 1) := by
    rw [hrem, hg.tsum_eq_zero_add, hg0, zero_add]
  have hlower : |x 0| * (1 / 4 - q / 3) ≤ |T| := by
    have hcancel : T + -(∑' j, f (j + 1)) = -x 0 / 4 := by linarith [hhead]
    have htriangle := abs_add_le T (-(∑' j, f (j + 1)))
    simp only [hcancel, abs_div, abs_neg, abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 4)] at htriangle
    nlinarith only [htriangle, hftail]
  have hupper : |rem| ≤ |x 0| * q / 3 := by
    rw [hremtail]
    exact hgtail
  refine ⟨hs, hT, hrem, hlower, hupper, ?_⟩
  intro t ht
  have hden : 0 < 1 - r := by linarith
  have hq0 : 0 ≤ q := div_nonneg hr0 hden.le
  have hq : q < 3 / 4 := by
    change r / (1 - r) < 3 / 4
    apply (div_lt_iff₀ hden).2
    change ρ ^ 2 < 3 / 7 at hρ2
    dsimp [r]
    nlinarith only [hρ2]
  have hD : 0 < 3 - 4 * q := by linarith
  have hprod := mul_le_mul_of_nonneg_left hlower (by positivity : 0 ≤ 4 * q)
  have hprod' := mul_le_mul_of_nonneg_right hupper hD.le
  have hcompare : (3 - 4 * q) * |rem| ≤ 4 * q * |T| := by
    nlinarith only [hprod, hprod']
  have hT4 := mul_le_mul_of_nonneg_left ht (by positivity : 0 ≤ 4 * q)
  apply (le_div_iff₀ hD).2
  nlinarith only [hcompare, hT4]

theorem particle_bias_weights :
  (∀ (κ c1 c2 c3 V : ℝ) (R : ℝ → ℝ), 0 < V →
    let κN : ℝ → ℝ := fun N => κ * (1 + c1 / N + c2 / N ^ 2 + c3 / N ^ 3) + R N
    (8 * κN (2 * V) - 6 * κN V + κN (V / 2)) / 3
        = κ * (1 + c3 / V ^ 3) + (8 * R (2 * V) - 6 * R V + R (V / 2)) / 3 ∧
      (6 * κN V - κN (V / 2) - 5 * κN (2 * V)) / 3
        = (κN (2 * V) - κ) - κ * c3 / V ^ 3 - (8 * R (2 * V) - 6 * R V + R (V / 2)) / 3) ∧
  (∀ (j : ℕ) (V : ℝ), 0 < V →
    (8 * ((2 * V) ^ j)⁻¹ - 6 * (V ^ j)⁻¹ + ((V / 2) ^ j)⁻¹) / 3 = ((2 : ℝ) ^ j - 6 + 8 / 2 ^ j) / 3 * (V ^ j)⁻¹) ∧
  ((2 : ℝ) ^ 0 - 6 + 8 / 2 ^ 0) / 3 = 1 ∧ ((2 : ℝ) ^ 1 - 6 + 8 / 2 ^ 1) / 3 = 0 ∧
    ((2 : ℝ) ^ 2 - 6 + 8 / 2 ^ 2) / 3 = 0 ∧ ((2 : ℝ) ^ 3 - 6 + 8 / 2 ^ 3) / 3 = 1 := by
  constructor
  · intro κ c1 c2 c3 V R hV κN
    have hV0 : V ≠ 0 := ne_of_gt hV
    have hdouble : 2 * V ≠ 0 := by positivity
    have hhalf : V / 2 ≠ 0 := by positivity
    dsimp only [κN]
    constructor
    · field_simp [hV0, hdouble, hhalf] <;> ring
    · field_simp [hV0, hdouble, hhalf] <;> ring
  constructor
  · intro j V hV
    have hVj : V ^ j ≠ 0 := pow_ne_zero j (ne_of_gt hV)
    have htwo : (2 : ℝ) ^ j ≠ 0 := pow_ne_zero j (by norm_num)
    rw [mul_pow, div_pow]
    field_simp [hVj, htwo] <;> ring
  norm_num

end KappaEstimator
end TensorEngine
