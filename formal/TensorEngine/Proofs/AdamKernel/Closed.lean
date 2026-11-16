/- gaussian_psi_closed: E[X psi(Y)] = C E psi'(sqrt V Z) for jointly Gaussian X, Y (Stein's identity after the regression of X on Y). -/
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Probability.Independence.Basic
import Mathlib.Basic.Real.Sign
import Mathlib.Analysis.Calculus.Deriv.Slope
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Tactic.Linarith
import TensorEngine.Proofs.AdamPositions.Pair
import TensorEngine.Proofs.Programs.Stein

open MeasureTheory ProbabilityTheory
open Filter Topology

namespace TensorEngine
namespace AdamKernel

lemma continuous_damped_sign {ε : ℝ} (hε : 0 < ε) :
    Continuous (fun y : ℝ => y / (|y| + ε)) := by
  exact continuous_id.div (continuous_abs.add continuous_const)
    (fun y => ne_of_gt (add_pos_of_nonneg_of_pos (abs_nonneg y) hε))

lemma abs_damped_sign_le_one {ε : ℝ} (hε : 0 < ε) (y : ℝ) :
    |y / (|y| + ε)| ≤ 1 := by
  have hd : 0 < |y| + ε := add_pos_of_nonneg_of_pos (abs_nonneg y) hε
  rw [abs_div, abs_of_pos hd, div_le_one hd]
  linarith

lemma hasDerivAt_damped_sign {ε : ℝ} (hε : 0 < ε) (y : ℝ) :
    HasDerivAt (fun t : ℝ => t / (|t| + ε)) (ε / (|y| + ε) ^ 2) y := by
  rcases lt_trichotomy y 0 with hy | hy | hy
  · have hd : ε - y ≠ 0 := by linarith
    have h := (hasDerivAt_id y).div ((hasDerivAt_id y).const_sub ε) hd
    change HasDerivAt (fun t : ℝ => t / (ε - t))
      ((1 * (ε - y) - y * (-1 : ℝ)) / (ε - y) ^ 2) y at h
    have heq : (1 * (ε - y) - y * (-1 : ℝ)) / (ε - y) ^ 2
        = ε / (|y| + ε) ^ 2 := by
      have hden : |y| + ε = ε - y := by
        rw [abs_of_neg hy]
        ring
      rw [hden]
      congr 1
      ring
    rw [heq] at h
    apply h.congr_of_eventuallyEq
    filter_upwards [eventually_lt_nhds hy] with t ht
    simp only [abs_of_neg ht, sub_eq_add_neg, add_comm]
  · subst y
    have hc : Continuous (fun t : ℝ => (|t| + ε)⁻¹) :=
      (continuous_abs.add continuous_const).inv₀
        (fun t => ne_of_gt (add_pos_of_nonneg_of_pos (abs_nonneg t) hε))
    have ht : Tendsto (fun t : ℝ => (|t| + ε)⁻¹) (𝓝[≠] 0) (𝓝 ε⁻¹) := by
      simpa only [abs_zero, zero_add] using
        tendsto_nhdsWithin_of_tendsto_nhds (hc.tendsto 0)
    have hd : HasDerivAt (fun t : ℝ => t / (|t| + ε)) ε⁻¹ 0 := by
      rw [hasDerivAt_iff_tendsto_slope]
      apply ht.congr'
      filter_upwards [self_mem_nhdsWithin] with t ht
      have ht0 : t ≠ 0 := ht
      simp only [slope_def_field, abs_zero, zero_add, zero_div, sub_zero]
      field_simp [ht0, ne_of_gt (add_pos_of_nonneg_of_pos (abs_nonneg t) hε)]
    have heq : ε / ε ^ 2 = ε⁻¹ := by
      simp only [pow_two, div_eq_mul_inv, mul_inv_rev, ← mul_assoc,
        mul_inv_cancel₀ (ne_of_gt hε), one_mul]
    simpa only [abs_zero, zero_add, heq] using hd
  · have hd : y + ε ≠ 0 := by linarith
    have h := (hasDerivAt_id y).div ((hasDerivAt_id y).add_const ε) hd
    change HasDerivAt (fun t : ℝ => t / (t + ε))
      ((1 * (y + ε) - y * 1) / (y + ε) ^ 2) y at h
    have heq : (1 * (y + ε) - y * 1) / (y + ε) ^ 2
        = ε / (|y| + ε) ^ 2 := by
      rw [abs_of_pos hy]
      congr 1
      ring
    rw [heq] at h
    apply h.congr_of_eventuallyEq
    filter_upwards [eventually_gt_nhds hy] with t ht
    simp only [abs_of_pos ht]

lemma abs_damped_sign_deriv_le {ε : ℝ} (hε : 0 < ε) (y : ℝ) :
    |ε / (|y| + ε) ^ 2| ≤ 1 / ε := by
  have hd : 0 < (|y| + ε) ^ 2 := sq_pos_of_pos
    (add_pos_of_nonneg_of_pos (abs_nonneg y) hε)
  rw [abs_of_nonneg (div_nonneg hε.le (sq_nonneg _))]
  apply (div_le_div_iff₀ hd hε).2
  nlinarith [mul_nonneg (abs_nonneg y) hε.le, sq_nonneg (|y|)]

lemma stein_damped_sign (v : NNReal) {ε : ℝ} (hε : 0 < ε) :
    (∫ y, y * (y / (|y| + ε)) ∂(gaussianReal 0 v))
      = (v : ℝ) * ∫ y, ε / (|y| + ε) ^ 2 ∂(gaussianReal 0 v) := by
  apply Programs.stein_gaussianReal v (hasDerivAt_damped_sign hε)
    (C := max 1 (1 / ε)) (q := 0)
  · intro y
    simp only [pow_zero, mul_one]
    exact (abs_damped_sign_le_one hε y).trans (le_max_left _ _)
  · intro y
    simp only [pow_zero, mul_one]
    exact (abs_damped_sign_deriv_le hε y).trans (le_max_right _ _)

lemma integral_damped_sign_deriv_scale (v : NNReal) {ε : ℝ} (hε : 0 < ε) :
    (∫ y, ε / (|y| + ε) ^ 2 ∂(gaussianReal 0 v))
      = ∫ z, ε / (Real.sqrt (v : ℝ) * |z| + ε) ^ 2 ∂(gaussianReal 0 1) := by
  have hv : NNReal.mk (Real.sqrt (v : ℝ) ^ 2) (sq_nonneg _) = v := by
    apply NNReal.eq
    exact Real.sq_sqrt v.property
  have hmap : (gaussianReal 0 1).map (fun z => Real.sqrt (v : ℝ) * z)
      = gaussianReal 0 v := by
    rw [gaussianReal_map_const_mul, mul_zero, mul_one, hv]
  have hc : Continuous (fun y : ℝ => ε / (|y| + ε) ^ 2) :=
    continuous_const.div ((continuous_abs.add continuous_const).pow 2)
      (fun y => ne_of_gt (sq_pos_of_pos
        (add_pos_of_nonneg_of_pos (abs_nonneg y) hε)))
  calc
    (∫ y, ε / (|y| + ε) ^ 2 ∂(gaussianReal 0 v))
        = ∫ z, ε / (|Real.sqrt (v : ℝ) * z| + ε) ^ 2 ∂(gaussianReal 0 1) := by
          rw [← hmap]
          exact integral_map (continuous_const.mul continuous_id).measurable.aemeasurable
            hc.aestronglyMeasurable
    _ = ∫ z, ε / (Real.sqrt (v : ℝ) * |z| + ε) ^ 2 ∂(gaussianReal 0 1) := by
      simp only [abs_mul, abs_of_nonneg (Real.sqrt_nonneg _)]

theorem gaussian_psi_closed :
  (∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {R : ℕ} (Z : Fin R → Ω → ℝ) (a b : Fin R → ℝ),
    iIndepFun Z → (∀ l, HasLaw (Z l) (gaussianReal 0 1)) → a ≠ 0 →
    let X : Ω → ℝ := fun ω => ∑ l, b l * Z l ω
    let Y : Ω → ℝ := fun ω => ∑ l, a l * Z l ω
    let C : ℝ := ∑ l, a l * b l
    let V : ℝ := ∑ l, a l * a l
    ∫ ω, X ω * Real.sign (Y ω) = C * (Real.sqrt (2 / Real.pi) / Real.sqrt V) ∧
      ∀ ε : ℝ, 0 < ε →
        ∫ ω, X ω * (Y ω / (|Y ω| + ε)) = C * ∫ z, ε / (Real.sqrt V * |z| + ε) ^ 2 ∂(gaussianReal 0 1)) := by
  intro Ω _ _ R Z a b hind hlaw ha X Y C V
  have hZ : AdamPositions.StdNoise Z := ⟨hind, hlaw⟩
  have hV0 : 0 ≤ V := Finset.sum_nonneg fun l _ => mul_self_nonneg (a l)
  have hV : V ≠ 0 := by
    intro hzero
    apply ha
    funext l
    have hterms := (Finset.sum_eq_zero_iff_of_nonneg
      (fun l (_ : l ∈ Finset.univ) => mul_self_nonneg (a l))).1 hzero
    exact mul_self_eq_zero.1 (hterms l (Finset.mem_univ l))
  constructor
  · calc
      (∫ ω, X ω * Real.sign (Y ω))
          = Real.sqrt (2 / Real.pi) * C / Real.sqrt V :=
            AdamPositions.stein_sign hZ a b hV
      _ = C * (Real.sqrt (2 / Real.pi) / Real.sqrt V) := by ring
  · intro ε hε
    have hc := continuous_damped_sign hε
    have hlawY := hZ.hasLaw_lin a hV0
    have hmean : (∫ ω, Y ω * (Y ω / (|Y ω| + ε)))
        = V * ∫ z, ε / (Real.sqrt V * |z| + ε) ^ 2 ∂(gaussianReal 0 1) := by
      calc
        (∫ ω, Y ω * (Y ω / (|Y ω| + ε)))
            = ∫ y, y * (y / (|y| + ε)) ∂(gaussianReal 0 ⟨V, hV0⟩) :=
              hlawY.integral_comp (continuous_id.mul hc).aestronglyMeasurable
        _ = V * ∫ y, ε / (|y| + ε) ^ 2 ∂(gaussianReal 0 ⟨V, hV0⟩) :=
          stein_damped_sign ⟨V, hV0⟩ hε
        _ = V * ∫ z, ε / (Real.sqrt V * |z| + ε) ^ 2 ∂(gaussianReal 0 1) := by
          rw [integral_damped_sign_deriv_scale ⟨V, hV0⟩ hε]
          rfl
    calc
      (∫ ω, X ω * (Y ω / (|Y ω| + ε)))
          = (C / V) * ∫ ω, Y ω * (Y ω / (|Y ω| + ε)) :=
            AdamPositions.stein_lin hZ a b hV _ hc.measurable (abs_damped_sign_le_one hε)
      _ = (C / V) * (V * ∫ z, ε / (Real.sqrt V * |z| + ε) ^ 2 ∂(gaussianReal 0 1)) := by
        rw [hmean]
      _ = C * ∫ z, ε / (Real.sqrt V * |z| + ε) ^ 2 ∂(gaussianReal 0 1) := by
        field_simp [hV]

end AdamKernel
end TensorEngine
