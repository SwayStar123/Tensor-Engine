/- A derivative along the innovations gives a functional on the image of the hat matrix.
   Separate a box to represent it without inverting that matrix. -/
import Mathlib.Analysis.LocallyConvex.Separation
import TensorEngine.Proofs.Gaussian.CameronMartin
import TensorEngine.Proofs.Programs.Measurable.Moments

open MeasureTheory ProbabilityTheory Finset Filter Real
open scoped Topology Matrix

noncomputable section

namespace TensorEngine.DyckTracking

open Programs Programs.Measurable

namespace ShiftBox

variable {K : ℕ}

private lemma dual_eq_sum (f : StrongDual ℝ (Fin K → ℝ)) (x : Fin K → ℝ) :
    f x = ∑ i, f (Pi.single i 1) * x i := by
  have he : x = ∑ i, x i • (Pi.single i (1 : ℝ) : Fin K → ℝ) := by
    funext j
    simp [Finset.sum_apply, Pi.single_apply]
  calc f x = f (∑ i, x i • (Pi.single i (1 : ℝ) : Fin K → ℝ)) := congrArg f he
    _ = _ := by
      rw [map_sum]
      exact sum_congr rfl fun i _ => by rw [map_smul, smul_eq_mul, mul_comm]

/-- Linear functionals bounded by a weighted sum of absolute linear forms are combinations
of those very forms with coefficients in the indicated box, even for dependent forms. -/
lemma represent (L : Fin K → Fin K → ℝ) (w y : Fin K → ℝ) (hw : ∀ i, 0 ≤ w i)
    (h : ∀ d : Fin K → ℝ, y ⬝ᵥ d ≤ ∑ j, w j * |L j ⬝ᵥ d|) :
    ∃ b : Fin K → ℝ, (∀ j, |b j| ≤ w j) ∧ ∀ d : Fin K → ℝ, y ⬝ᵥ d = ∑ j, b j * (L j ⬝ᵥ d) := by
  let T : (Fin K → ℝ) →ₗ[ℝ] (Fin K → ℝ) := (Matrix.of L)ᵀ.mulVecLin
  have e (b d : Fin K → ℝ) : T b ⬝ᵥ d = ∑ j, b j * (L j ⬝ᵥ d) := by
    change ((Matrix.of L)ᵀ *ᵥ b) ⬝ᵥ d = _
    simp only [Matrix.mulVec, dotProduct, Matrix.transpose_apply, Matrix.of_apply, sum_mul, mul_sum]
    rw [sum_comm]
    exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring
  have hm : y ∈ T '' Set.Icc (-w) w := by
    by_contra hn
    obtain ⟨f, u, hu, huy⟩ := geometric_hahn_banach_closed_point
      ((convex_Icc (-w) w).linear_image T) (isCompact_Icc.image T.continuous_of_finiteDimensional).isClosed hn
    let d : Fin K → ℝ := fun i => f (Pi.single i 1)
    have hd (x : Fin K → ℝ) : f x = x ⬝ᵥ d := (dual_eq_sum f x).trans (dotProduct_comm d x)
    let b : Fin K → ℝ := fun j => if 0 ≤ L j ⬝ᵥ d then w j else -w j
    have hb : b ∈ Set.Icc (-w) w := by
      constructor <;> intro i <;> simp only [b, Pi.neg_apply] <;> split <;> linarith [hw i]
    have hmax : f y ≤ f (T b) := by
      rw [hd, hd, e]
      refine (h d).trans (sum_le_sum fun j _ => ?_)
      dsimp only [b]
      split
      · rename_i hpos
        rw [abs_of_nonneg hpos]
      · rename_i hneg
        rw [abs_of_neg (not_le.mp hneg), mul_neg, neg_mul]
    exact (hu _ ⟨b, hb, rfl⟩).not_ge (huy.le.trans hmax)
  obtain ⟨b, hb, rfl⟩ := hm
  exact ⟨b, fun j => abs_le.mpr ⟨hb.1 j, hb.2 j⟩, e b⟩

private lemma exp_bound {F : (Fin K → ℝ) → ℝ} (hg : PolyBounded F) :
    ∃ A, ∀ x, |F x| ≤ A * exp (∑ j, |x j|) := by
  obtain ⟨B, hB, p, hb⟩ := hg.exists_nonneg
  refine ⟨B * ((p.factorial : ℝ) * exp 1), fun x => ?_⟩
  have hx : ‖x‖ ≤ ∑ j, |x j| :=
    (pi_norm_le_iff_of_nonneg (sum_nonneg fun _ _ => abs_nonneg _)).mpr fun j =>
      single_le_sum (f := fun i => |x i|) (fun _ _ => abs_nonneg _) (mem_univ j)
  have he := Real.pow_div_factorial_le_exp (1 + ‖x‖) (by positivity) p
  rw [div_le_iff₀ (by exact_mod_cast Nat.factorial_pos p), Real.exp_add] at he
  calc |F x| ≤ B * (1 + ‖x‖) ^ p := hb _
    _ ≤ B * (exp 1 * exp ‖x‖ * p.factorial) := mul_le_mul_of_nonneg_left he hB
    _ = B * ((p.factorial : ℝ) * exp 1) * exp ‖x‖ := by ring
    _ ≤ _ := by gcongr

/-- The factor in the directional estimate, independent of the direction and the covariance. -/
def cost (K p : ℕ) := 2 ^ p * ∫ x : Fin K → ℝ, (1 + ‖x‖) ^ p ∂stdPi K

lemma cost_nonneg (K p : ℕ) : 0 ≤ cost K p :=
  mul_nonneg (by positivity) (integral_nonneg fun _ => by positivity)

private lemma derivative_bound {F : (Fin K → ℝ) → ℝ} (hm : Measurable F) (hg : PolyBounded F)
    {A : ℝ} (hA : 0 ≤ A) (p : ℕ) (d : Fin K → ℝ)
    (h : ∀ (x : Fin K → ℝ) (r : ℝ), |F (x + r • d) - F x| ≤
      A * (1 + ‖x + r • d‖ + ‖x‖) ^ p * |r|) :
    |∫ x, F x * (d ⬝ᵥ x) ∂stdPi K| ≤ A * cost K p := by
  obtain ⟨B, hb⟩ := exp_bound hg
  have hd : HasDerivAt (fun r : ℝ => ∫ x, F (x + r • d) ∂stdPi K)
      (∫ x, F x * (d ⬝ᵥ x) ∂stdPi K) 0 := by
    have := AdamSde.hasDerivAt_shift d hm hb 0
    simp only [zero_mul, add_zero] at this
    exact this
  rw [← Real.norm_eq_abs]
  refine hd.le_of_lip' (mul_nonneg hA (cost_nonneg _ _)) ?_
  have hlim : Tendsto (fun r : ℝ => ‖r • d‖) (𝓝 0) (𝓝 0) := by
    have hc : Continuous fun r : ℝ => ‖r • d‖ := by fun_prop
    simpa using hc.tendsto 0
  filter_upwards [hlim.eventually (gt_mem_nhds one_pos)] with r hr
  have hi (a : Fin K → ℝ) : Integrable (fun x => F (x + a)) (stdPi K) := by
    obtain ⟨D, q, hD⟩ := hg
    have hD₀ : 0 ≤ D := by simpa using (abs_nonneg _).trans (hD 0)
    refine integrable_stdPi_of_growth (hm.comp (measurable_id.add_const a)).aestronglyMeasurable
      (C := D * (1 + ‖a‖) ^ q) (r := q) fun x => ?_
    rw [mul_assoc, ← mul_pow]
    refine (hD _).trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) ?_ q) hD₀)
    nlinarith [norm_add_le x a, mul_nonneg (norm_nonneg x) (norm_nonneg a)]
  rw [← integral_sub (hi _) (hi _)]
  refine (norm_integral_le_of_norm_le (g := fun x => (A * 2 ^ p * |r|) * (1 + ‖x‖) ^ p)
    ((integrable_one_add_norm_pow_stdPi K p).const_mul _) (ae_of_all _ fun x => ?_)).trans_eq ?_
  · simp only [zero_smul, add_zero, Real.norm_eq_abs]
    have ht : 1 + ‖x + r • d‖ + ‖x‖ ≤ 2 * (1 + ‖x‖) := by linarith [norm_add_le x (r • d)]
    calc _ ≤ _ := h x r
      _ ≤ A * (2 * (1 + ‖x‖)) ^ p * |r| := by gcongr
      _ = _ := by
        rw [mul_pow]
        ring
  · rw [integral_const_mul, sub_zero, Real.norm_eq_abs, cost]
    ring

/-- From a path bound on finite differences under shifts of the innovations to a simultaneous
box bound on a solution, without choosing a basis of retained hats. -/
theorem gaussian {F : (Fin K → ℝ) → ℝ} (hm : Measurable F) (hg : PolyBounded F)
    {A : ℝ} (hA : 0 ≤ A) (p : ℕ) (L : Fin K → Fin K → ℝ) (w : Fin K → ℝ) (hw : ∀ j, 0 ≤ w j)
    (h : ∀ x y, |F x - F y| ≤ A * (1 + ‖x‖ + ‖y‖) ^ p * ∑ j, w j * |L j ⬝ᵥ (x - y)|) :
    ∃ b : Fin K → ℝ, (∀ j, |b j| ≤ A * cost K p * w j) ∧
      ∀ d : Fin K → ℝ, (∫ x, F x * (d ⬝ᵥ x) ∂stdPi K) = ∑ j, b j * (L j ⬝ᵥ d) := by
  let y : Fin K → ℝ := fun i => ∫ x, F x * x i ∂stdPi K
  have hy (d : Fin K → ℝ) : y ⬝ᵥ d = ∫ x, F x * (d ⬝ᵥ x) ∂stdPi K := by
    have hi (i : Fin K) : Integrable (fun x => F x * x i * d i) (stdPi K) := by
      obtain ⟨D, q, hD⟩ := (hg.mul (polyBounded_eg i)).mul (PolyBounded.const (d i))
      exact integrable_stdPi_of_growth ((hm.mul (measurable_pi_apply i)).mul_const _).aestronglyMeasurable
        (by simpa [eg, i.isLt] using hD)
    simp only [y, dotProduct, ← integral_mul_const]
    rw [← integral_finsetSum _ fun i _ => hi i]
    exact integral_congr_ae (ae_of_all _ fun x => by
      beta_reduce
      rw [mul_sum]
      exact sum_congr rfl fun i _ => by ring)
  have hc := cost_nonneg K p
  suffices hh : ∀ d : Fin K → ℝ, y ⬝ᵥ d ≤ ∑ j, A * cost K p * w j * |L j ⬝ᵥ d| by
    obtain ⟨b, hb, he⟩ := represent L _ y (fun i => mul_nonneg (by positivity) (hw i)) hh
    exact ⟨b, hb, fun d => (hy d).symm.trans (he d)⟩
  intro d
  let W := ∑ j, w j * |L j ⬝ᵥ d|
  have hw' : 0 ≤ W := sum_nonneg fun i _ => mul_nonneg (hw _) (abs_nonneg _)
  rw [hy]
  refine (le_abs_self _).trans ((derivative_bound hm hg (mul_nonneg hA hw') p d ?_).trans_eq ?_)
  · intro x r
    refine (h _ _).trans_eq ?_
    simp only [add_sub_cancel_left, dotProduct_smul, smul_eq_mul, abs_mul]
    dsimp only [W]
    simp only [sum_mul, mul_sum]
    exact sum_congr rfl fun _ _ => by ring
  · dsimp only [W]
    simp only [mul_sum, sum_mul]
    exact sum_congr rfl fun _ _ => by ring

end ShiftBox
end TensorEngine.DyckTracking
