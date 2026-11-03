/- Gaussian moments of Euclidean-Lipschitz functions are finite; the convexity split of `(x + d)^(m+1)`; the
   Gaussian Poincare inequality `Var G ≤ K²` for smooth Euclidean-Lipschitz `G`. -/
import Mathlib.MeasureTheory.Function.LpSeminorm.CompareExp
import TensorEngine.Proofs.Poincare.Gradient
import TensorEngine.Proofs.Poincare.Smooth

open MeasureTheory ProbabilityTheory
open scoped ContDiff ENNReal

noncomputable section

namespace TensorEngine.Poincare

open Programs (stdPi)

variable {n : ℕ} {F : (Fin n → ℝ) → ℝ} {K : ℝ}

private lemma memLp_coord (p : ℝ≥0∞) (hp : p ≠ ⊤) (i : Fin n) :
    MemLp (fun x : Fin n → ℝ => x i) p (stdPi n) :=
  (memLp_id_gaussianReal' (μ := 0) (v := 1) p hp).comp_measurePreserving
    (measurePreserving_eval (fun _ => gaussianReal 0 1) i)

/-- A Euclidean-Lipschitz function has all finite Gaussian moments. -/
theorem EuclLip.memLp (hF : EuclLip K F) (p : ℝ≥0∞) (hp : p ≠ ⊤) : MemLp F p (stdPi n) := by
  have hs : MemLp (fun x : Fin n → ℝ => ∑ i, ‖x i‖) p (stdPi n) :=
    memLp_finsetSum (f := fun i (x : Fin n → ℝ) => ‖x i‖) Finset.univ fun i _ =>
      (memLp_coord p hp i).norm
  have hb : MemLp (fun x : Fin n → ℝ => |F 0| + |K| * ∑ i, ‖x i‖) p (stdPi n) :=
    (memLp_const (μ := stdPi n) |F 0|).add (hs.const_mul |K|)
  refine hb.mono' hF.continuous.aestronglyMeasurable (Filter.Eventually.of_forall fun x => ?_)
  have h1 := hF x 0
  have h2 : Real.sqrt (∑ i, (x i - (0 : Fin n → ℝ) i) ^ 2) ≤ ∑ i, ‖x i‖ := by
    rw [Real.sqrt_le_left (Finset.sum_nonneg fun i _ => norm_nonneg _)]
    simpa [Real.norm_eq_abs] using Finset.sum_sq_le_sq_sum_of_nonneg (s := Finset.univ)
      (f := fun i => ‖x i‖) fun i _ => norm_nonneg _
  have h3 : |K| * Real.sqrt (∑ i, (x i - (0 : Fin n → ℝ) i) ^ 2) ≤ |K| * ∑ i, ‖x i‖ :=
    mul_le_mul_of_nonneg_left h2 (abs_nonneg K)
  rw [Real.norm_eq_abs]
  calc |F x| = |F x - F 0 + F 0| := by ring_nf
    _ ≤ |F x - F 0| + |F 0| := abs_add_le _ _
    _ ≤ |K| * Real.sqrt (∑ i, (x i - (0 : Fin n → ℝ) i) ^ 2) + |F 0| := by
        gcongr
        exact h1.trans (mul_le_mul_of_nonneg_right (le_abs_self K) (Real.sqrt_nonneg _))
    _ ≤ _ := by linarith

/-- Absolute central moments of a Euclidean-Lipschitz function are integrable. -/
theorem EuclLip.integrable_abs_pow (hF : EuclLip K F) (c : ℝ) (k : ℕ) :
    Integrable (fun x => |F x - c| ^ k) (stdPi n) := by
  rcases Nat.eq_zero_or_pos k with rfl | hk
  · simp
  have := ((hF.memLp k (ENNReal.natCast_ne_top k)).sub (memLp_const c)).integrable_norm_pow
    (Nat.cast_ne_zero.2 hk.ne')
  simpa using this

/-- Convexity of `t ↦ t^(m+1)`: `(x + d)^(m+1) ≤ (1+η)^m x^(m+1) + (1+1/η)^m d^(m+1)`. -/
lemma pow_add_le {x d η : ℝ} (hx : 0 ≤ x) (hd : 0 ≤ d) (hη : 0 < η) (m : ℕ) :
    (x + d) ^ (m + 1) ≤ (1 + η) ^ m * x ^ (m + 1) + (1 + 1 / η) ^ m * d ^ (m + 1) := by
  have hθ : 0 < 1 / (1 + η) := by positivity
  have hφ : 0 < η / (1 + η) := by positivity
  have hsum : 1 / (1 + η) + η / (1 + η) = 1 := by field_simp
  have h := (convexOn_pow (m + 1)).2 (x := x / (1 / (1 + η))) (y := d / (η / (1 + η)))
    (Set.mem_Ici.2 (by positivity)) (Set.mem_Ici.2 (by positivity)) hθ.le hφ.le hsum
  simp only [smul_eq_mul] at h
  have e1 : 1 / (1 + η) * (x / (1 / (1 + η))) + η / (1 + η) * (d / (η / (1 + η))) = x + d := by
    field_simp
  have e2 : 1 / (1 + η) * (x / (1 / (1 + η))) ^ (m + 1) = (1 + η) ^ m * x ^ (m + 1) := by
    have : x / (1 / (1 + η)) = (1 + η) * x := by field_simp
    rw [this, mul_pow, pow_succ]
    field_simp
  have e3 : η / (1 + η) * (d / (η / (1 + η))) ^ (m + 1) = (1 + 1 / η) ^ m * d ^ (m + 1) := by
    have ha : d / (η / (1 + η)) = (1 + η) / η * d := by field_simp
    have hb : 1 + 1 / η = (1 + η) / η := by
      field_simp
      ring
    rw [ha, hb, mul_pow, pow_succ]
    field_simp
  rwa [e1, e2, e3] at h

/-- The Gaussian Poincare inequality for a smooth Euclidean-Lipschitz function. -/
theorem variance_le_of_smooth {G : (Fin n → ℝ) → ℝ} (hG : ContDiff ℝ ∞ G) (hL : EuclLip K G) :
    Var[G; stdPi n] ≤ K ^ 2 := by
  have hG1 : ContDiff ℝ 1 G := hG.of_le (by exact_mod_cast le_top)
  have hbd : ∀ x, ∑ i, coordPartial G i x ^ 2 ≤ K ^ 2 := fun x =>
    euclLip_gradient_bound hL ((hG1.differentiable one_ne_zero) x)
  have hd : ∀ i, MemLp (coordPartial G i) 2 (stdPi n) := fun i =>
    MemLp.of_bound (continuous_coordPartial hG1 i).aestronglyMeasurable |K|
      (Filter.Eventually.of_forall fun x => by
        rw [Real.norm_eq_abs]
        refine abs_le_of_sq_le_sq ?_ (abs_nonneg K)
        rw [sq_abs]
        exact coordPartial_sq_le hL ((hG1.differentiable one_ne_zero) x) i)
  refine (poincare_smooth hG1 (hL.memLp 2 (by simp)) hd).trans ?_
  rw [← integral_finsetSum _ fun i _ => (hd i).integrable_sq]
  calc _ ≤ ∫ _, K ^ 2 ∂stdPi n :=
        integral_mono (integrable_finsetSum _ fun i _ => (hd i).integrable_sq) (integrable_const _) hbd
    _ = K ^ 2 := by simp

end TensorEngine.Poincare
