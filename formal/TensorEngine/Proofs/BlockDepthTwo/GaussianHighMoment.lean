/- Explicit high Gaussian moments for controlling polynomial learned statistics off an operator event. -/
import Mathlib.Algebra.Order.Chebyshev
import TensorEngine.Proofs.DepthRay.DriftHalf

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Programs (stdG)
open DepthRay.DriftHalf (Mom)

/-- Exponential moments give an explicit factorial bound at every order. -/
theorem standard_gaussian_abs_moment_le (k : ℕ) :
    (∫ z : ℝ, |z| ^ k ∂gaussianReal 0 1) ≤ 2 * Real.exp (1 / 2) * (k.factorial : ℝ) := by
  have hip : Integrable (fun z : ℝ => Real.exp z) (gaussianReal 0 1) := by
    simpa using (integrable_exp_mul_gaussianReal (μ := 0) (v := 1) 1)
  have him : Integrable (fun z : ℝ => Real.exp (-z)) (gaussianReal 0 1) := by
    simpa using (integrable_exp_mul_gaussianReal (μ := 0) (v := 1) (-1))
  have hp (z : ℝ) : |z| ^ k ≤ (k.factorial : ℝ) * (Real.exp z + Real.exp (-z)) := by
    have hf : (0 : ℝ) < k.factorial := Nat.cast_pos.mpr (Nat.factorial_pos k)
    have h := (div_le_iff₀ hf).mp (Real.pow_div_factorial_le_exp |z| (abs_nonneg z) k)
    have he : Real.exp |z| ≤ Real.exp z + Real.exp (-z) := by
      rcases le_total 0 z with hz | hz
      · rw [abs_of_nonneg hz]
        exact le_add_of_nonneg_right (Real.exp_pos _).le
      · rw [abs_of_nonpos hz]
        exact le_add_of_nonneg_left (Real.exp_pos _).le
    exact h.trans (by nlinarith [mul_le_mul_of_nonneg_left he hf.le])
  have hi : Integrable (fun z : ℝ => (k.factorial : ℝ) * (Real.exp z + Real.exp (-z)))
      (gaussianReal 0 1) := by
    apply Integrable.const_mul
    exact hip.add him
  calc (∫ z : ℝ, |z| ^ k ∂gaussianReal 0 1)
      ≤ ∫ z : ℝ, (k.factorial : ℝ) * (Real.exp z + Real.exp (-z)) ∂gaussianReal 0 1 :=
        integral_mono_of_nonneg (Filter.Eventually.of_forall fun z => pow_nonneg (abs_nonneg z) k)
          hi (Filter.Eventually.of_forall hp)
    _ = 2 * Real.exp (1 / 2) * (k.factorial : ℝ) := by
      rw [integral_const_mul, integral_add hip him]
      have h1 := congrFun (mgf_fun_id_gaussianReal (μ := 0) (v := 1)) 1
      have hm1 := congrFun (mgf_fun_id_gaussianReal (μ := 0) (v := 1)) (-1)
      norm_num [mgf] at h1 hm1
      rw [h1, hm1]
      ring

lemma standard_gaussian_even_moment_le (k : ℕ) :
    (∫ z : ℝ, (z ^ 2) ^ k ∂gaussianReal 0 1) ≤
      2 * Real.exp (1 / 2) * ((2 * k).factorial : ℝ) := by
  have h := standard_gaussian_abs_moment_le (2 * k)
  simpa only [pow_mul, sq_abs] using h

variable {I : Type} [Fintype I]

lemma mom_pow {f : (I → ℝ) → ℝ} (hf : Mom f) : ∀ k : ℕ, Mom (fun W => f W ^ k)
  | 0 => by simpa using (Mom.const (ι := I) 1)
  | k + 1 => by simpa only [pow_succ] using (mom_pow hf k).mul hf

/-- The raw squared coordinate energy plus one, convenient for dominating every finite polynomial. -/
def gaussianEnergy (W : I → ℝ) : ℝ := 1 + ∑ i, W i ^ 2

lemma mom_gaussianEnergy : Mom (gaussianEnergy (I := I)) :=
  (Mom.const 1).add (Mom.sum _ fun i _ => mom_pow (Mom.coord i) 2)

lemma integral_coord_even_pow_le (i : I) (k : ℕ) :
    (∫ W : I → ℝ, (W i ^ 2) ^ k ∂stdG I) ≤
      2 * Real.exp (1 / 2) * ((2 * k).factorial : ℝ) := by
  have he : (∫ W : I → ℝ, (W i ^ 2) ^ k ∂stdG I) =
      ∫ z : ℝ, (z ^ 2) ^ k ∂gaussianReal 0 1 := by
    have hm : Measurable (fun z : ℝ => (z ^ 2) ^ k) := by fun_prop
    have h := integral_map (μ := stdG I) (φ := fun W => W i) (f := fun z : ℝ => (z ^ 2) ^ k)
      (measurable_pi_apply i).aemeasurable hm.aestronglyMeasurable
    unfold stdG at h
    rw [(measurePreserving_eval (fun _ : I => gaussianReal 0 1) i).map_eq] at h
    exact h.symm
  rw [he]
  exact standard_gaussian_even_moment_le k

/-- Explicit dimension and degree dependence; this is suitable for a growing-degree uniform-integrability bound. -/
theorem gaussianEnergy_moment_le (k : ℕ) :
    (∫ W : I → ℝ, gaussianEnergy W ^ k ∂stdG I) ≤
      2 * Real.exp (1 / 2) * (Fintype.card I + 1 : ℝ) ^ k * ((2 * k).factorial : ℝ) := by
  let X : Option I → (I → ℝ) → ℝ := fun j W => match j with
    | none => 1
    | some i => W i ^ 2
  have hX : ∀ j, Mom (X j) := by
    intro j
    cases j with
    | none => exact Mom.const 1
    | some i => exact mom_pow (Mom.coord i) 2
  have hsum (W : I → ℝ) : ∑ j, X j W = gaussianEnergy W := by
    simp [X, gaussianEnergy, Fintype.sum_option]
  have hX0 (j : Option I) (W : I → ℝ) : 0 ≤ X j W := by
    cases j <;> simp only [X]
    · norm_num
    · positivity
  have hC (m : ℕ) : 1 ≤ 2 * Real.exp (1 / 2) * ((2 * m).factorial : ℝ) := by
    have he : 1 ≤ Real.exp (1 / 2) := Real.one_le_exp_iff.mpr (by norm_num)
    have hf : (1 : ℝ) ≤ (2 * m).factorial := by exact_mod_cast Nat.factorial_pos (2 * m)
    nlinarith
  have hmoment (j : Option I) (m : ℕ) : (∫ W, X j W ^ m ∂stdG I) ≤
      2 * Real.exp (1 / 2) * ((2 * m).factorial : ℝ) := by
    cases j with
    | none => simpa [X] using hC m
    | some i => exact integral_coord_even_pow_le i m
  cases k with
  | zero => simpa [gaussianEnergy] using hC 0
  | succ k =>
    have hb (W : I → ℝ) : gaussianEnergy W ^ (k + 1) ≤
        (Fintype.card I + 1 : ℝ) ^ k * ∑ j, X j W ^ (k + 1) := by
      have h := pow_sum_le_card_mul_sum_pow (s := Finset.univ) (f := fun j => X j W)
        (fun j _ => hX0 j W) k
      simpa only [hsum, Finset.card_univ, Fintype.card_option, Nat.cast_add, Nat.cast_one] using h
    calc (∫ W : I → ℝ, gaussianEnergy W ^ (k + 1) ∂stdG I)
        ≤ ∫ W : I → ℝ, (Fintype.card I + 1 : ℝ) ^ k * ∑ j, X j W ^ (k + 1) ∂stdG I := by
          apply integral_mono (mom_pow mom_gaussianEnergy (k + 1)).integrable
            ((integrable_finsetSum _ fun j _ => (mom_pow (hX j) (k + 1)).integrable).const_mul _)
          exact hb
      _ = (Fintype.card I + 1 : ℝ) ^ k * ∑ j, ∫ W : I → ℝ, X j W ^ (k + 1) ∂stdG I := by
        rw [integral_const_mul, integral_finsetSum (μ := stdG I) _ fun j _ => (mom_pow (hX j) (k + 1)).integrable]
      _ ≤ (Fintype.card I + 1 : ℝ) ^ k * ∑ _j : Option I,
          (2 * Real.exp (1 / 2) * ((2 * (k + 1)).factorial : ℝ)) := by
        apply mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun j _ => hmoment j (k + 1))
        positivity
      _ = _ := by simp [pow_succ]; ring

/-- A bound without factorial notation, useful when the polynomial degree grows with depth. -/
theorem gaussianEnergy_moment_le_pow (k : ℕ) :
    (∫ W : I → ℝ, gaussianEnergy W ^ k ∂stdG I) ≤
      2 * Real.exp (1 / 2) * (Fintype.card I + 1 : ℝ) ^ k * (2 * k : ℝ) ^ (2 * k) := by
  refine (gaussianEnergy_moment_le k).trans ?_
  apply mul_le_mul_of_nonneg_left _ (by positivity)
  exact_mod_cast Nat.factorial_le_pow (2 * k)

end TensorEngine.BlockDepthTwo

#print axioms TensorEngine.BlockDepthTwo.standard_gaussian_abs_moment_le
#print axioms TensorEngine.BlockDepthTwo.gaussianEnergy_moment_le

#print axioms TensorEngine.BlockDepthTwo.gaussianEnergy_moment_le_pow
