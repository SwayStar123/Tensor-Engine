import Mathlib

open Finset

theorem theta_prod_bound {ι : Type*} [Fintype ι] (μ : ι → ℝ) (α R : ℝ)
    (hα0 : 0 ≤ α) (hα1 : α < 1) (hR : 0 ≤ R) (hμ : ∑ i, μ i ^ 2 ≤ α ^ 2) :
    ∏ i, (1 - μ i ^ 2) ^ (-(R / 2)) ≤ Real.exp (R / 2 * (α ^ 2 / (1 - α ^ 2))) := by
  have hα2 : α ^ 2 < 1 := by nlinarith
  have hd : 0 < 1 - α ^ 2 := by linarith
  have hle : ∀ i, μ i ^ 2 ≤ α ^ 2 :=
    fun i => (Finset.single_le_sum (f := fun i => μ i ^ 2) (fun j _ => sq_nonneg _)
      (Finset.mem_univ i)).trans hμ
  have hpos : ∀ i, 0 < 1 - μ i ^ 2 := fun i => by linarith [hle i]
  have term : ∀ i, (1 - μ i ^ 2) ^ (-(R / 2)) ≤
      Real.exp (R / 2 * (μ i ^ 2 / (1 - α ^ 2))) := by
    intro i
    rw [Real.rpow_def_of_pos (hpos i)]
    apply Real.exp_le_exp.2
    have h1 : Real.log (1 / (1 - μ i ^ 2)) ≤ 1 / (1 - μ i ^ 2) - 1 :=
      Real.log_le_sub_one_of_pos (by have := hpos i; positivity)
    rw [Real.log_div (by norm_num) (hpos i).ne', Real.log_one] at h1
    have h2 : 1 / (1 - μ i ^ 2) - 1 = μ i ^ 2 / (1 - μ i ^ 2) := by
      have := (hpos i).ne'
      field_simp
      ring
    have h3 : μ i ^ 2 / (1 - μ i ^ 2) ≤ μ i ^ 2 / (1 - α ^ 2) :=
      div_le_div_of_nonneg_left (sq_nonneg _) hd (by linarith [hle i])
    have h4 : Real.log (1 - μ i ^ 2) * -(R / 2) = R / 2 * (-Real.log (1 - μ i ^ 2)) := by ring
    rw [h4]
    apply mul_le_mul_of_nonneg_left _ (by positivity)
    linarith
  calc ∏ i, (1 - μ i ^ 2) ^ (-(R / 2))
      ≤ ∏ i, Real.exp (R / 2 * (μ i ^ 2 / (1 - α ^ 2))) :=
        by
          gcongr
          · exact fun i _ => Real.rpow_nonneg (hpos i).le _
          · exact term _
    _ = Real.exp (∑ i, R / 2 * (μ i ^ 2 / (1 - α ^ 2))) := (Real.exp_sum _ _).symm
    _ ≤ Real.exp (R / 2 * (α ^ 2 / (1 - α ^ 2))) := by
        apply Real.exp_le_exp.2
        rw [← Finset.mul_sum, ← Finset.sum_div]
        apply mul_le_mul_of_nonneg_left _ (by positivity)
        exact div_le_div_of_nonneg_right hμ hd.le

theorem theta_prod_bound_320 {ι : Type*} [Fintype ι] (μ : ι → ℝ) (α : ℝ)
    (hα0 : 0 ≤ α) (hα1 : α < 1) (hμ : ∑ i, μ i ^ 2 ≤ α ^ 2) :
    ∏ i, (1 - μ i ^ 2) ^ (-((320 : ℝ) / 2)) ≤ Real.exp (160 * α ^ 2 / (1 - α ^ 2)) := by
  have := theta_prod_bound μ α 320 hα0 hα1 (by norm_num) hμ
  have e : (320 : ℝ) / 2 * (α ^ 2 / (1 - α ^ 2)) = 160 * α ^ 2 / (1 - α ^ 2) := by ring
  rwa [e] at this

#print axioms theta_prod_bound
#print axioms theta_prod_bound_320
