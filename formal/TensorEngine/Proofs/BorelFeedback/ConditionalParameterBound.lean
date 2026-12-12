import TensorEngine.Proofs.BorelFeedback.Seeds
import TensorEngine.Proofs.Programs.Measurable.ParamSplit
import TensorEngine.Proofs.Programs.Measurable.SeedGood

open Finset MeasureTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable

variable {M L k n : ℕ} {P : Program M L}

/-- Uniform deterministic bounds on the conditional coefficients and scale once the
    regression tolerance and the positive structural event hold. -/
lemma conditional_parameter_bounds (E : Fin n → Row k)
    (hgood : GoodPrefix P.mat P.tr P.X (P.same k) (P.opposite k) E)
    {B S : ℝ} (hB : ‖regCoefN P.mat P.tr 1 P.freeze (P.pop k).law P.X 1 E‖ ≤ B)
    (hS : 0 ≤ S)
    (hΓ : ∀ j ∈ insert k (P.same k),
      |ip (GenX.xin P.X (P.resampled E) j) (GenX.xin P.X (P.resampled E) k)| ≤ S) :
    let x := GenX.xin P.X (P.resampled E)
    (∀ j ∈ P.same k, |cReg x (P.same k) k j| ≤ B) ∧
    (∀ j ∈ P.opposite k, |dReg x (GenX.colOf (P.resampled E)) (P.same k) (P.opposite k) k j| ≤ B) ∧
    (∀ i : Fin n, |condScale P.mat P.tr P.X (P.opposite k) E i| ≤
      1+S*(1+(P.same k).card*B)) := by
  classical
  let x := GenX.xin P.X (P.resampled E)
  let y := GenX.colOf (P.resampled E)
  let v := regCoefN P.mat P.tr 1 P.freeze (P.pop k).law P.X 1 E
  have hB₀ : 0 ≤ B := (norm_nonneg v).trans hB
  have hc (j : ℕ) (hj : j ∈ P.same k) : |cReg x (P.same k) k j| ≤ B := by
    have hp := PiLp.norm_apply_le v (Sum.inl ⟨j,hj⟩)
    exact (by simpa only [v,regCoefN,regCoef,PiLp.toLp_apply,Sum.elim_inl,Real.norm_eq_abs, x, Program.resampled, Program.same] using hp :
      |cReg x (P.same k) k j| ≤ ‖v‖).trans hB
  have hd (j : ℕ) (hj : j ∈ P.opposite k) :
      |dReg x y (P.same k) (P.opposite k) k j| ≤ B := by
    have hp := PiLp.norm_apply_le v (Sum.inr ⟨j,hj⟩)
    exact (by simpa only [v,regCoefN,regCoef,PiLp.toLp_apply,Sum.elim_inr,Real.norm_eq_abs,one_mul, x, y, Program.resampled, Program.same, Program.opposite] using hp :
      |dReg x y (P.same k) (P.opposite k) k j| ≤ ‖v‖).trans hB
  refine ⟨hc,hd,fun i => ?_⟩
  let Γ (a b : ℕ) := ip (x a) (x b)
  have hC : IsUnit (gramOn x (P.same k)).det := hgood.2.2.1
  have hD : IsUnit (gramOn x (P.opposite k)).det := hgood.2.2.2.1
  have hmem : ∀ j ∈ P.same k, j < k ∧ cls P.mat P.tr j = cls P.mat P.tr k :=
    fun j hj => (mem_retained_iff.1 hj).imp_right And.left
  have hs := gsNrm_sq_eq_qF (cls P.mat P.tr) x hmem hgood.1 hC
  let W := gsNrm (cls P.mat P.tr) x k
  have hW : 0 ≤ W := Real.sqrt_nonneg _
  have hsum :
      |∑ j ∈ range k, solveMat Γ (P.same k) (fun a => Γ a k) j*Γ j k| ≤ (P.same k).card*B*S := by
    rw [show (∑ j ∈ range k, solveMat Γ (P.same k) (fun a => Γ a k) j*Γ j k) =
        ∑ j ∈ P.same k, solveMat Γ (P.same k) (fun a => Γ a k) j*Γ j k by
      symm
      apply sum_subset (fun j hj => mem_range.2 (hmem j hj).1)
      intro j _ hj
      rw [solveMat_of_not_mem hj,zero_mul]]
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    calc
      _ ≤ ∑ j ∈ P.same k, B*S := by
        apply sum_le_sum
        intro j hj
        rw [abs_mul]
        exact mul_le_mul (hc j hj) (hΓ j (mem_insert_of_mem hj)) (abs_nonneg _) hB₀
      _ = _ := by rw [sum_const,nsmul_eq_mul]; ring
  have hΓk : Γ k k ≤ S := (le_abs_self _).trans (hΓ k (mem_insert_self _ _))
  have hSq : W^2 ≤ S*(1+(P.same k).card*B) := by
    change W^2 = qF (P.same k) k Γ at hs
    rw [hs,qF]
    linarith [neg_abs_le (∑ j ∈ range k, solveMat Γ (P.same k) (fun a => Γ a k) j*Γ j k)]
  have hBound : W ≤ 1+S*(1+(P.same k).card*B) := by nlinarith [sq_nonneg (W-1)]
  have hℓ : 0 ≤ projU x (P.opposite k) i i := projU_diag_nonneg hD i
  have hsqrt : Real.sqrt (1-projU x (P.opposite k) i i) ≤ 1 :=
    (Real.sqrt_le_sqrt (by linarith)).trans_eq Real.sqrt_one
  change |W * Real.sqrt (1-projU x (P.opposite k) i i)| ≤ _
  rw [abs_of_nonneg (mul_nonneg hW (Real.sqrt_nonneg _))]
  exact (mul_le_of_le_one_right hW hsqrt).trans hBound

end TensorEngine.BorelFeedback
