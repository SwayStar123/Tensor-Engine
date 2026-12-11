-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.Seeds
import TensorEngine.Proofs.BorelFeedback.ConditionalGaussianMoment
import TensorEngine.Proofs.Programs.Measurable.ACStep

open Finset MeasureTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (condMean condScale cReg dReg)

variable {M L k n : ℕ} {P : Program M L}

/-- Size of the relevant conditional row, with the old positive coordinates and new mean and scale. -/
def positiveConditionalMagnitude (P : Program M L) {k n : ℕ}
    (E : Fin n → Row k) (i : Fin n) : ℝ :=
  conditionalMagnitude (pick (P.pos k) (P.resampled E i))
    (condMean P.mat P.tr P.X (P.same k) (P.opposite k) E i)
    (condScale P.mat P.tr P.X (P.opposite k) E i)

/-- A deterministic polynomial envelope for the conditional row from the retained regressors. -/
lemma positiveConditionalMagnitude_le (E : Fin n → Row k) (i : Fin n)
    {R B C D : ℝ} (hR : 1 ≤ R) (hB : 0 ≤ B) (hC : 0 ≤ C) (hD : 0 ≤ D) (p : ℕ)
    (hu : ‖pick (P.pos k) (P.resampled E i)‖ ≤ R)
    (hY : ∀ j ∈ P.same k, |GenX.colOf (P.resampled E) j i| ≤ R)
    (hx : ∀ j ∈ P.opposite k, |GenX.xin P.X (P.resampled E) j i| ≤ C*R^p)
    (hc : ∀ j ∈ P.same k, |cReg (GenX.xin P.X (P.resampled E)) (P.same k) k j| ≤ B)
    (hd : ∀ j ∈ P.opposite k, |dReg (GenX.xin P.X (P.resampled E))
      (GenX.colOf (P.resampled E)) (P.same k) (P.opposite k) k j| ≤ B)
    (hσ : |condScale P.mat P.tr P.X (P.opposite k) E i| ≤ D) :
    positiveConditionalMagnitude P E i ≤
      (2+D+(P.same k).card*B+(P.opposite k).card*B*C)*R^(p+1) := by
  let G := P.resampled E
  let x := GenX.xin P.X G
  let y := GenX.colOf G
  let a := cReg x (P.same k) k
  let b := dReg x y (P.same k) (P.opposite k) k
  have hR₀ : 0 ≤ R := zero_le_one.trans hR
  have hP : R^p ≤ R^(p+1) := pow_le_pow_right₀ hR (Nat.le_succ _)
  have hp₁ : R ≤ R^(p+1) := by
    simpa only [pow_one] using pow_le_pow_right₀ hR (show 1 ≤ p+1 by omega)
  have hone : 1 ≤ R^(p+1) := one_le_pow₀ hR
  have hA : |∑ j ∈ P.same k, a j*y j i| ≤ (P.same k).card*B*R := by
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    calc
      _ ≤ ∑ j ∈ P.same k, B*R := by
        apply Finset.sum_le_sum
        intro j hj
        rw [abs_mul]
        exact mul_le_mul (hc j hj) (hY j hj) (abs_nonneg _) hB
      _ = _ := by rw [Finset.sum_const, nsmul_eq_mul]; ring
  have hE : |∑ j ∈ P.opposite k, b j*x j i| ≤ (P.opposite k).card*B*C*R^p := by
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    calc
      _ ≤ ∑ j ∈ P.opposite k, B*(C*R^p) := by
        apply Finset.sum_le_sum
        intro j hj
        rw [abs_mul]
        exact mul_le_mul (hd j hj) (hx j hj) (abs_nonneg _) hB
      _ = _ := by rw [Finset.sum_const, nsmul_eq_mul]; ring
  have hm :
      |condMean P.mat P.tr P.X (P.same k) (P.opposite k) E i| ≤
        (P.same k).card*B*R+(P.opposite k).card*B*C*R^p := by
    simp only [condMean,Pi.add_apply,Finset.sum_apply,Pi.smul_apply,smul_eq_mul]
    exact (abs_add_le _ _).trans (add_le_add hA hE)
  unfold positiveConditionalMagnitude conditionalMagnitude
  nlinarith [mul_le_mul_of_nonneg_left hp₁ (mul_nonneg (Nat.cast_nonneg _) hB :
      (0:ℝ) ≤ (P.same k).card*B),
    mul_le_mul_of_nonneg_left hP (mul_nonneg (mul_nonneg (Nat.cast_nonneg _) hB) hC :
      (0:ℝ) ≤ (P.opposite k).card*B*C),
    mul_le_mul_of_nonneg_left hone hD]

end TensorEngine.BorelFeedback

