/- The relu-type batch SGD limit theorem with the no-atom hypothesis discharged (area TrainingNoAtom). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.Training.Batch
import TensorEngine.Proofs.TrainingNoAtom.SGD

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.TrainNoAtom

open Training

variable {d : ℕ}

lemma twoSlope_lipschitz (α β : ℝ) (x y : ℝ) :
    |twoSlope α β x - twoSlope α β y| ≤ (|α| + |β|) * |x - y| := by
  have ha := abs_nonneg α
  have hb := abs_nonneg β
  have hxy := abs_nonneg (x - y)
  unfold twoSlope slope
  by_cases hx : 0 < x <;> by_cases hy : 0 < y <;> simp only [hx, hy, ite_true, ite_false]
  · rw [← mul_sub, abs_mul]
    nlinarith
  · have hy' : y ≤ 0 := not_lt.1 hy
    have h1 : |x| ≤ |x - y| := by rw [abs_of_pos hx, abs_of_pos (by linarith)]; linarith
    have h2 : |y| ≤ |x - y| := by rw [abs_of_nonpos hy', abs_of_pos (by linarith)]; linarith
    calc |α * x - β * y| ≤ |α| * |x| + |β| * |y| := by
          rw [← abs_mul, ← abs_mul]
          exact abs_sub _ _
      _ ≤ |α| * |x - y| + |β| * |x - y| :=
          add_le_add (mul_le_mul_of_nonneg_left h1 ha) (mul_le_mul_of_nonneg_left h2 hb)
      _ = (|α| + |β|) * |x - y| := by ring
  · have hx' : x ≤ 0 := not_lt.1 hx
    have h1 : |x| ≤ |x - y| := by rw [abs_of_nonpos hx', abs_of_neg (by linarith)]; linarith
    have h2 : |y| ≤ |x - y| := by rw [abs_of_pos hy, abs_of_neg (by linarith)]; linarith
    calc |β * x - α * y| ≤ |β| * |x| + |α| * |y| := by
          rw [← abs_mul, ← abs_mul]
          exact abs_sub _ _
      _ ≤ |β| * |x - y| + |α| * |x - y| :=
          add_le_add (mul_le_mul_of_nonneg_left h1 hb) (mul_le_mul_of_nonneg_left h2 ha)
      _ = (|α| + |β|) * |x - y| := by ring
  · rw [← mul_sub, abs_mul]
    nlinarith

lemma slope_measurable (α β : ℝ) : Measurable (slope α β) :=
  Measurable.ite measurableSet_Ioi measurable_const measurable_const

lemma slope_bound (α β x : ℝ) : |slope α β x| ≤ |α| + |β| := by
  unfold slope
  split_ifs
  · linarith [abs_nonneg β]
  · linarith [abs_nonneg α]

/-- **Batch SGD with a two-slope (relu-type) activation, no-atom hypothesis discharged.** Under `NonDeg` on the
    limit loss gradients and nonzero training inputs, the TP4 limit of `training_batch_sgd_limit` holds with
    nothing assumed about the kink. -/
theorem batchSGD_limit_twoSlope (α β η : ℝ) (dloss : ℕ → ℝ → ℝ) (B : ℕ) (ξs : ℕ → Fin d → ℝ)
    (hℓ : ∀ b, Continuous (dloss b)) (hξ : ∀ b < B, ξs b ≠ 0)
    (hθ : NonDeg α β η B ξs (thetaStarB (twoSlope α β) (slope α β) dloss η B ξs)) :
    (∀ s b, b < B → stdPi (d + 1) {r | hu (rsB (twoSlope α β) (slope α β) η B ξs s
        (thetaStarB (twoSlope α β) (slope α β) dloss η B ξs) r).1 (ξs b) = 0} = 0) ∧
    (∀ p, CvP (fun n => Limits.weightLaw n (d + 1))
        (fun _ E => chiHatB (twoSlope α β) (slope α β) dloss η B ξs E p)
        (thetaStarB (twoSlope α β) (slope α β) dloss η B ξs p)) ∧
    (∀ (t : ℕ) (x : Fin d → ℝ), CvP (fun n => Limits.weightLaw n (d + 1))
        (fun n E => out (twoSlope α β) (1 / n) (trajB (twoSlope α β) (slope α β) dloss η B ξs E t).1
          (trajB (twoSlope α β) (slope α β) dloss η B ξs E t).2 x)
        (∫ r, (rsB (twoSlope α β) (slope α β) η B ξs t (thetaStarB (twoSlope α β) (slope α β) dloss η B ξs) r).2
          * twoSlope α β (hu (rsB (twoSlope α β) (slope α β) η B ξs t
              (thetaStarB (twoSlope α β) (slope α β) dloss η B ξs) r).1 x) ∂(stdPi (d + 1)))) ∧
    (∀ (t : ℕ) (x : Fin d → ℝ), CvP (fun n => Limits.weightLaw n (d + 1))
        (fun n E => Ops.meanSquare n (fun i => hid (trajB (twoSlope α β) (slope α β) dloss η B ξs E t).1 x i
          - hid (Ue E) x i))
        (∫ r, (hu (rsB (twoSlope α β) (slope α β) η B ξs t
            (thetaStarB (twoSlope α β) (slope α β) dloss η B ξs) r).1 x - hu (Fin.init r) x) ^ 2
          ∂(stdPi (d + 1)))) := by
  have hatom : ∀ s b, b < B → stdPi (d + 1) {r | hu (rsB (twoSlope α β) (slope α β) η B ξs s
      (thetaStarB (twoSlope α β) (slope α β) dloss η B ξs) r).1 (ξs b) = 0} = 0 :=
    fun s b hb => noAtom_sgd hθ (hξ b hb) s
  refine ⟨hatom, ?_⟩
  exact batchSGD_limit_jump (Lφ := |α| + |β|) (M := |α| + |β|) (L' := 0) (twoSlope_lipschitz α β)
    (slope_measurable α β) (slope_bound α β) le_rfl
    (fun x y hx hy => by simp [slope, hx, hy]) (fun x y hx hy => by simp [slope, not_lt.2 hx.le, not_lt.2 hy.le])
    hℓ η ξs hatom

end TensorEngine.Programs.TrainNoAtom
