/- The finite-horizon relu-type limit theorems with the no-atom hypothesis discharged (area TrainingNoAtom):
   batch SGD (exact nondegeneracy condition for the first T steps) and Adam (bounded loss derivative, learning rate
   below the explicit Lipschitz threshold `a_T < 1`). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainingNoAtom.AdamNoAtom
import TensorEngine.Proofs.TrainingNoAtom.Horizon
import TensorEngine.Proofs.TrainingNoAtom.Limit

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.TrainNoAtom

open Training

variable {d : ℕ}

lemma lipSeq_a_mono {R η β₁ β₂ ε : ℝ} (hR : 0 ≤ R) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hε : 0 < ε) {s s' : ℕ}
    (h : s ≤ s') : (lipSeq R η β₁ β₂ ε s).1 ≤ (lipSeq R η β₁ β₂ ε s').1 := by
  induction s', h using Nat.le_induction with
  | base => exact le_rfl
  | succ s' _ ih =>
    refine ih.trans ?_
    obtain ⟨ha, hμ, hν⟩ := lipSeq_nonneg (η := η) (β₂ := β₂) hR hβ₁ hβ₁' hε s'
    have hc1 : 0 < 1 - β₁ ^ (s' + 1) := by
      have : β₁ ^ (s' + 1) < 1 := pow_lt_one₀ hβ₁ hβ₁' (Nat.succ_ne_zero s')
      linarith
    have hK := momK_nonneg (β₂ := β₂) hβ₁ hβ₁'.le (s' + 1)
    have hb : 0 ≤ 1 - β₁ := by linarith
    simp only [lipSeq]
    have : 0 ≤ |η| * ((β₁ * (lipSeq R η β₁ β₂ ε s').2.1
        + (1 - β₁) * (R * (1 + (lipSeq R η β₁ β₂ ε s').1)))
        + momK β₁ β₂ (s' + 1) * (Real.sqrt β₂ * (lipSeq R η β₁ β₂ ε s').2.2
        + Real.sqrt (1 - β₂) * (R * (1 + (lipSeq R η β₁ β₂ ε s').1)))) / ((1 - β₁ ^ (s' + 1)) * ε) := by
      positivity
    linarith

/-- **Batch SGD, two-slope activation, T steps, no-atom hypothesis discharged.** Horizon: conclusions for the loss
    gradients p ≤ T B and the output / feature change after t ≤ T steps; the nondegeneracy condition is only needed
    for the steps s < T. -/
theorem batchSGD_limit_twoSlope_le (α β η : ℝ) (dloss : ℕ → ℝ → ℝ) (B : ℕ) (ξs : ℕ → Fin d → ℝ) (T : ℕ)
    (hB : 0 < B) (hℓ : ∀ b, Continuous (dloss b)) (hξ : ∀ b < B, ξs b ≠ 0)
    (hθ : NonDegBelow α β η B ξs (thetaStarB (twoSlope α β) (slope α β) dloss η B ξs) T) :
    (∀ s b, b < B → s < T → stdPi (d + 1) {r | hu (rsB (twoSlope α β) (slope α β) η B ξs s
        (thetaStarB (twoSlope α β) (slope α β) dloss η B ξs) r).1 (ξs b) = 0} = 0) ∧
    (∀ p, p ≤ T * B → CvP (fun n => Limits.weightLaw n (d + 1))
        (fun _ E => chiHatB (twoSlope α β) (slope α β) dloss η B ξs E p)
        (thetaStarB (twoSlope α β) (slope α β) dloss η B ξs p)) ∧
    (∀ (t : ℕ) (x : Fin d → ℝ), t ≤ T → CvP (fun n => Limits.weightLaw n (d + 1))
        (fun n E => out (twoSlope α β) (1 / n) (trajB (twoSlope α β) (slope α β) dloss η B ξs E t).1
          (trajB (twoSlope α β) (slope α β) dloss η B ξs E t).2 x)
        (∫ r, (rsB (twoSlope α β) (slope α β) η B ξs t (thetaStarB (twoSlope α β) (slope α β) dloss η B ξs) r).2
          * twoSlope α β (hu (rsB (twoSlope α β) (slope α β) η B ξs t
              (thetaStarB (twoSlope α β) (slope α β) dloss η B ξs) r).1 x) ∂(stdPi (d + 1)))) ∧
    (∀ (t : ℕ) (x : Fin d → ℝ), t ≤ T → CvP (fun n => Limits.weightLaw n (d + 1))
        (fun n E => Ops.meanSquare n (fun i => hid (trajB (twoSlope α β) (slope α β) dloss η B ξs E t).1 x i
          - hid (Ue E) x i))
        (∫ r, (hu (rsB (twoSlope α β) (slope α β) η B ξs t
            (thetaStarB (twoSlope α β) (slope α β) dloss η B ξs) r).1 x - hu (Fin.init r) x) ^ 2
          ∂(stdPi (d + 1)))) := by
  have hatom0 : ∀ s b, b < B → s < T → stdPi (d + 1) {r | hu (rsB (twoSlope α β) (slope α β) η B ξs s
      (thetaStarB (twoSlope α β) (slope α β) dloss η B ξs) r).1 (ξs b) = 0} = 0 :=
    fun s b hb hs => noAtom_sgd_below (hθ.mono hs.le) (hξ b hb)
  have key := batchSGD_limit_jump_le (Lφ := |α| + |β|) (M := |α| + |β|) (L' := 0) (twoSlope_lipschitz α β)
    (slope_measurable α β) (slope_bound α β) le_rfl
    (fun x y hx hy => by simp [slope, hx, hy]) (fun x y hx hy => by simp [slope, not_lt.2 hx.le, not_lt.2 hy.le])
    hℓ η ξs (T * B) (fun s b hb hs => hatom0 s b hb (by
      have : s + 1 ≤ T := Nat.le_of_mul_le_mul_right (by linarith) hB
      omega))
  refine ⟨hatom0, key.1, fun t x ht => key.2.1 t x (Nat.mul_le_mul_right B ht),
    fun t x ht => key.2.2 t x (Nat.mul_le_mul_right B ht)⟩

/-- A bounded loss derivative bounds the limit loss gradients. -/
theorem thetaStarA_bound {φ φ' : ℝ → ℝ} {dloss : ℕ → ℝ → ℝ} {M η ε β₁ β₂ : ℝ} {B : ℕ} {ξs : ℕ → Fin d → ℝ}
    (hM : ∀ b x, |dloss b x| ≤ M) (p : ℕ) : |thetaStarA φ φ' dloss η ε β₁ β₂ B ξs p| ≤ M := by
  have h := progStar_eq (fun p => dloss (p % B)) (fRowA φ φ' η ε β₁ β₂ B ξs)
    (fRowA_congr _ _ η ε β₁ β₂ B ξs) p
  exact (show thetaStarA _ _ dloss η ε β₁ β₂ B ξs p = _ from h) ▸ hM _ _

/-- **Adam, two-slope activation, T steps, no-atom hypothesis discharged.** Bounded loss derivative |ℓ'_b| ≤ M and a
    learning rate with the explicit Lipschitz recursion `lipSeq` at a_T < 1 (a_T = O(|η|)); conclusions for the loss
    gradients p ≤ T B and the output / feature change after t ≤ T steps. The bound is on the LIMIT loss gradients
    (`hθ`; it holds if |ℓ'_b| ≤ M everywhere, `thetaStarA_bound`). -/
theorem adamT_limit_twoSlope_le (α β η ε β₁ β₂ M : ℝ) (dloss : ℕ → ℝ → ℝ) (B : ℕ) (ξs : ℕ → Fin d → ℝ) (T : ℕ)
    (hB : 0 < B) (hℓ : ∀ b, Continuous (dloss b)) (hM0 : 0 ≤ M)
    (hθ : ∀ p < T * B, |thetaStarA (twoSlope α β) (slope α β) dloss η ε β₁ β₂ B ξs p| ≤ M)
    (hξ : ∀ b < B, ξs b ≠ 0)
    (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hε : 0 < ε)
    (hlip : (lipSeq (wBound α β M B ξs) η β₁ β₂ ε T).1 < 1) :
    (∀ s b, b < B → s < T → stdPi (d + 1) {r | hu (rsA (twoSlope α β) (slope α β) η ε β₁ β₂ B ξs s
        (thetaStarA (twoSlope α β) (slope α β) dloss η ε β₁ β₂ B ξs) r).u (ξs b) = 0} = 0) ∧
    (∀ p, p ≤ T * B → CvP (fun n => Limits.weightLaw n (d + 1))
        (fun _ E => chiHatA (twoSlope α β) (slope α β) dloss η ε β₁ β₂ B ξs E p)
        (thetaStarA (twoSlope α β) (slope α β) dloss η ε β₁ β₂ B ξs p)) ∧
    (∀ (t : ℕ) (x : Fin d → ℝ), t ≤ T → CvP (fun n => Limits.weightLaw n (d + 1))
        (fun n E => out (twoSlope α β) (1 / n) (trajA (twoSlope α β) (slope α β) dloss η ε β₁ β₂ B ξs E t).U
          (trajA (twoSlope α β) (slope α β) dloss η ε β₁ β₂ B ξs E t).v x)
        (∫ r, (rsA (twoSlope α β) (slope α β) η ε β₁ β₂ B ξs t
            (thetaStarA (twoSlope α β) (slope α β) dloss η ε β₁ β₂ B ξs) r).v
          * twoSlope α β (hu (rsA (twoSlope α β) (slope α β) η ε β₁ β₂ B ξs t
              (thetaStarA (twoSlope α β) (slope α β) dloss η ε β₁ β₂ B ξs) r).u x) ∂(stdPi (d + 1)))) ∧
    (∀ (t : ℕ) (x : Fin d → ℝ), t ≤ T → CvP (fun n => Limits.weightLaw n (d + 1))
        (fun n E => Ops.meanSquare n (fun i => hid (trajA (twoSlope α β) (slope α β) dloss η ε β₁ β₂ B ξs E t).U x i
          - hid (Ue E) x i))
        (∫ r, (hu (rsA (twoSlope α β) (slope α β) η ε β₁ β₂ B ξs t
            (thetaStarA (twoSlope α β) (slope α β) dloss η ε β₁ β₂ B ξs) r).u x - hu (Fin.init r) x) ^ 2
          ∂(stdPi (d + 1)))) := by
  have hR : 0 ≤ wBound α β M B ξs := by
    unfold wBound
    have : 0 ≤ max |α| |β| := (abs_nonneg α).trans (le_max_left _ _)
    have : 0 ≤ ∑ b ∈ Finset.range B, ∑ j, |ξs b j| :=
      Finset.sum_nonneg fun b _ => Finset.sum_nonneg fun j _ => abs_nonneg _
    positivity
  have hatom0 : ∀ s b, b < B → s < T → stdPi (d + 1) {r | hu (rsA (twoSlope α β) (slope α β) η ε β₁ β₂ B ξs s
      (thetaStarA (twoSlope α β) (slope α β) dloss η ε β₁ β₂ B ξs) r).u (ξs b) = 0} = 0 :=
    fun s b hb hs => noAtom_adam hβ₁ hβ₁' hβ₂ hβ₂' hε hM0 s (fun p hp => hθ p (lt_of_lt_of_le hp (Nat.mul_le_mul_right B hs.le)))
      ((lipSeq_a_mono hR hβ₁ hβ₁' hε hs.le).trans_lt hlip) (hξ b hb)
  have key := adamT_limit_jump_le (Lφ := |α| + |β|) (M := |α| + |β|) (L' := 0) (twoSlope_lipschitz α β)
    (slope_measurable α β) (slope_bound α β) le_rfl
    (fun x y hx hy => by simp [slope, hx, hy]) (fun x y hx hy => by simp [slope, not_lt.2 hx.le, not_lt.2 hy.le])
    hℓ hβ₁ hβ₁'.le hβ₂ hβ₂' hε ξs (T * B) (fun s b hb hs => hatom0 s b hb (by
      have : s + 1 ≤ T := Nat.le_of_mul_le_mul_right (by linarith) hB
      omega))
  refine ⟨hatom0, key.1, fun t x ht => key.2.1 t x (Nat.mul_le_mul_right B ht),
    fun t x ht => key.2.2 t x (Nat.mul_le_mul_right B ht)⟩

end TensorEngine.Programs.TrainNoAtom
