/- Batch limits requiring no atoms only through the specified horizon. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.Training.AdamT

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.TrainNoAtom

open Training

variable {d : ℕ}

/-- **Batch SGD, relu-type φ', T steps (H = T B).** -/
theorem batchSGD_limit_jump_le {φ φ' : ℝ → ℝ} {dloss : ℕ → ℝ → ℝ} {Lφ M L' : ℝ}
    (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) (hφ'm : Measurable φ') (hM : ∀ x, |φ' x| ≤ M) (hL' : 0 ≤ L')
    (hpos : ∀ x y, 0 < x → 0 < y → |φ' x - φ' y| ≤ L' * |x - y|)
    (hneg : ∀ x y, x < 0 → y < 0 → |φ' x - φ' y| ≤ L' * |x - y|)
    (hℓ : ∀ b, Continuous (dloss b)) (η : ℝ) {B : ℕ} (ξs : ℕ → Fin d → ℝ) (H : ℕ)
    (hatom : ∀ s b, b < B → (s + 1) * B ≤ H →
      stdPi (d + 1) {r | hu (rsB φ φ' η B ξs s (thetaStarB φ φ' dloss η B ξs) r).1 (ξs b) = 0} = 0) :
    (∀ p, p ≤ H → CvP (fun n => Limits.weightLaw n (d + 1)) (fun _ E => chiHatB φ φ' dloss η B ξs E p)
        (thetaStarB φ φ' dloss η B ξs p)) ∧
    (∀ (t : ℕ) (x : Fin d → ℝ), t * B ≤ H → CvP (fun n => Limits.weightLaw n (d + 1))
        (fun n E => out φ (1 / n) (trajB φ φ' dloss η B ξs E t).1 (trajB φ φ' dloss η B ξs E t).2 x)
        (∫ r, (rsB φ φ' η B ξs t (thetaStarB φ φ' dloss η B ξs) r).2
          * φ (hu (rsB φ φ' η B ξs t (thetaStarB φ φ' dloss η B ξs) r).1 x) ∂(stdPi (d + 1)))) ∧
    (∀ (t : ℕ) (x : Fin d → ℝ), t * B ≤ H → CvP (fun n => Limits.weightLaw n (d + 1))
        (fun n E => Ops.meanSquare n (fun i => hid (trajB φ φ' dloss η B ξs E t).1 x i - hid (Ue E) x i))
        (∫ r, (hu (rsB φ φ' η B ξs t (thetaStarB φ φ' dloss η B ξs) r).1 x - hu (Fin.init r) x) ^ 2
          ∂(stdPi (d + 1)))) :=
  batchSGD_limit_of_rule_le hφ hℓ η ξs H
    (fun F => stdPi (d + 1) {r | F (thetaStarB φ φ' dloss η B ξs) r = 0} = 0)
    (fun _ _ hF h => hF.jump hφ'm hM hL' hpos hneg h) hatom

/-- **T μP Adam steps, relu-type φ', horizon H = T B.** -/
theorem adamT_limit_jump_le {φ φ' : ℝ → ℝ} {dloss : ℕ → ℝ → ℝ} {Lφ M L' : ℝ}
    (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) (hφ'm : Measurable φ') (hM : ∀ x, |φ' x| ≤ M) (hL' : 0 ≤ L')
    (hpos : ∀ x y, 0 < x → 0 < y → |φ' x - φ' y| ≤ L' * |x - y|)
    (hneg : ∀ x y, x < 0 → y < 0 → |φ' x - φ' y| ≤ L' * |x - y|)
    (hℓ : ∀ b, Continuous (dloss b)) {η ε β₁ β₂ : ℝ}
    (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ ≤ 1) (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) (hε : 0 < ε) {B : ℕ} (ξs : ℕ → Fin d → ℝ)
    (H : ℕ)
    (hatom : ∀ s b, b < B → (s + 1) * B ≤ H → stdPi (d + 1)
      {r | hu (rsA φ φ' η ε β₁ β₂ B ξs s (thetaStarA φ φ' dloss η ε β₁ β₂ B ξs) r).u (ξs b) = 0} = 0) :
    (∀ p, p ≤ H → CvP (fun n => Limits.weightLaw n (d + 1)) (fun _ E => chiHatA φ φ' dloss η ε β₁ β₂ B ξs E p)
        (thetaStarA φ φ' dloss η ε β₁ β₂ B ξs p)) ∧
    (∀ (t : ℕ) (x : Fin d → ℝ), t * B ≤ H → CvP (fun n => Limits.weightLaw n (d + 1))
        (fun n E => out φ (1 / n) (trajA φ φ' dloss η ε β₁ β₂ B ξs E t).U (trajA φ φ' dloss η ε β₁ β₂ B ξs E t).v x)
        (∫ r, (rsA φ φ' η ε β₁ β₂ B ξs t (thetaStarA φ φ' dloss η ε β₁ β₂ B ξs) r).v
          * φ (hu (rsA φ φ' η ε β₁ β₂ B ξs t (thetaStarA φ φ' dloss η ε β₁ β₂ B ξs) r).u x) ∂(stdPi (d + 1)))) ∧
    (∀ (t : ℕ) (x : Fin d → ℝ), t * B ≤ H → CvP (fun n => Limits.weightLaw n (d + 1))
        (fun n E => Ops.meanSquare n (fun i => hid (trajA φ φ' dloss η ε β₁ β₂ B ξs E t).U x i - hid (Ue E) x i))
        (∫ r, (hu (rsA φ φ' η ε β₁ β₂ B ξs t (thetaStarA φ φ' dloss η ε β₁ β₂ B ξs) r).u x
          - hu (Fin.init r) x) ^ 2 ∂(stdPi (d + 1)))) :=
  adamT_limit_of_rule_le hφ hℓ hβ₁ hβ₁' hβ₂ hβ₂' hε ξs H
    (fun F => stdPi (d + 1) {r | F (thetaStarA φ φ' dloss η ε β₁ β₂ B ξs) r = 0} = 0)
    (fun _ _ hF h => hF.jump hφ'm hM hL' hpos hneg h) hatom

end TensorEngine.Programs.TrainNoAtom
