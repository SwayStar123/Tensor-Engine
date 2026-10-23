/- Non-vacuity witness with a NONZERO training history, part 3 (Adam): every hypothesis of
   `mlp2_relu_adam_trained_natural` holds for the Gaussian witness network trained by t ≥ 1 Adam steps on the frozen
   backprop gradient of ℓ(f) = Σ_i z3_i (WitnessHist1), with the engine's learning-rate scales
   η = c (W_in), c / N (W_h1, W_out) and ANY Adam hyperparameters satisfying the executed update's side conditions
   (0 ≤ β₁, β₁² < β₂ < 1, ε ≥ 0), any c. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.TrainedRules.WitnessHist1
import TensorEngine.Proofs.TrainedRules.WitnessNet6

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option linter.unusedVariables false
set_option maxHeartbeats 8000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained.Witness

open Exp TensorEngine.Rules

/-- (c N^q)² is at most a constant times N^(2 val e) when val e = q (the learning rate has the scale of e). -/
theorem upper_lr (c q : ℝ) (e : Exp) (hq : val A r e = q) : Upper A r (fun N => |c * N ^ q| ^ 2) e := by
  obtain ⟨C, hC⟩ := sdq_upper q e hq
  refine ⟨c ^ 2 * C, fun N hN => ?_⟩
  have h := hC N hN
  calc |c * N ^ q| ^ 2 = c ^ 2 * (N ^ q) ^ 2 := by rw [sq_abs, mul_pow]
    _ ≤ c ^ 2 * (C * N ^ (2 * val A r e)) := mul_le_mul_of_nonneg_left h (sq_nonneg c)
    _ = c ^ 2 * C * N ^ (2 * val A r e) := by ring

theorem upper_lr_const (c : ℝ) : Upper A r (fun _ => |c| ^ 2) Exp.one :=
  ⟨c ^ 2, fun N hN => by simp [val_one]⟩

/-- The witness network after t Adam steps with the engine's learning-rate scales (W_in: c, W_h1 and W_out: c/N). -/
noncomputable def histAdamE (b1 b2 ε : ℝ) (t : ℕ) (c : ℝ) : Mlp2Net Om d0 n1 n2 n3 :=
  histAdam b1 b2 ε t (fun _ => c) (fun N => c * N ^ (-1 : ℝ)) (fun N => c * N ^ (-1 : ℝ))

theorem histAdamE_isGauss (b1 b2 ε : ℝ) (t : ℕ) (c : ℝ) : Mlp2IsGauss (histAdamE b1 b2 ε t c) Z1 Z2 Z3 :=
  ⟨fun _ _ _ _ => rfl, fun _ _ _ _ => rfl, fun _ _ _ _ => rfl⟩

section Hyp

variable {b1 b2 ε : ℝ} (hb1 : 0 ≤ b1) (hb : b1 ^ 2 < b2) (hb2 : b2 < 1) (hε : 0 ≤ ε) {t : ℕ} (ht : 1 ≤ t) (c : ℝ)

include hb1 hb hb2 hε ht

/-- Each of the three layers' steps is Adam's, with the engine's scales. -/
theorem histAdamE_adam : Mlp2Adam (histAdamE b1 b2 ε t c) A r := by
  refine ⟨?_, ?_, ?_⟩
  · exact History.adamStep_adamLayer lay1 hb1 hb hb2 hε (fun N ω i j _ => grad1 N ω i j)
      (fun N i j s => measurable_grad1 N i j) t ht (fun _ N => c) (fun N => |c|) (fun _ _ _ N => le_rfl)
      (upper_lr_const c) (upper_lr_const c)
  · exact History.adamStep_adamLayer lay2 hb1 hb hb2 hε (fun N ω i j _ => grad2 N ω i j)
      (fun N i j s => measurable_grad2 N i j) t ht (fun _ N => c * N ^ (-1 : ℝ))
      (fun N => |c * N ^ (-1 : ℝ)|) (fun _ _ _ N => le_rfl)
      (upper_lr c (-1) _ (by rw [val_width]; norm_num)) (upper_lr c (-1) _ (by rw [val_width]; norm_num))
  · exact History.adamStep_adamLayer lay3 hb1 hb hb2 hε (fun N ω i j _ => grad3 N ω i j)
      (fun N i j s => measurable_grad3 N i j) t ht (fun _ N => c * N ^ (-1 : ℝ))
      (fun N => |c * N ^ (-1 : ℝ)|) (fun _ _ _ N => le_rfl)
      (upper_lr c (-1) _ (by rw [val_width]; norm_num)) (upper_lr c (-1) _ (by rw [val_width]; norm_num))

end Hyp

end TensorEngine.Rules.Trained.Witness
