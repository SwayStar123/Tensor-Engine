/- At a zero readout both hidden gradients vanish, so the executed first step leaves the hidden weights
   unchanged and its loss does not depend on the hidden learning rates. Uses the executed `GenX` maps;
   holds for arbitrary hidden weights, including Gaussian weights. -/
import TensorEngine.Proofs.Programs.General.X.MlpNet
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp

open Finset

noncomputable section

namespace TensorEngine.LearningRateTransfer.ZeroReadout

open Programs.GenX

variable {n : ℕ}

/-- The empirical second moment of the executed hidden features. -/
def featureMoment (act : ℝ → ℝ) (W : Fin n → Fin n → ℝ)
    (U : Fin n → Fin 2 → ℝ) (x : Fin 2 → ℝ) : ℝ :=
  (∑ i, act (netH2 act W U x i) ^ 2) / n

/-- A simultaneous SGD step with separate base learning rates for the three groups. -/
def stepOutput (act dact : ℝ → ℝ) (y ηU ηW ηV : ℝ)
    (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (x : Fin 2 → ℝ) : ℝ :=
  netOut act
    (netStepW act dact (fun f => f - y) ηW W U (fun _ => 0) x)
    (netStepU act dact (fun f => f - y) ηU W U (fun _ => 0) x)
    (netStepV act (fun f => f - y) ηV W U (fun _ => 0) x) x

/-- Both hidden gradients vanish at a zero readout, independently of the activation. -/
theorem hidden_steps_eq (act dact dl : ℝ → ℝ) (ηU ηW : ℝ)
    (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (x : Fin 2 → ℝ) :
    netStepU act dact dl ηU W U (fun _ => 0) x = U ∧
    netStepW act dact dl ηW W U (fun _ => 0) x = W := by
  constructor
  · funext i j
    simp [netStepU, netGradU, netDx1, netDelta2, Ops.linearT]
  · funext i j
    simp [netStepW, netGradW, netDelta2]

/-- Exact executed output: the first-step loss cannot detect either hidden learning rate. -/
theorem stepOutput_eq (act dact : ℝ → ℝ) (y ηU ηW ηV : ℝ)
    (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (x : Fin 2 → ℝ) :
    stepOutput act dact y ηU ηW ηV W U x = ηV * y * featureMoment act W U x := by
  by_cases hn : n = 0
  · subst n
    simp [stepOutput, netOut_apply, featureMoment]
  have hnR : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn
  obtain ⟨hU, hW⟩ := hidden_steps_eq act dact (fun f => f - y) ηU ηW W U x
  unfold stepOutput
  rw [hU, hW, netOut_apply]
  simp only [netStepV, netGradV, netOut_apply, zero_mul, Finset.sum_const_zero,
    zero_sub]
  unfold featureMoment
  have hterm : (∑ i : Fin n, -(ηV * n * (-y * (1 / (n : ℝ)) * act (netH2 act W U x i))) *
      act (netH2 act W U x i)) = ηV * y * ∑ i : Fin n, act (netH2 act W U x i) ^ 2 := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    field_simp
  rw [hterm]
  ring

/-- Squared loss after the executed simultaneous SGD step. -/
def loss (act dact : ℝ → ℝ) (y ηU ηW ηV : ℝ)
    (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (x : Fin 2 → ℝ) : ℝ :=
  (stepOutput act dact y ηU ηW ηV W U x - y) ^ 2 / 2

/-- The first-step loss does not depend on the two hidden-group learning rates. -/
theorem loss_hidden_rate_invariant (act dact : ℝ → ℝ)
    (y ηU ηW ηU' ηW' ηV : ℝ)
    (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (x : Fin 2 → ℝ) :
    loss act dact y ηU ηW ηV W U x = loss act dact y ηU' ηW' ηV W U x := by
  simp only [loss, stepOutput_eq]

/-- If the target and feature moment are nonzero, the executed loss has a unique positive global
    minimizer in the readout base LR, for any hidden-group base rates. -/
theorem unique_argmin (act dact : ℝ → ℝ) {y : ℝ} (hy : y ≠ 0)
    (ηU ηW : ℝ) (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (x : Fin 2 → ℝ)
    (hq : 0 < featureMoment act W U x) :
    0 < (featureMoment act W U x)⁻¹ ∧
    (∀ η, loss act dact y ηU ηW (featureMoment act W U x)⁻¹ W U x ≤
      loss act dact y ηU ηW η W U x) ∧
    (∀ η, loss act dact y ηU ηW η W U x ≤
      loss act dact y ηU ηW (featureMoment act W U x)⁻¹ W U x ↔
      η = (featureMoment act W U x)⁻¹) := by
  have hq0 := ne_of_gt hq
  have hz : loss act dact y ηU ηW (featureMoment act W U x)⁻¹ W U x = 0 := by
    rw [loss, stepOutput_eq]
    have he : (featureMoment act W U x)⁻¹ * y * featureMoment act W U x = y := by
      field_simp
    rw [he]
    norm_num
  refine ⟨inv_pos.mpr hq, ?_, ?_⟩
  · intro η
    rw [hz]
    exact div_nonneg (sq_nonneg _) (by norm_num)
  · intro η
    rw [hz, loss, stepOutput_eq]
    constructor
    · intro h
      have hsq : (η * y * featureMoment act W U x - y) ^ 2 = 0 := by
        nlinarith [sq_nonneg (η * y * featureMoment act W U x - y)]
      have he := sq_eq_zero_iff.mp hsq
      rw [← one_div]
      apply (eq_div_iff hq0).mpr
      apply mul_right_cancel₀ hy
      nlinarith [he]
    · intro h
      subst η
      have he : (featureMoment act W U x)⁻¹ * y * featureMoment act W U x = y := by
        field_simp
      rw [he]
      norm_num

end TensorEngine.LearningRateTransfer.ZeroReadout

#print axioms TensorEngine.LearningRateTransfer.ZeroReadout.stepOutput_eq
#print axioms TensorEngine.LearningRateTransfer.ZeroReadout.loss_hidden_rate_invariant
#print axioms TensorEngine.LearningRateTransfer.ZeroReadout.unique_argmin
