import TensorEngine.Proofs.Programs.BPLikePlus.Yang
import TensorEngine.Proofs.Programs.Stein

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.VardimReal

variable {C : Type} [DecidableEq C] (S : Spec C) (ρ : C → ℝ) {T : ℕ} {L : ℝ} {p : ℕ}

local notation "ν" => S.feedbackHats ρ T
local notation "X" => S.feedbackInput ρ (T := T)

/-- The expected partial in TP3 [A:338] for an unwinding in the earlier hats. -/
def Spec.hatPartial (k : Fin T) (Φ : (Fin k → ℝ) → ℝ) (i : Fin k) : ℝ :=
  ∫ h, fderiv ℝ Φ (fun t => h (Fin.castLE k.isLt.le t)) (Pi.single i 1) ∂ν

/-- Stein's formula for a PL unwinding under the possibly singular CDC hat law. -/
theorem feedback_hat_stein (P : FeedbackPLProgram S T L p) (hρ : ∀ c, 0 < ρ c) (k : Fin T)
    (Φ : (Fin k → ℝ) → ℝ) (hd : Differentiable ℝ Φ) {LΦ : ℝ} {pΦ : ℕ}
    (hp : Limits.PseudoLipschitz Φ LΦ pΦ)
    (hu : ∀ᵐ h ∂ν, X k h = Φ (fun t => h (Fin.castLE k.isLt.le t))) (i : Fin k) :
    (∫ h, h (Fin.castLE k.isLt.le i) * X k h ∂ν) =
      ∑ j : Fin k, ((S.freeze (S.alpha ρ)).stage ρ T).cov i j * S.hatPartial ρ k Φ j := by
  sorry

/-- The derivative coefficients solve the reverse normal equations with the current orientation's variance. -/
theorem feedback_partial_normal (P : FeedbackPLProgram S T L p) (hρ : ∀ c, 0 < ρ c) (k : Fin T)
    (Φ : (Fin k → ℝ) → ℝ) (hd : Differentiable ℝ Φ) {LΦ : ℝ} {pΦ : ℕ}
    (hp : Limits.PseudoLipschitz Φ LΦ pΦ)
    (hu : ∀ᵐ h ∂ν, X k h = Φ (fun t => h (Fin.castLE k.isLt.le t))) (i : Fin k) (hi : S.reverse k i) :
    (∫ h, X (Fin.castLE k.isLt.le i) h *
      (∑ j : Fin k, if S.reverse k j then S.hatScale ρ k * S.hatPartial ρ k Φ j *
        X (Fin.castLE k.isLt.le j) h else 0) ∂ν) =
      (S.aspect ρ k)⁻¹ * ∫ h, h (Fin.castLE k.isLt.le i) * X k h ∂ν := by
  sorry

/-- P71 Theorem 1's frozen law satisfies TP3 defn:ZVarDim [A:338] for every differentiable PL unwinding. -/
theorem cdc_plus_zdot_derivative (P : FeedbackPLProgram S T L p) (hρ : ∀ c, 0 < ρ c) (k : Fin T)
    (Φ : (Fin k → ℝ) → ℝ) (hd : Differentiable ℝ Φ) {LΦ : ℝ} {pΦ : ℕ}
    (hp : Limits.PseudoLipschitz Φ LΦ pΦ)
    (hu : ∀ᵐ h ∂ν, X k h = Φ (fun t => h (Fin.castLE k.isLt.le t))) :
    S.feedbackDot ρ k =ᵐ[ν] fun h => ∑ j : Fin k, if S.reverse k j then
      S.hatScale ρ k * S.hatPartial ρ k Φ j * X (Fin.castLE k.isLt.le j) h else 0 :=
  (feedback_dot_unique S ρ P hρ k (fun j => S.hatScale ρ k * S.hatPartial ρ k Φ j) _
    (fun _ => rfl) (feedback_partial_normal S ρ P hρ k Φ hd hp hu)).symm

end TensorEngine.VardimReal
