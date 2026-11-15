/- Yang's Ẑ / Ż split of the NETSOR⊤+ limit row (TP4 Def 7.3): definitions the claim `netsor_zdot_identification`
   is stated about. Stage K, Gaussian row ξ ~ N(0, I_K), limit parameters `thetaStarG K K`. -/
import TensorEngine.Proofs.Programs.General.X.MDefs

noncomputable section

namespace TensorEngine.Programs.GenX

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)
  (ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

variable {φ} in
/-- The limit input x̃^a(Z) of instruction a in the stage-K limit row (moments θ̊ = E ψ from the limit parameters). -/
abbrev xStar (K a : ℕ) (ξ : Fin K → ℝ) : ℝ :=
  inpM σ φ (thetaStarG mat tr σ φ ψ K K) K a (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ)

/-- Ẑ_j = Σ_(s in j's class) L_js ξ_s, L = `cholK K K`: the Gaussian part of the G-var of instruction j. -/
def zHat (K j : ℕ) (ξ : Fin K → ℝ) : ℝ :=
  ∑ s : Fin K, (if cls mat tr s = cls mat tr j then cholK mat tr σ φ ψ K K j s else 0) * ξ s

end TensorEngine.Programs.GenX
