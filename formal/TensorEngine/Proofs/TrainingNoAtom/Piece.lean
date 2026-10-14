/- A batch SGD step with a two-slope activation is a piecewise linear map with finitely many pieces, each of the
   form I − η K_w (area TrainingNoAtom). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainingNoAtom.State

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.TrainNoAtom

open Training

variable {d : ℕ}

/-- The vector w_S = (1/(B √d)) Σ_b ϑ_b c_b ξ_b with c_b = α on the active set S and β off it. -/
def wS (α β : ℝ) (B : ℕ) (ξs : ℕ → Fin d → ℝ) (ϑ : ℕ → ℝ) (S : Finset ℕ) : Fin d → ℝ :=
  fun j => (∑ b ∈ Finset.range B, ϑ b * (if b ∈ S then α else β) * (ξs b j * (1 / Real.sqrt d))) / B

/-- The activation pattern of a state: the batch inputs with positive pre-activation. -/
def pattern (B : ℕ) (ξs : ℕ → Fin d → ℝ) (z : Fin (d + 1) → ℝ) : Finset ℕ :=
  (Finset.range B).filter fun b => 0 < hu (Fin.init z) (ξs b)

lemma slope_pattern (α β : ℝ) (B : ℕ) (ξs : ℕ → Fin d → ℝ) (z : Fin (d + 1) → ℝ) {b : ℕ}
    (hb : b ∈ Finset.range B) :
    slope α β (hu (Fin.init z) (ξs b)) = if b ∈ pattern B ξs z then α else β := by
  simp [slope, pattern, hb]

/-- **One step is linear on each activation pattern**: z ↦ (I − η K_(w_S)) z with S = the pattern of z. -/
theorem sgStep_eq_Lw (α β η : ℝ) (B : ℕ) (ξs : ℕ → Fin d → ℝ) (ϑ : ℕ → ℝ) (z : Fin (d + 1) → ℝ) :
    sgStep (twoSlope α β) (slope α β) η B ξs ϑ z = Lw η (wS α β B ξs ϑ (pattern B ξs z)) z := by
  funext i
  refine Fin.lastCases ?_ (fun j => ?_) i
  · simp only [sgStep, Lw, pack, LinearMap.coe_mk, AddHom.coe_mk, Fin.snoc_last]
    congr 2
    simp only [wS]
    have h1 : ∀ b ∈ Finset.range B, ϑ b * twoSlope α β (hu (Fin.init z) (ξs b))
        = ϑ b * (if b ∈ pattern B ξs z then α else β) * (hu (Fin.init z) (ξs b)) := fun b hb => by
      simp only [twoSlope, slope_pattern α β B ξs z hb]
      ring
    rw [Finset.sum_congr rfl h1]
    simp only [hu, Finset.sum_div, Finset.sum_mul, Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun b _ => Finset.sum_congr rfl fun j _ => by ring
  · simp only [sgStep, Lw, pack, LinearMap.coe_mk, AddHom.coe_mk, Fin.snoc_castSucc]
    congr 2
    simp only [wS]
    have h1 : ∀ b ∈ Finset.range B, ϑ b * (vrow z * slope α β (hu (Fin.init z) (ξs b)))
        * (ξs b j * (1 / Real.sqrt d))
        = vrow z * (ϑ b * (if b ∈ pattern B ξs z then α else β) * (ξs b j * (1 / Real.sqrt d))) := fun b hb => by
      rw [slope_pattern α β B ξs z hb]
      ring
    rw [Finset.sum_congr rfl h1, ← Finset.mul_sum]
    ring

end TensorEngine.Programs.TrainNoAtom
