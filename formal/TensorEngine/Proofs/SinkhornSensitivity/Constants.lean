import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Positivity
/-! The first block is the executed Sinkhorn's contraction constants (R, τ, D, h, δ, q); the rest serve the
    differentiated-sweep bounds. -/

namespace TensorEngine.SinkhornSensitivity

/-- `R = exp (2H)`, the within-row ratio bound of the softmax-plus-eps input. -/
noncomputable def sinkR (H : ℝ) : ℝ := Real.exp (2 * H)

/-- `τ = (R - 1) / (R + 1)`, the total-variation bound between conditional rows. -/
noncomputable def sinkTau (H : ℝ) : ℝ := (sinkR H - 1) / (sinkR H + 1)

/-- `D`, the width of the invariant order interval. -/
noncomputable def sinkD (ε H : ℝ) : ℝ :=
  Real.log (sinkR H) + max (-Real.log (1 - ε)) (Real.log (1 + ε * sinkR H))

/-- `h = (1 - ε) exp (-D)`, the marginal floor on the interval. -/
noncomputable def sinkFloor (ε H : ℝ) : ℝ := (1 - ε) * Real.exp (-sinkD ε H)

/-- `δ = (h / (h + ε))² (1 - τ)`, the contraction gap. -/
noncomputable def sinkGap (ε H : ℝ) : ℝ :=
  (sinkFloor ε H / (sinkFloor ε H + ε)) ^ 2 * (1 - sinkTau H)

/-- `q = 1 - δ`, the per-round contraction factor. -/
noncomputable def sinkQ (ε H : ℝ) : ℝ := 1 - sinkGap ε H



/-- Pairwise span used in the variance estimates for a differentiated sweep. -/
noncomputable def sinkSecondSpan (ε H : ℝ) : ℝ := 4 + 8 / sinkGap ε H

/-- Radius of either direct Hessian forcing block in a differentiated sweep. -/
noncomputable def sinkSecondForce (ε H : ℝ) : ℝ :=
  2 + sinkSecondSpan ε H ^ 2 / 4

/-- A uniform candidate radius for the oscillation of second potential derivatives. -/
noncomputable def sinkV (ε H : ℝ) : ℝ :=
  4 * sinkSecondForce ε H / sinkGap ε H

/-- The second-derivative constants are nonnegative whenever the contraction gap is positive. -/
theorem sinkV_nonneg (ε H : ℝ) (hgap : 0 < sinkGap ε H) :
    0 ≤ sinkSecondForce ε H ∧ 0 ≤ sinkV ε H := by
  have hspan : 0 ≤ sinkSecondSpan ε H := by
    rw [sinkSecondSpan]
    positivity
  have hforce : 0 ≤ sinkSecondForce ε H := by
    rw [sinkSecondForce]
    positivity
  exact ⟨hforce, div_nonneg (mul_nonneg (by norm_num) hforce) hgap.le⟩

/-- The second-derivative constant used in the column sensitivity estimate. -/
noncomputable def sinkM (ε H : ℝ) : ℝ :=
  sinkV ε (H + 1) + 2 * sinkSecondForce ε (H + 1)

/-- The prefactor in the column sensitivity estimate. -/
noncomputable def sinkC1 (ε H : ℝ) : ℝ :=
  max (2 * sinkR H) ((2 * sinkD ε (H + 1) + sinkM ε H / 2) /
    ((sinkFloor ε H + ε) * (1 - sinkGap ε (H + 1) / 2)))

/-- Uniform upper bound for the second-derivative span. -/
noncomputable def sinkSpanBar (H : ℝ) : ℝ :=
  4 + 8 / (2 / (sinkR (H + 1) + 1) ^ 5)

/-- Uniform upper bound for the second-derivative forcing. -/
noncomputable def sinkForceBar (H : ℝ) : ℝ := 2 + sinkSpanBar H ^ 2 / 4

/-- Uniform upper bound for the second-potential oscillation. -/
noncomputable def sinkVBar (H : ℝ) : ℝ :=
  4 * sinkForceBar H / (2 / (sinkR (H + 1) + 1) ^ 5)

/-- Epsilon-independent prefactor for column sensitivity. -/
noncomputable def sinkC1Bar (H : ℝ) : ℝ :=
  max (2 * sinkR H)
    ((2 * Real.log (sinkR (H + 1) * (sinkR (H + 1) + 2)) +
      (sinkVBar H + 2 * sinkForceBar H) / 2) *
      (4 * sinkR H * (sinkR H + 2)))

end TensorEngine.SinkhornSensitivity
