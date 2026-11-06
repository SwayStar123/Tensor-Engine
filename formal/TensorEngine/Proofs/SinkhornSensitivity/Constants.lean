/- p19's constants (1) for logit bound `H` and regulariser `ε`; none depends on the matrix size. -/
import Mathlib.Analysis.SpecialFunctions.Log.Basic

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

end TensorEngine.SinkhornSensitivity
