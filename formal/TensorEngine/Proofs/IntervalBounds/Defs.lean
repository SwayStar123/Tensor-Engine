/- A max-plus rule with real slopes and its box supremum, the interval recurrence's reading (P448 T3 §3.1). -/
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Data.Finset.Lattice.Fold

namespace TensorEngine.IntervalBounds

variable {ι κ : Type*} [Fintype ι]

/-- The max-plus rule max_{j ∈ J} (c_j + Σ_i a_ji x_i). -/
noncomputable def maxPlus (J : Finset κ) (hJ : J.Nonempty) (c : κ → ℝ) (a : κ → ι → ℝ) (x : ι → ℝ) : ℝ :=
  J.sup' hJ fun j => c j + ∑ i, a j i * x i

/-- Its box supremum φ^box(u, l) = max_j (c_j + Σ_i (a_ji⁺ u_i − a_ji⁻ l_i)): each positive slope reads the upper
    exponent u, each negative one the lower exponent l. -/
noncomputable def box (J : Finset κ) (hJ : J.Nonempty) (c : κ → ℝ) (a : κ → ι → ℝ) (u l : ι → ℝ) : ℝ :=
  J.sup' hJ fun j => c j + ∑ i, (max (a j i) 0 * u i + min (a j i) 0 * l i)

end TensorEngine.IntervalBounds
