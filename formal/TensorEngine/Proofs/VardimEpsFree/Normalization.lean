import TensorEngine.Proofs.VardimEpsFree.Projection
import TensorEngine.Proofs.VardimReal.Plus

noncomputable section

namespace TensorEngine.VardimReal

variable {k : ℕ} {α : ℕ → ℝ} {r b : ℝ}

/-- P71 Cor 14 (6.5), TP III [A:366-379], admits an ε-free RMS read at any positive lower bound. -/
theorem rmsNorm_on_momentBox (j s : Fin k) (hr : 0 < r) (hb : 0 < b) (hs : b ≤ α s - r) :
    JointPLOnMomentBox (fun μ u => u j / Real.sqrt (μ s)) α r
      (1 / Real.sqrt b + 1 / (2 * b * Real.sqrt b)) 1 := by
  sorry

/-- P71 Cor 14 (6.6), TP III [A:366-379], admits a causal mean and positive centered variance. -/
theorem layerNorm_on_momentBox (j a s : Fin k) (hr : 0 < r) (hb : 0 < b) (hs : b ≤ α s - r) :
    JointPLOnMomentBox (fun μ u => (u j - μ a) / Real.sqrt (μ s)) α r
      (2 / Real.sqrt b + (1 + (|α a| + r)) / (2 * b * Real.sqrt b)) 1 := by
  sorry

end TensorEngine.VardimReal
