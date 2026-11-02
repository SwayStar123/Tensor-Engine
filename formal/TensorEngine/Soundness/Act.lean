/- What `Hyp` gives about the activation beyond its fields: φ vanishes at most once and, being Lipschitz, grows at
   most affinely. -/
import TensorEngine.Soundness.Statement

noncomputable section

namespace TensorEngine.Soundness

/-- A K-Lipschitz function grows at most affinely. -/
lemma abs_le_of_lipschitzWith {g : ℝ → ℝ} {K : NNReal} (hg : LipschitzWith K g) (x : ℝ) :
    |g x| ≤ |g 0| + K * |x| := by
  have := hg.dist_le_mul x 0
  rw [Real.dist_eq, Real.dist_eq, sub_zero] at this
  linarith [abs_sub_abs_le_abs_sub (g x) (g 0)]

/-- φ vanishes at most once (it is strictly increasing). -/
lemma Setup.phi_zero_null {k d : ℕ} (S : Setup k d) (hS : Hyp S) : MeasureTheory.volume {y | S.φ y = 0} = 0 :=
  Set.Subsingleton.measure_zero (fun _ ha _ hb => hS.mono.injective (ha.trans hb.symm)) _

end TensorEngine.Soundness
