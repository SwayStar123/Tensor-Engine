/- The pseudo-Lipschitz algebra (`Blocks.PLx`) is closed under Gaussian conditioning and squares. -/
import TensorEngine.Proofs.Blocks.PLx

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks.PLx

open Limits

lemma condAvg {k : ℕ} {ψ : (Fin (k + 1) → ℝ) → ℝ} (hψ : PLx ψ) (v : NNReal) :
    PLx (Limits.condAvg ψ v) := by
  obtain ⟨L, p, h⟩ := hψ
  exact ⟨_, _, pseudoLipschitz_condAvg h v⟩

lemma sq {k : ℕ} {f : (Fin k → ℝ) → ℝ} (hf : PLx f) : PLx (fun u => f u ^ 2) := by
  obtain ⟨L, p, h⟩ := hf
  exact ⟨_, _, h.sq⟩

lemma continuous {k : ℕ} {f : (Fin k → ℝ) → ℝ} (hf : PLx f) : Continuous f := by
  obtain ⟨L, p, h⟩ := hf
  exact h.continuous

lemma norm_pow {k : ℕ} (q : ℕ) : PLx (fun u : Fin k → ℝ => (1 + ‖u‖) ^ (q + 1)) :=
  ⟨_, _, pseudoLipschitz_one_add_norm_pow q⟩

lemma last {k : ℕ} : PLx (fun y : Fin (k + 1) → ℝ => y (Fin.last k)) := by
  refine ⟨1, 0, fun u u' => ?_⟩
  simp only [pow_zero, mul_one, one_mul]
  exact norm_le_pi_norm (u - u') (Fin.last k)

end TensorEngine.Blocks.PLx
