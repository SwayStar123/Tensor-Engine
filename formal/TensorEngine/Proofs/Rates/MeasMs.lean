import TensorEngine.Proofs.Limits.MLP
import TensorEngine.Proofs.Limits.ProgramLaw
import TensorEngine.Proofs.Rates.UsedOnceOrtho

/-! Measurability of the executed root and mean squares the width lemmas (`mse_to_width`, `rms_window`) are applied
to: `Limits.pre` (the MLP chain) and `Limits.gvars` (the used-once program). -/

open MeasureTheory

noncomputable section

namespace TensorEngine.Rates

open Limits

/-- The executed pre-activation of layer l + 1 is measurable in the weights. -/
theorem measurable_pre (d0 n : ℕ) (σ : ℝ) {φ : ℝ → ℝ} (hφ : Measurable φ) (x : Fin d0 → ℝ) (l : ℕ) :
    Measurable (pre d0 n σ φ x l) := by
  rw [measurable_pi_iff]
  intro i
  simp only [pre, Ops.linear_apply]
  exact Measurable.mul_const (Finset.measurable_sum _ fun j _ =>
    ((measurable_pi_apply j).comp ((measurable_pi_apply i).comp measurable_snd)).mul
      ((measurable_pi_apply j).comp ((measurable_post d0 n σ hφ x l).comp measurable_fst))) _

/-- The mean square of the executed pre-activation is measurable (so is its root). -/
theorem measurable_ms_pre (d0 n : ℕ) (σ : ℝ) {φ : ℝ → ℝ} (hφ : Measurable φ) (x : Fin d0 → ℝ) (l : ℕ) :
    Measurable fun ω => Ops.meanSquare n (pre d0 n σ φ x l ω) :=
  measurable_meanSquare.comp (measurable_pre d0 n σ hφ x l)

variable (σ : ℕ → ℝ) {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} (hφ : ∀ k, Continuous (φ k)) (n k : ℕ)

include hφ in
/-- The RMS of every fixed linear readout of the G-vars is measurable. -/
theorem measurable_rms_gvars (a : Fin k → ℝ) :
    Measurable fun ω : PSpace n k => Real.sqrt (Ops.meanSquare n fun i => ∑ j, a j * gvars σ φ n k ω i j) := by
  refine (measurable_meanSquare.comp (measurable_pi_iff.2 fun i => ?_)).sqrt
  exact Finset.measurable_sum _ fun j _ => measurable_const.mul
    ((measurable_pi_apply j).comp ((measurable_pi_apply i).comp (measurable_gvars σ hφ n k)))

include hφ in
/-- The RMS of instruction k's input vector is measurable. -/
theorem measurable_rms_input :
    Measurable fun ω : PSpace n k => Real.sqrt (Ops.meanSquare n fun i => φ k (gvars σ φ n k ω i)) := by
  refine (measurable_meanSquare.comp (measurable_pi_iff.2 fun i => ?_)).sqrt
  exact (hφ k).measurable.comp ((measurable_pi_apply i).comp (measurable_gvars σ hφ n k))

end TensorEngine.Rates
