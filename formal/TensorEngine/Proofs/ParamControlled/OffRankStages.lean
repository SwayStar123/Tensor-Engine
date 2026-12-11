-- owner: S-G5b
import TensorEngine.Proofs.ParamControlled.OffRankEvents

open MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate

variable {M l : ℕ} (e : ExtSpec M l)

/-- Uniform off-rank control of the deviation of an arbitrary resampled statistic. -/
def UniformOff (k : ℕ) (X : (Fin l → ℝ) → ∀ n, (Fin n → Fin k → ℝ) → ℝ) (c : ℝ) : Prop :=
  ∀ ε > 0, ∃ δ > 0, ∃ C : ℝ≥0∞, C ≠ ∞ ∧ ∀ θ, ‖θ - e.center‖ < δ → ∀ n ≥ 1,
    Limits.weightLaw n k ({E | ε ≤ |X θ n E - c|} \ resampledRank e θ k n) ≤ C / (n : ℝ≥0∞)^2

/-- Uniform deviation of the resampled parameter array at a fixed prefix. -/
def UniformStageOff (k : ℕ) : Prop :=
  UniformOff e k
    (fun θ n E => ‖thetaHatG e.mat e.tr e.σ (e.atParam θ).φ (e.atParam θ).ψ e.K k E - e.limit.star k‖) 0

/-- The parameters at the empty prefix are deterministic and identical. -/
lemma uniformStageOff_zero : UniformStageOff e 0 := by
  sorry

/-- Control one slot of the added row by the regular LLN and stabilized pivots. -/
lemma uniformStageOff_newRow (he : ExtLocal e) {r : ℝ} (hr : 0 < r) (hg : GlobalNear e r)
    {k : ℕ} (hk : k < e.K) (hh : UniformStageOff e k) (t : Fin (k+1)) (q : Fin 5) :
    UniformOff e (k+1)
      (fun θ _ E => newRowHat e.mat e.tr e.σ (e.atParam θ).φ (e.atParam θ).ψ e.K k
        (thetaHatG e.mat e.tr e.σ (e.atParam θ).φ (e.atParam θ).ψ e.K k (initCol E)) E t q)
      (newRowStar e.mat e.tr e.σ e.limit.φ e.limit.ψ e.K k (e.limit.star k) t q) := by
  sorry

/-- Lift the old parameter block by column deletion and combine it with the new row by finite union. -/
lemma uniformStageOff_grow {k : ℕ} (hh : UniformStageOff e k)
    (hrow : ∀ t q, UniformOff e (k+1)
      (fun θ _ E => newRowHat e.mat e.tr e.σ (e.atParam θ).φ (e.atParam θ).ψ e.K k
        (thetaHatG e.mat e.tr e.σ (e.atParam θ).φ (e.atParam θ).ψ e.K k (initCol E)) E t q)
      (newRowStar e.mat e.tr e.σ e.limit.φ e.limit.ψ e.K k (e.limit.star k) t q)) :
    UniformStageOff e (k+1) := by
  sorry

lemma uniform_stage_off_rank (he : ExtLocal e) {r : ℝ} (hr : 0 < r) (hg : GlobalNear e r)
    (k : ℕ) (hk : k ≤ e.K) : UniformStageOff e k := by
  induction k with
  | zero => exact uniformStageOff_zero e
  | succ k ih =>
    have hp := ih (Nat.le_of_succ_le hk)
    exact uniformStageOff_grow e hp (uniformStageOff_newRow e he hr hg hk hp)

/-- The final readout adds the terminal moment by the regular LLN. -/
lemma uniform_readout_of_stage (he : ExtLocal e) {r : ℝ} (hr : 0 < r) (hg : GlobalNear e r)
    (hs : UniformStageOff e e.K) (f : e.Test) (hf : e.LocalTest f) :
    UniformOff e e.K (fun θ n E => resampledAverage e f θ n E) (e.expect f) := by
  sorry

end TensorEngine.Programs.GenX.ParamControlled
