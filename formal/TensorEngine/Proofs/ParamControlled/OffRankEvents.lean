-- owner: S-G5b
import TensorEngine.Proofs.ParamControlled.ExternalDefs

open MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate

variable {M l : ℕ} (e : ExtSpec M l)

/-- Rank failure up to k on the resampled Gaussian space. -/
def resampledRank (θ : Fin l → ℝ) (k n : ℕ) : Set (Fin n → Fin k → ℝ) :=
  {E | ∃ a : Fin k, usedLater e.mat e.K a ∧ e.limit.pivotStar a = 0 ∧
    thetaHatG e.mat e.tr e.σ (e.atParam θ).φ (e.atParam θ).ψ e.K k E a a 0 ≠ 0}

/-- Final readout from the resampled rows, including the terminal moment. -/
def resampledAverage (f : e.Test) (θ : Fin l → ℝ) (n : ℕ) (E : Fin n → Fin e.K → ℝ) : ℝ :=
  let p := e.atParam θ
  let rows := resGen e.mat e.tr (xM e.σ p.φ p.ψ) e.K E
  (∑ i, f ((fun b => momF p.ψ rows b), θ) (rows i)) / n

/-- One deviation-minus-rank event in row space, shared by both preimages. -/
def rowEvent (f : e.Test) (θ : Fin l → ℝ) (n : ℕ) (ε : ℝ) :
    Set (Fin n → Fin e.K → ℝ) :=
  {G | ε ≤ |(∑ i, f ((fun b => momF (e.atParam θ).ψ G b), θ) (G i)) / n - e.expect f|} \
  {G | ∃ a < e.K, usedLater e.mat e.K a ∧ e.limit.pivotStar a = 0 ∧
    cholRec (cls e.mat e.tr) (empGram (xM e.σ (e.atParam θ).φ (e.atParam θ).ψ) G) a a ≠ 0}

/-- The two representations of the single Borel row event as preimages. -/
lemma off_rank_preimages (he : ExtLocal e) (f : e.Test) (hf : e.LocalTest f)
    (θ : Fin l → ℝ) (n : ℕ) (ε : ℝ) :
    MeasurableSet (rowEvent e f θ n ε) ∧
    (e.atParam θ).rows e.K n ⁻¹' rowEvent e f θ n ε =
      ({W | ε ≤ |e.average f θ n W - e.expect f|} \ e.badRank θ e.K n) ∧
    resGen e.mat e.tr (xM e.σ (e.atParam θ).φ (e.atParam θ).ψ) e.K ⁻¹' rowEvent e f θ n ε =
      ({E | ε ≤ |resampledAverage e f θ n E - e.expect f|} \ resampledRank e θ e.K n) := by
  sorry

/-- Transport one Borel difference set, rather than estimating the two marginals separately. -/
lemma single_preimage_transport (he : ExtLocal e) (f : e.Test) (hf : e.LocalTest f)
    (θ : Fin l → ℝ) (n : ℕ) (ε : ℝ) :
    matsLaw M n ({W | ε ≤ |e.average f θ n W - e.expect f|} \ e.badRank θ e.K n) =
    Limits.weightLaw n e.K
      ({E | ε ≤ |resampledAverage e f θ n E - e.expect f|} \ resampledRank e θ e.K n) := by
  sorry

/-- Growth uniform locally in θ and polynomial in the entire (moment,row) vector. -/
def GlobalNear (δ : ℝ) : Prop :=
  (∀ a < e.K, ∃ (C : ℝ) (q : ℕ), 0 ≤ C ∧ ∀ m θ u, ‖θ - e.center‖ ≤ δ →
    |e.φ a (m, θ) u| ≤ C * (1 + ‖(m, u)‖)^q) ∧
  ∀ b ≤ e.K, ∃ (C : ℝ) (q : ℕ), 0 ≤ C ∧ ∀ m θ u, ‖θ - e.center‖ ≤ δ →
    |e.ψ b (m, θ) u| ≤ C * (1 + ‖(m, u)‖)^q

end TensorEngine.Programs.GenX.ParamControlled
