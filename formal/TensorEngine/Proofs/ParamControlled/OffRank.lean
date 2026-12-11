import TensorEngine.Proofs.ParamControlled.Clamp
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

/-- Shared stage-calculus interface with an exceptional event and a uniform external parameter. -/
lemma uniform_stage_off_rank (he : ExtLocal e) {r : ℝ} (hr : 0 < r) (hg : GlobalNear e r)
    (k : ℕ) (hk : k ≤ e.K) (ε : ℝ) (hε : 0 < ε) :
    ∃ δ > 0, ∃ C : ℝ≥0∞, C ≠ ∞ ∧ ∀ θ, ‖θ - e.center‖ < δ → ∀ n ≥ 1,
      Limits.weightLaw n k
        ({E | ε ≤ ‖thetaHatG e.mat e.tr e.σ (e.atParam θ).φ (e.atParam θ).ψ e.K k E - e.limit.star k‖} \
          resampledRank e θ k n) ≤ C / (n : ℝ≥0∞)^2 := by
  sorry

/-- Global resampled readout with an arbitrary locally regular test clamped in its parameter argument. -/
lemma resampled_off_rank (he : ExtLocal e) (f : e.Test) (hf : e.LocalTest f)
    (ε : ℝ) (hε : 0 < ε) :
    ∃ δ > 0, ∃ C : ℝ≥0∞, C ≠ ∞ ∧ ∀ θ, ‖θ - e.center‖ < δ → ∀ n ≥ 1,
      Limits.weightLaw n e.K
        ({E | ε ≤ |resampledAverage e f θ n E - e.expect f|} \ resampledRank e θ e.K n)
        ≤ C / (n : ℝ≥0∞)^2 := by
  sorry

/-- P447b Thm 2.3, uniform deterministic version (l = 0 gives the parameter-free version). -/
theorem uniform_off_rank (he : ExtLocal e) (f : e.Test) (hf : e.LocalTest f) (ε : ℝ) (hε : 0 < ε) :
    ∃ δ > 0, ∃ C : ℝ≥0∞, C ≠ ∞ ∧ ∀ θ, ‖θ - e.center‖ < δ → ∀ n ≥ 1,
      matsLaw M n ({W | ε ≤ |e.average f θ n W - e.expect f|} \ e.badRank θ e.K n)
        ≤ C / (n : ℝ≥0∞)^2 := by
  obtain ⟨δ, hδ, C, hC, hb⟩ := resampled_off_rank e he f hf ε hε
  exact ⟨δ, hδ, C, hC, fun θ hθ n hn =>
    (single_preimage_transport e he f hf θ n ε).le.trans (hb θ hθ n hn)⟩

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
  (W : Coupling M Ω P) (Θ : ℕ → Ω → Fin l → ℝ)

/-- Integrate the bound at fixed θ using the product law at each width. -/
lemma integrate_off_rank (he : ExtLocal e) (hΘ : ∀ n, Measurable (Θ n))
    (hInd : ∀ n, IndepFun (Θ n) (W.weights n) P)
    (f : e.Test) (hf : e.LocalTest f) (ε δ : ℝ) (C : ℝ≥0∞)
    (hb : ∀ θ, ‖θ - e.center‖ < δ → ∀ n ≥ 1,
      matsLaw M n ({W | ε ≤ |e.average f θ n W - e.expect f|} \ e.badRank θ e.K n)
        ≤ C / (n : ℝ≥0∞)^2) :
    ∀ n ≥ 1, P ({ω | ε ≤ |e.average f (Θ n ω) n (W.weights n ω) - e.expect f|} \
      ({ω | W.weights n ω ∈ e.badRank (Θ n ω) e.K n} ∪ {ω | δ ≤ ‖Θ n ω - e.center‖}))
      ≤ C / (n : ℝ≥0∞)^2 := by
  sorry

/-- P447b Thm 2.3, random independent parameter version; no independence across widths. -/
theorem independent_off_rank (he : ExtLocal e) (hΘ : ∀ n, Measurable (Θ n))
    (hInd : ∀ n, IndepFun (Θ n) (W.weights n) P)
    (f : e.Test) (hf : e.LocalTest f) (ε : ℝ) (hε : 0 < ε) :
    ∃ δ > 0, ∃ C : ℝ≥0∞, C ≠ ∞ ∧ ∀ n ≥ 1,
      P ({ω | ε ≤ |e.average f (Θ n ω) n (W.weights n ω) - e.expect f|} \
        ({ω | W.weights n ω ∈ e.badRank (Θ n ω) e.K n} ∪ {ω | δ ≤ ‖Θ n ω - e.center‖}))
        ≤ C / (n : ℝ≥0∞)^2 := by
  obtain ⟨δ, hδ, C, hC, hb⟩ := uniform_off_rank e he f hf ε hε
  exact ⟨δ, hδ, C, hC, integrate_off_rank e W Θ he hΘ hInd f hf ε δ C hb⟩

#print axioms uniform_off_rank
#print axioms independent_off_rank

end TensorEngine.Programs.GenX.ParamControlled
