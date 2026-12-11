-- owner: S-G5b
import TensorEngine.Proofs.ParamControlled.OffRankStages
import TensorEngine.Proofs.ParamControlled.Clamp

open MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate

variable {M l : ℕ} (e : ExtSpec M l)

/-- A local program with its moment arguments clamped at their original starred values. -/
def ExtSpec.clampedMoments (r : ℝ) : ExtSpec M l :=
  { e with
    φ := fun a x u => e.φ a (clampBox (fun b => e.limit.mstar b) r x.1, x.2) u
    ψ := fun a x u => e.ψ a (clampBox (fun b => e.limit.mstar b) r x.1, x.2) u }

/-- Choose common local radii and make the executed maps globally bounded in the moment variable. -/
lemma ext_global_near_of_clamp (he : ExtLocal e) :
    ∃ r > 0, ExtLocal (e.clampedMoments r) ∧ GlobalNear (e.clampedMoments r) r := by
  sorry

/-- Compare local and clamped readouts: the first moment escape controls their difference off rank failure. -/
lemma transfer_off_rank_clamp (he : ExtLocal e) {r : ℝ} (hr : 0 < r)
    (hs : ∀ k ≤ e.K, UniformStageOff (e.clampedMoments r) k)
    (hread : ∀ g : (e.clampedMoments r).Test, (e.clampedMoments r).LocalTest g →
      UniformOff (e.clampedMoments r) e.K
        (fun θ n E => resampledAverage (e.clampedMoments r) g θ n E) ((e.clampedMoments r).expect g))
    (f : e.Test) (hf : e.LocalTest f) :
    UniformOff e e.K (fun θ n E => resampledAverage e f θ n E) (e.expect f) := by
  sorry

lemma resampled_off_rank (he : ExtLocal e) (f : e.Test) (hf : e.LocalTest f) :
    UniformOff e e.K (fun θ n E => resampledAverage e f θ n E) (e.expect f) := by
  obtain ⟨r, hr, he', hg⟩ := ext_global_near_of_clamp e he
  have hs := uniform_stage_off_rank (e.clampedMoments r) he' hr hg
  exact transfer_off_rank_clamp e he hr hs
    (uniform_readout_of_stage (e.clampedMoments r) he' hr hg (hs e.K le_rfl)) f hf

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
