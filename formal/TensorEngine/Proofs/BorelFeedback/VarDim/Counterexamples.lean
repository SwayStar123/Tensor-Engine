import TensorEngine.Proofs.BorelFeedback.VarDim.BoundaryModel
import TensorEngine.Proofs.BorelFeedback.VarDim.BoundarySwitch
import TensorEngine.Proofs.BorelFeedback.VarDim.DecoderCounterexample
import TensorEngine.Proofs.BorelFeedback.BaireSelector
import TensorEngine.Proofs.BorelFeedback.VarDim.Necessity
import TensorEngine.Proofs.BorelFeedback.VarDim.SineDecoder
import TensorEngine.Proofs.BorelFeedback.VarDim.SpikePopulation

open Set Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward VardimRate

/-- P446's multiset decoder and selector produce a Borel map flat at the population scalar locus. -/
lemma boundary_c3_decoder :
    ∃ (q : ℕ ≃ ℚ) (Φ : Row 3 → ℝ),
      Measurable Φ ∧ (∀ t, |Φ t| ≤ 1/2) ∧
      (∀ r ∈ ratioBox (C := Fin 2) 2,
        (program6A Φ).scalarRegular ((program6A Φ).balanced r) 6 ∧
          ((program6A Φ).pop ((program6A Φ).balanced r) 6).θ 3 = 0) ∧
      ∀ᶠ j in atTop, let n := profile6A j
        (1/3 : ℝ≥0∞) ≤ matsLaw 3 (Width n)
          {W | 1 ≤ |(program6A Φ).average .source n 1 (test6A q) W|} := by
  sorry

/-- Positive population pivots away from the endpoint and continuous scalar/observable centres. -/
lemma boundary_c3_population (q : ℕ ≃ ℚ) (Φ : Row 3 → ℝ)
    (h : ∀ r ∈ ratioBox (C := Fin 2) 2,
      (program6A Φ).scalarRegular ((program6A Φ).balanced r) 6 ∧
        ((program6A Φ).pop ((program6A Φ).balanced r) 6).θ 3 = 0) :
    let P := program6A Φ
    let f := test6A q
    (∀ r ∈ ratioBox 2, RestrictedHyp P (P.balanced r) 6 ∧
        P.zeroOsc (P.balanced r) (P.classTest 1 f) ∧ P.realLimit (P.balanced r) 1 f = 0) ∧
    ContinuousOn (fun r => (P.pop (P.balanced r) 6).θ) (ratioBox 2) ∧
    (∀ j, let n := profile6A j
      n ∈ widthBox 2 ∧ P.rankEvent (P.balanced (minimumRatios n.1)) .source n 6 = Set.univ) := by
  sorry

/-- CE 6A: the moving rank event can be universal on the bad schedule even with continuous zero centre. -/
theorem vardim_counterexample_6A :
    ∃ (P : Program (Fin 2) 3 4) (f : Row 6 × Row 4 → ℝ) (ε : ℝ) (η : ℝ≥0∞),
      0 < ε ∧ 0 < η ∧
      (∀ r ∈ ratioBox 2, RestrictedHyp P (P.balanced r) 6 ∧
        P.zeroOsc (P.balanced r) (P.classTest 1 f) ∧ P.realLimit (P.balanced r) 1 f = 0) ∧
      ContinuousOn (fun r => (P.pop (P.balanced r) 6).θ) (ratioBox 2) ∧
      (∀ j, let n := profile6A j
        n ∈ widthBox 2 ∧ P.rankEvent (P.balanced (minimumRatios n.1)) .source n 6 = Set.univ) ∧
      (∀ᶠ j in atTop, let n := profile6A j
        η ≤ matsLaw 3 (Width n) {W | ε ≤ |P.average .source n 1 f W|}) := by
  obtain ⟨q, Φ, _, _, h, ht⟩ := boundary_c3_decoder
  obtain ⟨hp, hc, hr⟩ := boundary_c3_population q Φ h
  exact ⟨program6A Φ, test6A q, 1, 1/3, one_pos, ENNReal.div_pos one_ne_zero (by norm_num), hp, hc, hr, ht⟩

end TensorEngine.BorelFeedback.VarDim
