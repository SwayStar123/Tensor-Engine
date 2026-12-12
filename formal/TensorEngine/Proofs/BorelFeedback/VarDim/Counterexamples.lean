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

/-- CE 6A approaches the endpoint (2,1) from within the box. -/
def profile6A (j : ℕ) := twoWidths (2*j+2) (j+1)

/-- Boundary C3: the fifth column changes its residual direction as the sample mean crosses 1/2. -/
def program6A (Φ : Row 3 → ℝ) : Program (Fin 2) 3 4 where
  mat k := if k < 2 then 0 else if k = 2 then 2 else 1
  source _ := 0
  target _ := 1
  tr k := decide (k = 1 ∨ k = 2)
  time j := if j = 0 then 2 else 5
  ordered := by
    intro i j h
    by_cases hi : i = 0
    · by_cases hj : j = 0 <;> simp [hi,hj]
    · have hj : j ≠ 0 := fun hj => hi (Fin.le_zero_iff.1 (hj ▸ h))
      simp [hi,hj]
  momentClass j := if j = 0 then 0 else 1
  scalar j :=
    if j = 0 then .moment (fun x => eg x.1 1)
    else if j = 1 then .moment (fun x => independentMoment (eg x.1 3))
    else if j = 2 then .moment (fun x => independentMoment (eg x.1 4))
    else .map (fun t => Φ (fun i => eg t i.val))
  φ k x :=
    if k = 1 then eg x.1 0
    else if h : k = 4 then
      let m := x.2 ⟨0, by simp [h]⟩
      1 + max (1/2-m) 0 * eg x.1 1 + max (m-1/2) 0 * eg x.1 2
    else if h : k = 5 then (1 + x.2 ⟨3, by simp [h]⟩) * eg x.1 1
    else 1

/-- The final column is steered into the fixed null selector set. -/
def test6A (q : ℕ ≃ ℚ) (x : Row 6 × Row 4) : ℝ :=
  if x.1 5 ∈ selectorTarget q then 1 else 0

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
