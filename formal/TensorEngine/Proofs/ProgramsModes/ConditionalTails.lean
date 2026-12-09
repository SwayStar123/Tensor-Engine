/- When conditional means converge a.s. under every coupling and every σ-algebra sequence (P449d Thm 8.1): exactly
   when the L¹ tails are summable. `WidthConditioning` proves sufficiency; necessity tests one coupling with an
   independent uniform coordinate. A moving centre ℓ n reduces to c = 0 through X n − ℓ n. -/
import Mathlib.MeasureTheory.Constructions.UnitInterval
import TensorEngine.Proofs.ProgramsModes.WidthConditioning

open MeasureTheory Filter Topology
open scoped ENNReal NNReal

noncomputable section

namespace TensorEngine.ProgramsModes

open Rate

universe u

variable {A : ℕ → Type u} [∀ n, MeasurableSpace (A n)]
variable {μ : ∀ n, Measure (A n)} {X : ∀ n, A n → ℝ} {c : ℝ}

/-- P449d Thm 8.1 (3) ⇒ (4): a.s. convergence on one coupling times a uniform coordinate, for the ambient and every
one-set σ-algebra, forces summable L¹ tails. -/
theorem tails_of_condMean_ae {Ω₀ : Type*} [MeasurableSpace Ω₀] {P₀ : Measure Ω₀} [IsProbabilityMeasure P₀]
    {W : ∀ n, Ω₀ → A n} (hX : ∀ n, Measurable (X n)) (hi : ∀ n, Integrable (X n) (μ n))
    (hW : ∀ n, MeasurePreserving (W n) P₀ (μ n))
    -- `unitInterval` with Lebesgue `volume` is a ready-made probability space in `Type`, so Ω₀ keeps its universe.
    -- The ambient σ-algebra: there the conditional mean is the variable itself.
    (hfull : ∀ᵐ ω ∂(P₀.prod (volume : Measure unitInterval)), Tendsto (fun n => X n (W n ω.1)) atTop (𝓝 c))
    (hone : ∀ F : ℕ → Set (Ω₀ × unitInterval), (∀ n, MeasurableSet (F n)) →
      ∀ᵐ ω ∂(P₀.prod (volume : Measure unitInterval)),
        Tendsto (fun n => condExp (MeasurableSpace.generateFrom {F n}) (P₀.prod (volume : Measure unitInterval))
          (fun x => X n (W n x.1)) ω) atTop (𝓝 c)) :
    ∀ δ > 0, Summable (fun n => ∫ a in {a | δ ≤ |X n a - c|}, |X n a - c| ∂μ n) := by
  sorry

/-- P449d Thm 8.1: a.s. and complete convergence of conditional means under every coupling and every σ-algebra
sequence are each equivalent to summable L¹ tails. -/
theorem condMean_ae_iff_tails [∀ n, IsProbabilityMeasure (μ n)] (hX : ∀ n, Measurable (X n))
    (hi : ∀ n, Integrable (X n) (μ n)) :
    -- Couplings range over `Type u`, which holds the canonical test space `(∀ n, A n) × unitInterval`.
    ((∀ (Ω : Type u) [mΩ : MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P] (W : ∀ n, Ω → A n)
        (B : ℕ → MeasurableSpace Ω), (∀ n, MeasurePreserving (W n) P (μ n)) → (∀ n, B n ≤ mΩ) →
        ∀ᵐ ω ∂P, Tendsto (fun n => condExp (B n) P (X n ∘ W n) ω) atTop (𝓝 c)) ↔
      ∀ δ > 0, Summable (fun n => ∫ a in {a | δ ≤ |X n a - c|}, |X n a - c| ∂μ n)) ∧
    ((∀ (Ω : Type u) [mΩ : MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P] (W : ∀ n, Ω → A n)
        (B : ℕ → MeasurableSpace Ω), (∀ n, MeasurePreserving (W n) P (μ n)) → (∀ n, B n ≤ mΩ) →
        CvI SummableRate (fun _ : ℕ => P) (fun n => condExp (B n) P (X n ∘ W n)) c) ↔
      ∀ δ > 0, Summable (fun n => ∫ a in {a | δ ≤ |X n a - c|}, |X n a - c| ∂μ n)) := by
  sorry

/-- P449d Cor 8.2: for uniformly bounded variables, summable L¹ tails, complete convergence and a.s. convergence
under the independent product coupling coincide. -/
theorem tails_iff_complete_of_bounded [∀ n, IsProbabilityMeasure (μ n)] (hX : ∀ n, Measurable (X n)) {K : ℝ}
    (hK : ∀ n, ∀ᵐ a ∂μ n, |X n a| ≤ K) :
    ((∀ δ > 0, Summable (fun n => ∫ a in {a | δ ≤ |X n a - c|}, |X n a - c| ∂μ n)) ↔ CvI SummableRate μ X c) ∧
      (CvI SummableRate μ X c ↔
        ∀ᵐ ω ∂(Measure.infinitePi μ), Tendsto (fun n => X n (ω n)) atTop (𝓝 c)) := by
  sorry

/-- P449d Cor 8.3: a uniform Lʳ bound (r > 1) and summable tail probabilities to the power 1 − 1/r give summable
L¹ tails. -/
theorem tails_of_eLpNorm_le (hX : ∀ n, Measurable (X n)) {r : ℝ} (hr : 1 < r) {M : ℝ≥0}
    (hM : ∀ n, eLpNorm (fun a => X n a - c) (ENNReal.ofReal r) (μ n) ≤ M)
    (hP : ∀ ε > 0, Summable (fun n => (μ n).real {a | ε ≤ |X n a - c|} ^ (1 - 1 / r))) :
    ∀ δ > 0, Summable (fun n => ∫ a in {a | δ ≤ |X n a - c|}, |X n a - c| ∂μ n) := by
  sorry

end TensorEngine.ProgramsModes
