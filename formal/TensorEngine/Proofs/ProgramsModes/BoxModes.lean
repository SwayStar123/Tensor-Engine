import TensorEngine.Proofs.ProgramsModes.RatioModes
import TensorEngine.Proofs.VardimRate.Summability

/-! P444 T2(ii): TP3's modes uniformly over a balanced box as the minimum width grows, each profile centred at the
    limit at its own ratios. -/

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.ProgramsModes

open Programs VardimReal VardimRate

universe u

variable {C : Type} [DecidableEq C] [Fintype C] [Nonempty C]

/-- The profiles of the balanced box with ratio bound R. -/
abbrev BoxProfile (C : Type) [Fintype C] [Nonempty C] (R : ℝ) := {N : C → ℕ // Balanced N R (minDim N)}

/-- One profile's class-c rows, with the limit row frozen at the profile's own ratios. -/
abbrev profileRowModel (S : Spec C) (T : ℕ) (c : C) (N : C → ℕ) :=
  classRowModel S T c (minimumRatios N) fun _ => N

/-- TP3's modes uniformly over the box B_R (empty unless R ≥ 1) as min n → ∞, centred at `classRowLimit` at each profile's ratios. -/
structure BoxModes (S : Spec C) (T : ℕ) (c : C) (R : ℝ) : Prop where
  exchangeable : ∀ N : C → ℕ, Blocks.Exchangeable ((law S N).map (classRows S T c N))
  real_means : ∀ f ∈ plTests (T + T), ∀ r : ℝ, 1 ≤ r → ∀ ε > 0, ∃ N₀ : ℕ, ∀ N : BoxProfile C R,
    N₀ ≤ minDim N.val →
      let Y := fun W => classAverage S T c N.val f W - S.classRowLimit T (minimumRatios N.val) c f
      MemLp Y (ENNReal.ofReal r) (law S N.val) ∧ lpNorm Y (ENNReal.ofReal r) (law S N.val) < ε
  mean : ∀ f ∈ plTests (T + T), ∀ ε > 0, ∃ N₀ : ℕ, ∀ N : BoxProfile C R, N₀ ≤ minDim N.val →
    ∀ i : Fin (N.val c), Integrable (fun W => f (classRows S T c N.val W i)) (law S N.val) ∧
      |∫ W, f (classRows S T c N.val W i) ∂law S N.val - S.classRowLimit T (minimumRatios N.val) c f| < ε
  conditionalL1 : ∀ f ∈ plTests (T + T), ∀ {Ω : Type u} [mΩ : MeasurableSpace Ω] (P : Measure Ω)
    [IsProbabilityMeasure P] (W : ∀ N : BoxProfile C R, Ω → WIdx S N.val → ℝ),
    (∀ N, MeasurePreserving (W N) P (law S N.val)) → ∀ B : BoxProfile C R → MeasurableSpace Ω, (∀ N, B N ≤ mΩ) →
      ∀ ε > 0, ∃ N₀ : ℕ, ∀ N : BoxProfile C R, N₀ ≤ minDim N.val →
        ∫ ω, |condExp (B N) P (classAverage S T c N.val f ∘ W N) ω -
          S.classRowLimit T (minimumRatios N.val) c f| ∂P < ε
  distinct : ∀ (r : ℕ) (F : BoundedContinuousFunction (Fin r → Fin (T + T) → ℝ) ℝ), ∀ ε > 0, ∃ N₀ : ℕ,
    ∀ N : BoxProfile C R, N₀ ≤ minDim N.val → ∀ β : Fin r ↪ Fin (N.val c),
      |∫ W, F (fun i => classRows S T c N.val W (β i)) ∂law S N.val -
        ∫ ξ, F (fun i => (profileRowModel S T c N.val).limitRow (ξ i))
          ∂Measure.pi (fun _ : Fin r => (profileRowModel S T c N.val).noise)| < ε

/-- One draw per box profile: under every coupling and every family of sub-σ-algebras, a.s. the conditional means
    track the moving centre uniformly in the minimum width (P72 Proposition 19 for conditional means). -/
def BoxConditionalAS (S : Spec C) (T : ℕ) (c : C) (R : ℝ) : Prop :=
  ∀ f ∈ plTests (T + T), ∀ {Ω : Type u} [mΩ : MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P]
    (W : ∀ N : BoxProfile C R, Ω → WIdx S N.val → ℝ), (∀ N, MeasurePreserving (W N) P (law S N.val)) →
    ∀ B : BoxProfile C R → MeasurableSpace Ω, (∀ N, B N ≤ mΩ) →
      ∀ᵐ ω ∂P, ∀ ε > (0 : ℝ), ∃ N₀ : ℕ, ∀ N : BoxProfile C R, N₀ ≤ minDim N.val →
        |condExp (B N) P (classAverage S T c N.val f ∘ W N) ω - S.classRowLimit T (minimumRatios N.val) c f| < ε

variable {S : Spec C} {T : ℕ} {L : ℝ} {p : ℕ} (P : FeedbackPLProgram S T L p)

include P

/-- Along balanced profiles with diverging minimum, compactness of the ratio box and continuity of the limit in ρ
    reduce every mode to `vardim_ratio_modes` at a limit ratio. -/
theorem vardim_box_modes.{v} (c : C) (R : ℝ) : BoxModes.{v} S T c R := by
  sorry

/-- (G1) at order 2(|C| + 1), (UM) and conditional Markov make the conditional tails summable over the box. -/
theorem vardim_box_conditional_as.{v} (c : C) (R : ℝ) : BoxConditionalAS.{v} S T c R := by
  sorry

#print axioms vardim_box_modes
#print axioms vardim_box_conditional_as

end TensorEngine.ProgramsModes
