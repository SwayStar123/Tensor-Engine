import TensorEngine.Proofs.ProgramsModes.Dist
import TensorEngine.Proofs.ProgramsModes.WidthConditioning

open MeasureTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.ProgramsModes

open Rate

/-- The finite row array and the seed of one limiting row, with their sampling laws. -/
structure RowModel (A : ℕ → Type) [∀ m, MeasurableSpace (A m)] (Ξ : Type) [MeasurableSpace Ξ]
    (width : ℕ → ℕ) (d : ℕ) where
  law : ∀ m, Measure (A m)
  row : ∀ m, A m → Fin (width m) → Fin d → ℝ
  noise : Measure Ξ
  limitRow : Ξ → Fin d → ℝ
  law_prob : ∀ m, IsProbabilityMeasure (law m)
  noise_prob : IsProbabilityMeasure noise

namespace RowModel

universe u

variable {A : ℕ → Type} [∀ m, MeasurableSpace (A m)] {Ξ : Type} [MeasurableSpace Ξ]
  {width : ℕ → ℕ} {d : ℕ} (D : RowModel A Ξ width d)

def average (f : (Fin d → ℝ) → ℝ) (m : ℕ) (a : A m) : ℝ :=
  (∑ i, f (D.row m a i)) / width m

def expectation (f : (Fin d → ℝ) → ℝ) : ℝ := ∫ ξ, f (D.limitRow ξ) ∂D.noise

def ForPL (Q : ((Fin d → ℝ) → ℝ) → Prop) : Prop :=
  ∀ (f : (Fin d → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz f L p → Q f

/-- Sampling without replacement from the executed array, compared with independent limit seeds. -/
def SampleLimit {r : ℕ} (F : (Fin r → Fin d → ℝ) → ℝ) : Prop :=
  ∀ ε > 0, ∀ᶠ m in atTop, ∀ β : Fin r ↪ Fin (width m),
    |∫ a, F (fun i => D.row m a (β i)) ∂D.law m -
      ∫ ξ, F (fun i => D.limitRow (ξ i)) ∂Measure.pi (fun _ : Fin r => D.noise)| < ε

def SingleMean (f : (Fin d → ℝ) → ℝ) : Prop :=
  ∀ ε > 0, ∀ᶠ m in atTop, ∀ i : Fin (width m),
    Integrable (fun a => f (D.row m a i)) (D.law m) ∧
      (∫ a, f (D.row m a i) ∂D.law m) = (∫ a, D.average f m a ∂D.law m) ∧
      |∫ a, f (D.row m a i) ∂D.law m - D.expectation f| < ε

def PowerMeans : Prop :=
  ForPL fun f => ∀ r : ℕ, 1 ≤ r → MeanPower D.law (D.average f) (D.expectation f) r

def CompleteAverages : Prop :=
  ForPL fun f => CvI InvSqRate D.law (D.average f) (D.expectation f)

structure SymmetricRows : Prop where
  measurable_row : ∀ m, Measurable (D.row m)
  measurable_limit : Measurable D.limitRow
  integrable_limit : ForPL fun f => Integrable (f ∘ D.limitRow) D.noise
  exchangeable : ∀ m, Blocks.Exchangeable ((D.law m).map (D.row m))

/-- TP3's mean, conditional and distinct-coordinate conclusions on the executed row array. -/
structure Modes : Prop where
  exchangeable : ∀ m, Blocks.Exchangeable ((D.law m).map (D.row m))
  integrable_limit : ForPL fun f => Integrable (f ∘ D.limitRow) D.noise
  averages : D.PowerMeans
  mean : ForPL D.SingleMean
  conditional : ForPL fun f => ∀ {Ω : Type u} [mΩ : MeasurableSpace Ω] (P : Measure Ω)
    [IsProbabilityMeasure P] (W : ∀ m, Ω → A m), (∀ m, MeasurePreserving (W m) P (D.law m)) →
    ∀ B : ℕ → MeasurableSpace Ω, (∀ m, B m ≤ mΩ) →
      let X := fun m => condExp (B m) P (D.average f m ∘ W m)
      Tendsto (fun m => ∫ ω, |X m ω - D.expectation f| ∂P) atTop (𝓝 0) ∧
        ∀ᵐ ω ∂P, Tendsto (fun m => X m ω) atTop (𝓝 (D.expectation f))
  distinct : ∀ r (F : BoundedContinuousFunction (Fin r → Fin d → ℝ) ℝ), D.SampleLimit F

/-- Exchangeability identifies a row mean with the integrable empirical mean (TP3 [X:34-37]). -/
theorem singleMean_of_exchangeable (h : D.SymmetricRows) (hm : D.PowerMeans) : ForPL D.SingleMean := by
  sorry

/-- The collision estimate transfers products of empirical means to distinct rows (TP3 [X:118-142]). -/
theorem sampleLimit_products (hw : Tendsto width atTop atTop) (h : D.SymmetricRows) (hm : D.PowerMeans)
    {r : ℕ} (G : BoundedContinuousFunction (Fin r → Fin d → ℝ) ℝ) (hG : G ∈ prodTests r d) :
    D.SampleLimit G := by
  sorry

/-- Uniform first moments control tightness along every subsequence of injective row selections. -/
theorem tight_selected_rows (h : D.SymmetricRows) (hmean : ForPL D.SingleMean) {r : ℕ}
    (s : ℕ → ℕ) (hs : StrictMono s) (β : ∀ j, Fin r ↪ Fin (width (s j))) :
    IsTightMeasureSet {((D.law (s j)).map (fun a i => D.row (s j) a (β j i))) | j} := by
  sorry

/-- Tightness and the separating product algebra give bounded continuous tests (TP3 [X:103-116]). -/
theorem sampleLimit_of_products (h : D.SymmetricRows) (hmean : ForPL D.SingleMean) {r : ℕ}
    (hp : ∀ G ∈ prodTests r d, D.SampleLimit G) (F : BoundedContinuousFunction (Fin r → Fin d → ℝ) ℝ) :
    D.SampleLimit F := by
  sorry

/-- TP3 [X:11-32], [X:103-116] from exchangeability and the estimates of P68 (4)–(5), P71 Theorem 1. -/
theorem modes_of_estimates (hw : Tendsto width atTop atTop) (h : D.SymmetricRows)
    (hm : D.PowerMeans) (hc : D.CompleteAverages) : D.Modes := by
  haveI : ∀ m, IsProbabilityMeasure (D.law m) := D.law_prob
  have hmean := D.singleMean_of_exchangeable h hm
  refine ⟨h.exchangeable, h.integrable_limit, hm, hmean, ?_, fun r F =>
    D.sampleLimit_of_products h hmean (fun G hG => D.sampleLimit_products hw h hm G hG) F⟩
  intro f L p hf Ω mΩ P hP W hW B hB
  have hX (m : ℕ) : Measurable (D.average f m) :=
    (Finset.measurable_sum _ fun i _ => hf.continuous.measurable.comp
      ((measurable_pi_apply i).comp (h.measurable_row m))).div_const _
  exact conditional_modes_of_invSq hX (hm f L p hf 1 le_rfl) (hm f L p hf 4 (by norm_num))
    (hc f L p hf) hW hB

end RowModel
end TensorEngine.ProgramsModes
