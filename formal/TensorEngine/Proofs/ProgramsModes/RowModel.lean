import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic
import Mathlib.Topology.ContinuousMap.Bounded.Basic
import TensorEngine.Proofs.Blocks.Exchangeable
import TensorEngine.Proofs.Programs.Rate.CvI

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.ProgramsModes

open Rate

/-- Absolute error in the r-th mean on the width marginals, including eventual integrability. -/
def MeanPower {A : ℕ → Type*} [∀ n, MeasurableSpace (A n)] (μ : ∀ n, Measure (A n))
    (X : ∀ n, A n → ℝ) (c : ℝ) (r : ℕ) : Prop :=
  (∀ᶠ n in atTop, Integrable (fun a => |X n a - c| ^ r) (μ n)) ∧
    Tendsto (fun n => ∫ a, |X n a - c| ^ r ∂μ n) atTop (𝓝 0)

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
  (∀ m (i : Fin (width m)),
    Integrable (fun a => f (D.row m a i)) (D.law m) ∧
      (∫ a, f (D.row m a i) ∂D.law m) = ∫ a, D.average f m a ∂D.law m) ∧
    ∀ ε > 0, ∀ᶠ m in atTop, ∀ i : Fin (width m),
      |∫ a, f (D.row m a i) ∂D.law m - D.expectation f| < ε

def IntegrableRows : Prop :=
  ForPL fun f => ∀ m (i : Fin (width m)), Integrable (fun a => f (D.row m a i)) (D.law m)

def PowerMeans : Prop :=
  ForPL fun f => ∀ r : ℕ, 1 ≤ r → MeanPower D.law (D.average f) (D.expectation f) r

def RealPowerMeans : Prop :=
  ForPL fun f => ∀ r : ℝ, 1 ≤ r →
    let Y := fun m (a : A m) => D.average f m a - D.expectation f
    (∀ᶠ m in atTop, MemLp (Y m) (ENNReal.ofReal r) (D.law m)) ∧
      Tendsto (fun m => lpNorm (Y m) (ENNReal.ofReal r) (D.law m)) atTop (𝓝 0)

def CompleteAverages : Prop :=
  ForPL fun f => CvI InvSqRate D.law (D.average f) (D.expectation f)

structure SymmetricRows : Prop where
  measurable_row : ∀ m, Measurable (D.row m)
  measurable_limit : Measurable D.limitRow
  integrable_limit : ForPL fun f => Integrable (f ∘ D.limitRow) D.noise
  exchangeable : ∀ m, Blocks.Exchangeable ((D.law m).map (D.row m))

/-- P71's mean and TP3's sampling conclusions along a diverging width sequence. -/
structure MeanModes : Prop extends SymmetricRows D where
  averages : D.PowerMeans
  averages_real : D.RealPowerMeans
  mean : ForPL D.SingleMean
  conditionalL1 : ForPL fun f => ∀ {Ω : Type u} [mΩ : MeasurableSpace Ω] (P : Measure Ω)
    [IsProbabilityMeasure P] (W : ∀ m, Ω → A m), (∀ m, MeasurePreserving (W m) P (D.law m)) →
    ∀ B : ℕ → MeasurableSpace Ω, (∀ m, B m ≤ mΩ) →
      Tendsto (fun m => ∫ ω, |condExp (B m) P (D.average f m ∘ W m) ω - D.expectation f| ∂P)
        atTop (𝓝 0)
  distinct : ∀ r (F : BoundedContinuousFunction (Fin r → Fin d → ℝ) ℝ), D.SampleLimit F

/-- The inverse-square rate also controls moving conditional means almost surely. -/
structure Modes : Prop extends MeanModes.{u} D where
  conditionalAS : ForPL fun f => ∀ {Ω : Type u} [mΩ : MeasurableSpace Ω] (P : Measure Ω)
    [IsProbabilityMeasure P] (W : ∀ m, Ω → A m), (∀ m, MeasurePreserving (W m) P (D.law m)) →
    ∀ B : ℕ → MeasurableSpace Ω, (∀ m, B m ≤ mΩ) →
      ∀ᵐ ω ∂P, Tendsto (fun m => condExp (B m) P (D.average f m ∘ W m) ω) atTop (𝓝 (D.expectation f))

end RowModel
end TensorEngine.ProgramsModes
