import TensorEngine.Proofs.VardimRate.BetaStar.Conditioning
import TensorEngine.Proofs.VardimRate.BetaStar.Rows

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal InnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : Program C)

/-- The class row of all innovations, padded by zero off class. -/
def gaussianRow (n : C → ℕ) (x : P.Sample n) (c : C) (i : Fin (n c)) (t : Fin P.T) : ℝ :=
  (P.G n x t).ofLp ⟨c, i⟩

/-- Class row masking on the abstract Gaussian space. -/
def mask (c : C) (z : Fin P.T → ℝ) (t : Fin P.T) : ℝ :=
  if P.spec.outputClass t = c then z t else 0

/-- Empirical average of a row function on one class. -/
def rowAverage (n : C → ℕ) (x : P.Sample n) (c : C) (F : (Fin P.T → ℝ) → ℝ) : ℝ :=
  (∑ i, F (P.gaussianRow n x c i)) / n c

/-- Population average on that class's standard Gaussian row. -/
def rowMean (c : C) (F : (Fin P.T → ℝ) → ℝ) : ℝ :=
  ∫ z, F (P.mask c z) ∂Programs.stdPi P.T

/-- Bounds on the largest row and the two empirical power averages. -/
structure EnvelopeGood (n : C → ℕ) (x : P.Sample n) (p q : ℕ) (K M δ Y : ℝ) : Prop where
  max_row : ∀ c i, ‖P.gaussianRow n x c i‖ ≤ M * Real.sqrt Y
  gram_envelope : ∀ c, P.rowAverage n x c (fun z => 1 + ‖z‖ ^ (2 * (p+1) ^ (P.depth / 2))) ≤ M
  output_envelope : ∀ c, P.rowAverage n x c
    (fun z => 1 + ‖z‖ ^ ((P.outDegree p q + 1) * (p+1) ^ ((P.depth-1) / 2))) ≤ M

/-- Uniform control of Gram, moment and test averages over the parameter ball. -/
structure UniformAverageGood (n : C → ℕ) (x : P.Sample n) (p q : ℕ) (K M δ Y : ℝ) : Prop where
  gram : ∀ θ : P.Params, θ.Bounded K → ∀ t, ∀ r ∈ insert t (P.same t),
    |P.rowAverage n x (P.spec.inputClass t) (fun z => P.rowH θ z r * P.rowH θ z t) -
      P.rowMean (P.spec.inputClass t) (fun z => P.rowH θ z r * P.rowH θ z t)| ≤ δ
  moment : ∀ θ : P.Params, θ.Bounded K → ∀ t : Fin P.T,
    P.keptMoment t →
    |P.rowAverage n x (P.spec.momentClass t) (fun z => P.rowMoment θ z t) -
      P.rowMean (P.spec.momentClass t) (fun z => P.rowMoment θ z t)| ≤ δ
  test : ∀ θ : P.Params, θ.Bounded K →
    |P.rowAverage n x P.testClass (P.rowTest θ) - P.rowMean P.testClass (P.rowTest θ)| ≤ δ

/-- Stein and projection fluctuation bounds. -/
structure FluctuationGood (n : C → ℕ) (x : P.Sample n) (p q : ℕ) (K M δ Y : ℝ) : Prop where
  stein_fluctuation : ∀ θ : P.Params, θ.Bounded K → ∀ t, ∀ s ∈ P.opposite t,
    |(n (P.spec.inputClass t) / Real.sqrt (n (P.spec.source (P.spec.mat t)))) *
      (P.rowAverage n x (P.spec.inputClass t) (fun z => z s * P.rowH θ z t) -
       P.rowMean (P.spec.inputClass t) (fun z => z s * P.rowH θ z t))| ≤ M * Real.sqrt Y
  projection_earlier : ∀ t, ∀ s ∈ P.opposite t, ∀ r ∈ P.opposite s,
    |⟪(P.queries n).unit (P.inputs n x.1) r, P.G n x s⟫_ℝ| ≤ M * Real.sqrt Y
  projection_later : ∀ t, ∀ s ∈ P.opposite t, ∀ r ∈ insert t (P.same t), s < r →
    |⟪(P.queries n).unit (P.inputs n x.1) s, P.G n x r⟫_ℝ| ≤ M * Real.sqrt Y


/-- Intersection of the good events for the envelope, empirical tests and fluctuations. -/
def Good (n : C → ℕ) (x : P.Sample n) (p q : ℕ) (K M δ Y : ℝ) : Prop :=
  P.EnvelopeGood n x p q K M δ Y ∧ P.UniformAverageGood n x p q K M δ Y ∧
    P.FluctuationGood n x p q K M δ Y

/-- Uniform exponential bound on a family of bad events. -/
def EventRate (R β : ℝ) (E : (n : C → ℕ) → Set (P.Sample n)) : Prop :=
  ∃ B > (0 : ℝ), ∃ a > (0 : ℝ), ∃ N : ℕ, ∀ n,
    Balanced n R (minDim n) → N ≤ minDim n →
    P.sampleLaw n (E n) ≤ ENNReal.ofReal (B * Real.exp (-(a * (minDim n : ℝ) ^ β)))

end TensorEngine.VardimReal.BetaStar.Program
