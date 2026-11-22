import Mathlib.Analysis.Matrix.Spectrum
import Mathlib.MeasureTheory.Measure.WithDensity
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.Defs

open Filter MeasureTheory ProbabilityTheory
open scoped Topology

noncomputable section

namespace TensorEngine.TPCor.RMT

abbrev Square (n : ℕ) := Matrix (Fin n) (Fin n) ℝ

def normalizedTrace {n : ℕ} (A : Square n) : ℝ := A.trace / n

def esd {n : ℕ} {A : Square n} (hA : A.IsHermitian) : Measure ℝ :=
  (n : ENNReal)⁻¹ • ∑ i : Fin n, Measure.dirac (hA.eigenvalues i)

abbrev moment (ν : Measure ℝ) (k : ℕ) : ℝ := ProbabilityTheory.moment id k ν

def CompactLaw (ν : Measure ℝ) : Prop :=
  IsProbabilityMeasure ν ∧ ∃ R : ℝ, ∀ᵐ x ∂ν, |x| ≤ R

variable {Ω : Type*} [MeasurableSpace Ω]

def ASLimit (P : Measure Ω) (X : ℕ → Ω → ℝ) (c : ℝ) : Prop :=
  ∀ᵐ ω ∂P, Tendsto (fun n => X n ω) atTop (𝓝 c)

/-- TP3 [R:11] quantifies over compactly supported continuous tests before the null set. -/
def WeakAS (P : Measure Ω) (μ : ℕ → Ω → Measure ℝ) (ν : Measure ℝ) : Prop :=
  ∀ f : ℝ → ℝ, Continuous f → HasCompactSupport f →
    ASLimit P (fun n ω => ∫ x, f x ∂(μ n ω)) (∫ x, f x ∂ν)

theorem WeakAS.congr {P : Measure Ω} {μ μ' : ℕ → Ω → Measure ℝ} {ν : Measure ℝ}
    (h : WeakAS P μ ν) (he : ∀ᵐ ω ∂P, ∀ᶠ n in atTop, μ n ω = μ' n ω) : WeakAS P μ' ν := by
  intro f hf hc
  filter_upwards [h f hf hc, he] with ω hω heω
  exact hω.congr' (heω.mono fun n hn => congrArg (fun ξ : Measure ℝ => ∫ x, f x ∂ξ) hn)

/-- Each marginal is the repo's joint standard Gaussian matrix law, at positive width n + 1. -/
structure SquareDraw (P : Measure Ω) (M : ℕ) where
  raw : (n : ℕ) → Ω → Programs.Idx M (n + 1) → ℝ
  law : ∀ n, MeasurePreserving (raw n) P (Programs.matsLaw M (n + 1))

def gaussianFamily {M n : ℕ} (G : Programs.Idx M n → ℝ) (w : Fin M) : Square n :=
  (Real.sqrt n)⁻¹ • Matrix.of (Programs.blk G w)

def SquareDraw.weight {P : Measure Ω} {M : ℕ} (X : SquareDraw P M)
    (n : ℕ) (ω : Ω) : Fin M → Square (n + 1) := gaussianFamily (X.raw n ω)

/-- The finite spectral theorem converts a power trace into an ESD moment [R:21]. -/
theorem moment_esd {n : ℕ} {A : Square n} (hA : A.IsHermitian) (k : ℕ) :
    moment (esd hA) k = normalizedTrace (A ^ k) := by
  sorry

/-- A finite spectral law assigns full mass to every set containing its listed eigenvalues [J:14–15]. -/
theorem ae_esd_of_eigenvalues {n : ℕ} {A : Square n} (hA : A.IsHermitian)
    {p : ℝ → Prop} (h : ∀ i, p (hA.eigenvalues i)) : ∀ᵐ x ∂(esd hA), p x := by
  sorry

/-- Integrating over a fresh standard Gaussian probe computes a trace [S:51–54]. -/
theorem gaussian_probe_trace {n : ℕ} (A : Square n) :
    (∫ z : Fin n → ℝ, (∑ i, z i * (A.mulVec z i)) / n ∂(Programs.stdPi n)) =
      normalizedTrace A := by
  sorry

/-- Compact target support suffices for TP3's moment method [R:25–37]. -/
theorem compact_moment_method {ν : Measure ℝ} (hν : CompactLaw ν)
    (μ : ℕ → Measure ℝ) (hp : ∀ n, IsProbabilityMeasure (μ n))
    (hi : ∀ n k : ℕ, Integrable (fun x : ℝ => x ^ k) (μ n))
    (hm : ∀ k, Tendsto (fun n => moment (μ n) k) atTop (𝓝 (moment ν k)))
    (f : ℝ → ℝ) (hf : Continuous f) (hc : HasCompactSupport f) :
    Tendsto (fun n => ∫ x, f x ∂(μ n)) atTop (𝓝 (∫ x, f x ∂ν)) := by
  sorry

/-- A countable intersection of power-trace events gives the weak ESD limit [R:25–32]. -/
theorem weakAS_of_trace_moments {P : Measure Ω} {ν : Measure ℝ} {d : ℕ → ℕ}
    (hd : ∀ n, 0 < d n) (A : (n : ℕ) → Ω → Square (d n))
    (hA : ∀ n ω, (A n ω).IsHermitian) (hν : CompactLaw ν)
    (hm : ∀ k, ASLimit P (fun n ω => normalizedTrace (A n ω ^ k)) (moment ν k)) :
    WeakAS P (fun n ω => esd (hA n ω)) ν := by
  sorry

end TensorEngine.TPCor.RMT
