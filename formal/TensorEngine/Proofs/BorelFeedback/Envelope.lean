import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.MeasureTheory.Constructions.BorelSpace.ContinuousLinearMap
import Mathlib.MeasureTheory.Integral.Bochner.Basic

open Filter MeasureTheory
open scoped Topology ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

/-- A row of length k with the maximum norm. -/
abbrev Row (k : ℕ) := Fin k → ℝ

/-- Integrability of every polynomial radial weight. -/
def AllMoments {d : ℕ} (ν : Measure (Row d)) : Prop :=
  ∀ p : ℕ, Integrable (fun u => (1 + ‖u‖) ^ p) ν

/-- Jointly Borel observables with local uniform polynomial growth in their row argument. -/
def LocalPoly {d l : ℕ} (F : Row d × Row l → ℝ) (θ : Row l) : Prop :=
  Measurable F ∧ ∃ r > 0, ∃ C : ℝ, ∃ p : ℕ,
    ∀ u t, ‖t - θ‖ ≤ r → |F (u, t)| ≤ C * (1 + ‖u‖) ^ p

/-- A radius-indexed nonnegative Borel envelope, uniformly polynomial and vanishing in mean. -/
structure Envelope {d : ℕ} (ν : Measure (Row d)) (r₀ : ℝ) (D : ℝ → Row d → ℝ) : Prop where
  positive : 0 < r₀
  bound : ∃ C : ℝ, ∃ p : ℕ, ∀ r, 0 < r → r ≤ r₀ →
    Measurable (D r) ∧ ∀ u, 0 ≤ D r u ∧ D r u ≤ C * (1 + ‖u‖) ^ p
  vanishes : Tendsto (fun r => ∫ u, D r u ∂ν) (𝓝[Set.Ioi 0] 0) (𝓝 0)

/-- (H1): one exceptional null set for all nearby parameters. -/
def H1 {d l : ℕ} (ν : Measure (Row d)) (θ : Row l) (F : Row d × Row l → ℝ) : Prop :=
  LocalPoly F θ ∧ ∃ r₀ D, Envelope ν r₀ D ∧ ∃ N : Set (Row d), MeasurableSet N ∧ ν N = 0 ∧
    ∀ r, 0 < r → r ≤ r₀ → ∀ u ∉ N, ∀ t, ‖t - θ‖ ≤ r → |F (u,t) - F (u,θ)| ≤ D r u

/-- A specified (H2)(b) envelope for perturbing the singular coordinates and parameters together. -/
structure Oscillation {d e l : ℕ} (ν : Measure (Row d)) (A : Row d →L[ℝ] Row e)
    (θ : Row l) (F : (Row d × Row e) × Row l → ℝ) (r₀ C : ℝ) (p : ℕ)
    (N : Set (Row d)) (D : ℝ → Row d → ℝ) : Prop where
  measurable : Measurable F
  envelope : Envelope ν r₀ D
  nullMeas : MeasurableSet N
  null : ν N = 0
  growth : ∀ u v t, ‖t - θ‖ ≤ r₀ → |F ((u,v),t)| ≤ C * (1 + ‖u‖ + ‖v‖) ^ p
  osc : ∀ r, 0 < r → r ≤ r₀ → ∀ u ∉ N, ∀ v t, ‖v - A u‖ ≤ r → ‖t - θ‖ ≤ r →
    |F ((u,v),t) - F ((u,A u),θ)| ≤ D r u

/-- (H2)(b) with an explicit population linear surrogate. -/
def H2b {d e l : ℕ} (ν : Measure (Row d)) (A : Row d →L[ℝ] Row e) (θ : Row l)
    (F : (Row d × Row e) × Row l → ℝ) : Prop :=
  ∃ r₀ C p N D, Oscillation ν A θ F r₀ C p N D

/-- Pointwise linear-combination and multiplication closure. -/
def ObservableAlgebra {α : Type*} (P : (α → ℝ) → Prop) : Prop :=
  (∀ c : ℝ, P (fun _ => c)) ∧ ∀ F G, P F → P G →
    (∀ a b : ℝ, P (fun x => a * F x + b * G x)) ∧ P (fun x => F x * G x)

variable {d e l : ℕ} {ν : Measure (Row d)} {θ : Row l}

lemma envelope_rpow (hm : AllMoments ν) {r₀ : ℝ} {D : ℝ → Row d → ℝ} (hD : Envelope ν r₀ D)
    (q : ℝ) (hq : 1 ≤ q) :
    Tendsto (fun r => ∫ u, (D r u) ^ q ∂ν) (𝓝[Set.Ioi 0] 0) (𝓝 0) := by
  sorry

lemma h1_algebra (hm : AllMoments ν) : ObservableAlgebra (H1 ν θ) := by
  sorry

lemma oscillation_algebra (hm : AllMoments ν) (A : Row d →L[ℝ] Row e) :
    ObservableAlgebra (H2b ν A θ) := by
  sorry

/-- Lemma 1.1: interpolation at real exponents and algebra closure for both envelopes. -/
theorem borel_feedback_interpolation (hm : AllMoments ν) (A : Row d →L[ℝ] Row e) :
    (∀ r₀ D, Envelope ν r₀ D → ∀ q : ℝ, 1 ≤ q →
      Tendsto (fun r => ∫ u, (D r u) ^ q ∂ν) (𝓝[Set.Ioi 0] 0) (𝓝 0)) ∧
    ObservableAlgebra (H1 ν θ) ∧ ObservableAlgebra (H2b ν A θ) :=
  ⟨fun _ _ h => envelope_rpow hm h, h1_algebra hm, oscillation_algebra hm A⟩

/-- Explicit cutoff envelope of Lemma 1.3. -/
def cutoff {d e : ℕ} (A : Row d →L[ℝ] Row e) (C : ℝ) (p : ℕ) (D : ℝ → Row d → ℝ)
    (δ : ℝ) (u : Row d) : ℝ :=
  D (Real.sqrt δ) u +
    if (Real.sqrt δ)⁻¹ < ‖u‖ then 2 * C * (2 + ‖A‖) ^ p * (1 + ‖u‖) ^ p else 0

lemma cutoff_bound {A : Row d →L[ℝ] Row e} {F : (Row d × Row e) × Row l → ℝ}
    {r₀ C : ℝ} {p : ℕ} {N : Set (Row d)} {D : ℝ → Row d → ℝ}
    (hm : AllMoments ν) (h : Oscillation ν A θ F r₀ C p N D) :
    Envelope ν (min (r₀ ^ 2) 1) (cutoff A C p D) ∧
    ∀ δ, 0 < δ → δ ≤ min (r₀ ^ 2) 1 → ∀ u ∉ N, ∀ B : Row d →L[ℝ] Row e,
      ‖B - A‖ ≤ δ → ∀ t, ‖t - θ‖ ≤ δ → |F ((u,B u),t) - F ((u,A u),θ)| ≤ cutoff A C p D δ u := by
  sorry

lemma h1_of_cutoff {A : Row d →L[ℝ] Row e} {F : (Row d × Row e) × Row l → ℝ}
    {r₀ C : ℝ} {p : ℕ} {N : Set (Row d)} {D : ℝ → Row d → ℝ}
    (h : Oscillation ν A θ F r₀ C p N D)
    (hc : Envelope ν (min (r₀ ^ 2) 1) (cutoff A C p D) ∧
      ∀ δ, 0 < δ → δ ≤ min (r₀ ^ 2) 1 → ∀ u ∉ N, ∀ B : Row d →L[ℝ] Row e,
        ‖B - A‖ ≤ δ → ∀ t, ‖t - θ‖ ≤ δ → |F ((u,B u),t) - F ((u,A u),θ)| ≤ cutoff A C p D δ u)
    (B : Row l → (Row d →L[ℝ] Row e)) (hB : Measurable B) (hcont : ContinuousAt B θ) (heq : B θ = A) :
    H1 ν θ (fun x => F ((x.1,B x.2 x.1),x.2)) := by
  sorry

/-- Lemma 1.3: corrected cutoff radius; part (2) also requires Borel dependence of the linear map. -/
theorem borel_feedback_cutoff {A : Row d →L[ℝ] Row e} {F : (Row d × Row e) × Row l → ℝ}
    {r₀ C : ℝ} {p : ℕ} {N : Set (Row d)} {D : ℝ → Row d → ℝ}
    (hm : AllMoments ν) (h : Oscillation ν A θ F r₀ C p N D) :
    (Envelope ν (min (r₀ ^ 2) 1) (cutoff A C p D) ∧
    ∀ δ, 0 < δ → δ ≤ min (r₀ ^ 2) 1 → ∀ u ∉ N, ∀ B : Row d →L[ℝ] Row e,
      ‖B - A‖ ≤ δ → ∀ t, ‖t - θ‖ ≤ δ → |F ((u,B u),t) - F ((u,A u),θ)| ≤ cutoff A C p D δ u) ∧
    ∀ B : Row l → (Row d →L[ℝ] Row e), Measurable B → ContinuousAt B θ → B θ = A →
      H1 ν θ (fun x => F ((x.1,B x.2 x.1),x.2)) :=
  ⟨cutoff_bound hm h, h1_of_cutoff h (cutoff_bound hm h)⟩

end TensorEngine.BorelFeedback
