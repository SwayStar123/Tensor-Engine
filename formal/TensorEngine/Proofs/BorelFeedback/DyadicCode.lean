-- owner: S-G5sq
import Mathlib.Analysis.SpecialFunctions.Log.Base
import Mathlib.Probability.Distributions.Gaussian.Basic
import TensorEngine.Proofs.BorelFeedback.Envelope

open Filter MeasureTheory ProbabilityTheory
open scoped Topology ENNReal Classical

noncomputable section

namespace TensorEngine.BorelFeedback

/-- The paper's arctangent map from the real line to (0,1). -/
def squash (u : ℝ) : ℝ := 1 / 2 + Real.arctan u / Real.pi

/-- Each dyadic bin gets a distinct natural index. -/
def binIndex (k v : ℕ) : ℕ := 2 ^ k + v

/-- Factorial-spaced dyadic multiset code, with the sum starting at k=1. -/
def dyadicCode (x : ℝ) : ℝ :=
  ∑' i : ℕ, (2 : ℝ) ^ (-(Nat.factorial (binIndex (i+1) ⌊(2 : ℝ) ^ (i+1) * x⌋₊) : ℤ))

/-- The bounded coded statistic used in the Borel-dependence examples. -/
def independentMoment (u : ℝ) : ℝ := dyadicCode (squash u)

/-- Nonterminal dyadic endpoints in the unit interval. -/
def dyadics : Set ℝ := {x | ∃ k v : ℕ, 0 < v ∧ v < 2 ^ k ∧ x = v / (2 : ℝ) ^ k}

/-- Oscillation cutoff level. -/
def oscLevel (r : ℝ) : ℕ := max 1 ⌊(Real.logb 2 (1/r))/2⌋₊

/-- The paper's grid-distance envelope for the coded statistic. -/
def codeEnvelope (r u : ℝ) : ℝ :=
  let k := oscLevel r
  if ∀ v : ℤ, r / Real.pi < |squash u - v / (2 : ℝ) ^ k| then
    2 * (2 : ℝ) ^ (-(Nat.factorial (binIndex (k+1) 0) : ℤ))
  else 1

/-- The analytic part of the coding lemma. -/
def CodeOscillation : Prop :=
  Measurable independentMoment ∧
  (∀ u, independentMoment u ∈ Set.Icc 0 1) ∧
  (∀ u, squash u ∉ dyadics → ContinuousAt independentMoment u) ∧
  ∀ r, 0 < r → r ≤ 1 → Measurable (codeEnvelope r) ∧
    (∀ u, codeEnvelope r u ∈ Set.Icc 0 1 ∧
      ∀ v, |v-u| ≤ r → |independentMoment v - independentMoment u| ≤ codeEnvelope r u) ∧
    ∀ q : ℝ, 1 ≤ q →
      (∫ u, (codeEnvelope r u) ^ q ∂gaussianReal 0 1) ≤
        2 ^ q * (2 : ℝ) ^ (-q * (Nat.factorial (binIndex (oscLevel r + 1) 0) : ℝ))
          + (4 / Real.pi) * (Real.sqrt r + r)

lemma code_borel : Measurable independentMoment := by
  sorry

lemma code_bounded : ∀ u, independentMoment u ∈ Set.Icc 0 1 := by
  sorry

lemma code_continuous_off_dyadics : ∀ u, squash u ∉ dyadics → ContinuousAt independentMoment u := by
  sorry

lemma code_envelope_pointwise (r : ℝ) (hr : 0 < r) (hr₁ : r ≤ 1) :
    Measurable (codeEnvelope r) ∧
    ∀ u, codeEnvelope r u ∈ Set.Icc 0 1 ∧
      ∀ v, |v-u| ≤ r → |independentMoment v - independentMoment u| ≤ codeEnvelope r u := by
  sorry

lemma code_envelope_gaussian (r : ℝ) (hr : 0 < r) (hr₁ : r ≤ 1) (q : ℝ) (hq : 1 ≤ q) :
    (∫ u, (codeEnvelope r u) ^ q ∂gaussianReal 0 1) ≤
      2 ^ q * (2 : ℝ) ^ (-q * (Nat.factorial (binIndex (oscLevel r + 1) 0) : ℝ))
        + (4 / Real.pi) * (Real.sqrt r + r) := by
  sorry

lemma code_oscillation : CodeOscillation :=
  ⟨code_borel, code_bounded, code_continuous_off_dyadics, fun r hr hr₁ =>
    ⟨(code_envelope_pointwise r hr hr₁).1, (code_envelope_pointwise r hr hr₁).2,
      code_envelope_gaussian r hr hr₁⟩⟩

/-- The code is an (H2)(b) observable of a coordinate with the identity population surrogate. -/
def CodeH2b : Prop :=
  H2b ((gaussianReal 0 1).map (fun z (_ : Fin 1) => z))
    (ContinuousLinearMap.id ℝ (Row 1)) (0 : Row 0)
    (fun x => independentMoment (x.1.2 0))

lemma code_h2b (h : CodeOscillation) : CodeH2b := by
  sorry

/-- Q-linear independence of the factorial-spaced code on the open unit interval. -/
def CodeIndependent : Prop := LinearIndependent ℚ (fun x : Set.Ioo (0 : ℝ) 1 => dyadicCode x.val)

lemma code_independent : CodeIndependent := by
  sorry

end TensorEngine.BorelFeedback
