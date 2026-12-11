import TensorEngine.Proofs.BorelFeedback.Gaussian
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Arctan
import Mathlib.Analysis.SpecialFunctions.Log.Base
import Mathlib.MeasureTheory.Constructions.Polish.Basic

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

lemma code_oscillation : CodeOscillation := by
  sorry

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

/-- Sorted distinct samples in (0,1). -/
def SortedSample (n : ℕ) : Set (Row n) := {u | (∀ i, u i ∈ Set.Ioo 0 1) ∧ StrictMono u}

/-- The decoder's forward sample-average map. -/
def codeAverage {n : ℕ} (u : SortedSample n) : ℝ :=
  (∑ i, dyadicCode (u.val i)) / (n : ℝ)

/-- A Borel decoder on each disjoint code image (positive sample sizes). -/
def CodeDecoding : Prop :=
  (∀ n > 0, Function.Injective (@codeAverage n) ∧ MeasurableSet (Set.range (@codeAverage n)) ∧
    ∃ g : Set.range (@codeAverage n) → SortedSample n, Measurable g ∧
      ∀ x, codeAverage (g x) = x.val) ∧
  ∀ n m : ℕ, 0 < n → 0 < m → n ≠ m → Disjoint (Set.range (@codeAverage n)) (Set.range (@codeAverage m))

lemma code_decoding (h : CodeIndependent) : CodeDecoding := by
  sorry

/-- Rational interval cover at scale 2⁻ᵐ. -/
def rationalCover (q : ℕ ≃ ℚ) (m : ℕ) : Set ℝ :=
  ⋃ j : ℕ, let w := (2 : ℝ) ^ (-(m + j + 2 : ℤ))
    Set.Ioo ((q j : ℝ) - w) ((q j : ℝ) + w)

/-- Countable intersection of the open rational covers. -/
def selectorTarget (q : ℕ ≃ ℚ) : Set ℝ := ⋂ m, rationalCover q m

/-- Uniformly small Borel dilation into a specified dense null G-delta set. -/
def BaireSelection (q : ℕ ≃ ℚ) : Prop :=
  MeasurableSet (selectorTarget q) ∧ IsGδ (selectorTarget q) ∧ Dense (selectorTarget q) ∧
  volume (selectorTarget q) = 0 ∧
  ∀ l > 0, ∃ s : ({u : Row l // ∀ i, u i ≠ 0} × Set.Ioi (0 : ℝ)) → ℝ,
    Measurable s ∧ ∀ x, |s x| < min x.2.val (1/2) ∧
      ∀ i, (1 + s x) * x.1.val i ∈ selectorTarget q

lemma borel_baire_selection (q : ℕ ≃ ℚ) : BaireSelection q := by
  sorry

/-- Lemma 1.5: dyadic coding, Lusin–Souslin decoding, and a Borel Baire selector. -/
theorem borel_feedback_selector (q : ℕ ≃ ℚ) :
    CodeOscillation ∧ CodeH2b ∧ CodeIndependent ∧ CodeDecoding ∧ BaireSelection q :=
  ⟨code_oscillation, code_h2b code_oscillation, code_independent, code_decoding code_independent,
    borel_baire_selection q⟩

end TensorEngine.BorelFeedback
