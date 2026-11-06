import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Probability.Independence.Basic
import TensorEngine.Proofs.RouteFlips.Gate

/-!
# Gaussian scores: the cutoff gap and the flip probability are linear in the step (p22 Lemmas 8, 9)

For i.i.d. `N(0, σ²)` scores the probability that the top-`k` cutoff gap is at most `x` is `Θ(x/σ)`,
and an independent Gaussian score step of size `r` flips the selection with probability
`Θ(min(r/σ, 1))`: the margin exponent is `β = 1`. Ties have probability zero, so the strict top-`k`
events below are the executed selection almost surely.
-/

namespace TensorEngine.RouteFlips

open MeasureTheory ProbabilityTheory Finset
open scoped NNReal

variable {E : ℕ} {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]

/-- The top-`k` cutoff gap of `s` is at most `x` (`s` has a strict top-`k` set whose `k`-th and
`(k+1)`-th scores are within `x`). -/
def GapLe (k : ℕ) (x : ℝ) (s : Fin E → ℝ) : Prop :=
  ∃ A : Finset (Fin E), StrictTopK k A s ∧ ∃ i ∈ A, ∃ j ∉ A, s i - s j ≤ x

/-- The step `u` changes the strict top-`k` selection of `s`. -/
def Flips (k : ℕ) (s u : Fin E → ℝ) : Prop :=
  ∃ A B : Finset (Fin E), StrictTopK k A s ∧ StrictTopK k B (s + u) ∧ A ≠ B

/-- A small cutoff gap is witnessed by two distinct score coordinates. -/
private theorem gapLe_exists_ne (k : ℕ) (x : ℝ) (s : Fin E → ℝ) (h : GapLe k x s) :
    ∃ i j : Fin E, i ≠ j ∧ |s i - s j| ≤ x := by
  obtain ⟨A, hA, i, hiA, j, hjA, hij⟩ := h
  refine ⟨i, j, ?_, ?_⟩
  · intro hEq
    subst j
    exact hjA hiA
  · rw [abs_of_nonneg]
    · exact hij
    · linarith [hA.2 i hiA j hjA]

private theorem diff_law (v : ℝ≥0) (s : Ω → Fin E → ℝ)
    (hmeas : ∀ i, Measurable fun ω => s ω i) (hind : iIndepFun (fun i ω => s ω i) μ)
    (hlaw : ∀ i, μ.map (fun ω => s ω i) = gaussianReal 0 v) (i j : Fin E) (hij : i ≠ j) :
    μ.map (fun ω => s ω i - s ω j) = gaussianReal 0 (2 * v) := by
  have hi : HasLaw (fun ω => s ω i) (gaussianReal 0 v) μ := ⟨(hmeas i).aemeasurable, hlaw i⟩
  have hj : HasLaw (fun ω => -s ω j) (gaussianReal 0 v) μ := by
    refine ⟨(hmeas j).neg.aemeasurable, ?_⟩
    change μ.map ((fun x : ℝ => -x) ∘ fun ω => s ω j) = _
    rw [← Measure.map_map measurable_neg (hmeas j), hlaw j, gaussianReal_map_neg, neg_zero]
  have hinde := (hind.indepFun hij).comp measurable_id measurable_neg
  change μ.map ((fun ω => s ω i) + ((fun x : ℝ => -x) ∘ fun ω => s ω j)) = _
  simpa [two_mul] using gaussianReal_add_gaussianReal_of_indepFun hinde hi hj

/-- Lemma 8, upper bound: `P(G ≤ x) ≤ E(E-1)/(2√π) · x/σ` (union bound over pairs; each difference is
`N(0, 2σ²)` with density at most `1/(2σ√π)`). -/
theorem gap_prob_le (k : ℕ) (v : ℝ≥0) (hv : 0 < v) (x : ℝ) (hx : 0 ≤ x) (s : Ω → Fin E → ℝ)
    (hmeas : ∀ i, Measurable fun ω => s ω i) (hind : iIndepFun (fun i ω => s ω i) μ)
    (hlaw : ∀ i, μ.map (fun ω => s ω i) = gaussianReal 0 v) :
    (μ {ω | GapLe k x (s ω)}).toReal ≤ E * (E - 1) / (2 * Real.sqrt π) * x / Real.sqrt v := by
  sorry

/-- Lemma 8, lower bound (1 ≤ k < E, 0 < x ≤ σ): `P(G ≤ x) ≥ c_E x/σ`,
`c_E = e^{-1}/(2π) · b0^{E-2}`, `b0 = e^{-2}/√(2π)`. If the constant is wrong, prove a correct explicit
one and change the statement accordingly (report it). -/
theorem gap_prob_ge (k : ℕ) (hk : 1 ≤ k) (hkE : k < E) (v : ℝ≥0) (hv : 0 < v) (x : ℝ) (hx : 0 < x)
    (hxσ : x ≤ Real.sqrt v) (s : Ω → Fin E → ℝ) (hmeas : ∀ i, Measurable fun ω => s ω i)
    (hind : iIndepFun (fun i ω => s ω i) μ) (hlaw : ∀ i, μ.map (fun ω => s ω i) = gaussianReal 0 v) :
    Real.exp (-1) / (2 * π) * (Real.exp (-2) / Real.sqrt (2 * π)) ^ (E - 2) * x / Real.sqrt v ≤
      (μ {ω | GapLe k x (s ω)}).toReal := by
  sorry

/-- Lemma 9, upper bound: a Gaussian step `u = r U`, `U ~ N(0, I_E)` independent of the scores, flips
with probability at most `E(E-1)√E/√π · r/σ`. -/
theorem flip_prob_le (k : ℕ) (v : ℝ≥0) (hv : 0 < v) (r : ℝ) (hr : 0 < r) (s U : Ω → Fin E → ℝ)
    (hsm : ∀ i, Measurable fun ω => s ω i) (hUm : ∀ i, Measurable fun ω => U ω i)
    (hind : iIndepFun (fun i ω => Sum.elim (s ω) (U ω) i) μ)
    (hslaw : ∀ i, μ.map (fun ω => s ω i) = gaussianReal 0 v)
    (hUlaw : ∀ i, μ.map (fun ω => U ω i) = gaussianReal 0 1) :
    (μ {ω | Flips k (s ω) (r • U ω)}).toReal ≤
      E * (E - 1) * Real.sqrt E / Real.sqrt π * r / Real.sqrt v := by
  sorry

/-- Lemma 9, lower bound (1 ≤ k < E): the flip probability is at least `q0 c_E min(r/σ, 1)`,
`q0 = e^{-1}/(2√π)`. -/
theorem flip_prob_ge (k : ℕ) (hk : 1 ≤ k) (hkE : k < E) (v : ℝ≥0) (hv : 0 < v) (r : ℝ) (hr : 0 < r)
    (s U : Ω → Fin E → ℝ) (hsm : ∀ i, Measurable fun ω => s ω i) (hUm : ∀ i, Measurable fun ω => U ω i)
    (hind : iIndepFun (fun i ω => Sum.elim (s ω) (U ω) i) μ)
    (hslaw : ∀ i, μ.map (fun ω => s ω i) = gaussianReal 0 v)
    (hUlaw : ∀ i, μ.map (fun ω => U ω i) = gaussianReal 0 1) :
    Real.exp (-1) / (2 * Real.sqrt π) *
        (Real.exp (-1) / (2 * π) * (Real.exp (-2) / Real.sqrt (2 * π)) ^ (E - 2)) *
        min (r / Real.sqrt v) 1 ≤
      (μ {ω | Flips k (s ω) (r • U ω)}).toReal := by
  sorry

end TensorEngine.RouteFlips
