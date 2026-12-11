import TensorEngine.Proofs.VardimPL.FeedbackContinuity
import TensorEngine.Proofs.VardimRate.BalancedProfile

open MeasureTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

/-- Class exponent (1.1), with integer powers in the denominators. -/
def exponent (D p q : ℕ) : ℝ :=
  min 1 (min (1 / ((p : ℝ) + 1) ^ (D / 2))
    (2 / (((q : ℝ) + 1) * ((p : ℝ) + 1) ^ ((D - 1) / 2))))

/-- Syntactic vector and scalar read sets in the padded instruction order. -/
structure Reads where
  vec : Finset ℕ
  scalar : Finset ℕ

/-- Explicit read sets are allowed to overapproximate semantic dependence. -/
def Reads.Respects (r : Reads) {k : ℕ} (f : (Fin k → ℝ) → (Fin k → ℝ) → ℝ) : Prop :=
  ∀ μ μ' u u', (∀ i : Fin k, i.val ∈ r.scalar → μ i = μ' i) →
    (∀ i : Fin k, i.val ∈ r.vec → u i = u' i) → f μ u = f μ' u'

/-- A Spec with one slot per moment or MatMul; unused vector slots have zero scaled input. -/
structure Program (C : Type) where
  spec : Spec C
  T : ℕ
  steps : Finset ℕ
  inputReads : ℕ → Reads
  momentReads : ℕ → Reads
  testReads : Reads
  testClass : C
  test : (Fin (T + T) → ℝ) → ℝ

namespace Program

variable {C : Type} (P : Program C)

/-- The real MatMul count, not the padded horizon. -/
def depth : ℕ := P.steps.card

/-- Backward closure of the test's scalar reads in the causal slot order. -/
def liveMoments : Finset ℕ :=
  (List.range P.T).reverse.foldl
    (fun live j => if j ∈ live then live ∪ (P.momentReads j).scalar else live) P.testReads.scalar

/-- The degree is raised only when a test-live moment reads the final real MatMul. -/
def outDegree (p q : ℕ) : ℕ :=
  if ∃ j ∈ P.liveMoments, ∃ t ∈ P.steps, (∀ s ∈ P.steps, s ≤ t) ∧ t ∈ (P.momentReads j).vec
  then max q p else q

/-- Valid padded syntax, jointly PL inputs and moments, and a PL test. -/
structure Valid (p q : ℕ) : Prop where
  steps_lt : ∀ k ∈ P.steps, k < P.T
  input : ∀ k < P.T, (P.inputReads k).Respects (fun μ u => P.spec.σ k * P.spec.φ k μ u)
  moment : ∀ k < P.T, (P.momentReads k).Respects (P.spec.ψ k)
  test : P.testReads.Respects (fun μ u => P.test (Fin.append μ u))
  input_vec : ∀ k < P.T, ∀ s ∈ (P.inputReads k).vec,
    s ∈ P.steps ∧ s < k ∧ P.spec.outputClass s = P.spec.inputClass k
  moment_vec : ∀ k < P.T, ∀ s ∈ (P.momentReads k).vec,
    s ∈ P.steps ∧ s < k ∧ P.spec.outputClass s = P.spec.momentClass k
  test_vec : ∀ s ∈ P.testReads.vec, s ∈ P.steps ∧ P.spec.outputClass s = P.testClass
  input_scalar : ∀ k < P.T, ∀ j ∈ (P.inputReads k).scalar, j < k
  moment_scalar : ∀ k < P.T, ∀ j ∈ (P.momentReads k).scalar, j < k
  test_scalar : ∀ j ∈ P.testReads.scalar, j < P.T
  padding : ∀ k < P.T, k ∉ P.steps → ∀ μ u, P.spec.σ k * P.spec.φ k μ u = 0
  regularity : ∃ L, FeedbackPLProgram P.spec P.T L p
  test_regularity : ∃ L, 0 ≤ L ∧ Limits.PseudoLipschitz P.test L q

variable [DecidableEq C]

/-- The shipped finite-width test average. -/
def average (n : C → ℕ) (W : WIdx P.spec n → ℝ) : ℝ :=
  ProgramsModes.classAverage P.spec P.T P.testClass n P.test W

/-- The shipped real-ratio limit, with scalar registers frozen to their causal expectations. -/
def center (ρ : C → ℝ) : ℝ := P.spec.classRowLimit P.T ρ P.testClass P.test

variable [Fintype C] [Nonempty C]

/-- The centered statistic at the profile's own ratios. -/
def deviation (n : C → ℕ) (W : WIdx P.spec n → ℝ) : ℝ :=
  P.average n W - P.center (VardimRate.minimumRatios n)

/-- The bad event probability. -/
def tail (ε : ℝ) (n : C → ℕ) : ℝ≥0∞ := law P.spec n {W | ε ≤ |P.deviation n W|}

end Program

/-- Admissible output labels are exactly the two cases in §1.1. -/
def OutputLabel (p q out : ℕ) : Prop := out = q ∨ out = max q p

/-- An eventual stretched bound on the balanced box. -/
def Upper {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]
    (P : Program C) (R β ε : ℝ) : Prop :=
  ∃ K > (0 : ℝ), ∃ a > (0 : ℝ), ∃ N : ℕ, ∀ n,
    Balanced n R (minDim n) → N ≤ minDim n →
    P.tail ε n ≤ ENNReal.ofReal (K * Real.exp (-(a * (minDim n : ℝ) ^ β)))

/-- A matching lower bound on the same box, with a prescribed exponent constant. -/
def Lower {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]
    (P : Program C) (R β a ε : ℝ) : Prop :=
  ∃ k > (0 : ℝ), ∃ N : ℕ, ∀ n,
    Balanced n R (minDim n) → N ≤ minDim n →
    ENNReal.ofReal (k * Real.exp (-(a * (minDim n : ℝ) ^ β))) ≤ P.tail ε n

end TensorEngine.VardimReal.BetaStar
