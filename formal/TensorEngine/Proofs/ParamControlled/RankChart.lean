-- owner: S-G5b
import TensorEngine.Proofs.ParamControlled.RankRelations
import TensorEngine.Proofs.Programs.NonSmooth.ExactPW

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open NonSmooth

variable {M : ℕ} (p : Spec M) {n : ℕ}

/-- Solve the starred affine coordinate when its pivot is nonzero. -/
def chartCoordinate (i : Fin n) (k : ℕ) (E : Fin n → Fin k → ℝ)
    (y : Fin k → ℝ) (c : Fin n → ℝ) : ℝ :=
  if p.pivotStar k = 0 then c i
  else (NonSmooth.newCoord p.mat p.tr p.σ p.φ p.ψ k i E c -
    p.row (k+1) (Fin.snoc y 0) (Fin.last k)) / p.pivotStar k

/-- At a nondegenerate limit coordinate, the fresh entry must move the resampled coordinate. -/
def chartGood (i : Fin n) (k : ℕ) : Set (Fin n → Fin k → ℝ) :=
  {E | k < p.K ∧ (p.pivotStar k ≠ 0 →
    NonSmooth.newCoord p.mat p.tr p.σ p.φ p.ψ k i E (Function.update 0 i 1) ≠
    NonSmooth.newCoord p.mat p.tr p.σ p.φ p.ψ k i E (Function.update 0 i 0))}

/-- Exclude prior bad columns, zero fresh slopes, broken exact relations and exceptional limit rows. -/
def chartBad (β : ℕ → ℕ → ℝ) : (k : ℕ) → Set (Fin n → Fin k → ℝ)
  | 0 => ∅
  | k + 1 => {E | initCol E ∈ chartBad β k ∨ ∃ i, initCol E ∉ chartGood p i k ∨
      (p.pivotStar k = 0 ∧
        ¬ RelAt p.mat p.tr β k (resGen p.mat p.tr (xM p.σ p.φ p.ψ) (k+1) E i)) ∨
      (p.pivotStar k = 0 ∧ ¬ RelAt p.mat p.tr β k
        (p.row (k+1) (colRow (chartCoordinate p i) (k+1) E)))}

/-- Each constructed row maps back to the executed row outside the chart failure set. -/
lemma chartRow_exact (β : ℕ → ℕ → ℝ) {u : ℕ} (hu : u ≤ p.K)
    (E : Fin n → Fin u → ℝ) (hE : E ∉ chartBad (n := n) p β u) (i : Fin n) :
    p.row u (colRow (chartCoordinate p i) u E) = resGen p.mat p.tr (xM p.σ p.φ p.ψ) u E i := by
  sorry

/-- The triangular chart is Borel in its three arguments. -/
lemma chartCoordinate_measurable (hA : p.Global) (i : Fin n) (k : ℕ) :
    Measurable fun x : (Fin n → Fin k → ℝ) × (Fin k → ℝ) × (Fin n → ℝ) =>
      chartCoordinate p i k x.1 x.2.1 x.2.2 := by
  sorry

lemma chartGood_measurable (hA : p.Global) (i : Fin n) (k : ℕ) :
    MeasurableSet (chartGood p i k) := by
  sorry

/-- The good-column predicate guarantees a nonzero affine slope on a fresh entry. -/
lemma chartCoordinate_affine (i : Fin n) (k : ℕ) (E : Fin n → Fin k → ℝ)
    (hE : E ∈ chartGood p i k) (y : Fin k → ℝ) :
    ∃ j : Fin n, ∀ c : Fin n → ℝ, ∃ a b : ℝ, a ≠ 0 ∧
      ∀ x, chartCoordinate p i k E y (Function.update c j x) = a * x + b := by
  sorry

lemma chart_allGood (β : ℕ → ℕ → ℝ) (i : Fin n) :
    ∀ k (E : Fin n → Fin k → ℝ), E ∉ chartBad p β k → E ∈ allGood (chartGood p i) k
  | 0, _, _ => Set.mem_univ _
  | k+1, E, hE => by
    simp only [chartBad, Set.mem_ofPred_eq, not_or, not_exists] at hE
    exact ⟨chart_allGood β i k _ hE.1, not_not.mp (hE.2 i).1⟩

/-- Null sets are avoided on all good columns, independently of the chart relation exclusions. -/
lemma chartRow_null_good (hA : p.Global) (i : Fin n) (u : ℕ)
    (N : Set (Fin u → ℝ)) (hN : MeasurableSet N) (hnull : stdPi u N = 0) :
    Limits.weightLaw n u {E | E ∈ allGood (chartGood p i) u ∧ colRow (chartCoordinate p i) u E ∈ N} = 0 :=
  colRow_null (chartCoordinate_measurable p hA i) (chartGood_measurable p hA i)
    (chartCoordinate_affine p i) u N hN hnull

/-- Outside the complete chart exception we can apply the good-column null estimate. -/
lemma chartRow_null (hA : p.Global) (β : ℕ → ℕ → ℝ) (u : ℕ)
    (i : Fin n) (N : Set (Fin u → ℝ)) (hN : MeasurableSet N) (hnull : stdPi u N = 0) :
    Limits.weightLaw n u {E | E ∉ chartBad (n := n) p β u ∧ colRow (chartCoordinate p i) u E ∈ N} = 0 := by
  have hsub : {E | E ∉ chartBad (n := n) p β u ∧ colRow (chartCoordinate p i) u E ∈ N} ⊆
      {E | E ∈ allGood (chartGood p i) u ∧ colRow (chartCoordinate p i) u E ∈ N} := by
    intro E hE
    exact ⟨chart_allGood p β i u E hE.1, hE.2⟩
  exact le_antisymm ((measure_mono hsub).trans_eq (chartRow_null_good p hA i u N hN hnull)) bot_le

end TensorEngine.Programs.GenX.ParamControlled
