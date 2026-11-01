import TensorEngine.Proofs.Rates.UsedOnceDefs
import TensorEngine.Proofs.Programs.Gauss
import TensorEngine.Proofs.Rates.Gaussian
import TensorEngine.OpsReal

/-! Martingale orthogonality of the columns Ξ_j: for Δ_j measurable functions of the earlier columns,
E ms(Σ_j a_j Δ_j Ξ_j) = Σ_j a_j² E Δ_j² (`lintegral_ms_mix`) and E Δ_j² ms(Ξ_j) = E Δ_j² (`lintegral_sq_mul_ms`).
Both are lower integrals, so no integrability hypothesis appears. -/

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Rates

variable {n : ℕ}

theorem xiLaw_isProbabilityMeasure (n : ℕ) : ∀ k, IsProbabilityMeasure (xiLaw n k)
  | 0 => @Measure.dirac.isProbabilityMeasure (XSpace n 0) _ ()
  | k + 1 => by
      have := xiLaw_isProbabilityMeasure n k
      constructor
      show (xiLaw n k).prod (Programs.stdPi n) Set.univ = 1
      rw [← Set.univ_prod_univ, Measure.prod_prod, measure_univ, measure_univ, mul_one]

instance (n k : ℕ) : IsProbabilityMeasure (xiLaw n k) := xiLaw_isProbabilityMeasure n k

/-- Column j of Ξ (the j-th standard vector of the nested product). -/
def XSpace.col : {k : ℕ} → Fin k → XSpace n k → (Fin n → ℝ)
  | k + 1, j => if h : j.val = k then fun ξ => ξ.2 else fun ξ => XSpace.col ⟨j, by omega⟩ ξ.1

@[simp] theorem XSpace.col_last (k : ℕ) (ξ : XSpace n (k + 1)) : XSpace.col (Fin.last k) ξ = ξ.2 := by
  simp [XSpace.col]

@[simp] theorem XSpace.col_castSucc {k : ℕ} (j : Fin k) (ξ : XSpace n (k + 1)) :
    XSpace.col j.castSucc ξ = XSpace.col j ξ.1 := by
  have h' : j.val ≠ k := j.isLt.ne
  simp [XSpace.col, h']

theorem XSpace.measurable_col {k : ℕ} (j : Fin k) : Measurable (XSpace.col (n := n) j) := by
  induction k with
  | zero => exact j.elim0
  | succ k ih =>
    induction j using Fin.lastCases with
    | last =>
      have : XSpace.col (n := n) (Fin.last k) = fun ξ => ξ.2 := funext (XSpace.col_last k)
      rw [this]
      exact measurable_snd
    | cast j =>
      have : XSpace.col (n := n) j.castSucc = fun ξ => XSpace.col j ξ.1 :=
        funext (XSpace.col_castSucc j)
      rw [this]
      exact (ih j).comp measurable_fst

end TensorEngine.Rates
