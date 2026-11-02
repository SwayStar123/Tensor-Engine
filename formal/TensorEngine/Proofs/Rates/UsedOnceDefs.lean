import TensorEngine.Proofs.Limits.Defs
import TensorEngine.Proofs.Programs.Gauss

/-! Definitions of the used-once rate (`uo*`) and the ξ-space of the proof: programs in which each matrix is used
once (`Limits.gvars`, `Limits.progLaw`), inputs Lipschitz through one linear functional of the earlier G-vars; a
linear recursion at root scale (RMS) with the exact variance of the ideal program. -/

open MeasureTheory

noncomputable section

namespace TensorEngine.Rates

open Limits

/-! ### Programs with every matrix used once -/

section UsedOnce

variable (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (Lφ : ℕ → ℝ) (w : (k : ℕ) → Fin k → ℝ)

/-- G_k = E φ_k(Z)², Z_j ~ N(0, v_j) independent, v = `progVar` (the limit mean square of instruction k's input). -/
def uoG (k : ℕ) : ℝ := gaussIter k (progVar σ φ k) (fun u => φ k u ^ 2)

/-- Var φ_k(Z)² under the same law. -/
def uoVar (k : ℕ) : ℝ := gaussIter k (progVar σ φ k) (fun u => φ k u ^ 4) - uoG σ φ k ^ 2

/-- √n × the L² bound on rms(x^k) − √G_k, from √n × the L² bounds e_j on r̂_j − r*_j (j < k): the propagated
    part Lφ_k (Σ_j w_kj² e_j²)^½ (ℓ²(rows) triangle inequality, martingale orthogonality of the columns) plus the
    ideal program's own fluctuation (Var_k / G_k)^½ (x / 0 = 0: G_k = 0 forces x*^k = 0 a.s.). -/
def uoX (k : ℕ) (e : Fin k → ℝ) : ℝ :=
  Lφ k * Real.sqrt (∑ j, w k j ^ 2 * e j ^ 2) + Real.sqrt (uoVar σ φ k / uoG σ φ k)

/-- √n × the L² bounds on r̂_j − r*_j, j < k (r̂_j = |σ_j| rms(x^j), r*_j = √v_j): e_k = |σ_k| X_k. -/
def uoE : (k : ℕ) → Fin k → ℝ
  | 0 => Fin.elim0
  | k + 1 => Fin.snoc (α := fun _ => ℝ) (uoE k) (|σ k| * uoX σ φ Lφ w k (uoE k))

/-- √n × the L² bound on rms(Σ_j a_j g^j) − (Σ_j a_j² v_j)^½ for a fixed readout a (j < k): the G-var output of
    instruction k − 1 is a = e_(k−1); the residual stream is a = `cf c`. -/
def uoRead (k : ℕ) (a : Fin k → ℝ) : ℝ :=
  Real.sqrt (∑ j, a j ^ 2 * uoE σ φ Lφ w k j ^ 2) + Real.sqrt (2 * ∑ j, a j ^ 2 * (progVar σ φ k j : ℝ))

end UsedOnce

/-! ### The ξ-space: the columns of the matrices as independent standard vectors -/

/-- Sample space of k independent standard vectors Ξ_0, ..., Ξ_(k-1) ∈ ℝⁿ, nested like `PSpace`. -/
def XSpace (n : ℕ) : ℕ → Type
  | 0 => Unit
  | k + 1 => XSpace n k × (Fin n → ℝ)

/-- Its σ-algebra (the product σ-algebra, recursively). -/
@[instance_reducible]
def XSpace.measurableSpace (n : ℕ) : (k : ℕ) → MeasurableSpace (XSpace n k)
  | 0 => (inferInstance : MeasurableSpace Unit)
  | k + 1 => @Prod.instMeasurableSpace _ _ (XSpace.measurableSpace n k) MeasurableSpace.pi

instance (n k : ℕ) : MeasurableSpace (XSpace n k) := XSpace.measurableSpace n k

/-- The law of the columns: independent, each `Programs.stdPi n`. -/
def xiLaw (n : ℕ) : (k : ℕ) → Measure (XSpace n k)
  | 0 => Measure.dirac ()
  | k + 1 => (xiLaw n k).prod (Programs.stdPi n)

instance xiLaw_isProbabilityMeasure (n : ℕ) : ∀ k, IsProbabilityMeasure (xiLaw n k)
  | 0 => (inferInstance : IsProbabilityMeasure (Measure.dirac ()))
  | k + 1 => by
      have := xiLaw_isProbabilityMeasure n k
      exact (inferInstance : IsProbabilityMeasure ((xiLaw n k).prod (Programs.stdPi n)))

/-! ### Unfolding and sign lemmas -/

section UsedOnce

variable (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (Lφ : ℕ → ℝ) (w : (k : ℕ) → Fin k → ℝ)

theorem uoE_succ_last (k : ℕ) :
    uoE σ φ Lφ w (k + 1) (Fin.last k) = |σ k| * uoX σ φ Lφ w k (uoE σ φ Lφ w k) := by
  simp [uoE]

theorem uoE_succ_castSucc (k : ℕ) (j : Fin k) :
    uoE σ φ Lφ w (k + 1) j.castSucc = uoE σ φ Lφ w k j := by
  simp [uoE]

theorem uoX_nonneg {k : ℕ} (hL : 0 ≤ Lφ k) (e : Fin k → ℝ) : 0 ≤ uoX σ φ Lφ w k e :=
  add_nonneg (mul_nonneg hL (Real.sqrt_nonneg _)) (Real.sqrt_nonneg _)

theorem uoE_nonneg (hL : ∀ k, 0 ≤ Lφ k) (k : ℕ) (j : Fin k) : 0 ≤ uoE σ φ Lφ w k j := by
  induction k with
  | zero => exact j.elim0
  | succ k ih =>
    induction j using Fin.lastCases with
    | last => rw [uoE_succ_last]; exact mul_nonneg (abs_nonneg _) (uoX_nonneg σ φ Lφ w (hL k) _)
    | cast j => rw [uoE_succ_castSucc]; exact ih j

end UsedOnce

end TensorEngine.Rates
