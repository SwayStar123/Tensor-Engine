/- Definitions the Gaussian-conditioning claims are stated about (imported by `Generated/Gaussian.lean`):
   the law of an n × m matrix with iid N(0, v) entries (the same nested product measure as
   `Limits.weightLaw`, which is the case v = 1), and the orthogonal-complement projection
   P^⊥ = I - X (Xᵀ X)⁻¹ Xᵀ of the column span of X. No proofs here; they are in
   `Proofs/Gaussian/Basic.lean` and `Proofs/Gaussian.lean`. -/
import TensorEngine.MathSubset
import Mathlib.Probability.Distributions.Gaussian.HasGaussianLaw.Basic
import Mathlib.Probability.Distributions.Gaussian.HasGaussianLaw.Independence
import Mathlib.MeasureTheory.Constructions.Pi
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.Analysis.Matrix.MeasurableSpace
import TensorEngine.OpsReal

open MeasureTheory ProbabilityTheory Matrix

noncomputable section

namespace TensorEngine.GaussianCond

/-- Law of an n × m matrix W (as `Fin n → Fin m → ℝ`, the weight type of `Ops.linear`) with iid N(0, v)
    entries: a product measure over rows of product measures over columns. -/
def law (n m : ℕ) (v : NNReal) : Measure (Fin n → Fin m → ℝ) :=
  Measure.pi fun _ : Fin n => Measure.pi fun _ : Fin m => gaussianReal 0 v

/-- The projection onto the orthogonal complement of the column span of X (an m × k matrix):
    P^⊥ = I - X (Xᵀ X)⁻¹ Xᵀ. (When Xᵀ X is invertible, X (Xᵀ X)⁻¹ Xᵀ is the orthogonal projection onto
    the span of X's columns.) -/
def perp {m k : ℕ} (X : Matrix (Fin m) (Fin k) ℝ) : Matrix (Fin m) (Fin m) ℝ :=
  1 - X * (Xᵀ * X)⁻¹ * Xᵀ

end TensorEngine.GaussianCond
