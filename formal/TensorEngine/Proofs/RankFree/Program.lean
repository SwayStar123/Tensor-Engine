import TensorEngine.Proofs.Programs.Measurable.Limit
import TensorEngine.Proofs.Programs.NoRank.Zdot
import TensorEngine.Proofs.Programs.Rate.CvI
import TensorEngine.Proofs.Programs.Rate.Fast

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.RankFree

abbrev Row (k : ℕ) := Fin k → ℝ
abbrev Kernel (k l : ℕ) := Row k × Row l → ℝ
abbrev Draw (M n : ℕ) := Idx M n → ℝ

/-- The number of scalar instructions available after the first k matrix uses. -/
def count (L : ℕ) (stage : ℕ → ℕ) (k : ℕ) : ℕ :=
  ((Finset.range L).filter fun l => stage l ≤ k).card

/-- A square program with any number of scalar instructions between matrix uses. -/
structure Program (M K L : ℕ) where
  mat : ℕ → Fin M
  tr : ℕ → Bool
  stage : ℕ → ℕ
  ordered : Monotone stage
  terminal : ∀ l < L, stage l ≤ K
  φ : (k : ℕ) → Kernel k (count L stage k)
  scalar : (l : ℕ) → Kernel (stage l) l ⊕ (Row l → ℝ)

variable {M K L : ℕ} (P : Program M K L)

/-- Empirical averaging along the width axis. -/
def avg {n : ℕ} (x : Fin n → ℝ) : ℝ := (∑ i, x i) / n

/-- Truncate a row or pad it with zeros. -/
def read {k : ℕ} (u : Row k) (a : ℕ) : Row a := fun j => eg u j

/-- Evaluate scalar instructions in order using a supplied moment evaluator. -/
def Program.scalars (k : ℕ) (μ : (l : ℕ) → (Row (P.stage l) → ℝ) → ℝ) (l : ℕ) : ℝ :=
  if l < count L P.stage k then
    let θ : Row l := fun a => scalars k μ a
    match P.scalar l with
    | .inl f => μ l (fun u => f (u, θ))
    | .inr f => f θ
  else 0
termination_by l
decreasing_by exact a.isLt

/-- Scalars evaluated on the first k executed columns. -/
def Program.emp {n k : ℕ} (G : Fin n → Row k) : ℕ → ℝ :=
  P.scalars k fun l f => avg fun i => f (read (G i) (P.stage l))

/-- Causal feedback input map used by GenX. -/
def Program.input : GenX.InMap := fun k G i => if k < K then P.φ k (G i, fun l => P.emp G l) else 0

/-- Gates successively frozen at the regression-law scalar limits. -/
def Program.frozen : (k : ℕ) → (a : ℕ) → Row a → ℝ
  | 0 => fun _ _ => 0
  | k + 1 => fun a u =>
    if a = k then P.φ a (u, fun l => P.scalars k
      (fun b f => ∫ v, f (read v (P.stage b)) ∂(Measurable.limLaw P.mat P.tr 1 (frozen k) 1 k)) l)
    else frozen k a u

/-- Regression population law of the first k columns. -/
def Program.law (k : ℕ) : Measure (Row k) :=
  Measurable.limLaw P.mat P.tr 1 (P.frozen k) 1 k

/-- Scalar register values at the population law through stage k. -/
def Program.star (k : ℕ) : ℕ → ℝ :=
  P.scalars k fun l f => ∫ u, f (read u (P.stage l)) ∂(P.law k)

/-- Evaluation of a gate with an external scalar tuple. -/
def Program.atParams (θ : Row L) : GenX.InMap :=
  fun k G i => P.φ k (G i, read θ (count L P.stage k))

/-- Feedback execution. -/
abbrev Program.rows (k n : ℕ) (W : Draw M n) := GenX.gvarsT P.mat P.tr P.input n k W

/-- Moment-free execution on the same Gaussian matrices. -/
abbrev Program.frozenRows (k n : ℕ) (W : Draw M n) :=
  GenX.gvarsT P.mat P.tr (Measurable.rowX 1 (P.frozen K)) n k W

/-- Regression innovation variance of a matrix use. -/
def Program.pivot (k : ℕ) : ℝ := Measurable.qStar P.mat P.tr 1 (P.frozen K) (P.law k)

abbrev RatePred := (ℕ → ℝ≥0∞) → Prop
abbrev Conv (I : RatePred) {M : ℕ} := Rate.CvI I (matsLaw M)

/-- Terminal or prefix test average and its population expectation converge in the chosen rate. -/
def Program.testCv (I : RatePred) (k : ℕ) (f : Kernel k (count L P.stage k)) : Prop :=
  Conv I (fun n W => avg fun i => f (P.rows k n W i, fun l => P.emp (P.rows k n W) l))
    (∫ u, f (u, fun l => P.star k l) ∂(P.law k))

/-- All scalar registers available at stage k converge to their population values. -/
def Program.scalarCv (I : RatePred) (k : ℕ) : Prop :=
  ∀ l < count L P.stage k, Conv I (fun n W => P.emp (P.rows k n W) l) (P.star k l)

/-- Mean squared Euclidean row distance to the frozen execution goes to zero. -/
def Program.frozenCv (I : RatePred) (k : ℕ) : Prop :=
  Conv I (fun n W => avg fun i => ∑ j, (P.rows k n W i j - P.frozenRows k n W i j) ^ 2) 0

end TensorEngine.Programs.RankFree
