import TensorEngine.Proofs.Programs.Gauss
import Mathlib.Probability.Kernel.CondDistrib
import Mathlib.Data.Matrix.Mul

open MeasureTheory ProbabilityTheory
open scoped Matrix

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

variable {A X : Type*} [Fintype A] [DecidableEq A] [MeasurableSpace X]

/-- Linear query coefficients can depend on the mark and the observations strictly before the query. -/
structure Queries (A X : Type*) [MeasurableSpace X] where
  coeff : (k : ℕ) → X × (Fin k → ℝ) → A → ℝ
  measurable_coeff : ∀ k, Measurable (coeff k)

def observe (q : Queries A X) (x : X) (Y : A → ℝ) : (k : ℕ) → Fin k → ℝ
  | 0 => Fin.elim0
  | k + 1 =>
    let s := observe q x Y k
    Fin.snoc s (dotProduct (q.coeff k (x, s)) Y)

/-- Skip zero innovations; the projection does not use the matrix mean. -/
def projection (q : Queries A X) (x : X) : (k : ℕ) → (Fin k → ℝ) → Matrix A A ℝ
  | 0, _ => 0
  | k + 1, s =>
    let past := s ∘ Fin.castSucc
    let P := projection q x k past
    let u := q.coeff k (x, past)
    let d := u - P.mulVec u
    P + (dotProduct d d)⁻¹ • Matrix.vecMulVec d d

def residual (q : Queries A X) (x : X) (k : ℕ) (s : Fin k → ℝ) : Matrix A A ℝ :=
  1 - projection q x k s

/-- Reconstruction of PG uses the actual observations and holds the mark, mean and noise scale fixed. -/
def measuredPart (q : Queries A X) (x : X) (m : A → ℝ) (b : ℝ) :
    (k : ℕ) → (Fin k → ℝ) → A → ℝ
  | 0, _ => 0
  | k + 1, s =>
    let past := s ∘ Fin.castSucc
    let g := measuredPart q x m b k past
    let u := q.coeff k (x, past)
    let d := (residual q x k past).mulVec u
    g + (((s (Fin.last k) - dotProduct u m) / b - dotProduct u g) /
      dotProduct d d) • d

lemma measurable_projection (q : Queries A X) (k : ℕ) :
    Measurable fun (z : X × (Fin k → ℝ)) (i j : A) => projection q z.1 k z.2 i j := by
  sorry

lemma projection_spec (q : Queries A X) (x : X) (k : ℕ) (s : Fin k → ℝ) :
    let P := projection q x k s
    P.transpose = P ∧ P * P = P ∧
      ∀ H : A → ℝ, P.mulVec H = 0 ↔
        ∀ i : Fin k, dotProduct (q.coeff i (x, s ∘ Fin.castLE i.isLt.le)) H = 0 := by
  sorry

lemma measurable_observe (q : Queries A X) (k : ℕ) :
    Measurable fun z : X × (A → ℝ) => observe q z.1 z.2 k := by
  sorry

lemma measurable_measuredPart (q : Queries A X) (b : ℝ) (k : ℕ) :
    Measurable fun z : X × (A → ℝ) × (Fin k → ℝ) => measuredPart q z.1 z.2.1 b k z.2.2 := by
  sorry

/-- One fixed unit direction in the residual space splits off an independent scalar Gaussian. -/
lemma gaussian_orthogonal_split (Q : Matrix A A ℝ) (hQ : Q.transpose = Q) (hQQ : Q * Q = Q)
    (u : A → ℝ) (hu : Q.mulVec u = u) (hunit : dotProduct u u = 1) :
    (fun G => dotProduct u G) ⟂ᵢ[stdG A] (fun G => (Q - Matrix.vecMulVec u u).mulVec G) ∧
      (stdG A).map (dotProduct u) = gaussianReal 0 1 := by
  sorry

lemma measuredPart_eq (q : Queries A X) (x : X) (m G : A → ℝ) {b : ℝ} (hb : 0 < b) (k : ℕ) :
    let s := observe q x (m + b • G) k
    measuredPart q x m b k s = (projection q x k s).mulVec G := by
  sorry

/-- The adaptive posterior on a slice with mark and entire base matrix mean fixed. -/
theorem adaptive_gaussian (q : Queries A X) (x : X) (m : A → ℝ) {b : ℝ} (hb : 0 < b) (k : ℕ) :
    let s := fun G => observe q x (m + b • G) k
    ∀ᵐ h ∂(stdG A).map s, condDistrib id s (stdG A) h =
      (stdG A).map fun Z => measuredPart q x m b k h + (residual q x k h).mulVec Z := by
  sorry

/-- Any finite shift in a realised residual space leaves the same observations. -/
lemma observe_add_residual (q : Queries A X) (x : X) (Y H : A → ℝ) (k : ℕ) :
    observe q x (Y + (residual q x k (observe q x Y k)).mulVec H) k = observe q x Y k := by
  sorry

end TensorEngine.Programs.OuterNG.Transcript
