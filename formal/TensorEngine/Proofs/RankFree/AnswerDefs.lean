-- owner: S-G5rf
import Mathlib.Data.Nat.Factorial.DoubleFactorial
import TensorEngine.Proofs.RankFree.Program
import TensorEngine.Proofs.StableDegree.Moments.Det

open Finset MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)



/-- T2.1 ceiling with the repository’s larger moment factor and zero-based indexing. -/
def answerBound (s r : ℕ) : ℝ := ((s : ℝ) + 1) ^ (2 * r) *
  ((Nat.doubleFactorial (2 * r - 1) : ℝ) + s + 1)

/-- Width-independent tail constant from T2.1. -/
def answerTail (s r p : ℕ) : ℝ≥0∞ :=
  if p = 0 then 1 else
    (p : ℝ≥0∞) ^ (2 * p + 1) * 2 ^ (2 * p) * (Nat.doubleFactorial (4 * p * r - 1) : ℝ≥0∞) +
      2 * s * 2 ^ (p * r) * (Nat.factorial (p * r) : ℝ≥0∞)

variable {M n K : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : GenX.InMap)

/-- Projected innovation before masking out a zero residual. -/
def unmaskedAnswer (s : ℕ) (E : Fin n → Row K) : Row n :=
  let G := GenX.resGen mat tr X s (fun i j => eg (E i) j)
  GenX.projOut mat tr X G (oppClass mat tr s) s (GenX.colOf E s)

/-- Realized column tail on the matrix draw. -/
def answerEvent (s r : ℕ) : Set (Draw M n) :=
  {W | answerBound s r < mom (2 * r) (GenX.colOf (GenX.ansR mat tr X K W) s)}

/-- Unmasked column tail on the independent-innovation draw. -/
def unmaskedEvent (s r : ℕ) : Set (Fin n → Row K) :=
  {E | answerBound s r < mom (2 * r) (unmaskedAnswer mat tr X s E)}

end TensorEngine.Programs.RankFree
