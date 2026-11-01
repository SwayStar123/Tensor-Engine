/- Exact execution of arbitrary finite rectangular shapes through the existing square evaluator.
   The input map is unrestricted: it can compute scalar moments from the ragged history. -/
import TensorEngine.Proofs.Programs.FiniteTypes.Crop

open Finset

noncomputable section

namespace TensorEngine.Programs.FiniteTypes

/-- The earlier rectangular outputs, each with its own actual dimension. -/
abbrev RectHistory (outDim : ℕ → ℕ) (k : ℕ) := (t : Fin k) → Fin (outDim t) → ℝ

/-- An input vector may depend on the complete earlier rectangular history. -/
abbrev RectInputs (inDim outDim : ℕ → ℕ) := (k : ℕ) → RectHistory outDim k → Fin (inDim k) → ℝ

/-- Direct rectangular execution, using `Ops.linear` at each instruction. A transposed use is
    represented by the transpose of its original matrix in `A`; its normalizing factor is in `c`. -/
def rectRun (inDim outDim : ℕ → ℕ) (c : ℕ → ℝ) (X : RectInputs inDim outDim)
    (A : (k : ℕ) → Fin (outDim k) → Fin (inDim k) → ℝ) : (k : ℕ) → RectHistory outDim k
  | 0 => fun t => t.elim0
  | k + 1 => fun t => Fin.lastCases (motive := fun t : Fin (k + 1) => Fin (outDim t) → ℝ)
      (Ops.linear (c k) (A k) (X k (rectRun inDim outDim c X A k)))
      (fun s => rectRun inDim outDim c X A k s) t

variable {inDim outDim : ℕ → ℕ → ℕ}

/-- Read only the actual output coordinates of each prior instruction. -/
def readHistory (eo : ∀ n k, Fin (outDim n k) ↪ Fin n) {n k : ℕ}
    (G : Fin n → Fin k → ℝ) : RectHistory (outDim n) k := fun t j => G (eo n t j) t

/-- Square execution adapter. The extra `sqrt n` cancels the square engine's built-in factor. -/
def squareInput (eo : ∀ n k, Fin (outDim n k) ↪ Fin n)
    (ei : ∀ n k, Fin (inDim n k) ↪ Fin n) (c : ℕ → ℕ → ℝ)
    (X : ∀ n, RectInputs (inDim n) (outDim n)) : GenX.InMap :=
  fun {n} k G i => (Real.sqrt n * c n k) * pad (ei n k) (X n k (readHistory eo G)) i

/-- Cropped instruction matrices. Forward and transposed instructions use the same raw `W`. -/
def stepMatrix {M n : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool)
    (eo : ∀ n k, Fin (outDim n k) ↪ Fin n) (ei : ∀ n k, Fin (inDim n k) ↪ Fin n)
    (W : Idx M n → ℝ) (k : ℕ) : Fin (outDim n k) → Fin (inDim n k) → ℝ :=
  fun i j => if tr k then W (mat k, ei n k j, eo n k i) else W (mat k, eo n k i, ei n k j)

/-- **Exact rectangular execution encoding.** Every actual rectangular output is the corresponding
    crop of the square execution, for arbitrary finite shapes, nonlinear inputs, and transpose reuse. -/
theorem rectRun_eq_crop {M n : ℕ} (hn : 0 < n) (mat : ℕ → Fin M) (tr : ℕ → Bool)
    (eo : ∀ n k, Fin (outDim n k) ↪ Fin n) (ei : ∀ n k, Fin (inDim n k) ↪ Fin n)
    (c : ℕ → ℕ → ℝ) (X : ∀ n, RectInputs (inDim n) (outDim n)) (W : Idx M n → ℝ) (K : ℕ) :
    readHistory eo (GenX.gvarsT mat tr (squareInput eo ei c X) n K W) =
      rectRun (inDim n) (outDim n) (c n) (X n) (stepMatrix mat tr eo ei W) K := by
  induction K with
  | zero => exact funext fun t => t.elim0
  | succ k ih =>
    funext t j
    induction t using Fin.lastCases with
    | last =>
      simp only [readHistory, GenX.gvarsT, Fin.snoc_last, rectRun, Fin.lastCases_last]
      have hx : GenX.xin (squareInput eo ei c X)
          (GenX.gvarsT mat tr (squareInput eo ei c X) n k W) k =
          fun i => (Real.sqrt n * c n k) * pad (ei n k)
            (X n k (rectRun (inDim n) (outDim n) (c n) (X n) (stepMatrix mat tr eo ei W) k)) i := by
        unfold GenX.xin
        rw [dite_eq_left le_rfl]
        change (fun i => (Real.sqrt n * c n k) * pad (ei n k)
          (X n k (readHistory eo (GenX.gvarsT mat tr (squareInput eo ei c X) n k W))) i) = _
        rw [ih]
      rw [hx]
      cases ht : tr k
      · have hA : stepMatrix mat tr eo ei W k = fun r s => blk W (mat k) (eo n k r) (ei n k s) := by
          funext r s
          simp [stepMatrix, ht, blk]
        rw [hA]
        exact linear_pad hn (eo n k) (ei n k) (blk W (mat k)) _ (c n k) j
      · have hA : stepMatrix mat tr eo ei W k = fun r s => blk W (mat k) (ei n k s) (eo n k r) := by
          funext r s
          simp [stepMatrix, ht, blk]
        rw [hA]
        exact linearT_pad hn (eo n k) (ei n k) (blk W (mat k)) _ (c n k) j
    | cast t =>
      simpa only [readHistory, GenX.gvarsT, Fin.snoc_castSucc, rectRun, Fin.lastCases_castSucc, Fin.val_castSucc] using
        congrFun (congrFun ih t) j

#print axioms rectRun_eq_crop

end TensorEngine.Programs.FiniteTypes
