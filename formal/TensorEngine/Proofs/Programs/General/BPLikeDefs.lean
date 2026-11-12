/- TP2's BP-like NETSOR⊤ programs (`defn:BPlike`, docs/papers/tp2.md §2.6 [F:157-165]) in the encoding of
   `gvarsT`, where every G-var is a matmul (an input G-var is the use of a matrix on a constant or earlier input).
   The readout matrices `rd` carry the readouts v; a G-var is odd in v iff it is a readout or a transposed use
   (`oddG`). Imported by `Generated/ProgramsAS.lean`; proofs in `Degenerate/BPLike.lean`. -/
import Mathlib.Data.Real.Basic

namespace TensorEngine.Programs

variable {M : ℕ}

/-- Negate the coordinates s with b s. -/
def flipB {k : ℕ} (b : ℕ → Bool) (u : Fin k → ℝ) : Fin k → ℝ := fun s => if b s then -u s else u s

/-- G-var s is odd in the readouts: a readout (its matrix is a readout matrix) or a transposed use. -/
def oddG (mat : ℕ → Fin M) (tr : ℕ → Bool) (rd : Fin M → Bool) (s : ℕ) : Bool := rd (mat s) || tr s

/-- The first K instructions are BP-like with readout matrices rd: readout matrices are used forward only, and
    negating the odd G-vars negates the input of a transposed use (TP2's condition 1) and fixes the input of a
    forward use (condition 2, weakened from "does not depend on v" to "even in v"). Condition 3 (readouts zero-mean,
    independent of the other inputs) holds by construction: readouts are G-vars of their own matrices. -/
def BPLike (mat : ℕ → Fin M) (tr : ℕ → Bool) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (rd : Fin M → Bool) (K : ℕ) :
    Prop :=
  ∀ k < K, (rd (mat k) = true → tr k = false) ∧
    ∀ u : Fin k → ℝ, φ k (flipB (oddG mat tr rd) u) = if tr k then -φ k u else φ k u

end TensorEngine.Programs
