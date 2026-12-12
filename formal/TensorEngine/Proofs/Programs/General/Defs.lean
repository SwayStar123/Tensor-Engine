/- Matrix classes, Euclidean dot products and row lookups for NETSOR⊤. -/
import Mathlib.Probability.Moments.Basic

noncomputable section

namespace TensorEngine.Programs

variable {M : ℕ}

/-- The class of instruction s: its matrix and its orientation (2 w for forward, 2 w + 1 for transposed). -/
def cls (mat : ℕ → Fin M) (tr : ℕ → Bool) (s : ℕ) : Fin (2 * M) :=
  ⟨2 * (mat s : ℕ) + (if tr s then 1 else 0), by have := (mat s).isLt; split <;> omega⟩

/-- The class of the forward uses of matrix w. -/
def fClass (w : Fin M) : Fin (2 * M) := ⟨2 * (w : ℕ), by have := w.isLt; omega⟩

/-- The class of the transposed uses of matrix w. -/
def bClass (w : Fin M) : Fin (2 * M) := ⟨2 * (w : ℕ) + 1, by have := w.isLt; omega⟩

/-- The class opposite to instruction s's (same matrix, other orientation). -/
def oppClass (mat : ℕ → Fin M) (tr : ℕ → Bool) (s : ℕ) : Fin (2 * M) :=
  if tr s then fClass (mat s) else bClass (mat s)

/-- The Euclidean dot product. -/
def dot {n : ℕ} (u v : Fin n → ℝ) : ℝ := ∑ i, u i * v i

/-- Row-state lookup by a natural index (0 beyond the stage). -/
def sg {k : ℕ} (S : Fin k → Fin 2 → ℝ) (q : Fin 2) (s : ℕ) : ℝ := if hs : s < k then S ⟨s, hs⟩ q else 0

/-- A row read by natural indices (0 beyond its length). -/
def eg {k : ℕ} (e : Fin k → ℝ) (s : ℕ) : ℝ := if hs : s < k then e ⟨s, hs⟩ else 0

variable (mat : ℕ → Fin M)

/-- The matrix of instruction s is used again before the horizon K. -/
abbrev usedLater (K s : ℕ) : Prop := ∃ j ∈ Finset.Ioo s K, mat j = mat s

end TensorEngine.Programs
