/- TP2's BP-like NETSOR⊤ programs (`defn:BPlike`, docs/papers/tp2.md §2.6 [F:157-165]) in the encoding of
   `gvarsT`, where every G-var is a matmul (an input G-var is the use of a matrix on a constant or earlier input).
   The readout matrices `rd` carry the readouts v; a G-var is odd in v iff it is a readout or a transposed use
   (`oddG`). Also two witness programs (`witMat`, …; `wit2Mat`, …). Imported by `Generated/ProgramsAS.lean`; proofs in
   `Degenerate/BPLike.lean`, `Degenerate/BPLikeWitness.lean`. -/
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import TensorEngine.Proofs.Programs.General.Defs

noncomputable section

namespace TensorEngine.Programs

variable {M : ℕ}

/-- Negate the coordinates s with b s. -/
def flipB {k : ℕ} (b : ℕ → Bool) (u : Fin k → ℝ) : Fin k → ℝ := fun s => if b s then -u s else u s

/-- G-var s is odd in the readouts: a readout (its matrix is a readout matrix) or a transposed use. -/
def oddG (mat : ℕ → Fin M) (tr : ℕ → Bool) (rd : Fin M → Bool) (s : ℕ) : Bool := rd (mat s) || tr s

/-- A sufficient G-var-level form of BP-like for the first K instructions, with readout matrices rd: readout
    matrices are used forward only, and as an identity of φ_k on all u ∈ ℝ^k, negating the odd G-vars jointly
    negates the input of a transposed use (TP2's condition 1) and fixes the input of a forward use (condition 2,
    weakened from "does not depend on v" to "even in v"). It is not TP2's semantic condition: a parity that holds
    only through identities among G-vars (g = Wᵀv, g′ = Wᵀv, then W(g − g′)) needs φ rewritten first. Condition 3 is
    replaced by the limit: readouts are G-vars of their own matrices, independent of every other class in the limit
    (at finite n a readout W_r φ(h) with even non-constant φ is uncorrelated with h, not independent of it). -/
def BPLike (mat : ℕ → Fin M) (tr : ℕ → Bool) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (rd : Fin M → Bool) (K : ℕ) :
    Prop :=
  ∀ k < K, (rd (mat k) = true → tr k = false) ∧
    ∀ u : Fin k → ℝ, φ k (flipB (oddG mat tr rd) u) = if tr k then -φ k u else φ k u

/-! ### A witness beyond FwdThenBwd: h = W_in 1, h² = W tanh h, v = W_r 1, Wᵀ(tanh′(h²) v), W (tanh h + (Wᵀ…)²) -/

/-- Matrices: W_in = 0, W = 1 (forward, transposed, forward again), W_r = 2 (the readout). -/
def witMat (k : ℕ) : Fin 3 := if k = 1 ∨ k = 3 ∨ k = 4 then 1 else if k = 2 then 2 else 0

/-- Instruction 3 is the transposed use. -/
def witTr (k : ℕ) : Bool := k = 3

/-- W_r is the readout matrix. -/
def witRd (w : Fin 3) : Bool := w = 2

/-- The nonlinearities: 1, tanh h, 1, tanh′(h²) v, tanh h + (g³)². -/
def witPhi (k : ℕ) : (Fin k → ℝ) → ℝ :=
  if k = 1 then fun u => Real.tanh (eg u 0)
  else if k = 3 then fun u => (1 - Real.tanh (eg u 1) ^ 2) * eg u 2
  else if k = 4 then fun u => Real.tanh (eg u 0) + eg u 3 * eg u 3
  else fun _ => 1

/-! ### A witness in TP2's literal reading: v = W_r 1, Wᵀ v, h = W_in 1, W tanh h (forward input independent of v) -/

/-- Matrices: W_r = 2 (the readout), W = 1 (transposed, then forward), W_in = 0. -/
def wit2Mat (k : ℕ) : Fin 3 := if k = 0 then 2 else if k = 1 ∨ k = 3 then 1 else 0

/-- Instruction 1 is the transposed use. -/
def wit2Tr (k : ℕ) : Bool := k = 1

/-- The nonlinearities: 1, v, 1, tanh h. -/
def wit2Phi (k : ℕ) : (Fin k → ℝ) → ℝ :=
  if k = 1 then fun u => eg u 0
  else if k = 3 then fun u => Real.tanh (eg u 2)
  else fun _ => 1

end TensorEngine.Programs
