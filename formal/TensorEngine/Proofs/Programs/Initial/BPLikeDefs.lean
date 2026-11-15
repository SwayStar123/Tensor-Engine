/- TP2's BP-like NETSOR⊤ programs with Gaussian input G-vars (`defn:BPlike`, docs/papers/tp2.md §2.6 [F:157-165]),
   in the user's terms: d input G-vars with iid N(μ, S) rows, the readouts among them marked by `ro`, a moment-free
   program `IV.gvarsV mat tr σ (liftV φ) 0` reading (v, g^(<k)); BP-like as a parity of φ under negating the readouts
   and the transposed uses (`BPLikeV`). The encoding of `IV` as a `Programs.gvarsT` program (`encPhiP`, readout
   matrices `encRd`) and its Gaussian limit row (`zBP`). Imported by `Generated/ProgramsAS.lean`; proofs in
   `Initial/BPLike.lean`. -/
import TensorEngine.Proofs.Programs.General.BPLikeDefs
import TensorEngine.Proofs.Programs.Initial.Defs

noncomputable section

namespace TensorEngine.Programs.IV

variable {M d : ℕ}

/-- φ as moment-free nonlinearities of a program with initial vectors. -/
def liftV (φ : (k : ℕ) → (Fin (d + k) → ℝ) → ℝ) : (k : ℕ) → (Fin k → ℝ) → (Fin (d + k) → ℝ) → ℝ :=
  fun k _ u => φ k u

/-- No moments. -/
def zeroV : (k : ℕ) → (Fin k → ℝ) → (Fin (d + k) → ℝ) → ℝ := fun _ _ _ => 0

/-- Coordinate c of a row (v, g) is odd in the readouts: a readout input (`ro`) or a transposed use. -/
def oddV (ro : Fin d → Bool) (tr : ℕ → Bool) (c : ℕ) : Bool := if h : c < d then ro ⟨c, h⟩ else tr (c - d)

/-- BP-like in terms of φ, for the first K instructions: as an identity of φ_k on all of ℝ^(d+k), negating the
    readout inputs and the transposed uses negates the input of a transposed use and fixes that of a forward use. -/
def BPLikeV (tr : ℕ → Bool) (φ : (k : ℕ) → (Fin (d + k) → ℝ) → ℝ) (ro : Fin d → Bool) (K : ℕ) : Prop :=
  ∀ k < K, ∀ u : Fin (d + k) → ℝ, φ k (flipB (oddV ro tr) u) = if tr k then -φ k u else φ k u

/-- The encoded nonlinearities as a `Programs.gvarsT` program: 1 for the d fresh matrices, then φ at `encRow`. -/
def encPhiP (μ : Fin d → ℝ) (A : Matrix (Fin d) (Fin d) ℝ) (φ : (k : ℕ) → (Fin (d + k) → ℝ) → ℝ) :
    (k : ℕ) → (Fin k → ℝ) → ℝ :=
  fun a u => if d ≤ a then φ (a - d) (encRow μ A u (a - d)) else 1

/-- The readout matrices of the encoding: the fresh matrices of the readout inputs. -/
def encRd (ro : Fin d → Bool) (w : Fin (M + d)) : Bool := if h : M ≤ (w : ℕ) then ro ⟨w - M, by omega⟩ else false

/-- The limit row (v, g^(<K)) of a BP-like program with input G-vars, as a function of ξ ~ N(0, I_(d+K)). -/
def zBP (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin (d + k) → ℝ) → ℝ) (μ : Fin d → ℝ)
    (A : Matrix (Fin d) (Fin d) ℝ) (K : ℕ) (ξ : Fin (d + K) → ℝ) : Fin (d + K) → ℝ :=
  encRow μ A (mv (limStage (cls (encMat mat d) (encTr tr d)) (encSig σ d) (encPhiP μ A φ) (d + K)) ξ) K

end TensorEngine.Programs.IV
