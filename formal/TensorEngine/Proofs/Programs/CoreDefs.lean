/- Executed reused-matrix program and Gram definitions. -/
import Mathlib
import TensorEngine.OpsReal
import TensorEngine.Proofs.Limits.Base

open MeasureTheory ProbabilityTheory
noncomputable section
namespace TensorEngine.Programs

/-- Index of the entries of M square n × n matrices: (matrix, row, column). -/
abbrev Idx (M n : ℕ) : Type := Fin M × Fin n × Fin n

/-- M independent n × n matrices with iid N(0, 1) entries (one iid family over all entries). -/
def matsLaw (M n : ℕ) : Measure (Idx M n → ℝ) := Measure.pi fun _ => gaussianReal 0 1

/-- Matrix w of the family, in the weight format of `Ops.linear`. -/
def blk {M n : ℕ} (Ws : Idx M n → ℝ) (w : Fin M) : Fin n → Fin n → ℝ := fun i j => Ws (w, i, j)

/-- The standard Gaussian vector N(0, I_k). -/
def stdPi (k : ℕ) : Measure (Fin k → ℝ) := Measure.pi fun _ => gaussianReal 0 1

/-- Matrix-vector product (A u)_a = Σ_b A_ab u_b. -/
def mv {k : ℕ} (A : Fin k → Fin k → ℝ) (u : Fin k → ℝ) : Fin k → ℝ := fun a => ∑ b, A a b * u b

/-- The executed program, matrices reused: `gvarsR … k Ws i = (g^0_i, ..., g^(k-1)_i)`, where instruction k
    computes g^k = `Ops.linear (σ k / √n) W_(mat k) x^k`, x^k_j = φ k (g^0_j, ..., g^(k-1)_j). -/
def gvarsR {M : ℕ} (mat : ℕ → Fin M) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (n : ℕ) :
    (k : ℕ) → (Idx M n → ℝ) → Fin n → Fin k → ℝ
  | 0 => fun _ _ => Fin.elim0
  | k + 1 => fun Ws i => Fin.snoc (α := fun _ => ℝ) (gvarsR mat σ φ n k Ws i)
      (Ops.linear (σ k / Real.sqrt n) (blk Ws (mat k)) (fun j => φ k (gvarsR mat σ φ n k Ws j)) i)

/-- The (σ-scaled) input of instruction a, read from a row u of the first k G-vars (0 if a > k):
    σ a · φ a (u_0, ..., u_(a-1)). -/
def inp (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (k a : ℕ) (u : Fin k → ℝ) : ℝ :=
  if h : a ≤ k then σ a * φ a (fun i => u (Fin.castLE h i)) else 0

/-- Empirical Gram matrix of the inputs: ⟨x̃^a, x̃^b⟩_n = (1/n) Σ_i x̃^a_i x̃^b_i. -/
def empGram (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) {n k : ℕ} (G : Fin n → Fin k → ℝ) (a b : ℕ) :
    ℝ :=
  (∑ i, inp σ φ k a (G i) * inp σ φ k b (G i)) / n


end TensorEngine.Programs
