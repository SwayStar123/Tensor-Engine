/- Block programs: NETSOR⊤+ with dimension classes and fixed-size coordinate blocks (definitions).

   Every vector has `m` blocks (m is the growing width) of a fixed number of channels (the block size); a vector is
   stored as a block array `Fin m → Fin D → ℝ` whose first `d` channels are its coordinates (block j, channel a is
   coordinate `finProdFinEquiv (j, a) = a + d j` of the flat vector of m d coordinates), padded by zeros up to the
   global bound D. A weight matrix w is a DENSE (m dO w) × (m dI w) matrix with iid N(0, 1) entries (the executed
   `Ops.linear` / `Ops.linearT` with the fused factor 1/√(fan-in) = 1/√(m dI w)); a nonlinearity acts per BLOCK
   (it reads the d channels of every earlier vector at block j and returns the channels of the new input), so
   * rectangular weights and MLP expansion ratios are blocks of sizes (dO, dI), rectangular ratio dO / dI;
   * per-head softmax with fixed head_dim is a nonlinearity on the block of one head, H = m;
   * the square programs of `Programs` are block size 1 (`Blocks.square`).
   The moments (NETSOR⊤+) average over the m blocks. No proofs here; the embedding of a block program into the
   square NETSOR⊤+ program of `Programs.GenX` (one square m × m block per pair of channels) is in `Embed.lean`. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Finset.Basic
import Mathlib.LinearAlgebra.Matrix.BilinearForm
import Mathlib.MeasureTheory.Measure.MeasureSpaceDef
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Abel
import TensorEngine.OpsReal
import TensorEngine.Proofs.Programs.General.X.MDefs

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Blocks

/-- A block program (data only): M matrices, matrix w being `m dO w` × `m dI w`; instruction k applies matrix
    `mat k` (forward, or transposed when `tr k`) to the input σ_k Φ_k(moments; blocks of the earlier vectors);
    moment b is the block average of Ψ_b. D bounds every block size; channel arrays are padded to D. -/
structure Spec (D : ℕ) where
  M : ℕ
  dO : Fin M → ℕ
  dI : Fin M → ℕ
  mat : ℕ → Fin M
  tr : ℕ → Bool
  σ : ℕ → ℝ
  Φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → Fin D → ℝ) → Fin D → ℝ
  Ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → Fin D → ℝ) → ℝ
  /-- number of square matrices of the embedding and the label of the block (w, row channel, column channel);
      injective on the blocks inside the block sizes -/
  Mp : ℕ
  lab : Fin M → Fin D → Fin D → Fin Mp
  hD : 0 < D
  hO : ∀ w, dO w ≤ D
  hI : ∀ w, dI w ≤ D
  lab_inj : ∀ (w w' : Fin M) (a a' b b' : Fin D), a.val < dO w → b.val < dI w → a'.val < dO w' → b'.val < dI w' →
    lab w a b = lab w' a' b' → w = w' ∧ a = a' ∧ b = b'

variable {D : ℕ} (S : Spec D)

/-- Block size of the output / input vector of instruction k. -/
def Spec.outD (k : ℕ) : ℕ := if S.tr k then S.dI (S.mat k) else S.dO (S.mat k)
def Spec.inD (k : ℕ) : ℕ := if S.tr k then S.dO (S.mat k) else S.dI (S.mat k)

/-! ### The dense executed program -/

/-- Entries of the dense weight matrices: (matrix, row, column), the matrices of different shapes. -/
abbrev DIdx (m : ℕ) : Type := Σ w : Fin S.M, Fin (m * S.dO w) × Fin (m * S.dI w)

/-- The weights: all entries of all matrices iid N(0, 1). -/
def denseLaw (m : ℕ) : Measure (DIdx S m → ℝ) := Measure.pi fun _ => gaussianReal 0 1

/-- Matrix w of the family, in the weight format of `Ops.linear`. -/
def wblk {S : Spec D} {m : ℕ} (Wd : DIdx S m → ℝ) (w : Fin S.M) : Fin (m * S.dO w) → Fin (m * S.dI w) → ℝ :=
  fun p q => Wd ⟨w, p, q⟩

/-- A block array as a flat vector of m d coordinates (coordinate a + d j of block j, channel a; 0 beyond D). -/
def flatIn (m d : ℕ) (f : Fin m → Fin D → ℝ) : Fin (m * d) → ℝ := fun i =>
  if h : (finProdFinEquiv.symm i : Fin m × Fin d).2.val < D then
    f (finProdFinEquiv.symm i).1 ⟨(finProdFinEquiv.symm i).2, h⟩
  else 0

/-- A flat vector of m d coordinates as a block array (channels beyond d are 0). -/
def readOut (m d : ℕ) (v : Fin (m * d) → ℝ) : Fin m → Fin D → ℝ := fun j a =>
  if h : a.val < d then v (finProdFinEquiv (j, ⟨a, h⟩)) else 0

/-- The moments of a stage-a block array: m_b = (1/m) Σ_j Ψ_b(m_(<b); block j of the first b vectors). -/
def bmom (m : ℕ) {a : ℕ} (G : Fin m → Fin a → Fin D → ℝ) (b : ℕ) : ℝ :=
  if h : b ≤ a then (∑ j, S.Ψ b (fun c : Fin b => bmom m G c) (fun c => G j (Fin.castLE h c))) / m else 0
termination_by b
decreasing_by exact c.isLt

/-- The scaled input block function of instruction k: block j ↦ channel b ↦ σ_k Φ_k(m; blocks at j)_b. -/
def binp (m : ℕ) {k : ℕ} (G : Fin m → Fin k → Fin D → ℝ) : Fin m → Fin D → ℝ := fun j b =>
  S.σ k * S.Φ k (fun c : Fin k => bmom S m G c) (G j) b

/-- The new vector of instruction k (a block array): the executed dense op `Ops.linear` / `Ops.linearT` with the
    factor 1/√(m dI w) on the flattened input. -/
def bnext (m : ℕ) (Wd : DIdx S m → ℝ) {k : ℕ} (G : Fin m → Fin k → Fin D → ℝ) : Fin m → Fin D → ℝ :=
  if S.tr k then
    readOut m (S.dI (S.mat k)) (Ops.linearT (1 / Real.sqrt (m * S.dI (S.mat k : Fin S.M) : ℕ))
      (wblk Wd (S.mat k)) (flatIn m (S.dO (S.mat k)) (binp S m G)))
  else
    readOut m (S.dO (S.mat k)) (Ops.linear (1 / Real.sqrt (m * S.dI (S.mat k : Fin S.M) : ℕ))
      (wblk Wd (S.mat k)) (flatIn m (S.dI (S.mat k)) (binp S m G)))

/-- The executed block program: `bvars m Wd k j t a` = channel a of block j of vector t (t < k). -/
def bvars (m : ℕ) (Wd : DIdx S m → ℝ) : (k : ℕ) → Fin m → Fin k → Fin D → ℝ
  | 0 => fun _ => Fin.elim0
  | k + 1 => fun j => Fin.snoc (α := fun _ => Fin D → ℝ) (bvars m Wd k j) (bnext S m Wd (bvars m Wd k) j)

end TensorEngine.Blocks
