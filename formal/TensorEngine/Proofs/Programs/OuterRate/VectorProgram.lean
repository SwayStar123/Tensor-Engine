import TensorEngine.Proofs.Programs.OuterRate.InputLaw
import TensorEngine.Proofs.Programs.Initial.Limit

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.OuterRate

/-- An outer register can stand alone or feed an oriented MatMul on an original matrix. -/
structure VectorProgram (M v d : ℕ) where
  mat : ℕ → Option (Fin M)
  tr : ℕ → Bool
  σ : ℕ → ℝ
  order : ℕ → ℕ
  kernel : (t : Fin d → ℝ) → (k : ℕ) → (Fin (v + k + k) → ℝ) → Rows (order k) (v + k + k) → ℝ
  kernel_pl : ∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PLn
    (fun q : (Fin d → ℝ) × ((Fin (v + k + k) → ℝ) × Rows (order k) (v + k + k)) =>
      kernel q.1 k q.2.1 q.2.2) L p

namespace VectorProgram

variable {M v d : ℕ} (P : VectorProgram M v d)

/-- Execute directly from the supplied vector rows, matrix entries and scalar tuple. -/
def executedRows {n : ℕ} (x : VectorInput M v d n) : (k : ℕ) → Rows n (v + k + k)
  | 0 => x.1.1
  | k + 1 =>
    let R := executedRows x k
    let h := fun i => Outer.vstat (P.kernel x.2 k (R i)) R
    let g : Fin n → ℝ := match P.mat k with
      | none => 0
      | some m =>
        let y := fun i => P.σ k * h i
        if P.tr k then Ops.linearT (1 / Real.sqrt n) (blk x.1.2 m) y
        else Ops.linear (1 / Real.sqrt n) (blk x.1.2 m) y
    fun i => Fin.append
      (Fin.snoc (α := fun _ => ℝ) (fun j : Fin (v + k) => R i (Fin.castAdd k j)) (g i))
      (Fin.snoc (α := fun _ => ℝ) (fun j : Fin k => R i (Fin.natAdd (v + k) j)) (h i))

def scalarReadout (k : ℕ) (f : (Fin d → ℝ) × (Fin (v + k + k) → ℝ) → ℝ)
    {n : ℕ} (x : VectorInput M v d n) : ℝ :=
  (∑ i, f (x.2, P.executedRows x k i)) / n

/-- The extra matrix supplies a zero G-var at a register-only line of the frozen program. -/
def paddedMat (k : ℕ) : Fin (M + 1) :=
  match P.mat k with
  | some m => m.castSucc
  | none => Fin.last M

def scale (k : ℕ) : ℝ := if (P.mat k).isSome then P.σ k else 0

/-- The input-vector NETSOR recursion for a fixed family of frozen registers. -/
def gaussianRow (H : (a : ℕ) → (Fin (v + a) → ℝ) → ℝ) (k : ℕ) :=
  IV.zV (d := v) P.paddedMat P.tr P.scale (fun a _ u => H a u) (fun _ _ _ => 0) 0 1 k

def frozenRow (H : (a : ℕ) → (Fin (v + a) → ℝ) → ℝ) (k : ℕ)
    (u : Fin (v + k) → ℝ) : Fin (v + k + k) → ℝ :=
  Fin.append u fun b : Fin k => H b fun j => u (Fin.castLE (Nat.add_le_add_left b.isLt.le v) j)

/-- Integrate each native outer kernel against independent copies of the earlier joint ket. -/
def frozen (k : ℕ) (u : Fin (v + k) → ℝ) : ℝ :=
  let H := fun a (w : Fin (v + a) → ℝ) => if _h : a < k then frozen a w else 0
  Outer.vlim (fun ξ => frozenRow H k (P.gaussianRow H k ξ)) (P.order k)
    (P.kernel 0 k (frozenRow H k u))
termination_by k

def ketRow (k : ℕ) (ξ : Fin (v + k) → ℝ) : Fin (v + k + k) → ℝ :=
  frozenRow P.frozen k (P.gaussianRow P.frozen k ξ)

theorem ketRow_zero (ξ : Fin v → ℝ) : P.ketRow 0 ξ = ξ := by
  -- At horizon zero the tuple appended to the Gaussian coordinates is empty.
  unfold ketRow frozenRow
  rw [Fin.append_right_nil _ _ rfl]
  funext i
  -- The initial-coordinate formula uses zero mean and the identity matrix.
  calc
    P.gaussianRow P.frozen 0 ξ i = 0 + ((1 : Matrix (Fin v) (Fin v) ℝ).mulVec ξ) i :=
      IV.zV_init P.paddedMat P.tr P.scale (fun a _ u => P.frozen a u) (fun _ _ _ => 0)
        (0 : Fin v → ℝ) 1 0 ξ i
    _ = ξ i := by rw [Matrix.one_mulVec, zero_add]

end VectorProgram

end TensorEngine.Programs.OuterRate
