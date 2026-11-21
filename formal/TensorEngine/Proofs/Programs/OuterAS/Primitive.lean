import TensorEngine.Proofs.Programs.Initial.Defs
import TensorEngine.Proofs.Programs.OuterAS.Program

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.OuterAS

/-- A register can stand alone, supply a MatMul, or accompany an initial Gaussian vector. -/
inductive PrimitiveStep (M V : ℕ) where
  | register
  | matMul (label : Fin M) (transpose : Bool) (scale : ℝ)
  | input (label : Fin V)

structure PrimitiveProgram (M V d : ℕ) extends ScalarKernels d where
  step : ℕ → PrimitiveStep M V

abbrev PrimitiveDraw (M V n : ℕ) := (Fin n → Fin V → ℝ) × (Idx M n → ℝ)

/-- Setup 2.6.3 before the MatMul normalization by √n [TP4b:1058-1071]. -/
abbrev primitiveLaw (M V n : ℕ) : Measure (PrimitiveDraw M V n) :=
  (Measure.pi fun _ : Fin n => stdPi V).prod (matsLaw M n)

variable {M V d : ℕ} (P : PrimitiveProgram M V d)

/-- The companion register on a vector-input line is the constant one. -/
def PrimitiveProgram.lineKernel (c : Fin d → ℝ) : Outer.Kern P.order := fun k =>
  match P.step k with
  | .input _ => fun _ _ => 1
  | _ => P.kernel c k

/-- The extra matrix has scale zero on register-only lines. -/
def PrimitiveProgram.encoded : ScalarProgram ((M + 1) + V) d where
  mat k := match P.step k with
    | .register => Fin.castAdd V (Fin.last M)
    | .matMul w _ _ => Fin.castAdd V w.castSucc
    | .input v => Fin.natAdd (M + 1) v
  tr k := match P.step k with
    | .matMul _ t _ => t
    | _ => false
  scale k := match P.step k with
    | .register => 0
    | .matMul _ _ s => s
    | .input _ => 1
  order := P.order
  kernel := P.lineKernel
  regular k := by
    cases h : P.step k with
    | register => simpa only [PrimitiveProgram.lineKernel, h] using P.regular k
    | matMul w t s => simpa only [PrimitiveProgram.lineKernel, h] using P.regular k
    | input v => exact ⟨0, 0, fun x y => by simp [PrimitiveProgram.lineKernel, h]⟩

/-- Execute each MatMul on the supplied matrix and read each initial vector from the draw. -/
def PrimitiveProgram.gvars (P : PrimitiveProgram M V d) (c : Fin d → ℝ) {n : ℕ} (x : PrimitiveDraw M V n) :
    (k : ℕ) → Fin n → Fin k → ℝ
  | 0 => fun _ => Fin.elim0
  | k + 1 =>
    let G := PrimitiveProgram.gvars P c x k
    let z : Fin n → ℝ := match P.step k with
      | .register => 0
      | .input v => fun i => x.1 i v
      | .matMul w t s =>
        let h := fun i => s * Outer.reg P.order (P.lineKernel c) G k i
        if t then Ops.linearT (1 / Real.sqrt n) (blk x.2 w) h
        else Ops.linear (1 / Real.sqrt n) (blk x.2 w) h
    fun i => Fin.snoc (α := fun _ => ℝ) (G i) (z i)

abbrev PrimitiveProgram.rows (K : ℕ) (c : Fin d → ℝ) {n : ℕ} (x : PrimitiveDraw M V n) :=
  Outer.row P.order (P.lineKernel c) (P.gvars c x K) K le_rfl

def PrimitiveProgram.avg {K : ℕ} (f : (Fin (K + K) → ℝ) → ℝ) (c : Fin d → ℝ)
    {n : ℕ} (x : PrimitiveDraw M V n) : ℝ := (∑ i, f (P.rows K c x i)) / n

/-- The completion keeps the original matrices and has the prescribed normalized vector row sums. -/
structure Completes {n : ℕ} (W : Idx ((M + 1) + V) n → ℝ) (x : PrimitiveDraw M V n) : Prop where
  matrices : ∀ e : Idx M n, W (Fin.castAdd V e.1.castSucc, e.2) = x.2 e
  vectors : IV.xiOf (M := M + 1) W = x.1

/-- Independent Gaussian row residuals complete each original vector to a full Gaussian block. -/
theorem gaussian_completion (M V n : ℕ) :
    ∃ lift : PrimitiveDraw M V n × (Idx (V + 1) n → ℝ) → Idx ((M + 1) + V) n → ℝ,
      MeasurePreserving lift ((primitiveLaw M V n).prod (matsLaw (V + 1) n)) (matsLaw ((M + 1) + V) n) ∧
      ∀ x z, Completes (lift (x, z)) x := by
  sorry

/-- Agreement holds for every scalar value and every completion of the original draw. -/
theorem rows_of_completion {n : ℕ} {W : Idx ((M + 1) + V) n → ℝ} {x : PrimitiveDraw M V n}
    (h : Completes W x) (K : ℕ) (c : Fin d → ℝ) : P.encoded.rows K c n W = P.rows K c x := by
  sorry

end TensorEngine.Programs.OuterAS
