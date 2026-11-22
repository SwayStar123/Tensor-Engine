import TensorEngine.Proofs.Programs.OuterAS.Master
import Mathlib.Analysis.Calculus.FDeriv.Basic

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.Mu

open OuterAS
open Limits (PseudoLipschitz)

/-- Physical matrices include the initialization factor in [TP4b:1875-1892]. -/
structure Weights (M V S n : ℕ) where
  matrix : Fin M → Fin n → Fin n → ℝ
  vector : Fin V → Fin n → ℝ
  scalar : Fin S → ℝ

variable {M V S n : ℕ}

def initial (c : Fin S → ℝ) (x : PrimitiveDraw M V n) : Weights M V S n where
  matrix m i j := x.2 (m, i, j) / Real.sqrt n
  vector v i := x.1 i v
  scalar := c

/-- Expression form of a finite Def. 2.6.1 prefix, with Avg represented by a broadcast. -/
inductive Row (M V S : ℕ) where
  | vector (v : Fin V)
  | scalar (s : Fin S)
  | mul (m : Fin M) (transpose : Bool) (arg : Row M V S)
  | outer {r k : ℕ} (f : (Fin (r + 1) → Fin k → ℝ) → ℝ) (args : Fin k → Row M V S)

namespace Row

def eval (w : Weights M V S n) : Row M V S → Fin n → ℝ
  | .vector v => w.vector v
  | .scalar s => fun _ => w.scalar s
  | .mul m tr e =>
      if tr then Ops.linearT 1 (w.matrix m) (eval w e) else Ops.linear 1 (w.matrix m) (eval w e)
  | .outer (r := r) f es => fun i =>
      (∑ b : Fin r → Fin n, f (fun a j => eval w (es j) (Fin.cases i b a))) / (n : ℝ) ^ r

def point {k : ℕ} (f : (Fin k → ℝ) → ℝ) (es : Fin k → Row M V S) : Row M V S :=
  .outer (r := 0) (fun z => f (z 0)) es

def const (c : ℝ) : Row M V S := point (fun _ => c) (Fin.elim0 : Fin 0 → _)

def avg (e : Row M V S) : Row M V S := .outer (r := 1) (k := 1) (fun z => z 1 0) (fun _ => e)

def sum {k : ℕ} (es : Fin k → Row M V S) : Row M V S := point (fun z => ∑ j, z j) es

def times (a b : Row M V S) : Row M V S := point (fun z => z 0 * z 1) ![a, b]

def plusScaled (a : Row M V S) (η : ℝ) (b : Row M V S) : Row M V S :=
  point (fun z => z 0 + η * z 1) ![a, b]

end Row

/-- Finite-dimensional sup-norm PL on the separate OuterNonlin slots. -/
def KernelPL {r k : ℕ} (f : (Fin (r + 1) → Fin k → ℝ) → ℝ) : Prop :=
  ∃ (L : ℝ) (p : ℕ), Limits.PLn f L p

def slotPartial {r k : ℕ} (f : (Fin (r + 1) → Fin k → ℝ) → ℝ) (a : Fin (r + 1)) (j : Fin k)
    (x : Fin (r + 1) → Fin k → ℝ) : ℝ :=
  fderiv ℝ f x (fun b l => if b = a ∧ l = j then 1 else 0)

def SmoothKernel {r k : ℕ} (f : (Fin (r + 1) → Fin k → ℝ) → ℝ) : Prop :=
  Differentiable ℝ f ∧ ∀ a j, KernelPL (slotPartial f a j)

def Row.kernels (C : ∀ {r k : ℕ}, ((Fin (r + 1) → Fin k → ℝ) → ℝ) → Prop) :
    Row M V S → Prop
  | .vector _ | .scalar _ => True
  | .mul _ _ e => e.kernels C
  | .outer f es => C f ∧ ∀ j, (es j).kernels C

/-- A common finite G10 trace for a selection of rows, including their shared Gaussian labels. -/
structure Encoding {D : ℕ} (es : Fin D → Row M V S) where
  prog : PrimitiveProgram M V S
  length : ℕ
  slot : Fin D → Fin (length + length)
  correct : ∀ {n} (c : Fin S → ℝ) (x : PrimitiveDraw M V n) (i : Fin n) (j : Fin D),
    prog.rows length c x i (slot j) = (es j).eval (initial c x) i

/-- Primitive prefixes may be concatenated without resampling any input [TP4b:1020-1046]. -/
theorem encode_family {D : ℕ} {es : Fin D → Row M V S}
    (h : ∀ j, Nonempty (Encoding (fun _ : Fin 1 => es j))) : Nonempty (Encoding es) := by
  sorry

/-- A well-formed expression lowers to its vector or companion register [TP4b:1020-1049]. -/
theorem encode_row (e : Row M V S) (h : e.kernels KernelPL) :
    Nonempty (Encoding (fun _ : Fin 1 => e)) := by
  sorry

end TensorEngine.Programs.Mu
