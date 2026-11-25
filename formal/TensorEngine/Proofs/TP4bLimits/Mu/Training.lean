import TensorEngine.Proofs.TP4bLimits.Mu.Adjoint
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul

noncomputable section

namespace TensorEngine.Programs.Mu

open Limits (PseudoLipschitz)
open OuterAS

abbrev HistoryMap := (t : ℕ) → (Fin (t+1) → ℝ) → ℝ

structure Routine (M V S B : ℕ) where
  eta : ℝ
  error : ℕ → (Fin B → ℝ) → Fin B → ℝ
  matrixQ : Fin M → HistoryMap
  vectorQ : Fin V → HistoryMap
  scalarQ : Fin S → HistoryMap

variable {M V S B n : ℕ}

def RegularQ (q : HistoryMap) : Prop := ∀ t, ∃ L p, PseudoLipschitz (q t) L p

def Routine.Regular (u : Routine M V S B) : Prop :=
  (∀ t b, ∃ L p, PseudoLipschitz (fun z => u.error t z b) L p) ∧
  (∀ m, RegularQ (u.matrixQ m)) ∧ (∀ v, RegularQ (u.vectorQ v)) ∧ (∀ s, RegularQ (u.scalarQ s))

abbrev Outputs (M V S B : ℕ) := Fin B → Row M V S

def Row.mean (e : Row M V S) (w : Weights M V S n) : ℝ :=
  (∑ i, e.eval w i) / n

def logits (o : Outputs M V S B) (w : Weights M V S n) (b : Fin B) : ℝ :=
  (o b).mean w

/-- The error is held fixed in the VJP, even when the routine does not come from a loss. -/
def coordinateGradient (F : Weights M V S n → ℝ) (w : Weights M V S n) : Weights M V S n :=
  { matrix := fun m i j => n * deriv (fun a : ℝ => F { w with matrix := fun k l h =>
        (w.matrix k l h + (if (k,l,h) = (m,i,j) then a else 0)) }) 0
    vector := fun v i => n * deriv (fun a : ℝ => F { w with vector := fun j l =>
        (w.vector j l + (if (j,l) = (v,i) then a else 0)) }) 0
    scalar := fun s => deriv (fun a : ℝ => F { w with scalar := fun j =>
        (w.scalar j + (if j = s then a else 0)) }) 0 }

def gradient (o : Outputs M V S B) (w : Weights M V S n) (χ : Fin B → ℝ) : Weights M V S n :=
  coordinateGradient (fun v => ∑ b, χ b * logits o v b) w

/- [eqn:muP_scalar_update_general, TP4b:2231-2232] prints
        \mathring c_{t+1} &= \mathring c_t - \eta \overline{\db \mathring c_t}
The Jacobian in [TP4b:1911,1974-1988] is taken before applying the error. Broadcast the
trainable scalar c to every row. Each logit is c and its Jacobian is 1. With one output,
constant error 2, stationary Q = id and η = 1 the step is c − 2 at every positive width.
All maps have PL derivatives or are PL as required, and c may be a shared N(0,1) draw. -/
/-- A shared scalar receives the sum of the output cotangents, even for constant errors. -/
theorem scalar_readout_gradient (hn : 0 < n) (w : Weights M V 1 n) (χ : Fin B → ℝ) :
    (gradient (fun _ : Fin B => Row.scalar 0) w χ).scalar 0 = ∑ b, χ b := by
  let o : Outputs M V 1 B := fun _ => .scalar 0
  have read (v : Weights M V 1 n) (b : Fin B) : logits o v b = v.scalar 0 := by
    change (∑ _i : Fin n, v.scalar 0) / (n : ℝ) = v.scalar 0
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    exact mul_div_cancel_left₀ _ (Nat.cast_ne_zero.mpr hn.ne')
  change deriv (fun a : ℝ => ∑ b, χ b * logits o
    { w with scalar := fun j => w.scalar j + (if j = 0 then a else 0) } b) 0 = ∑ b, χ b
  simp only [read, ← Finset.sum_mul]
  simpa using (((hasDerivAt_const (0 : ℝ) (w.scalar 0)).add
    (hasDerivAt_id (0 : ℝ))).const_mul (∑ b, χ b)).deriv

/-- Update the physical weights with the matrix 1/n learning-rate multiplier [eqn:abcdupdate]. -/
def step (u : Routine M V S B) (t : ℕ) (w : Weights M V S n)
    (g : Fin (t+1) → Weights M V S n) : Weights M V S n where
  matrix m i j := w.matrix m i j - (u.eta / n) * u.matrixQ m t (fun s => (g s).matrix m i j)
  vector v i := w.vector v i - u.eta * u.vectorQ v t (fun s => (g s).vector v i)
  scalar a := w.scalar a - u.eta * u.scalarQ a t (fun s => (g s).scalar a)

/-- Executed weights and chronological history of scaled gradients. -/
def run (u : Routine M V S B) (o : Outputs M V S B) (w₀ : Weights M V S n) :
    (t : ℕ) → Weights M V S n × (Fin t → Weights M V S n)
  | 0 => (w₀, Fin.elim0)
  | t+1 =>
    let (w, past) := run u o w₀ t
    let hist := Fin.snoc (α := fun _ => Weights M V S n) past (gradient o w (u.error t (logits o w)))
    (step u t w hist, hist)

/-- Symbolic scaled gradients of the entire batch [eqn:ket_outer_product_general]. -/
def reverseBatch (u : Routine M V S B) (o : Outputs M V S B) (t : ℕ) (A : Fields M V S) :
    Fields M V S :=
  let values := fun b => (A.subst (o b)).avg
  Fields.combine (fun z => ∑ j, z j) (fun b : Fin B =>
    pull A (o b) (Row.point (fun z => u.error t z b) values))

/-- The three μP assignment updates
    [eqn:muP_op_update_general, eqn:muP_ket_update_general, eqn:muP_scalar_update_general]. -/
def update (u : Routine M V S B) (t : ℕ) (A : Fields M V S) (gs : Fin (t+1) → Fields M V S) :
    Fields M V S where
  matrix m := PairKernel.point (fun z => z 0 - u.eta * z 1)
    ![A.matrix m, PairKernel.point (u.matrixQ m t) (fun j => (gs j).matrix m)]
  vector v := (A.vector v).plusScaled (-u.eta) (Row.point (u.vectorQ v t) (fun j => (gs j).vector v))
  scalar s := (A.scalar s).plusScaled (-u.eta) (Row.point (u.scalarQ s t) (fun j => (gs j).scalar s))

/-- Unroll time before taking kets [TP4b:1310-1311,2284-2327]. -/
def assignments (u : Routine M V S B) (o : Outputs M V S B) :
    (t : ℕ) → Fields M V S × (Fin t → Fields M V S)
  | 0 => (.init, Fin.elim0)
  | t+1 =>
    let (A, past) := assignments u o t
    let gs := Fin.snoc (α := fun _ => Fields M V S) past (reverseBatch u o t A)
    (update u t A gs, gs)

end TensorEngine.Programs.Mu
