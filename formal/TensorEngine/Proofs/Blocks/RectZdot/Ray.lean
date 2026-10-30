/- Dimension-class programs with arbitrary class sizes (definitions): the executed network whose vectors of class c
   have n_c coordinates for ANY sizes (n_c(N) / N → ρ_c, inexact or irrational), and its block program for exact
   sizes n_c = d_c m (`toBlock`). Matrix w is a dense n_(rowC w) × n_(colC w) matrix with iid N(0, 1) entries,
   executed as `Ops.linear (1/√n_(colC w))` (or `Ops.linearT`, the same fused factor); instruction k reads coordinate i
   of the earlier vectors of its input class (vectors of other classes read as 0). Statements: index in `RectZdot.lean`. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Blocks.Heads
import TensorEngine.Proofs.Blocks.Square

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Blocks

/-- A dimension-class program (data only): C classes, M matrices (matrix w maps class colC w to class rowC w),
    instruction k applies matrix `mat k` (transposed when `tr k`) to σ_k φ_k(coordinate i of the earlier vectors). -/
structure CSpec where
  C : ℕ
  M : ℕ
  rowC : Fin M → Fin C
  colC : Fin M → Fin C
  mat : ℕ → Fin M
  tr : ℕ → Bool
  σ : ℕ → ℝ
  φ : (k : ℕ) → (Fin k → ℝ) → ℝ

variable (P : CSpec)

/-- Class of the output / input vector of instruction k. -/
def CSpec.outC (k : ℕ) : Fin P.C := if P.tr k then P.colC (P.mat k) else P.rowC (P.mat k)
def CSpec.inC (k : ℕ) : Fin P.C := if P.tr k then P.rowC (P.mat k) else P.colC (P.mat k)

/-- Entries of the dense matrices at class sizes n. -/
abbrev CIdx (n : Fin P.C → ℕ) : Type := Σ w : Fin P.M, Fin (n (P.rowC w)) × Fin (n (P.colC w))

/-- The weights: all entries iid N(0, 1). -/
def cLaw (n : Fin P.C → ℕ) : Measure (CIdx P n → ℝ) := Measure.pi fun _ => gaussianReal 0 1

instance (n : Fin P.C → ℕ) : IsProbabilityMeasure (cLaw P n) := by
  unfold cLaw
  infer_instance

/-- The input of instruction k at coordinate i (vectors stored as ℕ → ℝ, 0 beyond their size). -/
def cInp {k : ℕ} (G : Fin k → ℕ → ℝ) (i : ℕ) : ℝ :=
  P.σ k * P.φ k (fun t => if P.outC t = P.inC k then G t i else 0)

/-- The new vector of instruction k: the executed `Ops.linear` / `Ops.linearT` with the factor 1/√n_(colC w). -/
def cNext (n : Fin P.C → ℕ) (W : CIdx P n → ℝ) {k : ℕ} (G : Fin k → ℕ → ℝ) : ℕ → ℝ := fun i =>
  if P.tr k then
    if h : i < n (P.colC (P.mat k)) then
      Ops.linearT (1 / Real.sqrt (n (P.colC (P.mat k)))) (fun p q => W ⟨P.mat k, p, q⟩)
        (fun p => cInp P G p) ⟨i, h⟩
    else 0
  else
    if h : i < n (P.rowC (P.mat k)) then
      Ops.linear (1 / Real.sqrt (n (P.colC (P.mat k)))) (fun p q => W ⟨P.mat k, p, q⟩)
        (fun q => cInp P G q) ⟨i, h⟩
    else 0

/-- The executed program: `cvars n W k t i` = coordinate i of vector t (t < k). -/
def cvars (n : Fin P.C → ℕ) (W : CIdx P n → ℝ) : (k : ℕ) → Fin k → ℕ → ℝ
  | 0 => Fin.elim0
  | k + 1 => Fin.snoc (α := fun _ => ℕ → ℝ) (cvars n W k) (cNext P n W (cvars n W k))

/-- The class-c average of a test function of coordinate i of the first K vectors (other classes read as 0). -/
def cAvg (n : Fin P.C → ℕ) (W : CIdx P n → ℝ) (K : ℕ) (c : Fin P.C) (f : (Fin K → ℝ) → ℝ) : ℝ :=
  (∑ i : Fin (n c), f (fun t => if P.outC t = c then cvars P n W K t i else 0)) / n c

/-- The block program of exact sizes n_c = d_c m: block size d_c for class c, φ applied channelwise. -/
abbrev toBlock {D : ℕ} (d : Fin P.C → ℕ) (hD : 0 < D) (hd : ∀ c, d c ≤ D) : Spec D :=
  Spec.mk' P.M (fun w => d (P.rowC w)) (fun w => d (P.colC w)) P.mat P.tr P.σ
    (fun k _ u b => P.φ k (fun t => if P.outC t = P.inC k then u t b else 0)) (fun _ _ _ => 0) hD
    (fun _ => hd _) (fun _ => hd _)

/-- A class-c test function as a block test: the average over the d_c channels. -/
def classTest {D : ℕ} (d : Fin P.C → ℕ) (hd : ∀ c, d c ≤ D) {K : ℕ} (c : Fin P.C) (f : (Fin K → ℝ) → ℝ) :
    (Fin K → Fin D → ℝ) → ℝ := fun r =>
  (∑ a : Fin (d c), f (fun t => if P.outC t = c then r t (Fin.castLE (hd c) a) else 0)) / d c

end TensorEngine.Blocks
