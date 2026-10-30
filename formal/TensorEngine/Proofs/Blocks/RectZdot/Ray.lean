/- Dimension-class programs with arbitrary class sizes (definitions): the executed network whose vectors of class c
   have n_c coordinates for ANY sizes (n_c(N) / N → ρ_c, inexact or irrational), and its block program for exact
   sizes n_c = d_c m (`toBlock`). Matrix w is a dense n_(rowC w) × n_(colC w) matrix with iid N(0, 1) entries,
   executed as `Ops.linear (1/√n_(colC w))` (or `Ops.linearT`, the same fused factor); instruction k reads coordinate i
   of the earlier vectors of its input class (vectors of other classes read as 0). Statements in `RectZdot.lean`. -/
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

/-! ### The rectangular Ż witness -/

/-- Two classes (0: the dO side, 1: the dI side), one matrix W (class 1 → class 0): W used transposed on the constant 1
    (vector 0 = Wᵀ 1/√n_1, class 1), then forward on vector 0 (vector 1 = W Wᵀ 1/n_1, class 0): the Ż term of the
    forward use is the whole transposed input. -/
def rzP : CSpec where
  C := 2
  M := 1
  rowC := fun _ => 0
  colC := fun _ => 1
  mat := fun _ => 0
  tr := fun k => decide (k = 0)
  σ := fun _ => 1
  φ := fun k u => if k = 0 then 1 else if h : 0 < k then u ⟨0, h⟩ else 0

/-- The block sizes (dO, dI) of the witness. -/
def rzD (dO dI : ℕ) : Fin 2 → ℕ := ![dO, dI]

lemma rzD_le (dO dI : ℕ) : ∀ c, rzD dO dI c ≤ dO + dI := by
  intro c
  fin_cases c <;> simp [rzD]

/-- The witness as a block program (block size bound dO + dI). -/
abbrev rzSpec (dO dI : ℕ) (hO : 0 < dO) : Spec (dO + dI) := toBlock rzP (rzD dO dI) (by omega) (rzD_le dO dI)

/-- Goal-3 witness: two classes, one matrix W (class 1 → class 0), used forward on the constant 1 (vector 0 = W 1/√n_1,
    class 0) and transposed on vector 0 (vector 1 = Wᵀ W 1/n_1, class 1). -/
def rayP : CSpec where
  C := 2
  M := 1
  rowC := fun _ => 0
  colC := fun _ => 1
  mat := fun _ => 0
  tr := fun k => decide (k = 1)
  σ := fun _ => 1
  φ := fun k u => if k = 0 then 1 else if h : 0 < k then u ⟨0, h⟩ else 0

instance : NeZero rayP.C := ⟨by simp [rayP]⟩

/-! ### Channel-profile witnesses (block programs with non-exchangeable channels) -/

/-- The channel profile c = (1, 2) on the dO = 2 output-side channels (0 beyond). -/
def prc (b : ℕ) : ℝ := if b = 0 then 1 else if b = 1 then 2 else 0

/-- W ((2 m) × (m dI)) used transposed on the constant profile c (vector 0, dI channels), then forward on vector 0. -/
abbrev prSpec (dI : ℕ) : Spec (2 + dI) :=
  Spec.mk' 1 (fun _ => 2) (fun _ => dI) (fun _ => 0) (fun k => decide (k = 0)) (fun _ => 1)
    (fun k _ u b => if k = 0 then prc b else rdc u 0 b) (fun _ _ _ => 0) (by omega) (fun _ => by omega)
    (fun _ => by omega)

/-- Two opposite uses with correlated, channel-dependent inputs. Matrices W (0: (2 m) × (m dI)) and V (1: (2 m) × m).
    Vector 0 = V 1/√m (g, 2 channels, iid N(0, 1)); vector 1 = Wᵀ c; vector 2 = Wᵀ (g + c); vector 3 = W (v1 + v2). -/
abbrev pr2Spec (dI : ℕ) : Spec (2 + dI) :=
  Spec.mk' 2 (fun _ => 2) ![dI, 1] (fun k => if k = 0 then 1 else 0) (fun k => decide (k = 1 ∨ k = 2)) (fun _ => 1)
    (fun k _ u b => if k = 0 then 1 else if k = 1 then prc b else if k = 2 then rdc u 0 b + prc b
      else if k = 3 then rdc u 1 b + rdc u 2 b else 0)
    (fun _ _ _ => 0) (by omega) (fun _ => by omega) (fun w => by
      fin_cases w
      · show dI ≤ 2 + dI
        omega
      · show 1 ≤ 2 + dI
        omega)

end TensorEngine.Blocks
