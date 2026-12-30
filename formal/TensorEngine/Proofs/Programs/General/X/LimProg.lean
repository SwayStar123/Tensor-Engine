/- The limit program of a NETSOR⊤+ program with unit scalars (matrix map, orientations, input / output functions,
   length): its limit rows, moments, inputs and pivots at each stage, and how a row moves with one Gaussian coordinate.
   Every Adam family's ideal program, under any pair of outer functions, is one instance (`AdamNet/Piv.lean` adds the
   Cholesky rows and the zero-pivot lemmas). -/
import TensorEngine.Proofs.Programs.General.X.MlpStep
import TensorEngine.Proofs.Programs.General.X.PivotRow

noncomputable section

namespace TensorEngine.Programs.GenX

/-- A NETSOR⊤+ program of length K with unit scalars, by its matrix map, orientations and input / output functions:
    the data its limit pivots read. -/
structure LimProg where
  M : ℕ
  mat : ℕ → Fin M
  tr : ℕ → Bool
  φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ
  ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ
  K : ℕ

namespace LimProg

variable (P : LimProg)

/-- The limit parameters at stage u. -/
abbrev pTh (u : ℕ) : ParG u := thetaStarG P.mat P.tr (fun _ => 1) P.φ P.ψ P.K u

/-- The limit G-var row at stage u, by index. -/
abbrev pRow (u : ℕ) (ξ : Fin u → ℝ) : ℕ → ℝ := eg (zG P.mat P.tr (fun _ => 1) P.φ u (P.pTh u) ξ)

/-- The stored limit moments at stage u, by index. -/
abbrev pMom (u : ℕ) : ℕ → ℝ := eg fun b : Fin u => pg (P.pTh u) 4 b b

/-- The limit input of slot s at stage u on the stage's Gaussian row. -/
abbrev pInp (u s : ℕ) (ξ : Fin u → ℝ) : ℝ :=
  inpM (fun _ => 1) P.φ (P.pTh u) u s (zG P.mat P.tr (fun _ => 1) P.φ u (P.pTh u) ξ)

/-- **The limit pivot of slot u at its own stage** is nonzero: the Cholesky pivot of its limit input within its class
    (matrix and orientation) among the inputs of the earlier slots, nonzero iff the input is not in their L² span. -/
abbrev piv (u : ℕ) : Prop := cholRec (cls P.mat P.tr) (gramG P.mat P.tr (fun _ => 1) P.φ u (P.pTh u)) u u ≠ 0

/-- The row ξ with coordinate j moved so that the row value at j is y (affine in it, with slope the pivot). -/
def mvRow {u : ℕ} (j : Fin u) (ξ : Fin u → ℝ) (y : ℝ) : Fin u → ℝ :=
  Function.update ξ j (ξ j + (y - P.pRow u ξ j) / pg (P.pTh u) 0 j j)

variable {P}

lemma pRow_update_lt {u : ℕ} (ξ : Fin u → ℝ) (j : Fin u) (x : ℝ) {i : ℕ} (hi : i < j) :
    P.pRow u (Function.update ξ j x) i = P.pRow u ξ i :=
  eg_zG_update_lt _ _ _ _ ξ j x hi

lemma pRow_update_self {u : ℕ} (ξ : Fin u → ℝ) (j : Fin u) (x : ℝ) :
    P.pRow u (Function.update ξ j x) j = P.pRow u ξ j + pg (P.pTh u) 0 j j * (x - ξ j) :=
  eg_zG_update_self _ _ _ _ ξ j x

lemma mvRow_lt {u : ℕ} (j : Fin u) (ξ : Fin u → ℝ) (y : ℝ) {i : ℕ} (hi : i < j) :
    P.pRow u (P.mvRow j ξ y) i = P.pRow u ξ i :=
  pRow_update_lt ξ j _ hi

lemma mvRow_self {u : ℕ} (j : Fin u) (hL : pg (P.pTh u) 0 j j ≠ 0) (ξ : Fin u → ℝ) (y : ℝ) :
    P.pRow u (P.mvRow j ξ y) j = y := by
  rw [mvRow, pRow_update_self]
  field_simp
  ring

lemma mvRow_ne {u : ℕ} (j : Fin u) (ξ : Fin u → ℝ) (y : ℝ) {i : Fin u} (h : i ≠ j) : P.mvRow j ξ y i = ξ i :=
  Function.update_of_ne h _ _

/-- **A first use of its matrix with unit input is its Gaussian coordinate** at every later stage. -/
lemma pRow_first (P : LimProg) {u k : ℕ} (hu : k < u) (h1 : ∀ m x, P.φ k m x = 1) (hfirst : ∀ s < k, P.mat s ≠ P.mat k)
    (ξ : Fin u → ℝ) : P.pRow u ξ k = ξ ⟨k, hu⟩ := by
  have hgram : gramG P.mat P.tr (fun _ => 1) P.φ k (P.pTh k) k k = 1 := by
    unfold gramG inpM
    simp only [dite_eq_left le_rfl, h1, mul_one]
    simp
  simp only [eg, dite_eq_left hu]
  rw [show (⟨k, hu⟩ : Fin u) = ⟨k, Nat.succ_le_of_lt hu⟩ from rfl,
    zG_first_use P.mat P.tr (fun _ => 1) P.φ hfirst u (Nat.succ_le_of_lt hu),
    pivotStar_first _ _ _ _ _ hu fun s hs hc => hfirst s hs ((cls_eq_iff _ _).1 hc).1, hgram, Real.sqrt_one,
    one_mul]

end LimProg

end TensorEngine.Programs.GenX
