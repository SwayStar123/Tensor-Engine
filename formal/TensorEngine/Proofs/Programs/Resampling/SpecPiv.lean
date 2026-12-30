/- The limit rows, moments, inputs and pivots of a NETSOR⊤+ layout (`Spec`) at each stage, and how a row moves with
   one Gaussian coordinate. Every Adam family's ideal program, under any pair of outer functions, is one layout
   (`AdamNet/Piv.lean` adds the Cholesky rows and the zero-pivot lemmas). -/
import TensorEngine.Proofs.Programs.General.X.MlpStep
import TensorEngine.Proofs.Programs.General.X.PivotRow
import TensorEngine.Proofs.Programs.Resampling.Spec

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

variable {M : ℕ} (p : Spec M)

/-- The limit G-var row at stage u, by index. -/
abbrev Spec.pRow (u : ℕ) (ξ : Fin u → ℝ) : ℕ → ℝ := eg (p.row u ξ)

/-- The stored limit moments at stage u, by index. -/
abbrev Spec.pMom (u : ℕ) : ℕ → ℝ := eg fun b : Fin u => pg (p.star u) 4 b b

/-- The limit input of slot s at stage u on the stage's Gaussian row. -/
abbrev Spec.pInp (u s : ℕ) (ξ : Fin u → ℝ) : ℝ := inpM p.σ p.φ (p.star u) u s (p.row u ξ)

/-- **The limit pivot of slot u at its own stage is nonzero**: the Cholesky pivot of its limit input within its class
    (matrix and orientation) among the inputs of the earlier slots, nonzero iff the input is not in their L² span. -/
abbrev Spec.piv (u : ℕ) : Prop := p.pivotStar u ≠ 0

/-- The row ξ with coordinate j moved so that the row value at j is y (affine in it, with slope the pivot). -/
def Spec.mvRow {u : ℕ} (j : Fin u) (ξ : Fin u → ℝ) (y : ℝ) : Fin u → ℝ :=
  Function.update ξ j (ξ j + (y - p.pRow u ξ j) / pg (p.star u) 0 j j)

namespace Spec

variable {p}

lemma pRow_update_lt {u : ℕ} (ξ : Fin u → ℝ) (j : Fin u) (x : ℝ) {i : ℕ} (hi : i < j) :
    p.pRow u (Function.update ξ j x) i = p.pRow u ξ i :=
  eg_zG_update_lt _ _ _ _ ξ j x hi

lemma pRow_update_self {u : ℕ} (ξ : Fin u → ℝ) (j : Fin u) (x : ℝ) :
    p.pRow u (Function.update ξ j x) j = p.pRow u ξ j + pg (p.star u) 0 j j * (x - ξ j) :=
  eg_zG_update_self _ _ _ _ ξ j x

lemma mvRow_lt {u : ℕ} (j : Fin u) (ξ : Fin u → ℝ) (y : ℝ) {i : ℕ} (hi : i < j) :
    p.pRow u (p.mvRow j ξ y) i = p.pRow u ξ i :=
  pRow_update_lt ξ j _ hi

lemma mvRow_self {u : ℕ} (j : Fin u) (hL : pg (p.star u) 0 j j ≠ 0) (ξ : Fin u → ℝ) (y : ℝ) :
    p.pRow u (p.mvRow j ξ y) j = y := by
  rw [mvRow, pRow_update_self]
  field_simp
  ring

lemma mvRow_ne {u : ℕ} (j : Fin u) (ξ : Fin u → ℝ) (y : ℝ) {i : Fin u} (h : i ≠ j) : p.mvRow j ξ y i = ξ i :=
  Function.update_of_ne h _ _

variable (p) in
/-- **A first use of its matrix whose input is the constant 1 is its Gaussian coordinate** at every later stage. -/
lemma pRow_first {u k : ℕ} (hu : k < u) (hσ : p.σ k = 1) (h1 : ∀ m x, p.φ k m x = 1)
    (hfirst : ∀ s < k, p.mat s ≠ p.mat k) (ξ : Fin u → ℝ) : p.pRow u ξ k = ξ ⟨k, hu⟩ := by
  have hgram : gramG p.mat p.tr p.σ p.φ k (p.star k) k k = 1 := by
    unfold gramG inpM
    simp only [dite_eq_left le_rfl, hσ, h1, mul_one]
    simp
  simp only [Spec.pRow, Spec.row, eg, dite_eq_left hu]
  rw [show (⟨k, hu⟩ : Fin u) = ⟨k, Nat.succ_le_of_lt hu⟩ from rfl,
    zG_first_use p.mat p.tr p.σ p.φ hfirst u (Nat.succ_le_of_lt hu),
    pivotStar_first _ _ _ _ _ hu fun s hs hc => hfirst s hs ((cls_eq_iff _ _).1 hc).1, hgram, Real.sqrt_one,
    one_mul]

end Spec

end TensorEngine.Programs.GenX.ParamControlled
