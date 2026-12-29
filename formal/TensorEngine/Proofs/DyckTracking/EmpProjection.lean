/- Restrict the projection onto the retained opposite inputs to the true
   output window. The ambient padded width does not enter the fluctuation rate. -/
import TensorEngine.Proofs.DyckTracking.PopProjection
import TensorEngine.Proofs.DyckTracking.Link
import TensorEngine.Proofs.Programs.Measurable.CondStep

open MeasureTheory Finset Real Matrix
open scoped Classical

noncomputable section

namespace TensorEngine.DyckTracking.Empirical

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward GenX AllRoots

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k : ℕ}
  {R : WithTop ℝ} {U : Usage C M 0}

local notation "outC" => U.skeleton.outputClass k
local notation "cl" => cls U.skeleton.mat U.skeleton.tr k
local notation "opp" => oppClass U.skeleton.mat U.skeleton.tr k

/-- The basis event is predictable. It depends only on the sampled prefix,
not on the new Gaussian column or on any fitted target. -/
structure Basis (x : Sample U K R k) : Prop where
  same : ∀ s < k, cls U.skeleton.mat U.skeleton.tr s = cl →
    ∃ b : ℕ → ℝ, inputCols x s = ∑ j ∈ prev U x.i.val k, b j • inputCols x j
  opposite : ∀ t < k, cls U.skeleton.mat U.skeleton.tr t = opp → t ∉ basisAt U x.i.val k →
    ∃ b : ℕ → ℝ, inputCols x t = ∑ j ∈ basisAt U x.i.val k with j < t, b j • inputCols x j
  same_det : IsUnit (gramOn (inputCols x) (prev U x.i.val k)).det
  opp_det : IsUnit (gramOn (inputCols x) (basisAt U x.i.val k)).det

def padded (x : Sample U K R k) := projU (inputCols x) (basisAt U x.i.val k)

def restrictP (x : Sample U K R k) : Matrix (Fin (width x.i outC)) (Fin (width x.i outC)) ℝ :=
  (padded x).submatrix (Fin.castLE (le_outerWidth _ _)) (Fin.castLE (le_outerWidth _ _))

lemma padded_zero (x : Sample U K R k) (i j) (hj : width x.i outC ≤ j.val) :
    padded x i j = 0 := by
  have he (t : ↥(basisAt U x.i.val k)) : inputCols x t j = 0 := by
    have ht := U.mem_partners.mp (basis_subset t.property)
    rw [inputCols_eq x ht.1.le, (opp_classes ht).1]
    simp [block, not_lt.mpr hj]
  unfold padded projU
  rw [Matrix.mul_apply]
  exact sum_eq_zero fun t _ => by rw [Matrix.transpose_apply, colMat, Matrix.of_apply, he, mul_zero]

private lemma sum_crop {r n : ℕ} (hr : 0 < r) (hn : r ≤ n)
    (f : Fin n → ℝ) (hz : ∀ i, r ≤ i.val → f i = 0) :
    ∑ i, f i = ∑ i : Fin r, f (Fin.castLE hn i) := by
  have h := winAvg_eq hn f
  unfold winAvg at h
  refine Eq.trans (sum_congr rfl fun i _ => ?_) (mul_left_cancel₀ (inv_ne_zero (Nat.cast_ne_zero.mpr hr.ne')) h)
  split
  · rfl
  · exact hz i (by omega)

lemma restrictP_symm (x : Sample U K R k) : (restrictP x)ᵀ = restrictP x := by
  have h : (padded x)ᵀ = padded x := projU_transpose _ _
  exact congrArg (fun P => Matrix.submatrix P (Fin.castLE (le_outerWidth _ _))
    (Fin.castLE (le_outerWidth _ _))) h

lemma Basis.idem {x : Sample U K R k} (hb : Basis x) : restrictP x * restrictP x = restrictP x := by
  let e := Fin.castLE (le_outerWidth x.i.val.val outC)
  have he : padded x * padded x = padded x := projU_mul_self _ _ hb.opp_det
  ext i j
  refine Eq.trans ?_ (congrArg (fun P => P (e i) (e j)) he)
  simp only [Matrix.mul_apply]
  exact (sum_crop (x.i.val.property _) (le_outerWidth _ _)
    (fun l => padded x (e i) l * padded x l (e j)) (fun l hl => by rw [padded_zero x _ l hl, zero_mul])).symm

lemma restrictP_apply (x : Sample U K R k) (z : Row (Width x.i.val)) (i : Fin (width x.i outC)) :
    ((1 - padded x) *ᵥ z) (Fin.castLE (le_outerWidth _ _) i) =
      ((1 - restrictP x) *ᵥ trim (le_outerWidth _ _) z) i := by
  rw [Matrix.sub_mulVec, Matrix.one_mulVec, Matrix.sub_mulVec, Matrix.one_mulVec, Pi.sub_apply, Pi.sub_apply]
  exact congrArg (z _ - ·) (sum_crop (x.i.val.property _) (le_outerWidth _ _)
    (fun l => padded x (Fin.castLE (le_outerWidth _ _) i) l * z l)
    (fun l hl => by rw [padded_zero x _ l hl, zero_mul]))

end TensorEngine.DyckTracking.Empirical
