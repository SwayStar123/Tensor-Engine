import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Blocks.AttnWitness
import TensorEngine.Proofs.Blocks.Train

/-! The random-stream layer's program and its stream, query and key rows. -/

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs
open Limits (PseudoLipschitz)

section Rows

variable {dh : ℕ} (hdh : 0 < dh)

/-- The program. -/
abbrev Rs (dh : ℕ) (hdh : 0 < dh) : Spec dh := trainSpec 2 dh hdh

lemma rs_binp_stream (m : ℕ) {k : ℕ} (hk : k < 2) (G : Fin m → Fin k → Fin dh → ℝ) :
    binp (Rs dh hdh) m G = fun _ _ => 1 := by
  funext j b
  unfold binp
  show (1:ℝ) * (if k < 2 then (1:ℝ) else (if k < 4 * 2 then rdc _ (k % 2) b else if k = 4 * 2 then 1 else 0)) = 1
  rw [if_pos hk, mul_one]

lemma rs_tr_false {k : ℕ} (hk : k < 8) : (Rs dh hdh).tr k = false := by
  show decide (k = 4 * 2) = false
  simp only [decide_eq_false_iff_not]
  omega

/-- The stream vector p at head j, channel b: a normalised sum of the m dI weights of its row of its embedding matrix. -/
lemma rs_stream (m : ℕ) (W : DIdx (Rs dh hdh) m → ℝ) (p : Fin 2) (j : Fin m) (b : Fin dh) :
    bvars (Rs dh hdh) m W 9 j ⟨p, by omega⟩ b
      = (∑ q : Fin (m * (Rs dh hdh).dI ((Rs dh hdh).mat p)),
          W ⟨(Rs dh hdh).mat p, finProdFinEquiv (j, b), q⟩)
        / Real.sqrt ((m * (Rs dh hdh).dI ((Rs dh hdh).mat p) : ℕ) : ℝ) := by
  rw [bvars_col _ m W (by omega : (p : ℕ) < 9) j]
  unfold bnext
  simp only [rs_tr_false hdh (by have := p.isLt; omega : (p : ℕ) < 8), Bool.false_eq_true, if_false]
  have hb : (b : ℕ) < (Rs dh hdh).dO ((Rs dh hdh).mat p) := b.isLt
  unfold readOut
  rw [dif_pos hb, Ops.linear_apply, rs_binp_stream hdh m p.isLt]
  have hf : flatIn (D := dh) m ((Rs dh hdh).dI ((Rs dh hdh).mat p)) (fun _ _ => (1 : ℝ)) = fun _ => 1 := by
    funext i
    unfold flatIn
    rw [dif_pos (lt_of_lt_of_le (Fin.isLt _) ((Rs dh hdh).hI _))]
  rw [hf]
  simp only [wblk, mul_one, div_eq_mul_inv, one_mul]
  rfl

/-- The flat stream vector p (m dh coordinates). -/
def xvec (m : ℕ) (W : DIdx (Rs dh hdh) m → ℝ) (p : Fin 2) : Fin (m * dh) → ℝ := fun i =>
  bvars (Rs dh hdh) m W 9 (finProdFinEquiv.symm i).1 ⟨p, by omega⟩ (finProdFinEquiv.symm i).2

lemma rs_flat_stream (m : ℕ) (W : DIdx (Rs dh hdh) m → ℝ) (p : Fin 2) (t : ℕ) (hp : (p : ℕ) = t % 2) (ht : 2 ≤ t) (ht6 : t < 6)
    (i : Fin (m * dh)) :
    flatIn (D := dh) m dh (binp (Rs dh hdh) m (bvars (Rs dh hdh) m W t)) i = xvec hdh m W p i := by
  unfold flatIn
  rw [dif_pos (Fin.isLt _)]
  unfold binp xvec
  show (1 : ℝ) * (if t < 2 then (1 : ℝ) else if t < 4 * 2 then rdc _ (t % 2) _ else if t = 4 * 2 then 1 else 0) = _
  rw [if_neg (by omega), if_pos (by omega), one_mul]
  unfold rdc
  have h1 : t % 2 < t := by omega
  rw [dif_pos h1, dif_pos (Fin.isLt _)]
  have := congrFun (congrFun (bvars_restrict (Rs dh hdh) m W (by omega : t ≤ 9)) (finProdFinEquiv.symm i).1)
    ⟨t % 2, h1⟩
  have e9 : (⟨(p : ℕ), by omega⟩ : Fin 9) = Fin.castLE (by omega : t ≤ 9) ⟨t % 2, h1⟩ := Fin.ext hp
  rw [e9]
  exact (congrFun this _).symm

/-- Query of position 0: channel b of head j of vector 2 reads the stream vector 0 through the dense matrix Q. -/
lemma rs_q0 (m : ℕ) (W : DIdx (Rs dh hdh) m → ℝ) (j : Fin m) (b : Fin dh) :
    bvars (Rs dh hdh) m W 9 j ⟨2, by omega⟩ b
      = (∑ i : Fin (m * dh), W ⟨(Rs dh hdh).mat 2, finProdFinEquiv (j, b), i⟩ * xvec hdh m W 0 i)
        / Real.sqrt ((m * dh : ℕ) : ℝ) := by
  rw [bvars_col _ m W (by omega : 2 < 9) j]
  unfold bnext
  simp only [rs_tr_false hdh (by omega : 2 < 8), Bool.false_eq_true, if_false]
  have hb : (b : ℕ) < (Rs dh hdh).dO ((Rs dh hdh).mat 2) := b.isLt
  unfold readOut
  rw [dif_pos hb, Ops.linear_apply]
  have hf : flatIn (D := dh) m dh (binp (Rs dh hdh) m (bvars (Rs dh hdh) m W 2)) = xvec hdh m W 0 :=
    funext (rs_flat_stream hdh m W 0 2 rfl (by omega) (by omega))
  rw [show (flatIn (D := dh) m ((Rs dh hdh).dI ((Rs dh hdh).mat 2)) (binp (Rs dh hdh) m (bvars (Rs dh hdh) m W 2)))
      = xvec hdh m W 0 from hf]
  simp only [wblk, div_eq_mul_inv, one_mul]
  rfl

/-- Query of position 1. -/
lemma rs_q1 (m : ℕ) (W : DIdx (Rs dh hdh) m → ℝ) (j : Fin m) (b : Fin dh) :
    bvars (Rs dh hdh) m W 9 j ⟨3, by omega⟩ b
      = (∑ i : Fin (m * dh), W ⟨(Rs dh hdh).mat 3, finProdFinEquiv (j, b), i⟩ * xvec hdh m W 1 i)
        / Real.sqrt ((m * dh : ℕ) : ℝ) := by
  rw [bvars_col _ m W (by omega : 3 < 9) j]
  unfold bnext
  simp only [rs_tr_false hdh (by omega : 3 < 8), Bool.false_eq_true, if_false]
  have hb : (b : ℕ) < (Rs dh hdh).dO ((Rs dh hdh).mat 3) := b.isLt
  unfold readOut
  rw [dif_pos hb, Ops.linear_apply]
  have hf : flatIn (D := dh) m dh (binp (Rs dh hdh) m (bvars (Rs dh hdh) m W 3)) = xvec hdh m W 1 :=
    funext (rs_flat_stream hdh m W 1 3 rfl (by omega) (by omega))
  rw [show (flatIn (D := dh) m ((Rs dh hdh).dI ((Rs dh hdh).mat 3)) (binp (Rs dh hdh) m (bvars (Rs dh hdh) m W 3)))
      = xvec hdh m W 1 from hf]
  simp only [wblk, div_eq_mul_inv, one_mul]
  rfl

/-- Key of position 0 (the matrix K). -/
lemma rs_k0 (m : ℕ) (W : DIdx (Rs dh hdh) m → ℝ) (j : Fin m) (b : Fin dh) :
    bvars (Rs dh hdh) m W 9 j ⟨4, by omega⟩ b
      = (∑ i : Fin (m * dh), W ⟨(Rs dh hdh).mat 4, finProdFinEquiv (j, b), i⟩ * xvec hdh m W 0 i)
        / Real.sqrt ((m * dh : ℕ) : ℝ) := by
  rw [bvars_col _ m W (by omega : 4 < 9) j]
  unfold bnext
  simp only [rs_tr_false hdh (by omega : 4 < 8), Bool.false_eq_true, if_false]
  have hb : (b : ℕ) < (Rs dh hdh).dO ((Rs dh hdh).mat 4) := b.isLt
  unfold readOut
  rw [dif_pos hb, Ops.linear_apply]
  have hf : flatIn (D := dh) m dh (binp (Rs dh hdh) m (bvars (Rs dh hdh) m W 4)) = xvec hdh m W 0 :=
    funext (rs_flat_stream hdh m W 0 4 rfl (by omega) (by omega))
  rw [show (flatIn (D := dh) m ((Rs dh hdh).dI ((Rs dh hdh).mat 4)) (binp (Rs dh hdh) m (bvars (Rs dh hdh) m W 4)))
      = xvec hdh m W 0 from hf]
  simp only [wblk, div_eq_mul_inv, one_mul]
  rfl

/-- Key of position 1. -/
lemma rs_k1 (m : ℕ) (W : DIdx (Rs dh hdh) m → ℝ) (j : Fin m) (b : Fin dh) :
    bvars (Rs dh hdh) m W 9 j ⟨5, by omega⟩ b
      = (∑ i : Fin (m * dh), W ⟨(Rs dh hdh).mat 5, finProdFinEquiv (j, b), i⟩ * xvec hdh m W 1 i)
        / Real.sqrt ((m * dh : ℕ) : ℝ) := by
  rw [bvars_col _ m W (by omega : 5 < 9) j]
  unfold bnext
  simp only [rs_tr_false hdh (by omega : 5 < 8), Bool.false_eq_true, if_false]
  have hb : (b : ℕ) < (Rs dh hdh).dO ((Rs dh hdh).mat 5) := b.isLt
  unfold readOut
  rw [dif_pos hb, Ops.linear_apply]
  have hf : flatIn (D := dh) m dh (binp (Rs dh hdh) m (bvars (Rs dh hdh) m W 5)) = xvec hdh m W 1 :=
    funext (rs_flat_stream hdh m W 1 5 rfl (by omega) (by omega))
  rw [show (flatIn (D := dh) m ((Rs dh hdh).dI ((Rs dh hdh).mat 5)) (binp (Rs dh hdh) m (bvars (Rs dh hdh) m W 5)))
      = xvec hdh m W 1 from hf]
  simp only [wblk, div_eq_mul_inv, one_mul]
  rfl

end Rows

end TensorEngine.Blocks
