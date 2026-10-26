/- The forms of blocks 0, 1 and 2 of the multi-head program with T = 2 (any H, S, d, inputs, moment array m):
   `sdF x η dl m t` unfolded for t = 0 (no earlier block), t = 1 (r = 0) and t = 2 (r = 0, 1). -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AttentionHeads.Forms

open Finset

noncomputable section

namespace TensorEngine.Programs.Heads

open Programs.AttnNet (bs)

variable {H S d : ℕ} (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ) (m : Tag H S d 2 → ℝ)

local notation "sd" => sdF x η dl m

lemma stp10 : stp (1 : Fin (2 + 1)) ⟨0, by decide⟩ = 0 := rfl
lemma stp20 : stp (2 : Fin (2 + 1)) ⟨0, by decide⟩ = 0 := rfl
lemma stp21 : stp (2 : Fin (2 + 1)) ⟨1, by decide⟩ = 1 := rfl

lemma sum_fin0 {M : Type*} [AddCommMonoid M] (f : Fin (0 : Fin (2 + 1)).val → M) : ∑ r, f r = 0 :=
  Finset.sum_eq_zero fun r _ => absurd r.isLt (Nat.not_lt_zero _)

lemma sum_fin1 {M : Type*} [AddCommMonoid M] (f : Fin (1 : Fin (2 + 1)).val → M) : ∑ r, f r = f ⟨0, by decide⟩ :=
  Fin.sum_univ_one f

lemma sum_fin2 {M : Type*} [AddCommMonoid M] (f : Fin (2 : Fin (2 + 1)).val → M) :
    ∑ r, f r = f ⟨0, by decide⟩ + f ⟨1, by decide⟩ := Fin.sum_univ_two f

/-! ### Any block -/

lemma sdA (t : Fin (2 + 1)) (hd : Fin H) (p : Fin S) : (sd t).A hd p = ∑ q, pw m t hd p q • (sd t).Z 2 hd q := by
  rw [sdF_A, aF]
  simp only [sdF_Z]

lemma sdgy (t : Fin (2 + 1)) (p : Fin S) : (sd t).gy p = dl p (m (Tag.fm t p)) • (sd t).v := by
  rw [sdF_gy, sdF_v]
  rfl

lemma sdgQ (t : Fin (2 + 1)) (hd : Fin H) (p : Fin S) :
    (sd t).gZ 0 hd p = ∑ q, dSF m t hd p q • (sd t).Z 1 hd q := by
  rw [sdF_gZ]
  simp only [gZF, gQF, sdF_Z]

lemma sdgK (t : Fin (2 + 1)) (hd : Fin H) (q : Fin S) :
    (sd t).gZ 1 hd q = ∑ p, dSF m t hd p q • (sd t).Z 0 hd p := by
  rw [sdF_gZ]
  simp only [gZF, gKF, sdF_Z]

lemma sdgV (t : Fin (2 + 1)) (hd : Fin H) (q : Fin S) :
    (sd t).gZ 2 hd q = ∑ p, pw m t hd p q • (sd t).gA hd p := by
  rw [sdF_gZ]
  simp only [gZF, gVF, sdF_gA]

/-! ### Block 0 -/

lemma sd0_Hf (p : Fin S) : (sd 0).Hf p = h0 x p := by
  rw [sdF_Hf]; simp [hfF, sum_fin0]
lemma sd0_Z (k : Fin 3) (hd : Fin H) (p : Fin S) : (sd 0).Z k hd p = bs (Tag.fz k hd 0 p) := by
  rw [sdF_Z]; simp [zF, sum_fin0]
lemma sd0_Y (hd : Fin H) (p : Fin S) : (sd 0).Y hd p = bs (Tag.fo hd 0 p) := by
  rw [sdF_Y]; simp [yF, sum_fin0]
lemma sd0_v : (sd 0).v = bs Tag.rd := by
  rw [sdF_v]; simp [rdF, sum_fin0]
lemma sd0_gA (hd : Fin H) (p : Fin S) : (sd 0).gA hd p = bs (Tag.bo hd 0 p) := by
  rw [sdF_gA]; simp [gAF, sum_fin0]
lemma sd0_gH (p : Fin S) : (sd 0).gH p = ∑ hd, ∑ k : Fin 3, bs (Tag.bz k hd 0 p) := by
  rw [sdF_gH]; simp [gHF, sum_fin0]

/-! ### Block 1, in terms of block 0 -/

lemma sd1_Hf (p : Fin S) : (sd 1).Hf p = h0 x p - η • ∑ p', Gx x p p' • (sd 0).gH p' := by
  rw [sdF_Hf]; simp only [hfF, sum_fin1, stp10]
lemma sd1_Z (k : Fin 3) (hd : Fin H) (p : Fin S) :
    (sd 1).Z k hd p = bs (Tag.fz k hd 1 p) - η • ∑ p', m (Tag.gh 1 0 p' p) • (sd 0).gZ k hd p' := by
  rw [sdF_Z]; simp only [zF, sum_fin1, stp10]
lemma sd1_Y (hd : Fin H) (p : Fin S) :
    (sd 1).Y hd p = bs (Tag.fo hd 1 p) - η • ∑ p', m (Tag.aa hd 1 0 p' p) • (sd 0).gy p' := by
  rw [sdF_Y]; simp only [yF, sum_fin1, stp10]
lemma sd1_v : (sd 1).v = bs Tag.rd - η • ∑ p', dl p' (m (Tag.fm 0 p')) • ytot (sd 0) p' := by
  rw [sdF_v]; simp only [rdF, sum_fin1, stp10]
lemma sd1_gA (hd : Fin H) (p : Fin S) :
    (sd 1).gA hd p = bs (Tag.bo hd 1 p) - η • ∑ p', m (Tag.yy 1 0 p' p) • (sd 0).A hd p' := by
  rw [sdF_gA]; simp only [gAF, sum_fin1, stp10]
lemma sd1_gH (p : Fin S) :
    (sd 1).gH p = ∑ hd, ∑ k : Fin 3, (bs (Tag.bz k hd 1 p)
      - η • ∑ p', m (Tag.zz k hd 1 0 p' p) • (sd 0).Hf p') := by
  rw [sdF_gH]; simp only [gHF, sum_fin1, stp10]

/-! ### Block 2, in terms of blocks 0 and 1 -/

lemma sd2_Hf (p : Fin S) :
    (sd 2).Hf p = h0 x p - η • (∑ p', Gx x p p' • (sd 0).gH p' + ∑ p', Gx x p p' • (sd 1).gH p') := by
  rw [sdF_Hf]; simp only [hfF, sum_fin2, stp20, stp21]
lemma sd2_Z (k : Fin 3) (hd : Fin H) (p : Fin S) :
    (sd 2).Z k hd p = bs (Tag.fz k hd 2 p) - η • (∑ p', m (Tag.gh 2 0 p' p) • (sd 0).gZ k hd p'
      + ∑ p', m (Tag.gh 2 1 p' p) • (sd 1).gZ k hd p') := by
  rw [sdF_Z]; simp only [zF, sum_fin2, stp20, stp21]

end TensorEngine.Programs.Heads

end
