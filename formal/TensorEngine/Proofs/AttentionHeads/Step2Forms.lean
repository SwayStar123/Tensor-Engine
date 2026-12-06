/- The forms of the first blocks of the multi-head program, for an arbitrary moment array m: `sdF x η dl m t` unfolded
   for a block with no earlier block (t = 0), with one (t = 1, r = 0) and, for T = 2, block 2 (r = 0, 1). -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AttentionHeads.Forms
import TensorEngine.Proofs.AttentionLimit.Step2Forms

open Finset

noncomputable section

namespace TensorEngine.Programs.Heads

open Programs.AttnNet (Gx)

open Programs.AttnNet (bs sum_fin_zero' sum_fin_one')

variable {H S d T : ℕ} {x : Fin S → Fin d → ℝ} {η : ℝ} {dl : Fin S → ℝ → ℝ} (m : Tag H S d T → ℝ)

/-! ### Any block -/

section Any

variable (t : Fin (T + 1))

lemma sdF_A' (hd : Fin H) (p : Fin S) :
    (sdF x η dl m t).A hd p = ∑ q, pw m t hd p q • (sdF x η dl m t).Z 2 hd q := by
  unfold sdF
  rw [sdF_AWith, aFWith]
  simp only [sdF_ZWith]

lemma sdF_gy' (p : Fin S) : (sdF x η dl m t).gy p = dl p (m (Tag.fm t p)) • (sdF x η dl m t).v := by
  unfold sdF
  rw [sdF_gyWith, sdF_vWith]
  rfl

lemma sdF_gQ (hd : Fin H) (p : Fin S) :
    (sdF x η dl m t).gZ 0 hd p = ∑ q, dSF m t hd p q • (sdF x η dl m t).Z 1 hd q := by
  unfold sdF
  rw [sdF_gZWith]
  simp only [gZFWith, gQFWith, sdF_ZWith]

lemma sdF_gK (hd : Fin H) (q : Fin S) :
    (sdF x η dl m t).gZ 1 hd q = ∑ p, dSF m t hd p q • (sdF x η dl m t).Z 0 hd p := by
  unfold sdF
  rw [sdF_gZWith]
  simp only [gZFWith, gKFWith, sdF_ZWith]

lemma sdF_gV (hd : Fin H) (q : Fin S) :
    (sdF x η dl m t).gZ 2 hd q = ∑ p, pw m t hd p q • (sdF x η dl m t).gA hd p := by
  unfold sdF
  rw [sdF_gZWith]
  simp only [gZFWith, gVFWith, sdF_gAWith]

end Any

/-! ### A block with no earlier block -/

section Block0

variable (t : Fin (T + 1)) (ht : t.val = 0)
include ht

lemma sdF0_Hf (p : Fin S) : (sdF x η dl m t).Hf p = h0 x p := by
  unfold sdF
  rw [sdF_HfWith, hfFWith, Training.uniform, Programs.AttnNet.filterForm_sgd, sum_fin_zero' t ht, smul_zero, sub_zero]

lemma sdF0_Z (k : Fin 3) (hd : Fin H) (p : Fin S) : (sdF x η dl m t).Z k hd p = bs (Tag.fz k hd t p) := by
  unfold sdF
  rw [sdF_ZWith, zFWith, Training.uniform, Programs.AttnNet.filterForm_sgd, sum_fin_zero' t ht, smul_zero, sub_zero]

lemma sdF0_Y (hd : Fin H) (p : Fin S) : (sdF x η dl m t).Y hd p = bs (Tag.fo hd t p) := by
  unfold sdF
  rw [sdF_YWith, yFWith, Training.uniform, Programs.AttnNet.filterForm_sgd, sum_fin_zero' t ht, smul_zero, sub_zero]

lemma sdF0_v : (sdF x η dl m t).v = bs Tag.rd := by
  unfold sdF
  rw [sdF_vWith, rdFWith, Training.uniform, Programs.AttnNet.filterForm_sgd, sum_fin_zero' t ht, smul_zero, sub_zero]

lemma sdF0_gy (p : Fin S) : (sdF x η dl m t).gy p = dl p (m (Tag.fm t p)) • bs Tag.rd := by
  rw [sdF_gy', sdF0_v m t ht]

lemma sdF0_gA (hd : Fin H) (p : Fin S) : (sdF x η dl m t).gA hd p = bs (Tag.bo hd t p) := by
  unfold sdF
  rw [sdF_gAWith, gAFWith, Training.uniform, Programs.AttnNet.filterForm_sgd, sum_fin_zero' t ht, smul_zero, sub_zero]

lemma sdF0_gQ (hd : Fin H) (p : Fin S) :
    (sdF x η dl m t).gZ 0 hd p = ∑ q, dSF m t hd p q • bs (Tag.fz 1 hd t q) := by
  simp only [sdF_gQ, sdF0_Z m t ht]

lemma sdF0_gK (hd : Fin H) (q : Fin S) :
    (sdF x η dl m t).gZ 1 hd q = ∑ p, dSF m t hd p q • bs (Tag.fz 0 hd t p) := by
  simp only [sdF_gK, sdF0_Z m t ht]

lemma sdF0_gV (hd : Fin H) (q : Fin S) :
    (sdF x η dl m t).gZ 2 hd q = ∑ p, pw m t hd p q • bs (Tag.bo hd t p) := by
  simp only [sdF_gV, sdF0_gA m t ht]

lemma sdF0_gH (p : Fin S) : (sdF x η dl m t).gH p = ∑ hd, ∑ k : Fin 3, bs (Tag.bz k hd t p) := by
  unfold sdF
  rw [sdF_gHWith, gHFWith]
  simp only [Training.uniform, Programs.AttnNet.filterForm_sgd]
  simp only [sum_fin_zero' t ht, smul_zero, sub_zero]

end Block0

/-! ### A block with one earlier block -/

section Block1

variable (t t' : Fin (T + 1)) (ht : t.val = 1) (ht' : t'.val = 0)
include ht ht'

lemma stp_one : stp t ⟨0, by omega⟩ = t' := Fin.ext ht'.symm

lemma sdF1_Hf (p : Fin S) :
    (sdF x η dl m t).Hf p = h0 x p - η • ∑ p', Gx x p p' • (sdF x η dl m t').gH p' := by
  unfold sdF
  rw [sdF_HfWith, hfFWith, Training.uniform, Programs.AttnNet.filterForm_sgd, sum_fin_one' t ht]
  rw [stp_one t t' ht ht']

lemma sdF1_Z (k : Fin 3) (hd : Fin H) (p : Fin S) :
    (sdF x η dl m t).Z k hd p
      = bs (Tag.fz k hd t p) - η • ∑ p', m (Tag.gh t t' p' p) • (sdF x η dl m t').gZ k hd p' := by
  unfold sdF
  rw [sdF_ZWith, zFWith, Training.uniform, Programs.AttnNet.filterForm_sgd, sum_fin_one' t ht]
  rw [stp_one t t' ht ht']

lemma sdF1_Y (hd : Fin H) (p : Fin S) :
    (sdF x η dl m t).Y hd p
      = bs (Tag.fo hd t p) - η • ∑ p', m (Tag.aa hd t t' p' p) • (sdF x η dl m t').gy p' := by
  unfold sdF
  rw [sdF_YWith, yFWith, Training.uniform, Programs.AttnNet.filterForm_sgd, sum_fin_one' t ht]
  rw [stp_one t t' ht ht']

lemma sdF1_v :
    (sdF x η dl m t).v = bs Tag.rd - η • ∑ p', dl p' (m (Tag.fm t' p')) • ytot (sdF x η dl m t') p' := by
  unfold sdF
  rw [sdF_vWith, rdFWith, Training.uniform, Programs.AttnNet.filterForm_sgd, sum_fin_one' t ht]
  rw [stp_one t t' ht ht']

lemma sdF1_gA (hd : Fin H) (p : Fin S) :
    (sdF x η dl m t).gA hd p
      = bs (Tag.bo hd t p) - η • ∑ p', m (Tag.yy t t' p' p) • (sdF x η dl m t').A hd p' := by
  unfold sdF
  rw [sdF_gAWith, gAFWith, Training.uniform, Programs.AttnNet.filterForm_sgd, sum_fin_one' t ht]
  rw [stp_one t t' ht ht']

lemma sdF1_gH (p : Fin S) :
    (sdF x η dl m t).gH p = ∑ hd, ∑ k : Fin 3, (bs (Tag.bz k hd t p)
      - η • ∑ p', m (Tag.zz k hd t t' p' p) • (sdF x η dl m t').Hf p') := by
  unfold sdF
  rw [sdF_gHWith, gHFWith]
  simp only [Training.uniform, Programs.AttnNet.filterForm_sgd]
  simp only [sum_fin_one' t ht]
  rw [stp_one t t' ht ht']

end Block1

/-! ### Block 2 of a program with T = 2 -/

section Block2

variable (m : Tag H S d 2 → ℝ)

lemma sum_fin_two' {M : Type*} [AddCommMonoid M] (f : Fin (2 : Fin (2 + 1)).val → M) :
    ∑ r, f r = f ⟨0, by decide⟩ + f ⟨1, by decide⟩ := Fin.sum_univ_two f

lemma sdF2_Hf (p : Fin S) : (sdF x η dl m 2).Hf p
    = h0 x p - η • (∑ p', Gx x p p' • (sdF x η dl m 0).gH p' + ∑ p', Gx x p p' • (sdF x η dl m 1).gH p') := by
  unfold sdF
  rw [sdF_HfWith, hfFWith, Training.uniform, Programs.AttnNet.filterForm_sgd, sum_fin_two']
  rfl

lemma sdF2_Z (k : Fin 3) (hd : Fin H) (p : Fin S) :
    (sdF x η dl m 2).Z k hd p = bs (Tag.fz k hd 2 p) - η • (∑ p', m (Tag.gh 2 0 p' p) • (sdF x η dl m 0).gZ k hd p'
      + ∑ p', m (Tag.gh 2 1 p' p) • (sdF x η dl m 1).gZ k hd p') := by
  unfold sdF
  rw [sdF_ZWith, zFWith, Training.uniform, Programs.AttnNet.filterForm_sgd, sum_fin_two']
  rfl

end Block2

end TensorEngine.Programs.Heads

end
