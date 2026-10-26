/- The limit Gram table of the step-2 attention setting, step-1 transposed uses of W_O (any S; continues `Gram2`, no
   pivot hypothesis). A transposed use bo_1p is its Gaussian part (Gram dl_1p c_p' against the step-0 transposed uses)
   plus Ż terms -η dl_1p c_p' times the inputs of the step-0 forward uses, P on the values (`Z_bo1`). Together with
   `Gram2` this is the whole table (`gramTable`). -/
import TensorEngine.Proofs.AttentionLimit.Gram2

set_option linter.deprecated false

open Finset

noncomputable section

namespace TensorEngine.Programs.AttnNet.Gm2

open Heads.Fz Gm

variable {S d : ℕ} (x : Fin S → Fin d → ℝ) (η : ℝ) (y : Fin S → ℝ)

local notation "NN" => numbering S d 2
local notation "SP" => attnSpec (T := 2) x η (Ch.dlY y)
local notation "ZZ" => RE.ZF (numbering S d 2) (attnSpec (T := 2) x η (Ch.dlY y))
local notation "EV" => ev (numbering S d 2)
local notation "γ" => gauss (numbering S d 2) (attnSpec (T := 2) x η (Ch.dlY y))
local notation "GamN" => GamA (numbering S d 2) (attnSpec (T := 2) x η (Ch.dlY y))
local notation "MS" => mstar (numbering S d 2) (attnSpec (T := 2) x η (Ch.dlY y))
set_option quotPrecheck false in
local notation "inpN" => (attnSpec (T := 2) x η (Ch.dlY y)).inp

local macro "bsimp" : tactic =>
  `(tactic| simp only [RE.bil_add_left, RE.bil_add_right, RE.bil_sub_left, RE.bil_sub_right, RE.bil_smul_left,
    RE.bil_smul_right, RE.bil_sum_left, RE.bil_sum_right, RE.bil_zero_left, RE.bil_zero_right, Ch.B_bs])

/-- dl_1p = dl_p(m(fm 1 p)), the loss derivative at step 1. -/
def dd1 (p : Fin S) : ℝ := Ch.dlY y p (Ch.mm x η y (Tag.fm 1 p))

lemma dd1_eq (p : Fin S) : dd1 x η y p = Step2G.c1 (Gx x) η y p := Ch.c1_eq (stage0 x η y) (stage1 x η y) p

lemma inp_bo1 (p : Fin S) : inpN (Tag.bo 1 p) MS
    = dd1 x η y p • (bs Tag.rd - η • ∑ p', cc x η y p' • bs (Tag.fo 0 p' : Tag S d 2)) := by
  show (sdF η (Ch.dlY y) _ 1).gy p = _
  rw [sd1_gy, sd1_v]
  simp only [sd0_Y]
  rfl

lemma Gam_bo1_bo0 (p q : Fin S) : GamN (Tag.bo 1 p) (Tag.bo 0 q) = dd1 x η y p * cc x η y q := by
  rw [GamA_eq (hR2 x η y) (hW2 x η y) _ _ (cst_use x η y _ (by simp [attnUse])) (cst_use x η y _ (by simp [attnUse])),
    inp_bo1, inp_bo0]
  bsimp
  simp [Gt_rd, (Ch.GT_symm _ _).trans ((stage0 x η y).rf0 _)]
  ring

/-- The Ż coefficients of a step-1 transposed use: -η dl_1p c_p' times the Gaussian parts of the step-0 forward uses. -/
lemma cx_bo1 (p : Fin S) (u : Tag S d 2) (hu : u ∈ oppBefore NN SP (Tag.bo 1 p)) :
    cxA NN SP (Tag.bo 1 p) u = ∑ p', -η * dd1 x η y p * cc x η y p' * γ (Tag.fo 0 p') u := by
  obtain ⟨t', r, rfl, -⟩ := (mem_oppBefore_bo _ _ _).1 hu
  rw [cxA_cov (hR2 x η y) (hW2 x η y) _ _ (cst_use x η y _ (by simp [attnUse])), inp_bo1]
  simp only [cov_smul, cov_sub, cov_sum, cov_ev (hR2 x η y) (hW2 x η y) (Zph x η y Tag.rd rfl),
    cov_ev (hR2 x η y) (hW2 x η y) (Z_fo0 x η y _), bs_apply, reduceCtorEq, if_false, zero_sub, Finset.mul_sum,
    mul_neg, ← Finset.sum_neg_distrib]
  exact Finset.sum_congr rfl fun p' _ => by ring

/-- **The G-var of a step-1 transposed use**: its Gaussian part plus -η dl_1p (c P) on the values. -/
lemma Z_bo1 (p : Fin S) (ζ) : ZZ (Tag.bo 1 p) ζ
    = EV (γ (Tag.bo 1 p) + ∑ p', (-η * dd1 x η y p * cc x η y p') • ∑ q, Step2G.P p' q • γ (Tag.fv q)) ζ := by
  rw [Z_gauss (hR2 x η y) (hW2 x η y) (Tag.bo 1 p) (Finset.univ : Finset (Fin S)) (fun p' => Tag.fo 0 p')
    (fun p' => -η * dd1 x η y p * cc x η y p') (fun p' _ => (mem_oppBefore_bo _ _ _).2 ⟨0, p', rfl, by decide⟩)
    (fun _ _ => cst_use x η y _ (by simp [attnUse])) (cx_bo1 x η y p) ζ, ev_add, ev_sum]
  congr 1
  refine Finset.sum_congr rfl fun p' _ => ?_
  rw [inp_fo0, ins_sum, ev_smul, ev_sum]
  congr 1
  refine Finset.sum_congr rfl fun q _ => ?_
  rw [ins_smul, ins_bs, ev_smul, Z_fwd x η y _ (Or.inr (Or.inr rfl))]

lemma lin_fv (q q' : Fin S) : lin (γ (Tag.fv q)) (γ (Tag.fv q')) = Gx x q q' := by
  rw [lin_gg_eq x η y (a := Tag.fv q) (b := Tag.fv q') rfl (by simp [attnUse]),
    Gam_hF x η y _ _ q q' (by simp [attnUse]) (by simp [attnUse]) rfl rfl]

/-- **The stage-2 Gram entries.** -/
theorem stage2 : Ch.Stage2 x η y where
  b1v := fun p q => by
    rw [GT_ev x η y (Z_bo1 x η y p) (Z_fwd x η y _ (Or.inr (Or.inr rfl))), lin_add, lin_gg x η y (by simp [attnUse]),
      zero_add, lin_sum]
    simp only [lin_smul, lin_sum, lin_fv, dd1_eq, cc_eq, Step2G.gG, Step2G.g, Finset.mul_sum]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring
  b1b0 := fun p p' => by
    rw [GT_ev x η y (Z_bo1 x η y p) (Z_bo0 x η y p'), lin_add, lin_gg_eq x η y (a := Tag.bo 0 p') (b := Tag.bo 1 p) rfl
      (by simp [attnUse]), gam_comm, Gam_bo1_bo0, lin_sum]
    simp only [lin_smul, lin_sum, lin_gg x η y (a := Tag.bo 0 p') (b := Tag.fv _) (by simp [attnUse]), mul_zero,
      Finset.sum_const_zero, add_zero, dd1_eq, cc_eq]
    ring

/-- **The limit Gram table of the step-2 setting** (every entry the chain reads; no pivot hypothesis). -/
theorem gramTable : Ch.GramTable x η y := Ch.gramTable_of x η y (stage0 x η y) (stage1 x η y) (stage2 x η y)

end TensorEngine.Programs.AttnNet.Gm2

end
