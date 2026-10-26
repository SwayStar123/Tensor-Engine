/- The limit row map of the multi-head program in the step-2 setting (H heads, S positions, d = S one-hot tokens, T = 2,
   squared loss, any target), block 0. Every G-var needed is a linear form in the Gaussian coordinates: its Gaussian
   part `gauss` (the Cholesky row of its class, never computed) plus Ż terms that are inputs of earlier opposite uses
   (`Gm.Z_gauss`). Block 0 has no Ż term; the moments of block 0 are 0 (scores, outputs, dP), so the attention is the
   causal uniform window P and dS₀ = 0. -/
import TensorEngine.Proofs.AttentionLimit.Chain
import TensorEngine.Proofs.AttentionLimit.Recon
import TensorEngine.Proofs.AttentionHeads.Order
import TensorEngine.Proofs.AttentionHeads.Pl
import TensorEngine.Proofs.AttentionHeads.Pos
import TensorEngine.Proofs.AttentionHeads.Step2Forms
import TensorEngine.Proofs.AttentionHeads.Step2H

set_option linter.deprecated false

open Finset

noncomputable section

namespace TensorEngine.Programs.Heads.Hs

open Programs.AttnNet (bs Regular WellOrdered sameBefore oppBefore nIns pMat pTr lip_sub cls_ne_of_use cls_idx_eq_iff)
open Programs.AttnNet.Gm Programs.AttnNet.RE Fz
open Programs.AttnNet.Step2G (P M c0 g)
open Programs.AttnNet.Ch (xI dlY)

variable {H S : ℕ} (η : ℝ) (y : Fin S → ℝ)

/-- The program of the step-2 setting. -/
abbrev SP (H : ℕ) (η : ℝ) (y : Fin S → ℝ) : AttnNet.Spec (Tag H S S 2) (4 * H) := attnSpec xI η (dlY y)

/-- The limit moments by tag. -/
abbrev mm (H : ℕ) (η : ℝ) (y : Fin S → ℝ) : Tag H S S 2 → ℝ := mstar (numbering H S S 2) (SP H η y)

local notation "NN" => numbering H S S 2
local notation "ZZ" => ZF (numbering H S S 2) (SP H η y)
local notation "γ" => gauss (numbering H S S 2) (SP H η y)
local notation "EV" => ev (numbering H S S 2)
local notation "GT" => Gt (numbering H S S 2) (SP H η y)
local notation "MS" => mm H η y

lemma hR2 : Regular (N := numbering H S S 2) (SP H η y) := attn_regular (fun p => lip_sub (y p)) xI

lemma hW2 : WellOrdered (numbering H S S 2) (SP H η y) := attn_wellOrdered xI

/-! ### Plumbing -/

lemma cst_use (a : Tag H S S 2) (h : attnUse a ≠ none) : (SP H η y).cst a MS = 0 := by
  simp [attnSpec, attnCst, h]

lemma mm_bil (a : Tag H S S 2) : MS a = bil NN (SP H η y) ((SP H η y).pa a MS) ((SP H η y).pb a MS) :=
  mstar_eq_bil (hR2 η y) (hW2 η y) a

/-- The Gram of two G-vars with coordinates. -/
lemma GT_ev {a b : Tag H S S 2} {α β : Tag H S S 2 → ℝ} (ha : ∀ ζ, ZZ a ζ = EV α ζ) (hb : ∀ ζ, ZZ b ζ = EV β ζ) :
    GT a b = lin β α := Gt_ev (hR2 η y) (hW2 η y) ha hb

/-- A placeholder's G-var is its coordinate. -/
lemma Zph (a : Tag H S S 2) (h : attnUse a = none) (ζ) : ZZ a ζ = EV (bs a) ζ := by
  rw [Z_ph (hR2 η y) (hW2 η y) a h (by simp [attnSpec, attnCst, h])
    (fun c => by cases a <;> simp_all [attnUse, attnInp, attnSpec]) ζ, ev, lin_bs]

lemma Z_emb (c : Fin S) (ζ) : ZZ (Tag.emb c) ζ = EV (bs (Tag.emb c)) ζ := Zph η y _ rfl ζ
lemma Z_rd (ζ) : ZZ Tag.rd ζ = EV (bs Tag.rd) ζ := Zph η y _ rfl ζ

/-- Gaussian parts of two different uses are orthogonal. -/
lemma lin_gg {a b : Tag H S S 2} (h : attnUse a ≠ attnUse b) : lin (γ a) (γ b) = 0 :=
  lin_gauss_cls a b (cls_ne_of_use NN (SP H η y) h)

/-- Gaussian parts of two uses of one class have the Gram of their inputs. -/
lemma lin_gg_eq {a b : Tag H S S 2} (h : attnUse a = attnUse b) (hu : attnUse a ≠ none) :
    lin (γ a) (γ b) = GamA NN (SP H η y) a b :=
  lin_gauss_cls_eq (hR2 η y) a b ((cls_idx_eq_iff NN (SP H η y) b a).2
    (Or.inr ⟨show attnUse b ≠ none from h ▸ hu, show attnUse a = attnUse b from h⟩))

/-- A Gaussian part vanishes off its class. -/
lemma gauss_off {a c : Tag H S S 2} (h : attnUse c ≠ attnUse a) : γ a c = 0 :=
  gauss_cls a c (cls_ne_of_use NN (SP H η y) h)

lemma lin_bs_left (b : Tag H S S 2) (α : Tag H S S 2 → ℝ) : lin (bs b) α = α b := by
  rw [lin_comm, lin_bs]

/-- The inputs of the one-hot tokens. -/
lemma h0_xI (p : Fin S) : h0 (H := H) (T := 2) xI p = bs (Tag.emb p) := by
  simp [h0, xI]

lemma Gx_xI (p p' : Fin S) : Gx (xI : Fin S → Fin S → ℝ) p p' = if p = p' then 1 else 0 := by
  simp [Gx, xI]

/-! ### Block 0: no Ż terms -/

lemma Z_fz0 (k : Fin 3) (hd : Fin H) (p : Fin S) (ζ) : ZZ (Tag.fz k hd 0 p) ζ = EV (γ (Tag.fz k hd 0 p)) ζ :=
  Z_gauss0 (hR2 η y) (hW2 η y) _ (fun u hu => by
    obtain ⟨t', p', -, h⟩ := (mem_oppBefore_fz xI η (dlY y)).1 hu
    exact absurd h (by simp)) ζ

lemma Z_fo0 (hd : Fin H) (p : Fin S) (ζ) : ZZ (Tag.fo hd 0 p) ζ = EV (γ (Tag.fo hd 0 p)) ζ :=
  Z_gauss0 (hR2 η y) (hW2 η y) _ (fun u hu => by
    obtain ⟨t', p', -, h⟩ := (mem_oppBefore_fo xI η (dlY y)).1 hu
    exact absurd h (by simp)) ζ

lemma Z_bo0 (hd : Fin H) (p : Fin S) (ζ) : ZZ (Tag.bo hd 0 p) ζ = EV (γ (Tag.bo hd 0 p)) ζ :=
  Z_gauss0 (hR2 η y) (hW2 η y) _ (fun u hu => by
    obtain ⟨t', p', rfl, -⟩ := (mem_oppBefore_bo xI η (dlY y)).1 hu
    rw [cxA_cov (hR2 η y) (hW2 η y) _ _ (cst_use η y _ (by simp [attnUse]))]
    show cov NN (SP H η y) ((sdF xI η (dlY y) MS 0).gy p) _ = 0
    rw [sdF0_gy MS 0 rfl, cov_smul, cov_ev (hR2 η y) (hW2 η y) (Z_rd η y), bs_apply, if_neg (by simp), mul_zero]) ζ

lemma Z_bz0 (k : Fin 3) (hd : Fin H) (p : Fin S) (ζ) : ZZ (Tag.bz k hd 0 p) ζ = EV (γ (Tag.bz k hd 0 p)) ζ :=
  Z_gauss0 (hR2 η y) (hW2 η y) _ (fun u hu => by
    obtain ⟨t', r, rfl, ht⟩ := (mem_oppBefore_bz xI η (dlY y)).1 hu
    rw [cxA_cov (hR2 η y) (hW2 η y) _ _ (cst_use η y _ (by simp [attnUse]))]
    show cov NN (SP H η y) ((sdF xI η (dlY y) MS 0).gZ k hd p) _ = 0
    fin_cases k <;> simp only [Fin.reduceFinMk]
    · rw [sdF0_gQ MS 0 rfl, cov_sum]
      refine Finset.sum_eq_zero fun q _ => ?_
      rw [cov_smul, cov_ev (hR2 η y) (hW2 η y) (Z_fz0 η y 1 hd q), gauss_off η y (by simp [attnUse, wi_inj]),
        mul_zero]
    · rw [sdF0_gK MS 0 rfl, cov_sum]
      refine Finset.sum_eq_zero fun q _ => ?_
      rw [cov_smul, cov_ev (hR2 η y) (hW2 η y) (Z_fz0 η y 0 hd q), gauss_off η y (by simp [attnUse, wi_inj]),
        mul_zero]
    · rw [sdF0_gV MS 0 rfl, cov_sum]
      refine Finset.sum_eq_zero fun q _ => ?_
      rw [cov_smul, cov_ev (hR2 η y) (hW2 η y) (Z_bo0 η y hd q), gauss_off η y (by simp [attnUse]), mul_zero]) ζ

/-! ### The moments of block 0 -/

theorem mm_sc0 (hd : Fin H) (p q : Fin S) : MS (Tag.sc hd 0 p q) = 0 := by
  rw [mm_bil]
  show bil NN (SP H η y) ((sdF xI η (dlY y) MS 0).Z 0 hd p) ((sdF xI η (dlY y) MS 0).Z 1 hd q) = 0
  rw [sdF0_Z MS 0 rfl, sdF0_Z MS 0 rfl, bil_single, GT_ev η y (Z_fz0 η y 0 hd p) (Z_fz0 η y 1 hd q),
    lin_gg η y (by simp [attnUse, wi_inj])]

theorem mm_fm0 (p : Fin S) : MS (Tag.fm 0 p) = 0 := by
  rw [mm_bil]
  show bil NN (SP H η y) (sdF xI η (dlY y) MS 0).v (ytot (sdF xI η (dlY y) MS 0) p) = 0
  rw [sdF0_v MS 0 rfl, ytot, bil_sum_right]
  refine Finset.sum_eq_zero fun hd _ => ?_
  rw [sdF0_Y MS 0 rfl, bil_single, GT_ev η y (Z_rd η y) (Z_fo0 η y hd p), lin_bs, gauss_off η y (by simp [attnUse])]

theorem mm_dp0 (hd : Fin H) (p q : Fin S) : MS (Tag.dp hd 0 p q) = 0 := by
  rw [mm_bil]
  show bil NN (SP H η y) ((sdF xI η (dlY y) MS 0).gA hd p) ((sdF xI η (dlY y) MS 0).Z 2 hd q) = 0
  rw [sdF0_gA MS 0 rfl, sdF0_Z MS 0 rfl, bil_single, GT_ev η y (Z_bo0 η y hd p) (Z_fz0 η y 2 hd q),
    lin_gg η y (by simp [attnUse, wi_inj])]

/-- The loss derivative at step 0: c₀ = -y. -/
lemma c0_eq (p : Fin S) : dlY y p (MS (Tag.fm 0 p)) = c0 y p := by
  rw [mm_fm0]
  simp [c0]

/-- With vanishing scores the causal weights are those of the uniform window. -/
lemma pw_eq_P (t : Fin (2 + 1)) (hz : ∀ hd p q, MS (Tag.sc hd t p q) = 0) (hd : Fin H) (p q : Fin S) :
    pw MS t hd p q = P p q := by
  unfold pw
  have : (fun j => MS (Tag.sc hd t p j)) = fun _ => (0 : ℝ) := funext (hz hd p)
  rw [this, causalSoftmaxRow_const]
  rfl

lemma pw0 (hd : Fin H) (p q : Fin S) : pw MS 0 hd p q = P p q := pw_eq_P η y 0 (mm_sc0 η y) hd p q

lemma dS0 (hd : Fin H) (p q : Fin S) : dSF MS 0 hd p q = 0 := by
  simp [dSF, mm_dp0]

end TensorEngine.Programs.Heads.Hs

end
