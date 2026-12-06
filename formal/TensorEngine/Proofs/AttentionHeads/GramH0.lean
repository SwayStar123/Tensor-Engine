/- The limit row map of the multi-head program in the step-2 setting (H heads, S positions, any token matrix x, T = 2,
   squared loss, any target), block 0. Every G-var needed is a linear form in the Gaussian coordinates: its Gaussian
   part `gauss` (the Cholesky row of its class, never computed) plus Ż terms that are inputs of earlier opposite uses
   (`Gm.Z_gauss`). Block 0 has no Ż term; the moments of block 0 are 0 (scores, outputs, dP), so the attention is the
   causal uniform window P and dS₀ = 0. -/
import TensorEngine.Proofs.AttentionHeads.Order
import TensorEngine.Proofs.AttentionHeads.Pl
import TensorEngine.Proofs.AttentionHeads.Pos
import TensorEngine.Proofs.AttentionHeads.Step2Forms
import TensorEngine.Proofs.AttentionLimit.Chain
import TensorEngine.Proofs.AttentionLimit.Recon

set_option linter.deprecated false

open Finset

noncomputable section

namespace TensorEngine.Programs.Heads.Hs

open Programs.AttnNet (Gx Gx_comm)

open Programs.AttnNet (bs Regular WellOrdered sameBefore oppBefore nIns pMat pTr cls_ne_of_use cls_idx_eq_iff)
open Programs.AttnNet.Gm Programs.AttnNet.RE Fz
open Programs.AttnNet.Step2G (P c0 g)
open Programs.AttnNet.Ch (xI dlY)

variable {H S d : ℕ} (x : Fin S → Fin d → ℝ) (η : ℝ) (y : Fin S → ℝ)

/-- The program of the step-2 setting. -/
abbrev SP (H : ℕ) (x : Fin S → Fin d → ℝ) (η : ℝ) (y : Fin S → ℝ) : AttnNet.Spec (Tag H S d 2) (4 * H) :=
  attnSpec x η (dlY y)

/-- The limit moments by tag. -/
abbrev mm (H : ℕ) (x : Fin S → Fin d → ℝ) (η : ℝ) (y : Fin S → ℝ) : Tag H S d 2 → ℝ :=
  mstar (numbering H S d 2) (SP H x η y)

local notation "NN" => numbering H S d 2
local notation "ZZ" => ZF (numbering H S d 2) (SP H x η y)
local notation "γ" => gauss (numbering H S d 2) (SP H x η y)
local notation "EV" => ev (numbering H S d 2)
local notation "GT" => Gt (numbering H S d 2) (SP H x η y)
local notation "MS" => mm H x η y

lemma hR2 : Regular (N := numbering H S d 2) (SP H x η y) := attn_regular (fun p => Programs.GenX.lip_sub (y p)) x

lemma hW2 : WellOrdered (numbering H S d 2) (SP H x η y) := attn_wellOrdered x

/-! ### Plumbing -/

lemma cst_use (a : Tag H S d 2) (h : attnUse a ≠ none) : (SP H x η y).cst a MS = 0 := by
  simp [attnSpec, attnSpecWith, attnCst, h]

lemma mm_bil (a : Tag H S d 2) : MS a = bil NN (SP H x η y) ((SP H x η y).pa a MS) ((SP H x η y).pb a MS) :=
  mstar_eq_bil (hR2 x η y) (hW2 x η y) a

/-- The Gram of two G-vars with coordinates. -/
lemma GT_ev {a b : Tag H S d 2} {α β : Tag H S d 2 → ℝ} (ha : ∀ ζ, ZZ a ζ = EV α ζ) (hb : ∀ ζ, ZZ b ζ = EV β ζ) :
    GT a b = lin β α := Gt_ev (hR2 x η y) (hW2 x η y) ha hb

/-- A placeholder's G-var is its coordinate. -/
lemma Zph (a : Tag H S d 2) (h : attnUse a = none) (ζ) : ZZ a ζ = EV (bs a) ζ := by
  rw [Z_ph (hR2 x η y) (hW2 x η y) a h (by simp [attnSpec, attnSpecWith, attnCst, h])
    (fun c => by cases a <;> simp_all [attnUse, attnInpWith, attnSpec, attnSpecWith]) ζ, ev, lin_bs]

lemma Z_emb (c : Fin d) (ζ) : ZZ (Tag.emb c) ζ = EV (bs (Tag.emb c)) ζ := Zph x η y _ rfl ζ
lemma Z_rd (ζ) : ZZ Tag.rd ζ = EV (bs Tag.rd) ζ := Zph x η y _ rfl ζ

/-- Gaussian parts of two different uses are orthogonal. -/
lemma lin_gg {a b : Tag H S d 2} (h : attnUse a ≠ attnUse b) : lin (γ a) (γ b) = 0 :=
  lin_gauss_cls a b (cls_ne_of_use NN (SP H x η y) h)

/-- Gaussian parts of two uses of one class have the Gram of their inputs. -/
lemma lin_gg_eq {a b : Tag H S d 2} (h : attnUse a = attnUse b) (hu : attnUse a ≠ none) :
    lin (γ a) (γ b) = GamA NN (SP H x η y) a b :=
  lin_gauss_cls_eq (hR2 x η y) a b ((cls_idx_eq_iff NN (SP H x η y) b a).2
    (Or.inr ⟨show attnUse b ≠ none from h ▸ hu, show attnUse a = attnUse b from h⟩))

/-- A Gaussian part vanishes off its class. -/
lemma gauss_off {a c : Tag H S d 2} (h : attnUse c ≠ attnUse a) : γ a c = 0 :=
  gauss_cls a c (cls_ne_of_use NN (SP H x η y) h)

lemma lin_bs_left (b : Tag H S d 2) (α : Tag H S d 2 → ℝ) : lin (bs b) α = α b := by
  rw [lin_comm, lin_bs]

/-! ### The initial embedding outputs h0_p = Σ_c x_pc u_c -/

lemma lin_h0_bs (p : Fin S) (a : Tag H S d 2) (ha : ∀ c, a ≠ Tag.emb c) : (h0 x p : Tag H S d 2 → ℝ) a = 0 := by
  simp [h0, Finset.sum_apply, bs_apply, ha]

lemma ins_h0 (p : Fin S) (ζ) : ins NN (SP H x η y) (h0 x p) ζ = EV (h0 x p) ζ := by
  rw [h0, ins_sum, ev_sum]
  exact Finset.sum_congr rfl fun c _ => by rw [ins_smul, ins_bs, Z_emb x η y c ζ, ev_smul]

lemma cov_h0 (p : Fin S) (u : Tag H S d 2) : cov NN (SP H x η y) (h0 x p) u = (h0 x p : Tag H S d 2 → ℝ) u := by
  rw [h0, cov_sum, Finset.sum_apply]
  exact Finset.sum_congr rfl fun c _ => by
    rw [cov_smul, cov_ev (hR2 x η y) (hW2 x η y) (Z_emb x η y c), Pi.smul_apply, smul_eq_mul]

lemma G_emb_emb (c c' : Fin d) : GT (Tag.emb c) (Tag.emb c') = if c' = c then 1 else 0 := by
  rw [GT_ev x η y (Z_emb x η y c) (Z_emb x η y c'), lin_bs, bs_apply]
  simp [eq_comm]

/-- A Gaussian part off the embedding class does not see the initial embedding outputs. -/
lemma lin_gauss_h0 {a : Tag H S d 2} (ha : attnUse a ≠ none) (q : Fin S) : lin (γ a) (h0 x q) = 0 := by
  rw [h0, lin_sum]
  exact Finset.sum_eq_zero fun c _ => by rw [lin_smul, lin_bs, gauss_off x η y (by simpa [attnUse] using ha.symm),
    mul_zero]

/-- The Gram of the initial embedding outputs is the token Gram. -/
lemma bil_h0_h0 (p' p : Fin S) : bil NN (SP H x η y) (h0 x p') (h0 x p) = Gx x p' p := by
  simp only [h0, bil_sum_left, bil_sum_right, bil_smul_left, bil_smul_right, bil_single, G_emb_emb, mul_ite,
    mul_one, mul_zero, Finset.sum_ite_eq, Finset.mem_univ, if_true, Gx]
  exact Finset.sum_congr rfl fun c _ => mul_comm _ _

/-- The initial embedding outputs are orthogonal to a G-var with no coordinate on the embedding columns. -/
lemma bil_h0_bs (p : Fin S) (a : Tag H S d 2) {α : Tag H S d 2 → ℝ} (ha : ∀ ζ, ZZ a ζ = EV α ζ)
    (hα : ∀ c, α (Tag.emb c) = 0) : bil NN (SP H x η y) (h0 x p) (bs a) = 0 := by
  have h : ∀ c, Gt NN (SP H x η y) (Tag.emb c) a = 0 := fun c => by rw [GT_ev x η y (Z_emb x η y c) ha, lin_bs, hα]
  simp only [h0, bil_sum_left, bil_smul_left, bil_single, h, mul_zero, Finset.sum_const_zero]

/-! ### Block 0: no Ż terms -/

lemma Z_fz0 (k : Fin 3) (hd : Fin H) (p : Fin S) (ζ) : ZZ (Tag.fz k hd 0 p) ζ = EV (γ (Tag.fz k hd 0 p)) ζ :=
  Z_gauss0 (hR2 x η y) (hW2 x η y) _ (fun u hu => by
    obtain ⟨t', p', -, h⟩ := (mem_oppBefore_fz x η (dlY y)).1 hu
    exact absurd h (by simp)) ζ

lemma Z_fo0 (hd : Fin H) (p : Fin S) (ζ) : ZZ (Tag.fo hd 0 p) ζ = EV (γ (Tag.fo hd 0 p)) ζ :=
  Z_gauss0 (hR2 x η y) (hW2 x η y) _ (fun u hu => by
    obtain ⟨t', p', -, h⟩ := (mem_oppBefore_fo x η (dlY y)).1 hu
    exact absurd h (by simp)) ζ

lemma Z_bo0 (hd : Fin H) (p : Fin S) (ζ) : ZZ (Tag.bo hd 0 p) ζ = EV (γ (Tag.bo hd 0 p)) ζ :=
  Z_gauss0 (hR2 x η y) (hW2 x η y) _ (fun u hu => by
    obtain ⟨t', p', rfl, -⟩ := (mem_oppBefore_bo x η (dlY y)).1 hu
    rw [cxA_cov (hR2 x η y) (hW2 x η y) _ _ (cst_use x η y _ (by simp [attnUse]))]
    show cov NN (SP H x η y) ((sdF x η (dlY y) MS 0).gy p) _ = 0
    rw [sdF0_gy MS 0 rfl, cov_smul, cov_ev (hR2 x η y) (hW2 x η y) (Z_rd x η y), bs_apply, if_neg (by simp), mul_zero]) ζ

lemma Z_bz0 (k : Fin 3) (hd : Fin H) (p : Fin S) (ζ) : ZZ (Tag.bz k hd 0 p) ζ = EV (γ (Tag.bz k hd 0 p)) ζ :=
  Z_gauss0 (hR2 x η y) (hW2 x η y) _ (fun u hu => by
    obtain ⟨t', r, rfl, ht⟩ := (mem_oppBefore_bz x η (dlY y)).1 hu
    rw [cxA_cov (hR2 x η y) (hW2 x η y) _ _ (cst_use x η y _ (by simp [attnUse]))]
    show cov NN (SP H x η y) ((sdF x η (dlY y) MS 0).gZ k hd p) _ = 0
    fin_cases k <;> simp only [Fin.reduceFinMk]
    · rw [sdF0_gQ MS 0 rfl, cov_sum]
      refine Finset.sum_eq_zero fun q _ => ?_
      rw [cov_smul, cov_ev (hR2 x η y) (hW2 x η y) (Z_fz0 x η y 1 hd q), gauss_off x η y (by simp [attnUse, wi_inj]),
        mul_zero]
    · rw [sdF0_gK MS 0 rfl, cov_sum]
      refine Finset.sum_eq_zero fun q _ => ?_
      rw [cov_smul, cov_ev (hR2 x η y) (hW2 x η y) (Z_fz0 x η y 0 hd q), gauss_off x η y (by simp [attnUse, wi_inj]),
        mul_zero]
    · rw [sdF0_gV MS 0 rfl, cov_sum]
      refine Finset.sum_eq_zero fun q _ => ?_
      rw [cov_smul, cov_ev (hR2 x η y) (hW2 x η y) (Z_bo0 x η y hd q), gauss_off x η y (by simp [attnUse]), mul_zero]) ζ

/-! ### The moments of block 0 -/

theorem mm_sc0 (hd : Fin H) (p q : Fin S) : MS (Tag.sc hd 0 p q) = 0 := by
  rw [mm_bil]
  show bil NN (SP H x η y) ((sdF x η (dlY y) MS 0).Z 0 hd p) ((sdF x η (dlY y) MS 0).Z 1 hd q) = 0
  rw [sdF0_Z MS 0 rfl, sdF0_Z MS 0 rfl, bil_single, GT_ev x η y (Z_fz0 x η y 0 hd p) (Z_fz0 x η y 1 hd q),
    lin_gg x η y (by simp [attnUse, wi_inj])]

theorem mm_fm0 (p : Fin S) : MS (Tag.fm 0 p) = 0 := by
  rw [mm_bil]
  show bil NN (SP H x η y) (sdF x η (dlY y) MS 0).v (ytot (sdF x η (dlY y) MS 0) p) = 0
  rw [sdF0_v MS 0 rfl, ytot, bil_sum_right]
  refine Finset.sum_eq_zero fun hd _ => ?_
  rw [sdF0_Y MS 0 rfl, bil_single, GT_ev x η y (Z_rd x η y) (Z_fo0 x η y hd p), lin_bs, gauss_off x η y (by simp [attnUse])]

theorem mm_dp0 (hd : Fin H) (p q : Fin S) : MS (Tag.dp hd 0 p q) = 0 := by
  rw [mm_bil]
  show bil NN (SP H x η y) ((sdF x η (dlY y) MS 0).gA hd p) ((sdF x η (dlY y) MS 0).Z 2 hd q) = 0
  rw [sdF0_gA MS 0 rfl, sdF0_Z MS 0 rfl, bil_single, GT_ev x η y (Z_bo0 x η y hd p) (Z_fz0 x η y 2 hd q),
    lin_gg x η y (by simp [attnUse, wi_inj])]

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

lemma pw0 (hd : Fin H) (p q : Fin S) : pw MS 0 hd p q = P p q := pw_eq_P x η y 0 (mm_sc0 x η y) hd p q

lemma dS0 (hd : Fin H) (p q : Fin S) : dSF MS 0 hd p q = 0 := by
  simp [dSF, mm_dp0]

end TensorEngine.Programs.Heads.Hs

end
