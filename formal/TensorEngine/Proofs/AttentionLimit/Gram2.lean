/- The limit Gram table of the attention program in the step-2 setting (any S; any frozen token matrix x with token
   Gram G = x xᵀ, T = 2, squared loss), from the limit row map, with no hypothesis on x or y. Every G-var needed is a linear form in the Gaussian
   coordinates: its Gaussian part `gauss` (the Cholesky row of its class, never computed: Gaussian parts of one class
   have the Gram of their inputs, `Gm.lin_gauss_cls_eq`) plus Ż terms that are inputs of earlier opposite uses
   (`Gm.Z_gauss`). Stage 0 (`stage0`): no Ż terms. Stage 1 (`stage1`): a step-1 forward use of W_O reads the inputs of
   the step-0 transposed uses, -η (M_G c)_p on the readout (M_G = P G Pᵀ). The step-1 transposed uses are in `Gram3`. -/
import TensorEngine.Proofs.AttentionLimit.Chain
import TensorEngine.Proofs.AttentionLimit.Limit
import TensorEngine.Proofs.AttentionLimit.Pos
import TensorEngine.Proofs.AttentionLimit.Recon

set_option linter.deprecated false

open Finset

noncomputable section

namespace TensorEngine.Programs.AttnNet.Gm2

open Heads.Fz Gm
open Step2G (P c0 MG)

variable {S d : ℕ} (x : Fin S → Fin d → ℝ) (η : ℝ) (y : Fin S → ℝ)

abbrev hlY : ∀ p, GenX.Lip (Ch.dlY y p) := fun p => Programs.GenX.lip_sub (y p)

lemma hR2 : Regular (N := numbering S d 2) (attnSpec x η (Ch.dlY y)) := attn_regular (hlY y) x

lemma hW2 : WellOrdered (numbering S d 2) (attnSpec x η (Ch.dlY y)) := attn_wellOrdered x

local notation "NN" => numbering S d 2
local notation "SP" => attnSpec (T := 2) x η (Ch.dlY y)
local notation "ZZ" => RE.ZF (numbering S d 2) (attnSpec (T := 2) x η (Ch.dlY y))
local notation "EV" => ev (numbering S d 2)
local notation "γ" => gauss (numbering S d 2) (attnSpec (T := 2) x η (Ch.dlY y))
local notation "GamN" => GamA (numbering S d 2) (attnSpec (T := 2) x η (Ch.dlY y))
local notation "MS" => mstar (numbering S d 2) (attnSpec (T := 2) x η (Ch.dlY y))
set_option quotPrecheck false in
local notation "inpN" => (attnSpec (T := 2) x η (Ch.dlY y)).inp

lemma GT_ev {a b : Tag S d 2} {α β : Tag S d 2 → ℝ} (ha : ∀ ζ, ZZ a ζ = EV α ζ) (hb : ∀ ζ, ZZ b ζ = EV β ζ) :
    Ch.GT x η y a b = lin β α :=
  Gt_ev (hR2 x η y) (hW2 x η y) ha hb

lemma cst_use (a : Tag S d 2) (h : attnUse a ≠ none) : (attnSpec x η (Ch.dlY y)).cst a MS = 0 := by
  simp [attnSpec, attnSpecWith, attnCst, h]

/-- A placeholder's G-var is its coordinate. -/
lemma Zph (a : Tag S d 2) (h : attnUse a = none) (ζ) : ZZ a ζ = EV (bs a) ζ := by
  rw [Z_ph (hR2 x η y) (hW2 x η y) a h (by simp [attnSpec, attnSpecWith, attnCst, h])
    (fun c => by cases a <;> simp_all [attnUse, attnInpWith, attnSpec, attnSpecWith]) ζ, ev, lin_bs]

/-- Gaussian parts of two different uses are orthogonal. -/
lemma lin_gg {a b : Tag S d 2} (h : attnUse a ≠ attnUse b) : lin (γ a) (γ b) = 0 :=
  lin_gauss_cls a b (cls_ne_of_use NN SP h)

/-- Gaussian parts of two uses of one class have the Gram of their inputs. -/
lemma lin_gg_eq {a b : Tag S d 2} (h : attnUse a = attnUse b) (hu : attnUse a ≠ none) :
    lin (γ a) (γ b) = GamN a b :=
  lin_gauss_cls_eq (hR2 x η y) a b ((cls_idx_eq_iff NN SP b a).2
    (Or.inr ⟨show attnUse b ≠ none from h ▸ hu, show attnUse a = attnUse b from h⟩))

/-- A Gaussian part vanishes off its class. -/
lemma gauss_off {a c : Tag S d 2} (h : attnUse c ≠ attnUse a) : γ a c = 0 :=
  gauss_cls a c (cls_ne_of_use NN SP h)

local macro "bsimp" : tactic =>
  `(tactic| simp only [RE.bil_add_left, RE.bil_add_right, RE.bil_sub_left, RE.bil_sub_right, RE.bil_smul_left,
    RE.bil_smul_right, RE.bil_sum_left, RE.bil_sum_right, RE.bil_zero_left, RE.bil_zero_right, Ch.B_bs])

/-! ### Stage 0: no Ż terms -/

lemma Gt_emb (c c' : Fin d) : Ch.GT x η y (Tag.emb c) (Tag.emb c') = if c = c' then 1 else 0 := by
  rw [GT_ev x η y (Zph x η y _ rfl) (Zph x η y _ rfl), lin_bs, bs_apply]
  simp

lemma Gt_rd : Ch.GT x η y Tag.rd Tag.rd = 1 := by
  rw [GT_ev x η y (Zph x η y _ rfl) (Zph x η y _ rfl), lin_bs, bs_apply, if_pos rfl]

/-- W_Q, W_K, W_V are never used transposed: their G-vars are their Gaussian parts. -/
lemma Z_fwd (a : Tag S d 2) (h : attnUse a = some (0, false) ∨ attnUse a = some (1, false) ∨
    attnUse a = some (2, false)) (ζ) : ZZ a ζ = EV (γ a) ζ :=
  Z_gauss0 (hR2 x η y) (hW2 x η y) _ (fun u hu => by rw [oppBefore_fwd _ _ _ _ h] at hu; simp at hu) ζ

/-- The input Gram of two uses reading tokens H_p, H_q: the token Gram G_pq. -/
lemma Gam_hF (a b : Tag S d 2) (p q : Fin S) (ha : attnUse a ≠ none) (hb : attnUse b ≠ none)
    (hia : inpN a MS = hF x p) (hib : inpN b MS = hF x q) : GamN a b = Gx x p q := by
  rw [GamA_eq (hR2 x η y) (hW2 x η y) _ _ (cst_use x η y _ ha) (cst_use x η y _ hb), hia, hib]
  simp only [hF, RE.bil_sum_left, RE.bil_sum_right, RE.bil_smul_left, RE.bil_smul_right, Ch.B_bs, Gt_emb, mul_ite,
    mul_one, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ite_true, Gx]
  exact Finset.sum_congr rfl fun _ _ => mul_comm _ _

lemma Gt_fwd (a b : Tag S d 2) (p q : Fin S) (hab : attnUse a = attnUse b)
    (h : attnUse a = some (0, false) ∨ attnUse a = some (1, false) ∨ attnUse a = some (2, false))
    (hia : inpN a MS = hF x p) (hib : inpN b MS = hF x q) :
    Ch.GT x η y a b = Gx x p q := by
  have hu : attnUse a ≠ none := by rcases h with h | h | h <;> simp [h]
  rw [GT_ev x η y (Z_fwd x η y a h) (Z_fwd x η y b (hab ▸ h)), lin_gg_eq x η y hab.symm (hab ▸ hu),
    Gam_hF x η y b a q p (hab ▸ hu) hu hib hia, Gx_comm]

lemma Gt_fv (p q : Fin S) : Ch.GT x η y (Tag.fv p) (Tag.fv q) = Gx x p q :=
  Gt_fwd x η y _ _ p q rfl (Or.inr (Or.inr rfl)) rfl rfl

lemma Z_fo0 (p : Fin S) (ζ) : ZZ (Tag.fo 0 p) ζ = EV (γ (Tag.fo 0 p)) ζ :=
  Z_gauss0 (hR2 x η y) (hW2 x η y) _ (fun u hu => by
    obtain ⟨t', p', -, h⟩ := (mem_oppBefore_fo _ _ _).1 hu
    exact absurd h (by simp)) ζ

/-- c_p = dl_p(m(fm 0 p)), the loss derivative at step 0. -/
def cc (p : Fin S) : ℝ := Ch.dlY y p (Ch.mm x η y (Tag.fm 0 p))

lemma inp_bo0 (p : Fin S) : inpN (Tag.bo 0 p) MS = cc x η y p • bs (Tag.rd : Tag S d 2) := by
  show (sdF η (Ch.dlY y) _ 0).gy p = _
  rw [sd0_gy]
  rfl

lemma Z_bo0 (p : Fin S) (ζ) : ZZ (Tag.bo 0 p) ζ = EV (γ (Tag.bo 0 p)) ζ :=
  Z_gauss0 (hR2 x η y) (hW2 x η y) _ (fun u hu => by
    obtain ⟨t', p', rfl, -⟩ := (mem_oppBefore_bo _ _ _).1 hu
    rw [cxA_cov (hR2 x η y) (hW2 x η y) _ _ (cst_use x η y _ (by simp [attnUse])), inp_bo0, cov_smul,
      cov_ev (hR2 x η y) (hW2 x η y) (Zph x η y Tag.rd rfl), bs_apply, if_neg (by simp), mul_zero]) ζ

/-- **The stage-0 Gram table.** -/
theorem stage0 : Ch.Stage0 x η y where
  emb := Gt_emb x η y
  rd := Gt_rd x η y
  qq := fun p p' => Gt_fwd x η y _ _ p p' rfl (Or.inl rfl) rfl rfl
  kk := fun p p' => Gt_fwd x η y _ _ p p' rfl (Or.inr (Or.inl rfl)) rfl rfl
  vv := Gt_fv x η y
  qk := fun p q => by
    rw [GT_ev x η y (Z_fwd x η y _ (Or.inl rfl)) (Z_fwd x η y _ (Or.inr (Or.inl rfl))), lin_gg x η y (by simp [attnUse])]
  rf0 := fun p => by rw [GT_ev x η y (Zph x η y _ rfl) (Z_fo0 x η y p), lin_bs, gauss_off x η y (by simp [attnUse])]
  b0v := fun p q => by
    rw [GT_ev x η y (Z_bo0 x η y p) (Z_fwd x η y _ (Or.inr (Or.inr rfl))), lin_gg x η y (by simp [attnUse])]

lemma cc_eq (p : Fin S) : cc x η y p = Step2G.c0 y p := Ch.c0_eq (stage0 x η y) p

/-! ### Stage 1: the forward uses of W_O at step 1 -/

lemma inp_fo0 (p : Fin S) : inpN (Tag.fo 0 p) MS = ∑ q, P p q • bs (Tag.fv q : Tag S d 2) := by
  show (sdF η (Ch.dlY y) _ 0).A p = _
  rw [sd0_A]
  exact Finset.sum_congr rfl fun q _ => by
    rw [Ch.pw_eq_P _ 0 (fun p q => attnMomStar_sc_zero (hlY y) p q) p q]

lemma inp_fo1 (p : Fin S) : inpN (Tag.fo 1 p) MS
    = ∑ q, P p q • (bs (Tag.fv q) - η • ∑ q', Gx x q' q • ∑ j, P j q' • bs (Tag.bo 0 j : Tag S d 2)) := by
  have h0 := stage0 x η y
  show (sdF η (Ch.dlY y) (Ch.mm x η y) 1).A p = _
  rw [sd1_A]
  refine Finset.sum_congr rfl fun q _ => ?_
  rw [Ch.pw1 h0, sd1_V]
  simp only [sd0_gV, Ch.mm_gh h0, Ch.pw0 h0]

lemma Gam_fo1_fo0 (p q : Fin S) : GamN (Tag.fo 1 p) (Tag.fo 0 q) = MG (Gx x) q p := by
  have h0 := stage0 x η y
  rw [GamA_eq (hR2 x η y) (hW2 x η y) _ _ (cst_use x η y _ (by simp [attnUse])) (cst_use x η y _ (by simp [attnUse])),
    inp_fo1, inp_fo0]
  bsimp
  simp only [Gt_fv, h0.b0v, mul_zero, Finset.sum_const_zero, sub_zero, MG, Finset.mul_sum]
  exact Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => by rw [Gx_comm x b a]; ring

/-- The Ż coefficients of a step-1 forward use: -η (M_G)_ip times the Gaussian parts of the step-0 transposed uses. -/
lemma cx_fo1 (p : Fin S) (u : Tag S d 2) (hu : u ∈ oppBefore NN SP (Tag.fo 1 p)) :
    cxA NN SP (Tag.fo 1 p) u = ∑ i, -η * MG (Gx x) i p * γ (Tag.bo 0 i) u := by
  obtain ⟨t', j, rfl, -⟩ := (mem_oppBefore_fo _ _ _).1 hu
  have hv : ∀ q, γ (Tag.fv q) (Tag.bo t' j) = 0 := fun q => gauss_off x η y (by simp [attnUse])
  have hs := Step2G.sum_PGP (Gx x) p fun i => γ (Tag.bo 0 i) (Tag.bo t' j)
  rw [cxA_cov (hR2 x η y) (hW2 x η y) _ _ (cst_use x η y _ (by simp [attnUse])), inp_fo1]
  simp only [cov_sum, cov_smul, cov_sub, cov_ev (hR2 x η y) (hW2 x η y) (Z_fwd x η y (Tag.fv _) (Or.inr (Or.inr rfl))),
    cov_ev (hR2 x η y) (hW2 x η y) (Z_bo0 x η y _), hv, zero_sub]
  rw [show ∑ i, -η * MG (Gx x) i p * γ (Tag.bo 0 i) (Tag.bo t' j)
      = -η * ∑ i, MG (Gx x) i p * γ (Tag.bo 0 i) (Tag.bo t' j) by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun _ _ => by ring, ← hs, Finset.mul_sum]
  exact Finset.sum_congr rfl fun _ _ => by ring

/-- **The G-var of a step-1 forward use**: its Gaussian part plus -η (M_G c)_p on the readout. -/
lemma Z_fo1 (p : Fin S) (ζ) : ZZ (Tag.fo 1 p) ζ
    = EV (γ (Tag.fo 1 p) + (-η * ∑ i, MG (Gx x) i p * cc x η y i) • bs Tag.rd) ζ := by
  rw [Z_gauss (hR2 x η y) (hW2 x η y) (Tag.fo 1 p) (Finset.univ : Finset (Fin S)) (fun i => Tag.bo 0 i)
    (fun i => -η * MG (Gx x) i p) (fun i _ => (mem_oppBefore_fo _ _ _).2 ⟨0, i, rfl, by decide⟩)
    (fun _ _ => cst_use x η y _ (by simp [attnUse])) (cx_fo1 x η y p) ζ, ev_add, ev_smul]
  congr 1
  simp only [inp_bo0, ins_smul, ins_bs, Zph x η y Tag.rd rfl ζ, Finset.mul_sum, Finset.sum_mul]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- **The stage-1 Gram entries.** -/
theorem stage1 : Ch.Stage1 x η y where
  rf1 := fun p => by
    rw [GT_ev x η y (Zph x η y _ rfl) (Z_fo1 x η y p), lin_bs, Pi.add_apply, Pi.smul_apply, bs_apply, if_pos rfl,
      gauss_off x η y (by simp [attnUse]), smul_eq_mul, mul_one, zero_add]
    simp only [cc_eq]
  f0f1 := fun p' p => by
    rw [GT_ev x η y (Z_fo0 x η y p') (Z_fo1 x η y p), lin_comm, lin_add, lin_smul, lin_bs,
      gauss_off x η y (by simp [attnUse]), mul_zero, add_zero,
      lin_gg_eq x η y (a := Tag.fo 0 p') (b := Tag.fo 1 p) rfl (by simp [attnUse]),
      gam_comm, Gam_fo1_fo0]

end TensorEngine.Programs.AttnNet.Gm2

end
