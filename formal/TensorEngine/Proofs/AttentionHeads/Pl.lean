/- Every coefficient of the multi-head attention program's forms is a pseudo-Lipschitz function of the moments
   (`attn_regular`): the forms are built from basis forms by sums and products with moments, the loss derivative
   (Lipschitz) of an output moment, the (constant) Gram scalars of the inputs, and softmax weights of score moments
   (2-Lipschitz). -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Cases
import TensorEngine.Proofs.AttentionHeads.Forms
import TensorEngine.Proofs.AttentionLimit.Softmax
import TensorEngine.Proofs.AttentionLimit.LinProg

open Finset

noncomputable section

namespace TensorEngine.Programs.Heads

open Programs.AttnNet (PlT plT_const plT_proj softmaxRow_pl Regular)

variable {H S d T : ℕ}

/-- A form-valued function of the moments with pseudo-Lipschitz coefficients. -/
def PlF (F : (Tag H S d T → ℝ) → LF H S d T) : Prop :=
  ∀ a, PlT (numbering H S d T) fun w => F w a

section Calc

lemma plF_const (G : LF H S d T) : PlF fun _ : Tag H S d T → ℝ => G := fun _ => plT_const _

lemma plF_bs (b : Tag H S d T) : PlF fun _ : Tag H S d T → ℝ => bs b := plF_const _

lemma PlF.add {F G : (Tag H S d T → ℝ) → LF H S d T} (hF : PlF F) (hG : PlF G) :
    PlF fun w => F w + G w := fun a => (hF a).add (hG a)

lemma PlF.sub {F G : (Tag H S d T → ℝ) → LF H S d T} (hF : PlF F) (hG : PlF G) :
    PlF fun w => F w - G w := fun a => (hF a).sub (hG a)

lemma PlF.smul {c : (Tag H S d T → ℝ) → ℝ} {F : (Tag H S d T → ℝ) → LF H S d T}
    (hc : PlT (numbering H S d T) c) (hF : PlF F) : PlF fun w => c w • F w := fun a => by
  have := hc.mul (hF a)
  simpa only [Pi.smul_apply, smul_eq_mul] using this

lemma PlF.sum {ι : Type*} (s : Finset ι) {F : ι → (Tag H S d T → ℝ) → LF H S d T}
    (h : ∀ i ∈ s, PlF (F i)) : PlF fun w => ∑ i ∈ s, F i w := fun a => by
  have := Programs.AttnNet.PlT.sum s (N := numbering H S d T) (F := fun i w => F i w a) fun i hi => h i hi a
  simpa only [Finset.sum_apply] using this

lemma PlF.congr {F G : (Tag H S d T → ℝ) → LF H S d T} (h : ∀ w, F w = G w) (hF : PlF F) : PlF G := by
  have : F = G := funext h
  rwa [← this]

lemma plT_pw (t : Fin (T + 1)) (hd : Fin H) (p q : Fin S) :
    PlT (numbering H S d T) fun w => pw w t hd p q :=
  Programs.AttnNet.PlT.vec (softmaxRow_pl p q) (F := fun j w => w (Tag.sc hd t p j)) fun j => plT_proj _

lemma plT_dSF (t : Fin (T + 1)) (hd : Fin H) (p q : Fin S) :
    PlT (numbering H S d T) fun w => dSF w t hd p q := by
  unfold dSF
  exact (plT_pw t hd p q).mul ((plT_proj _).sub
    (Programs.AttnNet.PlT.sum _ fun j _ => (plT_proj _).mul (plT_pw t hd p j)))

end Calc

variable {η : ℝ} {dl : Fin S → ℝ → ℝ}

/-- The forms the later blocks read. -/
structure PlHist (H S d T : ℕ) (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ) (s : Fin (T + 1)) : Prop where
  Hf : ∀ p, PlF fun m : Tag H S d T → ℝ => (sdF x η dl m s).Hf p
  A : ∀ hd p, PlF fun m : Tag H S d T → ℝ => (sdF x η dl m s).A hd p
  Y : ∀ hd p, PlF fun m : Tag H S d T → ℝ => (sdF x η dl m s).Y hd p
  gy : ∀ p, PlF fun m : Tag H S d T → ℝ => (sdF x η dl m s).gy p
  gZ : ∀ k hd p, PlF fun m : Tag H S d T → ℝ => (sdF x η dl m s).gZ k hd p
  gH : ∀ p, PlF fun m : Tag H S d T → ℝ => (sdF x η dl m s).gH p

/-- All forms of block t. -/
structure PlLoc (H S d T : ℕ) (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ) (t : Fin (T + 1)) : Prop where
  Hf : ∀ p, PlF fun m : Tag H S d T → ℝ => (sdF x η dl m t).Hf p
  Z : ∀ k hd p, PlF fun m : Tag H S d T → ℝ => (sdF x η dl m t).Z k hd p
  A : ∀ hd p, PlF fun m : Tag H S d T → ℝ => (sdF x η dl m t).A hd p
  Y : ∀ hd p, PlF fun m : Tag H S d T → ℝ => (sdF x η dl m t).Y hd p
  v : PlF fun m : Tag H S d T → ℝ => (sdF x η dl m t).v
  gy : ∀ p, PlF fun m : Tag H S d T → ℝ => (sdF x η dl m t).gy p
  gA : ∀ hd p, PlF fun m : Tag H S d T → ℝ => (sdF x η dl m t).gA hd p
  gZ : ∀ k hd p, PlF fun m : Tag H S d T → ℝ => (sdF x η dl m t).gZ k hd p
  gH : ∀ p, PlF fun m : Tag H S d T → ℝ => (sdF x η dl m t).gH p

lemma PlLoc.hist {x : Fin S → Fin d → ℝ} {t : Fin (T + 1)} (h : PlLoc H S d T x η dl t) :
    PlHist H S d T x η dl t :=
  ⟨h.Hf, h.A, h.Y, h.gy, h.gZ, h.gH⟩

lemma plLoc_of_hist (hl : ∀ p, GenX.Lip (dl p)) (x : Fin S → Fin d → ℝ) (t : Fin (T + 1))
    (hist : ∀ r : Fin t.val, PlHist H S d T x η dl (stp t r)) : PlLoc H S d T x η dl t := by
  have hHf : ∀ p, PlF fun m : Tag H S d T → ℝ => hfF x η t (fun r => sdF x η dl m (stp t r)) p := fun p => by
    unfold hfF
    refine PlF.sub (plF_const _) (PlF.smul (plT_const η) (PlF.sum _ fun r _ => PlF.sum _ fun p' _ => ?_))
    exact PlF.smul (plT_const _) ((hist r).gH p')
  have hZ : ∀ k hd p, PlF fun m : Tag H S d T → ℝ => zF η m t (fun r => sdF x η dl m (stp t r)) k hd p :=
    fun k hd p => by
    unfold zF
    refine PlF.sub (plF_bs _) (PlF.smul (plT_const η) (PlF.sum _ fun r _ => PlF.sum _ fun p' _ => ?_))
    exact PlF.smul (plT_proj _) ((hist r).gZ k hd p')
  have hA : ∀ hd p, PlF fun m : Tag H S d T → ℝ => aF η m t (fun r => sdF x η dl m (stp t r)) hd p :=
    fun hd p => by
    unfold aF
    exact PlF.sum _ fun q _ => PlF.smul (plT_pw t hd p q) (hZ 2 hd q)
  have hY : ∀ hd p, PlF fun m : Tag H S d T → ℝ => yF η m t (fun r => sdF x η dl m (stp t r)) hd p :=
    fun hd p => by
    unfold yF
    refine PlF.sub (plF_bs _) (PlF.smul (plT_const η) (PlF.sum _ fun r _ => PlF.sum _ fun p' _ => ?_))
    exact PlF.smul (plT_proj _) ((hist r).gy p')
  have hv : PlF fun m : Tag H S d T → ℝ => rdF η dl m t (fun r => sdF x η dl m (stp t r)) := by
    unfold rdF
    refine PlF.sub (plF_bs _) (PlF.smul (plT_const η) (PlF.sum _ fun r _ => PlF.sum _ fun p' _ => ?_))
    refine PlF.smul ((plT_proj _).comp (hl p')) ?_
    unfold ytot
    exact PlF.sum _ fun hd _ => (hist r).Y hd p'
  have hgy : ∀ p, PlF fun m : Tag H S d T → ℝ => gyF η dl m t (fun r => sdF x η dl m (stp t r)) p :=
    fun p => by
    unfold gyF
    exact PlF.smul ((plT_proj _).comp (hl p)) hv
  have hgA : ∀ hd p, PlF fun m : Tag H S d T → ℝ => gAF η m t (fun r => sdF x η dl m (stp t r)) hd p :=
    fun hd p => by
    unfold gAF
    refine PlF.sub (plF_bs _) (PlF.smul (plT_const η) (PlF.sum _ fun r _ => PlF.sum _ fun p' _ => ?_))
    exact PlF.smul (plT_proj _) ((hist r).A hd p')
  have hgV : ∀ hd q, PlF fun m : Tag H S d T → ℝ => gVF η m t (fun r => sdF x η dl m (stp t r)) hd q :=
    fun hd q => by
    unfold gVF
    exact PlF.sum _ fun p _ => PlF.smul (plT_pw t hd p q) (hgA hd p)
  have hgQ : ∀ hd p, PlF fun m : Tag H S d T → ℝ => gQF η m t (fun r => sdF x η dl m (stp t r)) hd p :=
    fun hd p => by
    unfold gQF
    exact PlF.sum _ fun q _ => PlF.smul (plT_dSF t hd p q) (hZ 1 hd q)
  have hgK : ∀ hd q, PlF fun m : Tag H S d T → ℝ => gKF η m t (fun r => sdF x η dl m (stp t r)) hd q :=
    fun hd q => by
    unfold gKF
    exact PlF.sum _ fun p _ => PlF.smul (plT_dSF t hd p q) (hZ 0 hd p)
  have hgZ : ∀ k hd p, PlF fun m : Tag H S d T → ℝ => gZF η m t (fun r => sdF x η dl m (stp t r)) k hd p :=
    fun k hd p => by
    fin_cases k
    · exact hgQ hd p
    · exact hgK hd p
    · exact hgV hd p
  have hgH : ∀ p, PlF fun m : Tag H S d T → ℝ => gHF η m t (fun r => sdF x η dl m (stp t r)) p := fun p => by
    unfold gHF
    refine PlF.sum _ fun hd _ => PlF.sum _ fun k _ => PlF.sub (plF_bs _)
      (PlF.smul (plT_const η) (PlF.sum _ fun r _ => PlF.sum _ fun p' _ => ?_))
    exact PlF.smul (plT_proj _) ((hist r).Hf p')
  exact ⟨fun p => (hHf p).congr fun w => (sdF_Hf x η dl w t p).symm,
    fun k hd p => (hZ k hd p).congr fun w => (sdF_Z x η dl w t k hd p).symm,
    fun hd p => (hA hd p).congr fun w => (sdF_A x η dl w t hd p).symm,
    fun hd p => (hY hd p).congr fun w => (sdF_Y x η dl w t hd p).symm,
    hv.congr fun w => (sdF_v x η dl w t).symm,
    fun p => (hgy p).congr fun w => (sdF_gy x η dl w t p).symm,
    fun hd p => (hgA hd p).congr fun w => (sdF_gA x η dl w t hd p).symm,
    fun k hd p => (hgZ k hd p).congr fun w => (sdF_gZ x η dl w t k hd p).symm,
    fun p => (hgH p).congr fun w => (sdF_gH x η dl w t p).symm⟩

theorem plLoc (hl : ∀ p, GenX.Lip (dl p)) (x : Fin S → Fin d → ℝ) (t : Fin (T + 1)) :
    PlLoc H S d T x η dl t := by
  induction' hn : t.val using Nat.strong_induction_on with n ih generalizing t
  exact plLoc_of_hist hl x t fun r => (ih r.val (by rw [← hn]; exact r.isLt) (stp t r) rfl).hist

/-- **Every coefficient of the multi-head attention program is pseudo-Lipschitz in the moments** (when the loss
    derivatives are Lipschitz). -/
theorem attn_regular (hl : ∀ p, GenX.Lip (dl p)) (x : Fin S → Fin d → ℝ) :
    Programs.AttnNet.Regular (N := numbering H S d T) (attnSpec x η dl) := by
  have L := fun t : Fin (T + 1) => plLoc (H := H) (η := η) hl x t
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro a
    show PlT _ fun _ => if attnUse a = none then (1 : ℝ) else 0
    exact plT_const _
  · intro a a'
    show PlT _ fun w => attnInp x η dl a w a'
    cases a with
    | fz k hd t p => exact (L t).Hf p a'
    | fo hd t p => exact (L t).A hd p a'
    | bo hd t p => exact (L t).gy p a'
    | bz k hd t p => exact (L t).gZ k hd p a'
    | _ => exact plT_const 0
  · intro a a'
    show PlT _ fun w => attnPa x η dl a w a'
    cases a with
    | gh t r p' p =>
        by_cases hr : r.val < t.val
        · simp only [attnPa, if_pos hr]
          exact (L r).Hf p' a'
        · simp only [attnPa, if_neg hr, Pi.zero_apply]
          exact plT_const 0
    | sc hd t p q => exact (L t).Z 0 hd p a'
    | aa hd t r p' p =>
        by_cases hr : r.val < t.val
        · simp only [attnPa, if_pos hr]
          exact (L r).A hd p' a'
        · simp only [attnPa, if_neg hr, Pi.zero_apply]
          exact plT_const 0
    | fm t p => exact (L t).v a'
    | yy t r p' p =>
        by_cases hr : r.val < t.val
        · simp only [attnPa, if_pos hr]
          exact (L r).gy p' a'
        · simp only [attnPa, if_neg hr, Pi.zero_apply]
          exact plT_const 0
    | dp hd t p q => exact (L t).gA hd p a'
    | zz k hd t r p' p =>
        by_cases hr : r.val < t.val
        · simp only [attnPa, if_pos hr]
          exact (L r).gZ k hd p' a'
        · simp only [attnPa, if_neg hr, Pi.zero_apply]
          exact plT_const 0
    | _ => exact plT_const 0
  · intro a a'
    show PlT _ fun w => attnPb x η dl a w a'
    cases a with
    | gh t r p' p =>
        by_cases hr : r.val < t.val
        · simp only [attnPb, if_pos hr]
          exact (L t).Hf p a'
        · simp only [attnPb, if_neg hr, Pi.zero_apply]
          exact plT_const 0
    | sc hd t p q => exact (L t).Z 1 hd q a'
    | aa hd t r p' p =>
        by_cases hr : r.val < t.val
        · simp only [attnPb, if_pos hr]
          exact (L t).A hd p a'
        · simp only [attnPb, if_neg hr, Pi.zero_apply]
          exact plT_const 0
    | fm t p =>
        show PlT _ fun w => ytot (sdF x η dl w t) p a'
        unfold ytot
        simpa only [Finset.sum_apply] using
          Programs.AttnNet.PlT.sum (N := numbering H S d T) (univ : Finset (Fin H))
            (F := fun hd w => (sdF x η dl w t).Y hd p a') fun hd _ => (L t).Y hd p a'
    | yy t r p' p =>
        by_cases hr : r.val < t.val
        · simp only [attnPb, if_pos hr]
          exact (L t).gy p a'
        · simp only [attnPb, if_neg hr, Pi.zero_apply]
          exact plT_const 0
    | dp hd t p q => exact (L t).Z 2 hd q a'
    | zz k hd t r p' p =>
        by_cases hr : r.val < t.val
        · simp only [attnPb, if_pos hr]
          exact (L t).gZ k hd p a'
        · simp only [attnPb, if_neg hr, Pi.zero_apply]
          exact plT_const 0
    | _ => exact plT_const 0

end TensorEngine.Programs.Heads
