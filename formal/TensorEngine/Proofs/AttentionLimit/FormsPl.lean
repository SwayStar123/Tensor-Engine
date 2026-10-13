/- Every coefficient of the attention program's forms is a pseudo-Lipschitz function of the moments (`attn_regular`):
   the forms are built from basis forms by sums and products with moments, the loss derivative (Lipschitz) of an
   output moment, and softmax weights of score moments (2-Lipschitz). -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AttentionLimit.FormsOrder2
import TensorEngine.Proofs.AttentionLimit.Softmax

open Finset

noncomputable section

namespace TensorEngine.Programs.AttnNet

variable {S d T : ℕ}

/-- A form-valued function of the moments with pseudo-Lipschitz coefficients. -/
def PlF (F : (Tag S d T → ℝ) → LF S d T) : Prop := ∀ a, PlT (numbering S d T) fun w => F w a

section Calc

lemma plF_const (G : LF S d T) : PlF fun _ : Tag S d T → ℝ => G := fun a => plT_const _

lemma plF_zero : PlF fun _ : Tag S d T → ℝ => (0 : LF S d T) := fun a => plT_const 0

lemma plF_bs (b : Tag S d T) : PlF fun _ : Tag S d T → ℝ => bs b := plF_const _

lemma PlF.add {F G : (Tag S d T → ℝ) → LF S d T} (hF : PlF F) (hG : PlF G) : PlF fun w => F w + G w :=
  fun a => (hF a).add (hG a)

lemma PlF.sub {F G : (Tag S d T → ℝ) → LF S d T} (hF : PlF F) (hG : PlF G) : PlF fun w => F w - G w :=
  fun a => (hF a).sub (hG a)

lemma PlF.smul {c : (Tag S d T → ℝ) → ℝ} {F : (Tag S d T → ℝ) → LF S d T} (hc : PlT (numbering S d T) c)
    (hF : PlF F) : PlF fun w => c w • F w := fun a => by
  have := hc.mul (hF a)
  simpa only [Pi.smul_apply, smul_eq_mul] using this

lemma PlF.sum {ι : Type*} (s : Finset ι) {F : ι → (Tag S d T → ℝ) → LF S d T} (h : ∀ i ∈ s, PlF (F i)) :
    PlF fun w => ∑ i ∈ s, F i w := fun a => by
  have := PlT.sum s (N := numbering S d T) (F := fun i w => F i w a) fun i hi => h i hi a
  simpa only [Finset.sum_apply] using this

lemma plT_pw (t : Fin (T + 1)) (p q : Fin S) :
    PlT (numbering S d T) fun w => pw w t p q :=
  PlT.vec (softmaxRow_pl p q) (F := fun j w => w (Tag.sc t p j)) fun j => plT_proj _

lemma plT_dSF (t : Fin (T + 1)) (p q : Fin S) : PlT (numbering S d T) fun w => dSF w t p q := by
  unfold dSF
  exact (plT_pw t p q).mul ((plT_proj _).sub (PlT.sum _ fun j _ => (plT_proj _).mul (plT_pw t p j)))

end Calc

variable {η : ℝ} {dl : Fin S → ℝ → ℝ}

/-- The six forms the later blocks read. -/
def PlHist (d : ℕ) (η : ℝ) (dl : Fin S → ℝ → ℝ) (s : Fin (T + 1)) : Prop :=
  ∀ p, (PlF fun m : Tag S d T → ℝ => (sdF η dl m s).A p) ∧ (PlF fun m : Tag S d T → ℝ => (sdF η dl m s).Y p) ∧
    (PlF fun m : Tag S d T → ℝ => (sdF η dl m s).gy p) ∧ (PlF fun m : Tag S d T → ℝ => (sdF η dl m s).gQ p) ∧
    (PlF fun m : Tag S d T → ℝ => (sdF η dl m s).gK p) ∧ (PlF fun m : Tag S d T → ℝ => (sdF η dl m s).gV p)

/-- All forms of block t. -/
def PlLoc (d : ℕ) (η : ℝ) (dl : Fin S → ℝ → ℝ) (t : Fin (T + 1)) : Prop :=
  (∀ p, PlF fun m : Tag S d T → ℝ => (sdF η dl m t).Q p) ∧ (∀ p, PlF fun m : Tag S d T → ℝ => (sdF η dl m t).K p) ∧
  (∀ p, PlF fun m : Tag S d T → ℝ => (sdF η dl m t).V p) ∧ (∀ p, PlF fun m : Tag S d T → ℝ => (sdF η dl m t).A p) ∧
  (∀ p, PlF fun m : Tag S d T → ℝ => (sdF η dl m t).Y p) ∧ (PlF fun m : Tag S d T → ℝ => (sdF η dl m t).v) ∧
  (∀ p, PlF fun m : Tag S d T → ℝ => (sdF η dl m t).gy p) ∧ (∀ p, PlF fun m : Tag S d T → ℝ => (sdF η dl m t).gA p) ∧
  (∀ p, PlF fun m : Tag S d T → ℝ => (sdF η dl m t).gV p) ∧ (∀ p, PlF fun m : Tag S d T → ℝ => (sdF η dl m t).gQ p) ∧
  (∀ p, PlF fun m : Tag S d T → ℝ => (sdF η dl m t).gK p)

lemma PlF.congr {F G : (Tag S d T → ℝ) → LF S d T} (h : ∀ w, F w = G w) (hF : PlF F) : PlF G := by
  have : F = G := funext h
  rwa [← this]

lemma plLoc_of_hist (hl : ∀ p, GenX.Lip (dl p)) (t : Fin (T + 1)) (hist : ∀ r : Fin t.val, PlHist d η dl (stp t r)) :
    PlLoc d η dl t := by
  have hQ : ∀ p, PlF fun m : Tag S d T → ℝ => qF η m t (fun r => sdF η dl m (stp t r)) p := fun p => by
    unfold qF
    refine PlF.sub (plF_bs _) (PlF.smul (plT_const η) (PlF.sum _ fun r _ => PlF.sum _ fun p' _ => ?_))
    exact PlF.smul (plT_proj _) (hist r p').2.2.2.1
  have hK : ∀ p, PlF fun m : Tag S d T → ℝ => kF η m t (fun r => sdF η dl m (stp t r)) p := fun p => by
    unfold kF
    refine PlF.sub (plF_bs _) (PlF.smul (plT_const η) (PlF.sum _ fun r _ => PlF.sum _ fun p' _ => ?_))
    exact PlF.smul (plT_proj _) (hist r p').2.2.2.2.1
  have hV : ∀ p, PlF fun m : Tag S d T → ℝ => vvF η m t (fun r => sdF η dl m (stp t r)) p := fun p => by
    unfold vvF
    refine PlF.sub (plF_bs _) (PlF.smul (plT_const η) (PlF.sum _ fun r _ => PlF.sum _ fun p' _ => ?_))
    exact PlF.smul (plT_proj _) (hist r p').2.2.2.2.2
  have hA : ∀ p, PlF fun m : Tag S d T → ℝ => aF η m t (fun r => sdF η dl m (stp t r)) p := fun p => by
    unfold aF
    exact PlF.sum _ fun q _ => PlF.smul (plT_pw t p q) (hV q)
  have hY : ∀ p, PlF fun m : Tag S d T → ℝ => yF η m t (fun r => sdF η dl m (stp t r)) p := fun p => by
    unfold yF
    refine PlF.sub (plF_bs _) (PlF.smul (plT_const η) (PlF.sum _ fun r _ => PlF.sum _ fun p' _ => ?_))
    exact PlF.smul (plT_proj _) (hist r p').2.2.1
  have hv : PlF fun m : Tag S d T → ℝ => rdF η dl m t (fun r => sdF η dl m (stp t r)) := by
    unfold rdF
    refine PlF.sub (plF_bs _) (PlF.smul (plT_const η) (PlF.sum _ fun r _ => PlF.sum _ fun p' _ => ?_))
    exact PlF.smul ((plT_proj _).comp (hl p')) (hist r p').2.1
  have hgy : ∀ p, PlF fun m : Tag S d T → ℝ => gyF η dl m t (fun r => sdF η dl m (stp t r)) p := fun p => by
    unfold gyF
    exact PlF.smul ((plT_proj _).comp (hl p)) hv
  have hgA : ∀ p, PlF fun m : Tag S d T → ℝ => gAF η m t (fun r => sdF η dl m (stp t r)) p := fun p => by
    unfold gAF
    refine PlF.sub (plF_bs _) (PlF.smul (plT_const η) (PlF.sum _ fun r _ => PlF.sum _ fun p' _ => ?_))
    exact PlF.smul (plT_proj _) (hist r p').1
  have hgV : ∀ q, PlF fun m : Tag S d T → ℝ => gVF η m t (fun r => sdF η dl m (stp t r)) q := fun q => by
    unfold gVF
    exact PlF.sum _ fun p _ => PlF.smul (plT_pw t p q) (hgA p)
  have hgQ : ∀ p, PlF fun m : Tag S d T → ℝ => gQF η m t (fun r => sdF η dl m (stp t r)) p := fun p => by
    unfold gQF
    exact PlF.sum _ fun q _ => PlF.smul (plT_dSF t p q) (hK q)
  have hgK : ∀ q, PlF fun m : Tag S d T → ℝ => gKF η m t (fun r => sdF η dl m (stp t r)) q := fun q => by
    unfold gKF
    exact PlF.sum _ fun p _ => PlF.smul (plT_dSF t p q) (hQ p)
  exact ⟨fun p => (hQ p).congr fun w => (sdF_Q η dl w t p).symm,
    fun p => (hK p).congr fun w => (sdF_K η dl w t p).symm,
    fun p => (hV p).congr fun w => (sdF_V η dl w t p).symm,
    fun p => (hA p).congr fun w => (sdF_A η dl w t p).symm,
    fun p => (hY p).congr fun w => (sdF_Y η dl w t p).symm,
    hv.congr fun w => (sdF_v η dl w t).symm,
    fun p => (hgy p).congr fun w => (sdF_gy η dl w t p).symm,
    fun p => (hgA p).congr fun w => (sdF_gA η dl w t p).symm,
    fun p => (hgV p).congr fun w => (sdF_gV η dl w t p).symm,
    fun p => (hgQ p).congr fun w => (sdF_gQ η dl w t p).symm,
    fun p => (hgK p).congr fun w => (sdF_gK η dl w t p).symm⟩

lemma PlLoc.hist {t : Fin (T + 1)} (h : PlLoc d η dl t) : PlHist d η dl t := by
  obtain ⟨-, -, -, hA, hY, -, hgy, -, hgV, hgQ, hgK⟩ := h
  exact fun p => ⟨hA p, hY p, hgy p, hgQ p, hgK p, hgV p⟩

theorem plLoc (hl : ∀ p, GenX.Lip (dl p)) (t : Fin (T + 1)) : PlLoc d η dl t := by
  induction' hn : t.val using Nat.strong_induction_on with n ih generalizing t
  exact plLoc_of_hist hl t fun r => (ih r.val (by rw [← hn]; exact r.isLt) (stp t r) rfl).hist

/-- **Every coefficient of the attention program is pseudo-Lipschitz in the moments** (when the loss derivatives
    are Lipschitz). -/
theorem attn_regular (hl : ∀ p, GenX.Lip (dl p)) (x : Fin S → Fin d → ℝ) :
    Regular (N := numbering S d T) (attnSpec x η dl) := by
  have L := fun t : Fin (T + 1) => plLoc (d := d) (η := η) hl t
  have hFc : ∀ p, PlF fun _ : Tag S d T → ℝ => hF (T := T) x p := fun p => plF_const _
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro a
    exact plT_const _
  · intro a a'
    show PlT _ fun w => attnInp x η dl a w a'
    cases a with
    | fq p => exact hFc p a'
    | fk p => exact hFc p a'
    | fv p => exact hFc p a'
    | fo t p => exact (L t).2.2.2.1 p a'
    | bo t p => exact (L t).2.2.2.2.2.2.1 p a'
    | _ => exact plT_const 0
  · intro a a'
    show PlT _ fun w => attnPa x η dl a w a'
    cases a with
    | gh p p' => exact hFc p a'
    | sc t p q => exact (L t).1 p a'
    | aa t r p' p =>
        by_cases hr : r.val < t.val
        · simp only [attnPa, if_pos hr]
          exact (L r).2.2.2.1 p' a'
        · simp only [attnPa, if_neg hr, Pi.zero_apply]
          exact plT_const 0
    | fm t p => exact (L t).2.2.2.2.2.1 a'
    | yy t r p' p =>
        by_cases hr : r.val < t.val
        · simp only [attnPa, if_pos hr]
          exact (L r).2.2.2.2.2.2.1 p' a'
        · simp only [attnPa, if_neg hr, Pi.zero_apply]
          exact plT_const 0
    | dp t p q => exact (L t).2.2.2.2.2.2.2.1 p a'
    | _ => exact plT_const 0
  · intro a a'
    show PlT _ fun w => attnPb x η dl a w a'
    cases a with
    | gh p p' => exact hFc p' a'
    | sc t p q => exact (L t).2.1 q a'
    | aa t r p' p =>
        by_cases hr : r.val < t.val
        · simp only [attnPb, if_pos hr]
          exact (L t).2.2.2.1 p a'
        · simp only [attnPb, if_neg hr, Pi.zero_apply]
          exact plT_const 0
    | fm t p => exact (L t).2.2.2.2.1 p a'
    | yy t r p' p =>
        by_cases hr : r.val < t.val
        · simp only [attnPb, if_pos hr]
          exact (L t).2.2.2.2.2.2.1 p a'
        · simp only [attnPb, if_neg hr, Pi.zero_apply]
          exact plT_const 0
    | dp t p q => exact (L t).2.2.1 q a'
    | _ => exact plT_const 0

end TensorEngine.Programs.AttnNet
