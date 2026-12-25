/- The bounds of the attention forms (support below a rank, dependence on moments of smaller rank): induction over the
   blocks (`locBd`), then `attn_wellOrdered` by `wellOrdered_of_bd` (the calculus is `WellOrder.lean`). Block t has base
   B = 16 (t + 1); its families sit at B + 1 (sc), B + 2 (aa), B + 3 (fo), B + 4 (fm), B + 5 (yy), B + 6 (bo),
   B + 7 (dp). The forms of block t are bounded by B + 8. -/
import Mathlib.Tactic.Cases
import TensorEngine.Proofs.AttentionLimit.Forms
import TensorEngine.Proofs.AttentionLimit.WellOrder

open Finset

noncomputable section

namespace TensorEngine.Programs.AttnNet

variable {S d T : ℕ} (η : ℝ) (dl : Fin S → ℝ → ℝ)

/-- The base rank of block t. -/
abbrev bB (t : Fin (T + 1)) : ℕ := 16 * (t.val + 1)

lemma sdF_Q (m : Tag S d T → ℝ) (t : Fin (T + 1)) (p : Fin S) :
    (sdF η dl m t).Q p = qF η m t (fun r => sdF η dl m (stp t r)) p := by rw [sdF_eq]; rfl
lemma sdF_K (m : Tag S d T → ℝ) (t : Fin (T + 1)) (p : Fin S) :
    (sdF η dl m t).K p = kF η m t (fun r => sdF η dl m (stp t r)) p := by rw [sdF_eq]; rfl
lemma sdF_V (m : Tag S d T → ℝ) (t : Fin (T + 1)) (p : Fin S) :
    (sdF η dl m t).V p = vvF η m t (fun r => sdF η dl m (stp t r)) p := by rw [sdF_eq]; rfl
lemma sdF_A (m : Tag S d T → ℝ) (t : Fin (T + 1)) (p : Fin S) :
    (sdF η dl m t).A p = aF η m t (fun r => sdF η dl m (stp t r)) p := by rw [sdF_eq]; rfl
lemma sdF_Y (m : Tag S d T → ℝ) (t : Fin (T + 1)) (p : Fin S) :
    (sdF η dl m t).Y p = yF η m t (fun r => sdF η dl m (stp t r)) p := by rw [sdF_eq]; rfl
lemma sdF_gy (m : Tag S d T → ℝ) (t : Fin (T + 1)) (p : Fin S) :
    (sdF η dl m t).gy p = gyF η dl m t (fun r => sdF η dl m (stp t r)) p := by rw [sdF_eq]; rfl
lemma sdF_gA (m : Tag S d T → ℝ) (t : Fin (T + 1)) (p : Fin S) :
    (sdF η dl m t).gA p = gAF η m t (fun r => sdF η dl m (stp t r)) p := by rw [sdF_eq]; rfl
lemma sdF_gQ (m : Tag S d T → ℝ) (t : Fin (T + 1)) (p : Fin S) :
    (sdF η dl m t).gQ p = gQF η m t (fun r => sdF η dl m (stp t r)) p := by rw [sdF_eq]; rfl
lemma sdF_gK (m : Tag S d T → ℝ) (t : Fin (T + 1)) (p : Fin S) :
    (sdF η dl m t).gK p = gKF η m t (fun r => sdF η dl m (stp t r)) p := by rw [sdF_eq]; rfl
lemma sdF_gV (m : Tag S d T → ℝ) (t : Fin (T + 1)) (p : Fin S) :
    (sdF η dl m t).gV p = gVF η m t (fun r => sdF η dl m (stp t r)) p := by rw [sdF_eq]; rfl
lemma sdF_v (m : Tag S d T → ℝ) (t : Fin (T + 1)) :
    (sdF η dl m t).v = rdF η dl m t (fun r => sdF η dl m (stp t r)) := by rw [sdF_eq]; rfl

/-- The bounds of the forms of block t. -/
def LocBd (d : ℕ) (η : ℝ) (dl : Fin S → ℝ → ℝ) (t : Fin (T + 1)) : Prop :=
  (∀ p, Bd Tag.rk (bB t) (bB t) fun m : Tag S d T → ℝ => (sdF η dl m t).Q p) ∧
  (∀ p, Bd Tag.rk (bB t) (bB t) fun m : Tag S d T → ℝ => (sdF η dl m t).K p) ∧
  (∀ p, Bd Tag.rk (bB t) (bB t) fun m : Tag S d T → ℝ => (sdF η dl m t).V p) ∧
  (∀ p, Bd Tag.rk (bB t) (bB t + 2) fun m : Tag S d T → ℝ => (sdF η dl m t).A p) ∧
  (∀ p, Bd Tag.rk (bB t + 4) (bB t + 3) fun m : Tag S d T → ℝ => (sdF η dl m t).Y p) ∧
  (Bd Tag.rk (bB t) (bB t) fun m : Tag S d T → ℝ => (sdF η dl m t).v) ∧
  (∀ p, Bd Tag.rk (bB t) (bB t + 5) fun m : Tag S d T → ℝ => (sdF η dl m t).gy p) ∧
  (∀ p, Bd Tag.rk (bB t + 7) (bB t + 6) fun m : Tag S d T → ℝ => (sdF η dl m t).gA p) ∧
  (∀ p, Bd Tag.rk (bB t + 7) (bB t + 8) fun m : Tag S d T → ℝ => (sdF η dl m t).gV p) ∧
  (∀ p, Bd Tag.rk (bB t) (bB t + 8) fun m : Tag S d T → ℝ => (sdF η dl m t).gQ p) ∧
  (∀ p, Bd Tag.rk (bB t) (bB t + 8) fun m : Tag S d T → ℝ => (sdF η dl m t).gK p)

/-- What the later blocks read of block s. -/
def HistBd (d : ℕ) (η : ℝ) (dl : Fin S → ℝ → ℝ) (s : Fin (T + 1)) : Prop :=
  ∀ p, (Bd Tag.rk (bB s + 8) (bB s + 8) fun m : Tag S d T → ℝ => (sdF η dl m s).A p) ∧
    (Bd Tag.rk (bB s + 8) (bB s + 8) fun m : Tag S d T → ℝ => (sdF η dl m s).Y p) ∧
    (Bd Tag.rk (bB s + 8) (bB s + 8) fun m : Tag S d T → ℝ => (sdF η dl m s).gy p) ∧
    (Bd Tag.rk (bB s + 8) (bB s + 8) fun m : Tag S d T → ℝ => (sdF η dl m s).gQ p) ∧
    (Bd Tag.rk (bB s + 8) (bB s + 8) fun m : Tag S d T → ℝ => (sdF η dl m s).gK p) ∧
    (Bd Tag.rk (bB s + 8) (bB s + 8) fun m : Tag S d T → ℝ => (sdF η dl m s).gV p)

variable {η dl}

lemma LocBd.hist {t : Fin (T + 1)} (h : LocBd d η dl t) : HistBd d η dl t := by
  obtain ⟨-, -, -, hA, hY, -, hgy, -, hgV, hgQ, hgK⟩ := h
  exact fun p => ⟨(hA p).mono (by omega) (by omega), (hY p).mono (by omega) (by omega),
    (hgy p).mono (by omega) (by omega), (hgQ p).mono (by omega) (by omega),
    (hgK p).mono (by omega) (by omega), (hgV p).mono (by omega) (by omega)⟩

lemma depS_pw (t : Fin (T + 1)) (p q : Fin S) : DepS Tag.rk (bB t + 2) fun m : Tag S d T → ℝ => pw m t p q := by
  intro w w' hm
  have h : (fun j => w (Tag.sc t p j)) = fun j => w' (Tag.sc t p j) :=
    funext fun j => hm _ (by simp only [Tag.rk, bB]; omega)
  simp only [pw, h]

lemma depS_dp (t : Fin (T + 1)) (p q : Fin S) : DepS Tag.rk (bB t + 8) fun m : Tag S d T → ℝ => m (Tag.dp t p q) :=
  depS_proj _ (by simp only [Tag.rk, bB]; omega)

lemma depS_dSF (t : Fin (T + 1)) (p q : Fin S) : DepS Tag.rk (bB t + 8) fun m : Tag S d T → ℝ => dSF m t p q := by
  unfold dSF
  exact ((depS_pw t p q).mono (by omega)).mul
    ((depS_dp t p q).sub (DepS.sum _ fun j _ => (depS_dp t p j).mul ((depS_pw t p j).mono (by omega))))

lemma locBd_of_hist (t : Fin (T + 1)) (hist : ∀ r : Fin t.val, HistBd d η dl (stp t r)) : LocBd d η dl t := by
  have hle : ∀ r : Fin t.val, bB (stp t r) + 8 ≤ bB t := fun r => by
    have := r.isLt
    simp only [bB, stp]
    omega
  have hQ : ∀ p, Bd Tag.rk (bB t) (bB t) fun m => qF η m t (fun r => sdF η dl m (stp t r)) p := fun p => by
    unfold qF
    refine Bd.sub (Bd.bs _ (by simp only [Tag.rk, bB]; omega)) (Bd.smulc η (Bd.sum _ fun r _ => Bd.sum _ fun p' _ => ?_))
    exact Bd.smul (depS_proj _ (by simp only [Tag.rk, bB]; omega))
      (((hist r p').2.2.2.1).mono (hle r) (hle r))
  have hK : ∀ p, Bd Tag.rk (bB t) (bB t) fun m => kF η m t (fun r => sdF η dl m (stp t r)) p := fun p => by
    unfold kF
    refine Bd.sub (Bd.bs _ (by simp only [Tag.rk, bB]; omega)) (Bd.smulc η (Bd.sum _ fun r _ => Bd.sum _ fun p' _ => ?_))
    exact Bd.smul (depS_proj _ (by simp only [Tag.rk, bB]; omega))
      (((hist r p').2.2.2.2.1).mono (hle r) (hle r))
  have hV : ∀ p, Bd Tag.rk (bB t) (bB t) fun m => vvF η m t (fun r => sdF η dl m (stp t r)) p := fun p => by
    unfold vvF
    refine Bd.sub (Bd.bs _ (by simp only [Tag.rk, bB]; omega)) (Bd.smulc η (Bd.sum _ fun r _ => Bd.sum _ fun p' _ => ?_))
    exact Bd.smul (depS_proj _ (by simp only [Tag.rk, bB]; omega))
      (((hist r p').2.2.2.2.2).mono (hle r) (hle r))
  have hA : ∀ p, Bd Tag.rk (bB t) (bB t + 2) fun m => aF η m t (fun r => sdF η dl m (stp t r)) p := fun p => by
    unfold aF
    exact Bd.sum _ fun q _ => Bd.smul (depS_pw t p q) ((hV q).mono le_rfl (by omega))
  have hY : ∀ p, Bd Tag.rk (bB t + 4) (bB t + 3) fun m => yF η m t (fun r => sdF η dl m (stp t r)) p := fun p => by
    unfold yF
    refine Bd.sub (Bd.bs _ (by simp only [Tag.rk, bB]; omega)) (Bd.smulc η (Bd.sum _ fun r _ => Bd.sum _ fun p' _ => ?_))
    exact Bd.smul (depS_proj _ (by simp only [Tag.rk, bB, stp]; omega))
      (((hist r p').2.2.1).mono (by have := hle r; omega) (by have := hle r; omega))
  have hv : Bd Tag.rk (bB t) (bB t) fun m : Tag S d T → ℝ => rdF η dl m t (fun r => sdF η dl m (stp t r)) := by
    unfold rdF
    refine Bd.sub (Bd.bs _ (by simp only [Tag.rk, bB]; omega)) (Bd.smulc η (Bd.sum _ fun r _ => Bd.sum _ fun p' _ => ?_))
    have hr := r.isLt
    exact Bd.smul (DepS.comp (depS_proj _ (by simp only [Tag.rk, bB, stp]; omega)) (dl p'))
      (((hist r p').2.1).mono (hle r) (hle r))
  have hgy : ∀ p, Bd Tag.rk (bB t) (bB t + 5) fun m => gyF η dl m t (fun r => sdF η dl m (stp t r)) p := fun p => by
    unfold gyF
    exact Bd.smul (DepS.comp (depS_proj _ (by simp only [Tag.rk, bB]; omega)) (dl p)) (hv.mono le_rfl (by omega))
  have hgA : ∀ p, Bd Tag.rk (bB t + 7) (bB t + 6) fun m => gAF η m t (fun r => sdF η dl m (stp t r)) p := fun p => by
    unfold gAF
    refine Bd.sub (Bd.bs _ (by simp only [Tag.rk, bB]; omega)) (Bd.smulc η (Bd.sum _ fun r _ => Bd.sum _ fun p' _ => ?_))
    have hr := r.isLt
    exact Bd.smul (depS_proj _ (by simp only [Tag.rk, bB, stp]; omega))
      (((hist r p').1).mono (by have := hle r; omega) (by have := hle r; omega))
  have hgV : ∀ q, Bd Tag.rk (bB t + 7) (bB t + 8) fun m => gVF η m t (fun r => sdF η dl m (stp t r)) q := fun q => by
    unfold gVF
    exact Bd.sum _ fun p _ => Bd.smul ((depS_pw t p q).mono (by omega)) ((hgA p).mono le_rfl (by omega))
  have hgQ : ∀ p, Bd Tag.rk (bB t) (bB t + 8) fun m => gQF η m t (fun r => sdF η dl m (stp t r)) p := fun p => by
    unfold gQF
    exact Bd.sum _ fun q _ => Bd.smul (depS_dSF t p q) ((hK q).mono le_rfl (by omega))
  have hgK : ∀ q, Bd Tag.rk (bB t) (bB t + 8) fun m => gKF η m t (fun r => sdF η dl m (stp t r)) q := fun q => by
    unfold gKF
    exact Bd.sum _ fun p _ => Bd.smul (depS_dSF t p q) ((hQ p).mono le_rfl (by omega))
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

theorem locBd (t : Fin (T + 1)) : LocBd d η dl t := by
  induction' hn : t.val using Nat.strong_induction_on with n ih generalizing t
  exact locBd_of_hist t fun r => (ih r.val (by rw [← hn]; exact r.isLt) (stp t r) rfl).hist

/-! ### Well-orderedness -/

@[simp] lemma rk_emb (c : Fin d) : (Tag.emb c : Tag S d T).rk = 0 := rfl
@[simp] lemma rk_rd : (Tag.rd : Tag S d T).rk = 0 := rfl
@[simp] lemma rk_gh (p p' : Fin S) : (Tag.gh p p' : Tag S d T).rk = 1 := rfl
@[simp] lemma rk_fq (p : Fin S) : (Tag.fq p : Tag S d T).rk = 2 := rfl
@[simp] lemma rk_fk (p : Fin S) : (Tag.fk p : Tag S d T).rk = 2 := rfl
@[simp] lemma rk_fv (p : Fin S) : (Tag.fv p : Tag S d T).rk = 2 := rfl


lemma hF_supp (x : Fin S → Fin d → ℝ) (p : Fin S) (c : Tag S d T) (hc : 1 ≤ c.rk) : hF x p c = 0 := by
  unfold hF
  rw [Finset.sum_apply]
  refine Finset.sum_eq_zero fun c' _ => ?_
  simp only [Pi.smul_apply, bs, Pi.single_apply, smul_eq_mul]
  rw [if_neg, mul_zero]
  rintro rfl
  simp [Tag.rk] at hc

theorem attn_wellOrdered (x : Fin S → Fin d → ℝ) : WellOrdered (numbering S d T) (attnSpec x η dl) := by
  have L := fun t : Fin (T + 1) => locBd (d := d) (η := η) (dl := dl) t
  have Hs := fun t : Fin (T + 1) => (L t).hist
  have hx : ∀ (p : Fin S) {κ κ' : ℕ}, 1 ≤ κ → Bd Tag.rk κ κ' fun _ : Tag S d T → ℝ => hF x p :=
    fun p _ _ hκ => Bd.const _ fun c hc => hF_supp x p c (hκ.trans hc)
  refine wellOrdered_of_bd _ (fun _ _ _ _ => rfl) (fun a => ?_) (fun a => ?_) (fun a => ?_)
  · show Bd Tag.rk a.rk a.rk (attnInp x η dl a)
    cases a with
    | fq p => exact hx p (by simp)
    | fk p => exact hx p (by simp)
    | fv p => exact hx p (by simp)
    | fo t p => exact ((L t).2.2.2.1 p).mono (by simp only [Tag.rk, bB]; omega) (by simp only [Tag.rk, bB]; omega)
    | bo t p =>
        exact ((L t).2.2.2.2.2.2.1 p).mono (by simp only [Tag.rk, bB]; omega) (by simp only [Tag.rk, bB]; omega)
    | _ => exact Bd.zero
  · show Bd Tag.rk a.rk a.rk (attnPa x η dl a)
    cases a with
    | gh p p' => exact hx p (by simp)
    | sc t p q => exact ((L t).1 p).mono (by simp only [Tag.rk, bB]; omega) (by simp only [Tag.rk, bB]; omega)
    | aa t r p' p =>
        exact Bd.ite _ fun hr =>
          ((Hs r) p').1.mono (by simp only [Tag.rk, bB]; omega) (by simp only [Tag.rk, bB]; omega)
    | fm t p => exact (L t).2.2.2.2.2.1.mono (by simp only [Tag.rk, bB]; omega) (by simp only [Tag.rk, bB]; omega)
    | yy t r p' p =>
        exact Bd.ite _ fun hr =>
          ((Hs r) p').2.2.1.mono (by simp only [Tag.rk, bB]; omega) (by simp only [Tag.rk, bB]; omega)
    | dp t p q =>
        exact ((L t).2.2.2.2.2.2.2.1 p).mono (by simp only [Tag.rk, bB]; omega) (by simp only [Tag.rk, bB]; omega)
    | _ => exact Bd.zero
  · show Bd Tag.rk a.rk a.rk (attnPb x η dl a)
    cases a with
    | gh p p' => exact hx p' (by simp)
    | sc t p q => exact ((L t).2.1 q).mono (by simp only [Tag.rk, bB]; omega) (by simp only [Tag.rk, bB]; omega)
    | aa t r p' p =>
        exact Bd.ite _ fun hr =>
          ((L t).2.2.2.1 p).mono (by simp only [Tag.rk, bB]; omega) (by simp only [Tag.rk, bB]; omega)
    | fm t p =>
        exact ((L t).2.2.2.2.1 p).mono (by simp only [Tag.rk, bB]; omega) (by simp only [Tag.rk, bB]; omega)
    | yy t r p' p =>
        exact Bd.ite _ fun hr =>
          ((L t).2.2.2.2.2.2.1 p).mono (by simp only [Tag.rk, bB]; omega) (by simp only [Tag.rk, bB]; omega)
    | dp t p q => exact ((L t).2.2.1 q).mono (by simp only [Tag.rk, bB]; omega) (by simp only [Tag.rk, bB]; omega)
    | _ => exact Bd.zero

end TensorEngine.Programs.AttnNet
