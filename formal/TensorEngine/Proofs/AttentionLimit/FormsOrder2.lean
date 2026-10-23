/- The bounds of the attention forms (support below a rank, dependence on moments of smaller rank): induction over the
   blocks (`locBd`), then `attn_wellOrdered`. -/
import Mathlib.Tactic.Cases
import TensorEngine.Proofs.AttentionLimit.ExecGen
import TensorEngine.Proofs.AttentionLimit.FormsOrder

open Finset

noncomputable section

namespace TensorEngine.Programs.AttnNet

variable {S d T : ℕ} (η : ℝ) (dl : Fin S → ℝ → ℝ)

/-- The base rank of block t. -/
abbrev bB (t : Fin (T + 1)) : ℕ := 16 * (t.val + 1)

lemma Bd.congr {κs κd : ℕ} {F G : (Tag S d T → ℝ) → LF S d T} (h : ∀ w, F w = G w) (hF : Bd κs κd F) :
    Bd κs κd G := by
  have : F = G := funext h
  rwa [← this]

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
  (∀ p, Bd (bB t) (bB t) fun m : Tag S d T → ℝ => (sdF η dl m t).Q p) ∧
  (∀ p, Bd (bB t) (bB t) fun m : Tag S d T → ℝ => (sdF η dl m t).K p) ∧
  (∀ p, Bd (bB t) (bB t) fun m : Tag S d T → ℝ => (sdF η dl m t).V p) ∧
  (∀ p, Bd (bB t) (bB t + 2) fun m : Tag S d T → ℝ => (sdF η dl m t).A p) ∧
  (∀ p, Bd (bB t + 4) (bB t + 3) fun m : Tag S d T → ℝ => (sdF η dl m t).Y p) ∧
  (Bd (bB t) (bB t) fun m : Tag S d T → ℝ => (sdF η dl m t).v) ∧
  (∀ p, Bd (bB t) (bB t + 5) fun m : Tag S d T → ℝ => (sdF η dl m t).gy p) ∧
  (∀ p, Bd (bB t + 7) (bB t + 6) fun m : Tag S d T → ℝ => (sdF η dl m t).gA p) ∧
  (∀ p, Bd (bB t + 7) (bB t + 8) fun m : Tag S d T → ℝ => (sdF η dl m t).gV p) ∧
  (∀ p, Bd (bB t) (bB t + 8) fun m : Tag S d T → ℝ => (sdF η dl m t).gQ p) ∧
  (∀ p, Bd (bB t) (bB t + 8) fun m : Tag S d T → ℝ => (sdF η dl m t).gK p)

/-- What the later blocks read of block s. -/
def HistBd (d : ℕ) (η : ℝ) (dl : Fin S → ℝ → ℝ) (s : Fin (T + 1)) : Prop :=
  ∀ p, (Bd (bB s + 8) (bB s + 8) fun m : Tag S d T → ℝ => (sdF η dl m s).A p) ∧
    (Bd (bB s + 8) (bB s + 8) fun m : Tag S d T → ℝ => (sdF η dl m s).Y p) ∧
    (Bd (bB s + 8) (bB s + 8) fun m : Tag S d T → ℝ => (sdF η dl m s).gy p) ∧
    (Bd (bB s + 8) (bB s + 8) fun m : Tag S d T → ℝ => (sdF η dl m s).gQ p) ∧
    (Bd (bB s + 8) (bB s + 8) fun m : Tag S d T → ℝ => (sdF η dl m s).gK p) ∧
    (Bd (bB s + 8) (bB s + 8) fun m : Tag S d T → ℝ => (sdF η dl m s).gV p)

variable {η dl}

lemma LocBd.hist {t : Fin (T + 1)} (h : LocBd d η dl t) : HistBd d η dl t := by
  obtain ⟨-, -, -, hA, hY, -, hgy, -, hgV, hgQ, hgK⟩ := h
  exact fun p => ⟨(hA p).mono (by omega) (by omega), (hY p).mono (by omega) (by omega),
    (hgy p).mono (by omega) (by omega), (hgQ p).mono (by omega) (by omega),
    (hgK p).mono (by omega) (by omega), (hgV p).mono (by omega) (by omega)⟩

lemma depS_pw (t : Fin (T + 1)) (p q : Fin S) : DepS (bB t + 2) fun m : Tag S d T → ℝ => pw m t p q := by
  intro w w' hm
  have h : (fun j => w (Tag.sc t p j)) = fun j => w' (Tag.sc t p j) :=
    funext fun j => hm _ (by simp only [Tag.rk, bB]; omega)
  simp only [pw, h]

lemma depS_dp (t : Fin (T + 1)) (p q : Fin S) : DepS (bB t + 8) fun m : Tag S d T → ℝ => m (Tag.dp t p q) :=
  depS_proj _ (by simp only [Tag.rk, bB]; omega)

lemma depS_dSF (t : Fin (T + 1)) (p q : Fin S) : DepS (bB t + 8) fun m : Tag S d T → ℝ => dSF m t p q := by
  unfold dSF
  exact ((depS_pw t p q).mono (by omega)).mul
    ((depS_dp t p q).sub (DepS.sum _ fun j _ => (depS_dp t p j).mul ((depS_pw t p j).mono (by omega))))

lemma locBd_of_hist (t : Fin (T + 1)) (hist : ∀ r : Fin t.val, HistBd d η dl (stp t r)) : LocBd d η dl t := by
  have hle : ∀ r : Fin t.val, bB (stp t r) + 8 ≤ bB t := fun r => by
    have := r.isLt
    simp only [bB, stp]
    omega
  have hQ : ∀ p, Bd (bB t) (bB t) fun m => qF η m t (fun r => sdF η dl m (stp t r)) p := fun p => by
    unfold qF
    refine Bd.sub (Bd.bs _ (by simp only [Tag.rk, bB]; omega)) (Bd.smulc η (Bd.sum _ fun r _ => Bd.sum _ fun p' _ => ?_))
    exact Bd.smul (depS_proj _ (by simp only [Tag.rk, bB]; omega))
      (((hist r p').2.2.2.1).mono (hle r) (hle r))
  have hK : ∀ p, Bd (bB t) (bB t) fun m => kF η m t (fun r => sdF η dl m (stp t r)) p := fun p => by
    unfold kF
    refine Bd.sub (Bd.bs _ (by simp only [Tag.rk, bB]; omega)) (Bd.smulc η (Bd.sum _ fun r _ => Bd.sum _ fun p' _ => ?_))
    exact Bd.smul (depS_proj _ (by simp only [Tag.rk, bB]; omega))
      (((hist r p').2.2.2.2.1).mono (hle r) (hle r))
  have hV : ∀ p, Bd (bB t) (bB t) fun m => vvF η m t (fun r => sdF η dl m (stp t r)) p := fun p => by
    unfold vvF
    refine Bd.sub (Bd.bs _ (by simp only [Tag.rk, bB]; omega)) (Bd.smulc η (Bd.sum _ fun r _ => Bd.sum _ fun p' _ => ?_))
    exact Bd.smul (depS_proj _ (by simp only [Tag.rk, bB]; omega))
      (((hist r p').2.2.2.2.2).mono (hle r) (hle r))
  have hA : ∀ p, Bd (bB t) (bB t + 2) fun m => aF η m t (fun r => sdF η dl m (stp t r)) p := fun p => by
    unfold aF
    exact Bd.sum _ fun q _ => Bd.smul (depS_pw t p q) ((hV q).mono le_rfl (by omega))
  have hY : ∀ p, Bd (bB t + 4) (bB t + 3) fun m => yF η m t (fun r => sdF η dl m (stp t r)) p := fun p => by
    unfold yF
    refine Bd.sub (Bd.bs _ (by simp only [Tag.rk, bB]; omega)) (Bd.smulc η (Bd.sum _ fun r _ => Bd.sum _ fun p' _ => ?_))
    exact Bd.smul (depS_proj _ (by simp only [Tag.rk, bB, stp]; omega))
      (((hist r p').2.2.1).mono (by have := hle r; omega) (by have := hle r; omega))
  have hv : Bd (bB t) (bB t) fun m : Tag S d T → ℝ => rdF η dl m t (fun r => sdF η dl m (stp t r)) := by
    unfold rdF
    refine Bd.sub (Bd.bs _ (by simp only [Tag.rk, bB]; omega)) (Bd.smulc η (Bd.sum _ fun r _ => Bd.sum _ fun p' _ => ?_))
    have hr := r.isLt
    exact Bd.smul (DepS.comp (depS_proj _ (by simp only [Tag.rk, bB, stp]; omega)) (dl p'))
      (((hist r p').2.1).mono (hle r) (hle r))
  have hgy : ∀ p, Bd (bB t) (bB t + 5) fun m => gyF η dl m t (fun r => sdF η dl m (stp t r)) p := fun p => by
    unfold gyF
    exact Bd.smul (DepS.comp (depS_proj _ (by simp only [Tag.rk, bB]; omega)) (dl p)) (hv.mono le_rfl (by omega))
  have hgA : ∀ p, Bd (bB t + 7) (bB t + 6) fun m => gAF η m t (fun r => sdF η dl m (stp t r)) p := fun p => by
    unfold gAF
    refine Bd.sub (Bd.bs _ (by simp only [Tag.rk, bB]; omega)) (Bd.smulc η (Bd.sum _ fun r _ => Bd.sum _ fun p' _ => ?_))
    have hr := r.isLt
    exact Bd.smul (depS_proj _ (by simp only [Tag.rk, bB, stp]; omega))
      (((hist r p').1).mono (by have := hle r; omega) (by have := hle r; omega))
  have hgV : ∀ q, Bd (bB t + 7) (bB t + 8) fun m => gVF η m t (fun r => sdF η dl m (stp t r)) q := fun q => by
    unfold gVF
    exact Bd.sum _ fun p _ => Bd.smul ((depS_pw t p q).mono (by omega)) ((hgA p).mono le_rfl (by omega))
  have hgQ : ∀ p, Bd (bB t) (bB t + 8) fun m => gQF η m t (fun r => sdF η dl m (stp t r)) p := fun p => by
    unfold gQF
    exact Bd.sum _ fun q _ => Bd.smul (depS_dSF t p q) ((hK q).mono le_rfl (by omega))
  have hgK : ∀ q, Bd (bB t) (bB t + 8) fun m => gKF η m t (fun r => sdF η dl m (stp t r)) q := fun q => by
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

lemma dep_apply {F : (Tag S d T → ℝ) → LF S d T} {κd κ : ℕ} (hD : Dep κd F) (h : κd ≤ κ) {w w' : Tag S d T → ℝ}
    (hw : Agree κ w w') (c : Tag S d T) : F w c = F w' c :=
  congrFun (hD w w' (hw.mono h)) c

lemma sup_apply {F : (Tag S d T → ℝ) → LF S d T} {κs : ℕ} (hS : Sup κs F) {a c : Tag S d T}
    (h : κs ≤ a.rk) {w : Tag S d T → ℝ} (hc : a.rk ≤ c.rk) : F w c = 0 :=
  hS w c (le_trans h hc)

theorem attn_wellOrdered (x : Fin S → Fin d → ℝ) : WellOrdered (numbering S d T) (attnSpec x η dl) := by
  have L := fun t : Fin (T + 1) => locBd (d := d) (η := η) (dl := dl) t
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro a w w' h
    rfl
  · intro a w w' h c
    have h' : Agree a.rk w w' := h
    show attnInp x η dl a w c = attnInp x η dl a w' c
    cases a with
    | fo t p =>
        obtain ⟨-, -, -, hA, -⟩ := L t
        exact dep_apply (hA p).2 (by simp only [Tag.rk, bB]; omega) h' c
    | bo t p =>
        obtain ⟨-, -, -, -, -, -, hgy, -⟩ := L t
        exact dep_apply (hgy p).2 (by simp only [Tag.rk, bB]; omega) h' c
    | _ => rfl
  · intro a w c h
    have h' : a.rk ≤ c.rk := h
    show attnInp x η dl a w c = 0
    cases a with
    | fq p => exact hF_supp x p c (by simp only [rk_fq, rk_fk, rk_fv, rk_gh] at h'; omega)
    | fk p => exact hF_supp x p c (by simp only [rk_fq, rk_fk, rk_fv, rk_gh] at h'; omega)
    | fv p => exact hF_supp x p c (by simp only [rk_fq, rk_fk, rk_fv, rk_gh] at h'; omega)
    | fo t p =>
        obtain ⟨-, -, -, hA, -⟩ := L t
        exact sup_apply (hA p).1 (by simp only [Tag.rk, bB]; omega) h'
    | bo t p =>
        obtain ⟨-, -, -, -, -, -, hgy, -⟩ := L t
        exact sup_apply (hgy p).1 (by simp only [Tag.rk, bB]; omega) h'
    | _ => rfl
  · intro a w w' h c
    have h' : Agree a.rk w w' := h
    show attnPa x η dl a w c = attnPa x η dl a w' c
    cases a with
    | sc t p q =>
        obtain ⟨hQ, -⟩ := L t
        exact dep_apply (hQ p).2 (by simp only [Tag.rk, bB]; omega) h' c
    | aa t r p' p =>
        by_cases hr : r.val < t.val
        · have := (locBd (d := d) (η := η) (dl := dl) r).hist
          simp only [attnPa, if_pos hr]
          exact dep_apply (this p').1.2 (by simp only [Tag.rk, bB]; omega) h' c
        · simp only [attnPa, if_neg hr, Pi.zero_apply]
    | fm t p =>
        obtain ⟨-, -, -, -, -, hv, -⟩ := L t
        exact dep_apply hv.2 (by simp only [Tag.rk, bB]; omega) h' c
    | yy t r p' p =>
        by_cases hr : r.val < t.val
        · have := (locBd (d := d) (η := η) (dl := dl) r).hist
          simp only [attnPa, if_pos hr]
          exact dep_apply (this p').2.2.1.2 (by simp only [Tag.rk, bB]; omega) h' c
        · simp only [attnPa, if_neg hr, Pi.zero_apply]
    | dp t p q =>
        obtain ⟨-, -, -, -, -, -, -, hgA, -⟩ := L t
        exact dep_apply (hgA p).2 (by simp only [Tag.rk, bB]; omega) h' c
    | _ => rfl
  · intro a w c h
    have h' : a.rk ≤ c.rk := h
    show attnPa x η dl a w c = 0
    cases a with
    | gh p p' => exact hF_supp x p c (by simp only [rk_fq, rk_fk, rk_fv, rk_gh] at h'; omega)
    | sc t p q =>
        obtain ⟨hQ, -⟩ := L t
        exact sup_apply (hQ p).1 (by simp only [Tag.rk, bB]; omega) h'
    | aa t r p' p =>
        by_cases hr : r.val < t.val
        · have := (locBd (d := d) (η := η) (dl := dl) r).hist
          simp only [attnPa, if_pos hr]
          exact sup_apply (this p').1.1 (by simp only [Tag.rk, bB]; omega) h'
        · simp only [attnPa, if_neg hr, Pi.zero_apply]
    | fm t p =>
        obtain ⟨-, -, -, -, -, hv, -⟩ := L t
        exact sup_apply hv.1 (by simp only [Tag.rk, bB]; omega) h'
    | yy t r p' p =>
        by_cases hr : r.val < t.val
        · have := (locBd (d := d) (η := η) (dl := dl) r).hist
          simp only [attnPa, if_pos hr]
          exact sup_apply (this p').2.2.1.1 (by simp only [Tag.rk, bB]; omega) h'
        · simp only [attnPa, if_neg hr, Pi.zero_apply]
    | dp t p q =>
        obtain ⟨-, -, -, -, -, -, -, hgA, -⟩ := L t
        exact sup_apply (hgA p).1 (by simp only [Tag.rk, bB]; omega) h'
    | _ => rfl
  · intro a w w' h c
    have h' : Agree a.rk w w' := h
    show attnPb x η dl a w c = attnPb x η dl a w' c
    cases a with
    | sc t p q =>
        obtain ⟨-, hK, -⟩ := L t
        exact dep_apply (hK q).2 (by simp only [Tag.rk, bB]; omega) h' c
    | aa t r p' p =>
        by_cases hr : r.val < t.val
        · obtain ⟨-, -, -, hA, -⟩ := L t
          simp only [attnPb, if_pos hr]
          exact dep_apply (hA p).2 (by simp only [Tag.rk, bB]; omega) h' c
        · simp only [attnPb, if_neg hr, Pi.zero_apply]
    | fm t p =>
        obtain ⟨-, -, -, -, hY, -⟩ := L t
        exact dep_apply (hY p).2 (by simp only [Tag.rk, bB]; omega) h' c
    | yy t r p' p =>
        by_cases hr : r.val < t.val
        · obtain ⟨-, -, -, -, -, -, hgy, -⟩ := L t
          simp only [attnPb, if_pos hr]
          exact dep_apply (hgy p).2 (by simp only [Tag.rk, bB]; omega) h' c
        · simp only [attnPb, if_neg hr, Pi.zero_apply]
    | dp t p q =>
        obtain ⟨-, -, hV, -⟩ := L t
        exact dep_apply (hV q).2 (by simp only [Tag.rk, bB]; omega) h' c
    | _ => rfl
  · intro a w c h
    have h' : a.rk ≤ c.rk := h
    show attnPb x η dl a w c = 0
    cases a with
    | gh p p' => exact hF_supp x p' c (by simp only [rk_gh] at h'; omega)
    | sc t p q =>
        obtain ⟨-, hK, -⟩ := L t
        exact sup_apply (hK q).1 (by simp only [Tag.rk, bB]; omega) h'
    | aa t r p' p =>
        by_cases hr : r.val < t.val
        · obtain ⟨-, -, -, hA, -⟩ := L t
          simp only [attnPb, if_pos hr]
          exact sup_apply (hA p).1 (by simp only [Tag.rk, bB]; omega) h'
        · simp only [attnPb, if_neg hr, Pi.zero_apply]
    | fm t p =>
        obtain ⟨-, -, -, -, hY, -⟩ := L t
        exact sup_apply (hY p).1 (by simp only [Tag.rk, bB]; omega) h'
    | yy t r p' p =>
        by_cases hr : r.val < t.val
        · obtain ⟨-, -, -, -, -, -, hgy, -⟩ := L t
          simp only [attnPb, if_pos hr]
          exact sup_apply (hgy p).1 (by simp only [Tag.rk, bB]; omega) h'
        · simp only [attnPb, if_neg hr, Pi.zero_apply]
    | dp t p q =>
        obtain ⟨-, -, hV, -⟩ := L t
        exact sup_apply (hV q).1 (by simp only [Tag.rk, bB]; omega) h'
    | _ => rfl

end TensorEngine.Programs.AttnNet
