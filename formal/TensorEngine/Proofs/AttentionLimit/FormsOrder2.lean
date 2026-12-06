/- The bounds of the attention forms (support below a rank, dependence on moments of smaller rank): induction over the
   blocks (`locBd`), then `attn_wellOrderedWith`. -/
import Mathlib.Tactic.Cases
import TensorEngine.Proofs.AttentionLimit.ExecGen
import TensorEngine.Proofs.AttentionLimit.FormsOrder

open Finset

noncomputable section

namespace TensorEngine.Programs.AttnNet

variable {S d T : ℕ} (upd : Training) (dl : Fin S → ℝ → ℝ)

/-- The base rank of block t. -/
abbrev bB (t : Fin (T + 1)) : ℕ := 16 * (t.val + 1)

lemma Bd.congr {κs κd : ℕ} {F G : (Tag S d T → ℝ) → LF S d T} (h : ∀ w, F w = G w) (hF : Bd κs κd F) :
    Bd κs κd G := by
  have : F = G := funext h
  rwa [← this]

lemma sdF_QWith (m : Tag S d T → ℝ) (t : Fin (T + 1)) (p : Fin S) :
    (sdFWith upd dl m t).Q p = qFWith upd m t (fun r => sdFWith upd dl m (stp t r)) p := by rw [sdF_eqWith]; rfl
lemma sdF_KWith (m : Tag S d T → ℝ) (t : Fin (T + 1)) (p : Fin S) :
    (sdFWith upd dl m t).K p = kFWith upd m t (fun r => sdFWith upd dl m (stp t r)) p := by rw [sdF_eqWith]; rfl
lemma sdF_VWith (m : Tag S d T → ℝ) (t : Fin (T + 1)) (p : Fin S) :
    (sdFWith upd dl m t).V p = vvFWith upd m t (fun r => sdFWith upd dl m (stp t r)) p := by rw [sdF_eqWith]; rfl
lemma sdF_AWith (m : Tag S d T → ℝ) (t : Fin (T + 1)) (p : Fin S) :
    (sdFWith upd dl m t).A p = aFWith upd m t (fun r => sdFWith upd dl m (stp t r)) p := by rw [sdF_eqWith]; rfl
lemma sdF_YWith (m : Tag S d T → ℝ) (t : Fin (T + 1)) (p : Fin S) :
    (sdFWith upd dl m t).Y p = yFWith upd m t (fun r => sdFWith upd dl m (stp t r)) p := by rw [sdF_eqWith]; rfl
lemma sdF_gyWith (m : Tag S d T → ℝ) (t : Fin (T + 1)) (p : Fin S) :
    (sdFWith upd dl m t).gy p = gyFWith upd dl m t (fun r => sdFWith upd dl m (stp t r)) p := by rw [sdF_eqWith]; rfl
lemma sdF_gAWith (m : Tag S d T → ℝ) (t : Fin (T + 1)) (p : Fin S) :
    (sdFWith upd dl m t).gA p = gAFWith upd m t (fun r => sdFWith upd dl m (stp t r)) p := by rw [sdF_eqWith]; rfl
lemma sdF_gQWith (m : Tag S d T → ℝ) (t : Fin (T + 1)) (p : Fin S) :
    (sdFWith upd dl m t).gQ p = gQFWith upd m t (fun r => sdFWith upd dl m (stp t r)) p := by rw [sdF_eqWith]; rfl
lemma sdF_gKWith (m : Tag S d T → ℝ) (t : Fin (T + 1)) (p : Fin S) :
    (sdFWith upd dl m t).gK p = gKFWith upd m t (fun r => sdFWith upd dl m (stp t r)) p := by rw [sdF_eqWith]; rfl
lemma sdF_gVWith (m : Tag S d T → ℝ) (t : Fin (T + 1)) (p : Fin S) :
    (sdFWith upd dl m t).gV p = gVFWith upd m t (fun r => sdFWith upd dl m (stp t r)) p := by rw [sdF_eqWith]; rfl
lemma sdF_vWith (m : Tag S d T → ℝ) (t : Fin (T + 1)) :
    (sdFWith upd dl m t).v = rdFWith upd dl m t (fun r => sdFWith upd dl m (stp t r)) := by rw [sdF_eqWith]; rfl

/-- The bounds of the forms of block t. -/
def LocBd (d : ℕ) (upd : Training) (dl : Fin S → ℝ → ℝ) (t : Fin (T + 1)) : Prop :=
  (∀ p, Bd (bB t) (bB t) fun m : Tag S d T → ℝ => (sdFWith upd dl m t).Q p) ∧
  (∀ p, Bd (bB t) (bB t) fun m : Tag S d T → ℝ => (sdFWith upd dl m t).K p) ∧
  (∀ p, Bd (bB t) (bB t) fun m : Tag S d T → ℝ => (sdFWith upd dl m t).V p) ∧
  (∀ p, Bd (bB t) (bB t + 2) fun m : Tag S d T → ℝ => (sdFWith upd dl m t).A p) ∧
  (∀ p, Bd (bB t + 4) (bB t + 3) fun m : Tag S d T → ℝ => (sdFWith upd dl m t).Y p) ∧
  (Bd (bB t) (bB t) fun m : Tag S d T → ℝ => (sdFWith upd dl m t).v) ∧
  (∀ p, Bd (bB t) (bB t + 5) fun m : Tag S d T → ℝ => (sdFWith upd dl m t).gy p) ∧
  (∀ p, Bd (bB t + 7) (bB t + 6) fun m : Tag S d T → ℝ => (sdFWith upd dl m t).gA p) ∧
  (∀ p, Bd (bB t + 7) (bB t + 8) fun m : Tag S d T → ℝ => (sdFWith upd dl m t).gV p) ∧
  (∀ p, Bd (bB t) (bB t + 8) fun m : Tag S d T → ℝ => (sdFWith upd dl m t).gQ p) ∧
  (∀ p, Bd (bB t) (bB t + 8) fun m : Tag S d T → ℝ => (sdFWith upd dl m t).gK p)

/-- What the later blocks read of block s. -/
def HistBd (d : ℕ) (upd : Training) (dl : Fin S → ℝ → ℝ) (s : Fin (T + 1)) : Prop :=
  ∀ p, (Bd (bB s + 8) (bB s + 8) fun m : Tag S d T → ℝ => (sdFWith upd dl m s).A p) ∧
    (Bd (bB s + 8) (bB s + 8) fun m : Tag S d T → ℝ => (sdFWith upd dl m s).Y p) ∧
    (Bd (bB s + 8) (bB s + 8) fun m : Tag S d T → ℝ => (sdFWith upd dl m s).gy p) ∧
    (Bd (bB s + 8) (bB s + 8) fun m : Tag S d T → ℝ => (sdFWith upd dl m s).gQ p) ∧
    (Bd (bB s + 8) (bB s + 8) fun m : Tag S d T → ℝ => (sdFWith upd dl m s).gK p) ∧
    (Bd (bB s + 8) (bB s + 8) fun m : Tag S d T → ℝ => (sdFWith upd dl m s).gV p)

variable {upd dl}

lemma LocBd.hist {t : Fin (T + 1)} (h : LocBd d upd dl t) : HistBd d upd dl t := by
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

private lemma Bd.filter {a b : ℕ} (u : LinearFilter) (t : ℕ) {F : (Tag S d T → ℝ) → LF S d T}
    {G : Fin t → (Tag S d T → ℝ) → LF S d T} (hF : Bd a b F) (hG : ∀ r, Bd a b (G r)) :
    Bd a b fun m => filterForm u t (F m) (fun r => G r m) :=
  Bd.sub (Bd.smulc _ hF) (Bd.sum _ fun r _ => Bd.smulc _ (hG r))

lemma locBd_of_hist (t : Fin (T + 1)) (hist : ∀ r : Fin t.val, HistBd d upd dl (stp t r)) : LocBd d upd dl t := by
  have hle : ∀ r : Fin t.val, bB (stp t r) + 8 ≤ bB t := fun r => by
    have := r.isLt
    simp only [bB, stp]
    omega
  have hQ : ∀ p, Bd (bB t) (bB t) fun m => qFWith upd m t (fun r => sdFWith upd dl m (stp t r)) p := fun p => by
    unfold qFWith
    refine Bd.filter _ _ (Bd.bs _ (by simp only [Tag.rk, bB]; omega)) (fun r => Bd.sum _ fun p' _ => ?_)
    exact Bd.smul (depS_proj _ (by simp only [Tag.rk, bB]; omega))
      (((hist r p').2.2.2.1).mono (hle r) (hle r))
  have hK : ∀ p, Bd (bB t) (bB t) fun m => kFWith upd m t (fun r => sdFWith upd dl m (stp t r)) p := fun p => by
    unfold kFWith
    refine Bd.filter _ _ (Bd.bs _ (by simp only [Tag.rk, bB]; omega)) (fun r => Bd.sum _ fun p' _ => ?_)
    exact Bd.smul (depS_proj _ (by simp only [Tag.rk, bB]; omega))
      (((hist r p').2.2.2.2.1).mono (hle r) (hle r))
  have hV : ∀ p, Bd (bB t) (bB t) fun m => vvFWith upd m t (fun r => sdFWith upd dl m (stp t r)) p := fun p => by
    unfold vvFWith
    refine Bd.filter _ _ (Bd.bs _ (by simp only [Tag.rk, bB]; omega)) (fun r => Bd.sum _ fun p' _ => ?_)
    exact Bd.smul (depS_proj _ (by simp only [Tag.rk, bB]; omega))
      (((hist r p').2.2.2.2.2).mono (hle r) (hle r))
  have hA : ∀ p, Bd (bB t) (bB t + 2) fun m => aFWith upd m t (fun r => sdFWith upd dl m (stp t r)) p := fun p => by
    unfold aFWith
    exact Bd.sum _ fun q _ => Bd.smul (depS_pw t p q) ((hV q).mono le_rfl (by omega))
  have hY : ∀ p, Bd (bB t + 4) (bB t + 3) fun m => yFWith upd m t (fun r => sdFWith upd dl m (stp t r)) p := fun p => by
    unfold yFWith
    refine Bd.filter _ _ (Bd.bs _ (by simp only [Tag.rk, bB]; omega)) (fun r => Bd.sum _ fun p' _ => ?_)
    exact Bd.smul (depS_proj _ (by simp only [Tag.rk, bB, stp]; omega))
      (((hist r p').2.2.1).mono (by have := hle r; omega) (by have := hle r; omega))
  have hv : Bd (bB t) (bB t) fun m : Tag S d T → ℝ => rdFWith upd dl m t (fun r => sdFWith upd dl m (stp t r)) := by
    unfold rdFWith
    refine Bd.filter _ _ (Bd.bs _ (by simp only [Tag.rk, bB]; omega)) (fun r => Bd.sum _ fun p' _ => ?_)
    have hr := r.isLt
    exact Bd.smul (DepS.comp (depS_proj _ (by simp only [Tag.rk, bB, stp]; omega)) (dl p'))
      (((hist r p').2.1).mono (hle r) (hle r))
  have hgy : ∀ p, Bd (bB t) (bB t + 5) fun m => gyFWith upd dl m t (fun r => sdFWith upd dl m (stp t r)) p := fun p => by
    unfold gyFWith
    exact Bd.smul (DepS.comp (depS_proj _ (by simp only [Tag.rk, bB]; omega)) (dl p)) (hv.mono le_rfl (by omega))
  have hgA : ∀ p, Bd (bB t + 7) (bB t + 6) fun m => gAFWith upd m t (fun r => sdFWith upd dl m (stp t r)) p := fun p => by
    unfold gAFWith
    refine Bd.filter _ _ (Bd.bs _ (by simp only [Tag.rk, bB]; omega)) (fun r => Bd.sum _ fun p' _ => ?_)
    have hr := r.isLt
    exact Bd.smul (depS_proj _ (by simp only [Tag.rk, bB, stp]; omega))
      (((hist r p').1).mono (by have := hle r; omega) (by have := hle r; omega))
  have hgV : ∀ q, Bd (bB t + 7) (bB t + 8) fun m => gVFWith upd m t (fun r => sdFWith upd dl m (stp t r)) q := fun q => by
    unfold gVFWith
    exact Bd.sum _ fun p _ => Bd.smul ((depS_pw t p q).mono (by omega)) ((hgA p).mono le_rfl (by omega))
  have hgQ : ∀ p, Bd (bB t) (bB t + 8) fun m => gQFWith upd m t (fun r => sdFWith upd dl m (stp t r)) p := fun p => by
    unfold gQFWith
    exact Bd.sum _ fun q _ => Bd.smul (depS_dSF t p q) ((hK q).mono le_rfl (by omega))
  have hgK : ∀ q, Bd (bB t) (bB t + 8) fun m => gKFWith upd m t (fun r => sdFWith upd dl m (stp t r)) q := fun q => by
    unfold gKFWith
    exact Bd.sum _ fun p _ => Bd.smul (depS_dSF t p q) ((hQ p).mono le_rfl (by omega))
  exact ⟨fun p => (hQ p).congr fun w => (sdF_QWith upd dl w t p).symm,
    fun p => (hK p).congr fun w => (sdF_KWith upd dl w t p).symm,
    fun p => (hV p).congr fun w => (sdF_VWith upd dl w t p).symm,
    fun p => (hA p).congr fun w => (sdF_AWith upd dl w t p).symm,
    fun p => (hY p).congr fun w => (sdF_YWith upd dl w t p).symm,
    hv.congr fun w => (sdF_vWith upd dl w t).symm,
    fun p => (hgy p).congr fun w => (sdF_gyWith upd dl w t p).symm,
    fun p => (hgA p).congr fun w => (sdF_gAWith upd dl w t p).symm,
    fun p => (hgV p).congr fun w => (sdF_gVWith upd dl w t p).symm,
    fun p => (hgQ p).congr fun w => (sdF_gQWith upd dl w t p).symm,
    fun p => (hgK p).congr fun w => (sdF_gKWith upd dl w t p).symm⟩

theorem locBd (t : Fin (T + 1)) : LocBd d upd dl t := by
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

theorem attn_wellOrderedWith (x : Fin S → Fin d → ℝ) : WellOrdered (numbering S d T) (attnSpecWith x upd dl) := by
  have L := fun t : Fin (T + 1) => locBd (d := d) (upd := upd) (dl := dl) t
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro a w w' h
    rfl
  · intro a w w' h c
    have h' : Agree a.rk w w' := h
    show attnInpWith x upd dl a w c = attnInpWith x upd dl a w' c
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
    show attnInpWith x upd dl a w c = 0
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
    show attnPaWith x upd dl a w c = attnPaWith x upd dl a w' c
    cases a with
    | sc t p q =>
        obtain ⟨hQ, -⟩ := L t
        exact dep_apply (hQ p).2 (by simp only [Tag.rk, bB]; omega) h' c
    | aa t r p' p =>
        by_cases hr : r.val < t.val
        · have := (locBd (d := d) (upd := upd) (dl := dl) r).hist
          simp only [attnPaWith, if_pos hr]
          exact dep_apply (this p').1.2 (by simp only [Tag.rk, bB]; omega) h' c
        · simp only [attnPaWith, if_neg hr, Pi.zero_apply]
    | fm t p =>
        obtain ⟨-, -, -, -, -, hv, -⟩ := L t
        exact dep_apply hv.2 (by simp only [Tag.rk, bB]; omega) h' c
    | yy t r p' p =>
        by_cases hr : r.val < t.val
        · have := (locBd (d := d) (upd := upd) (dl := dl) r).hist
          simp only [attnPaWith, if_pos hr]
          exact dep_apply (this p').2.2.1.2 (by simp only [Tag.rk, bB]; omega) h' c
        · simp only [attnPaWith, if_neg hr, Pi.zero_apply]
    | dp t p q =>
        obtain ⟨-, -, -, -, -, -, -, hgA, -⟩ := L t
        exact dep_apply (hgA p).2 (by simp only [Tag.rk, bB]; omega) h' c
    | _ => rfl
  · intro a w c h
    have h' : a.rk ≤ c.rk := h
    show attnPaWith x upd dl a w c = 0
    cases a with
    | gh p p' => exact hF_supp x p c (by simp only [rk_fq, rk_fk, rk_fv, rk_gh] at h'; omega)
    | sc t p q =>
        obtain ⟨hQ, -⟩ := L t
        exact sup_apply (hQ p).1 (by simp only [Tag.rk, bB]; omega) h'
    | aa t r p' p =>
        by_cases hr : r.val < t.val
        · have := (locBd (d := d) (upd := upd) (dl := dl) r).hist
          simp only [attnPaWith, if_pos hr]
          exact sup_apply (this p').1.1 (by simp only [Tag.rk, bB]; omega) h'
        · simp only [attnPaWith, if_neg hr, Pi.zero_apply]
    | fm t p =>
        obtain ⟨-, -, -, -, -, hv, -⟩ := L t
        exact sup_apply hv.1 (by simp only [Tag.rk, bB]; omega) h'
    | yy t r p' p =>
        by_cases hr : r.val < t.val
        · have := (locBd (d := d) (upd := upd) (dl := dl) r).hist
          simp only [attnPaWith, if_pos hr]
          exact sup_apply (this p').2.2.1.1 (by simp only [Tag.rk, bB]; omega) h'
        · simp only [attnPaWith, if_neg hr, Pi.zero_apply]
    | dp t p q =>
        obtain ⟨-, -, -, -, -, -, -, hgA, -⟩ := L t
        exact sup_apply (hgA p).1 (by simp only [Tag.rk, bB]; omega) h'
    | _ => rfl
  · intro a w w' h c
    have h' : Agree a.rk w w' := h
    show attnPbWith x upd dl a w c = attnPbWith x upd dl a w' c
    cases a with
    | sc t p q =>
        obtain ⟨-, hK, -⟩ := L t
        exact dep_apply (hK q).2 (by simp only [Tag.rk, bB]; omega) h' c
    | aa t r p' p =>
        by_cases hr : r.val < t.val
        · obtain ⟨-, -, -, hA, -⟩ := L t
          simp only [attnPbWith, if_pos hr]
          exact dep_apply (hA p).2 (by simp only [Tag.rk, bB]; omega) h' c
        · simp only [attnPbWith, if_neg hr, Pi.zero_apply]
    | fm t p =>
        obtain ⟨-, -, -, -, hY, -⟩ := L t
        exact dep_apply (hY p).2 (by simp only [Tag.rk, bB]; omega) h' c
    | yy t r p' p =>
        by_cases hr : r.val < t.val
        · obtain ⟨-, -, -, -, -, -, hgy, -⟩ := L t
          simp only [attnPbWith, if_pos hr]
          exact dep_apply (hgy p).2 (by simp only [Tag.rk, bB]; omega) h' c
        · simp only [attnPbWith, if_neg hr, Pi.zero_apply]
    | dp t p q =>
        obtain ⟨-, -, hV, -⟩ := L t
        exact dep_apply (hV q).2 (by simp only [Tag.rk, bB]; omega) h' c
    | _ => rfl
  · intro a w c h
    have h' : a.rk ≤ c.rk := h
    show attnPbWith x upd dl a w c = 0
    cases a with
    | gh p p' => exact hF_supp x p' c (by simp only [rk_gh] at h'; omega)
    | sc t p q =>
        obtain ⟨-, hK, -⟩ := L t
        exact sup_apply (hK q).1 (by simp only [Tag.rk, bB]; omega) h'
    | aa t r p' p =>
        by_cases hr : r.val < t.val
        · obtain ⟨-, -, -, hA, -⟩ := L t
          simp only [attnPbWith, if_pos hr]
          exact sup_apply (hA p).1 (by simp only [Tag.rk, bB]; omega) h'
        · simp only [attnPbWith, if_neg hr, Pi.zero_apply]
    | fm t p =>
        obtain ⟨-, -, -, -, hY, -⟩ := L t
        exact sup_apply (hY p).1 (by simp only [Tag.rk, bB]; omega) h'
    | yy t r p' p =>
        by_cases hr : r.val < t.val
        · obtain ⟨-, -, -, -, -, -, hgy, -⟩ := L t
          simp only [attnPbWith, if_pos hr]
          exact sup_apply (hgy p).1 (by simp only [Tag.rk, bB]; omega) h'
        · simp only [attnPbWith, if_neg hr, Pi.zero_apply]
    | dp t p q =>
        obtain ⟨-, -, hV, -⟩ := L t
        exact sup_apply (hV q).1 (by simp only [Tag.rk, bB]; omega) h'
    | _ => rfl

theorem attn_wellOrdered {η : ℝ} (x : Fin S → Fin d → ℝ) :
    WellOrdered (numbering S d T) (attnSpec x η dl) :=
  attn_wellOrderedWith x

end TensorEngine.Programs.AttnNet
