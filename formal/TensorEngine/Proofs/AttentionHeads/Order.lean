/- The multi-head attention program is well ordered: the forms of an instruction read only the G-vars and moments of
   instructions of smaller rank (`WellOrdered`), so the truncated rows the program sees are the full ones
   (`AttentionLimit/ExecGen.lean`). Adaptation of the single-head proof (`AttentionLimit/FormsOrder2.lean`).

   For a function F of the moment array (by tag) with values in forms: `Sup Tag.rk κ F` (the coefficient vanishes on tags of
   rank ≥ κ) and `Dep Tag.rk κ F` (F depends on the moments of tags of rank < κ only); `DepS` for scalars. Block t has base
   B = 16 (t + 1); the ranks of its tags are fz B+1, gh B+2, sc B+3, aa B+4, fo B+5, fm B+6, yy B+7, bo B+8, dp B+9,
   bz B+10, zz B+11. The bounds (Bd support dependence) of the forms of block t:
     Hf: (B, B); Z: (B+2, B+3); A: (B+2, B+4); Y: (B+6, B+5); v: (B, B); gy: (B, B+7);
     gA: (B+9, B+8); gZ: (B+9, B+10); gH: (B+11, B+12). -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Cases
import TensorEngine.Proofs.AttentionHeads.Forms
import TensorEngine.Proofs.AttentionLimit.WellOrder

open Finset

noncomputable section

namespace TensorEngine.Programs.Heads

open Programs.AttnNet (bs Agree DepS Dep Sup Bd depS_const depS_proj wellOrdered_of_bd)

variable {H S d T : ℕ}

/-! ### The bounds of the forms, by induction over the blocks -/

variable (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ)

/-- The base rank of block t. -/
abbrev bB (t : Fin (T + 1)) : ℕ := 16 * (t.val + 1)

/-- The bounds of the forms of block t. -/
def LocBd (H : ℕ) (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ) (t : Fin (T + 1)) : Prop :=
  (∀ p, Bd Tag.rk (bB t) (bB t) fun m : Tag H S d T → ℝ => (sdF x η dl m t).Hf p) ∧
  (∀ k hd p, Bd Tag.rk (bB t + 2) (bB t + 3) fun m : Tag H S d T → ℝ => (sdF x η dl m t).Z k hd p) ∧
  (∀ hd p, Bd Tag.rk (bB t + 2) (bB t + 4) fun m : Tag H S d T → ℝ => (sdF x η dl m t).A hd p) ∧
  (∀ hd p, Bd Tag.rk (bB t + 6) (bB t + 5) fun m : Tag H S d T → ℝ => (sdF x η dl m t).Y hd p) ∧
  (Bd Tag.rk (bB t) (bB t) fun m : Tag H S d T → ℝ => (sdF x η dl m t).v) ∧
  (∀ p, Bd Tag.rk (bB t) (bB t + 7) fun m : Tag H S d T → ℝ => (sdF x η dl m t).gy p) ∧
  (∀ hd p, Bd Tag.rk (bB t + 9) (bB t + 8) fun m : Tag H S d T → ℝ => (sdF x η dl m t).gA hd p) ∧
  (∀ k hd p, Bd Tag.rk (bB t + 9) (bB t + 10) fun m : Tag H S d T → ℝ => (sdF x η dl m t).gZ k hd p) ∧
  (∀ p, Bd Tag.rk (bB t + 11) (bB t + 12) fun m : Tag H S d T → ℝ => (sdF x η dl m t).gH p)

/-- What the later blocks read of block s. -/
def HistBd (H : ℕ) (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ) (s : Fin (T + 1)) : Prop :=
  (∀ p, Bd Tag.rk (bB s + 12) (bB s + 12) fun m : Tag H S d T → ℝ => (sdF x η dl m s).Hf p) ∧
  (∀ hd p, Bd Tag.rk (bB s + 12) (bB s + 12) fun m : Tag H S d T → ℝ => (sdF x η dl m s).A hd p) ∧
  (∀ hd p, Bd Tag.rk (bB s + 12) (bB s + 12) fun m : Tag H S d T → ℝ => (sdF x η dl m s).Y hd p) ∧
  (∀ p, Bd Tag.rk (bB s + 12) (bB s + 12) fun m : Tag H S d T → ℝ => ytot (sdF x η dl m s) p) ∧
  (∀ p, Bd Tag.rk (bB s + 12) (bB s + 12) fun m : Tag H S d T → ℝ => (sdF x η dl m s).gy p) ∧
  (∀ k hd p, Bd Tag.rk (bB s + 12) (bB s + 12) fun m : Tag H S d T → ℝ => (sdF x η dl m s).gZ k hd p) ∧
  (∀ p, Bd Tag.rk (bB s + 12) (bB s + 12) fun m : Tag H S d T → ℝ => (sdF x η dl m s).gH p)

variable {x η dl}

lemma LocBd.hist {t : Fin (T + 1)} (h : LocBd H x η dl t) : HistBd H x η dl t := by
  obtain ⟨hHf, -, hA, hY, -, hgy, -, hgZ, hgH⟩ := h
  refine ⟨fun p => (hHf p).mono (by omega) (by omega), fun hd p => (hA hd p).mono (by omega) (by omega),
    fun hd p => (hY hd p).mono (by omega) (by omega), fun p => ?_, fun p => (hgy p).mono (by omega) (by omega),
    fun k hd p => (hgZ k hd p).mono (by omega) (by omega), fun p => (hgH p).mono (by omega) (by omega)⟩
  have : Bd Tag.rk (bB t + 6) (bB t + 5) fun m : Tag H S d T → ℝ => ∑ hd, (sdF x η dl m t).Y hd p :=
    Bd.sum _ fun hd _ => hY hd p
  exact this.mono (by omega) (by omega)

lemma depS_pw (t : Fin (T + 1)) (hd : Fin H) (p q : Fin S) :
    DepS Tag.rk (bB t + 4) fun m : Tag H S d T → ℝ => pw m t hd p q := by
  intro w w' hm
  have h : (fun j => w (Tag.sc hd t p j)) = fun j => w' (Tag.sc hd t p j) :=
    funext fun j => hm _ (by simp only [Tag.rk, bB]; omega)
  simp only [pw, h]

lemma depS_dp (t : Fin (T + 1)) (hd : Fin H) (p q : Fin S) :
    DepS Tag.rk (bB t + 10) fun m : Tag H S d T → ℝ => m (Tag.dp hd t p q) :=
  depS_proj _ (by simp only [Tag.rk, bB]; omega)

lemma depS_dSF (t : Fin (T + 1)) (hd : Fin H) (p q : Fin S) :
    DepS Tag.rk (bB t + 10) fun m : Tag H S d T → ℝ => dSF m t hd p q := by
  unfold dSF
  exact ((depS_pw t hd p q).mono (by omega)).mul
    ((depS_dp t hd p q).sub (DepS.sum _ fun j _ => (depS_dp t hd p j).mul ((depS_pw t hd p j).mono (by omega))))

lemma locBd_of_hist (t : Fin (T + 1)) (hist : ∀ r : Fin t.val, HistBd H x η dl (stp t r)) :
    LocBd H x η dl t := by
  have hle : ∀ r : Fin t.val, bB (stp t r) + 12 ≤ bB t := fun r => by
    have := r.isLt
    simp only [bB, stp]
    omega
  have h0B : ∀ p, Bd Tag.rk (bB t) (bB t) fun _ : Tag H S d T → ℝ => h0 (H := H) (T := T) x p := fun p => by
    unfold h0
    exact Bd.sum _ fun c _ => Bd.smulc _ (Bd.bs _ (by simp only [Tag.rk, bB]; omega))
  have hHf : ∀ p, Bd Tag.rk (bB t) (bB t) fun m => hfF x η t (fun r => sdF x η dl m (stp t r)) p := fun p => by
    unfold hfF
    refine Bd.sub (h0B p) (Bd.smulc η (Bd.sum _ fun r _ => Bd.sum _ fun p' _ => ?_))
    exact Bd.smulc _ (((hist r).2.2.2.2.2.2 p').mono (hle r) (hle r))
  have hZ : ∀ k (hd : Fin H) p, Bd Tag.rk (bB t + 2) (bB t + 3) fun m => zF η m t (fun r => sdF x η dl m (stp t r)) k hd p :=
    fun k hd p => by
      unfold zF
      refine Bd.sub (Bd.bs _ (by simp only [Tag.rk, bB]; omega))
        (Bd.smulc η (Bd.sum _ fun r _ => Bd.sum _ fun p' _ => ?_))
      exact Bd.smul (depS_proj _ (by simp only [Tag.rk, bB]; omega))
        (((hist r).2.2.2.2.2.1 k hd p').mono (by have := hle r; omega) (by have := hle r; omega))
  have hA : ∀ (hd : Fin H) p, Bd Tag.rk (bB t + 2) (bB t + 4) fun m => aF η m t (fun r => sdF x η dl m (stp t r)) hd p :=
    fun hd p => by
      unfold aF
      exact Bd.sum _ fun q _ => Bd.smul (depS_pw t hd p q) ((hZ 2 hd q).mono le_rfl (by omega))
  have hY : ∀ (hd : Fin H) p, Bd Tag.rk (bB t + 6) (bB t + 5) fun m => yF η m t (fun r => sdF x η dl m (stp t r)) hd p :=
    fun hd p => by
      unfold yF
      refine Bd.sub (Bd.bs _ (by simp only [Tag.rk, bB]; omega))
        (Bd.smulc η (Bd.sum _ fun r _ => Bd.sum _ fun p' _ => ?_))
      have hr := r.isLt
      exact Bd.smul (depS_proj _ (by simp only [Tag.rk, bB, stp]; omega))
        (((hist r).2.2.2.2.1 p').mono (by have := hle r; omega) (by have := hle r; omega))
  have hv : Bd Tag.rk (bB t) (bB t) fun m : Tag H S d T → ℝ => rdF η dl m t (fun r => sdF x η dl m (stp t r)) := by
    unfold rdF
    refine Bd.sub (Bd.bs _ (by simp only [Tag.rk, bB]; omega))
      (Bd.smulc η (Bd.sum _ fun r _ => Bd.sum _ fun p' _ => ?_))
    have hr := r.isLt
    exact Bd.smul (DepS.comp (depS_proj _ (by simp only [Tag.rk, bB, stp]; omega)) (dl p'))
      (((hist r).2.2.2.1 p').mono (hle r) (hle r))
  have hgy : ∀ p, Bd Tag.rk (bB t) (bB t + 7) fun m => gyF η dl m t (fun r => sdF x η dl m (stp t r)) p := fun p => by
    unfold gyF
    exact Bd.smul (DepS.comp (depS_proj _ (by simp only [Tag.rk, bB]; omega)) (dl p))
      (hv.mono le_rfl (by omega))
  have hgA : ∀ (hd : Fin H) p, Bd Tag.rk (bB t + 9) (bB t + 8) fun m => gAF η m t (fun r => sdF x η dl m (stp t r)) hd p :=
    fun hd p => by
      unfold gAF
      refine Bd.sub (Bd.bs _ (by simp only [Tag.rk, bB]; omega))
        (Bd.smulc η (Bd.sum _ fun r _ => Bd.sum _ fun p' _ => ?_))
      have hr := r.isLt
      exact Bd.smul (depS_proj _ (by simp only [Tag.rk, bB, stp]; omega))
        (((hist r).2.1 hd p').mono (by have := hle r; omega) (by have := hle r; omega))
  have hgV : ∀ (hd : Fin H) q, Bd Tag.rk (bB t + 9) (bB t + 8) fun m => gVF η m t (fun r => sdF x η dl m (stp t r)) hd q :=
    fun hd q => by
      unfold gVF
      exact Bd.sum _ fun p _ => Bd.smul ((depS_pw t hd p q).mono (by omega)) (hgA hd p)
  have hgQ : ∀ (hd : Fin H) p, Bd Tag.rk (bB t + 9) (bB t + 10) fun m => gQF η m t (fun r => sdF x η dl m (stp t r)) hd p :=
    fun hd p => by
      unfold gQF
      exact Bd.sum _ fun q _ => Bd.smul (depS_dSF t hd p q) ((hZ 1 hd q).mono (by omega) (by omega))
  have hgK : ∀ (hd : Fin H) q, Bd Tag.rk (bB t + 9) (bB t + 10) fun m => gKF η m t (fun r => sdF x η dl m (stp t r)) hd q :=
    fun hd q => by
      unfold gKF
      exact Bd.sum _ fun p _ => Bd.smul (depS_dSF t hd p q) ((hZ 0 hd p).mono (by omega) (by omega))
  have hgZ : ∀ k (hd : Fin H) p, Bd Tag.rk (bB t + 9) (bB t + 10) fun m => gZF η m t (fun r => sdF x η dl m (stp t r)) k hd p :=
    fun k hd p => by
      fin_cases k
      · exact hgQ hd p
      · exact hgK hd p
      · exact (hgV hd p).mono le_rfl (by omega)
  have hgH : ∀ p, Bd Tag.rk (bB t + 11) (bB t + 12) fun m => gHF η m t (fun r => sdF x η dl m (stp t r)) p :=
    fun p => by
      unfold gHF
      refine Bd.sum _ fun hd _ => Bd.sum _ fun k _ => Bd.sub (Bd.bs _ (by simp only [Tag.rk, bB]; omega))
        (Bd.smulc η (Bd.sum _ fun r _ => Bd.sum _ fun p' _ => ?_))
      have hr := r.isLt
      exact Bd.smul (depS_proj _ (by simp only [Tag.rk, bB, stp]; omega))
        (((hist r).1 p').mono (by have := hle r; omega) (by have := hle r; omega))
  exact ⟨fun p => (hHf p).congr fun w => (sdF_Hf x η dl w t p).symm,
    fun k hd p => (hZ k hd p).congr fun w => (sdF_Z x η dl w t k hd p).symm,
    fun hd p => (hA hd p).congr fun w => (sdF_A x η dl w t hd p).symm,
    fun hd p => (hY hd p).congr fun w => (sdF_Y x η dl w t hd p).symm,
    hv.congr fun w => (sdF_v x η dl w t).symm,
    fun p => (hgy p).congr fun w => (sdF_gy x η dl w t p).symm,
    fun hd p => (hgA hd p).congr fun w => (sdF_gA x η dl w t hd p).symm,
    fun k hd p => (hgZ k hd p).congr fun w => (sdF_gZ x η dl w t k hd p).symm,
    fun p => (hgH p).congr fun w => (sdF_gH x η dl w t p).symm⟩

theorem locBd (t : Fin (T + 1)) : LocBd H x η dl t := by
  induction' hn : t.val using Nat.strong_induction_on with n ih generalizing t
  exact locBd_of_hist t fun r => (ih r.val (by rw [← hn]; exact r.isLt) (stp t r) rfl).hist

/-! ### Well-orderedness -/

theorem attn_wellOrdered (x : Fin S → Fin d → ℝ) :
    Programs.AttnNet.WellOrdered (numbering H S d T) (attnSpec x η dl) := by
  have L := fun t : Fin (T + 1) => locBd (H := H) (x := x) (η := η) (dl := dl) t
  have Hs := fun t : Fin (T + 1) => (L t).hist
  refine wellOrdered_of_bd _ (fun _ _ _ _ => rfl) (fun a => ?_) (fun a => ?_) (fun a => ?_)
  · show Bd Tag.rk a.rk a.rk (attnInp x η dl a)
    cases a with
    | fz k hd t p => exact ((L t).1 p).mono (by simp only [Tag.rk, bB]; omega) (by simp only [Tag.rk, bB]; omega)
    | fo hd t p =>
        exact ((L t).2.2.1 hd p).mono (by simp only [Tag.rk, bB]; omega) (by simp only [Tag.rk, bB]; omega)
    | bo hd t p =>
        exact ((L t).2.2.2.2.2.1 p).mono (by simp only [Tag.rk, bB]; omega) (by simp only [Tag.rk, bB]; omega)
    | bz k hd t p =>
        exact ((L t).2.2.2.2.2.2.2.1 k hd p).mono (by simp only [Tag.rk, bB]; omega)
          (by simp only [Tag.rk, bB]; omega)
    | _ => exact Bd.zero
  · show Bd Tag.rk a.rk a.rk (attnPa x η dl a)
    cases a with
    | gh t r p' p =>
        exact Bd.ite _ fun hr =>
          ((Hs r).1 p').mono (by simp only [Tag.rk, bB]; omega) (by simp only [Tag.rk, bB]; omega)
    | sc hd t p q =>
        exact ((L t).2.1 0 hd p).mono (by simp only [Tag.rk, bB]; omega) (by simp only [Tag.rk, bB]; omega)
    | aa hd t r p' p =>
        exact Bd.ite _ fun hr =>
          ((Hs r).2.1 hd p').mono (by simp only [Tag.rk, bB]; omega) (by simp only [Tag.rk, bB]; omega)
    | fm t p => exact (L t).2.2.2.2.1.mono (by simp only [Tag.rk, bB]; omega) (by simp only [Tag.rk, bB]; omega)
    | yy t r p' p =>
        exact Bd.ite _ fun hr =>
          ((Hs r).2.2.2.2.1 p').mono (by simp only [Tag.rk, bB]; omega) (by simp only [Tag.rk, bB]; omega)
    | dp hd t p q =>
        exact ((L t).2.2.2.2.2.2.1 hd p).mono (by simp only [Tag.rk, bB]; omega) (by simp only [Tag.rk, bB]; omega)
    | zz k hd t r p' p =>
        exact Bd.ite _ fun hr =>
          ((Hs r).2.2.2.2.2.1 k hd p').mono (by simp only [Tag.rk, bB]; omega) (by simp only [Tag.rk, bB]; omega)
    | _ => exact Bd.zero
  · show Bd Tag.rk a.rk a.rk (attnPb x η dl a)
    cases a with
    | gh t r p' p =>
        exact Bd.ite _ fun hr =>
          ((L t).1 p).mono (by simp only [Tag.rk, bB]; omega) (by simp only [Tag.rk, bB]; omega)
    | sc hd t p q =>
        exact ((L t).2.1 1 hd q).mono (by simp only [Tag.rk, bB]; omega) (by simp only [Tag.rk, bB]; omega)
    | aa hd t r p' p =>
        exact Bd.ite _ fun hr =>
          ((L t).2.2.1 hd p).mono (by simp only [Tag.rk, bB]; omega) (by simp only [Tag.rk, bB]; omega)
    | fm t p =>
        have hyt : Bd Tag.rk (bB t + 6) (bB t + 5) fun m : Tag H S d T → ℝ => ytot (sdF x η dl m t) p :=
          Bd.sum _ fun hd _ => (L t).2.2.2.1 hd p
        exact hyt.mono (by simp only [Tag.rk, bB]; omega) (by simp only [Tag.rk, bB]; omega)
    | yy t r p' p =>
        exact Bd.ite _ fun hr =>
          ((L t).2.2.2.2.2.1 p).mono (by simp only [Tag.rk, bB]; omega) (by simp only [Tag.rk, bB]; omega)
    | dp hd t p q =>
        exact ((L t).2.1 2 hd q).mono (by simp only [Tag.rk, bB]; omega) (by simp only [Tag.rk, bB]; omega)
    | zz k hd t r p' p =>
        exact Bd.ite _ fun hr =>
          ((L t).2.2.2.2.2.2.2.1 k hd p).mono (by simp only [Tag.rk, bB]; omega) (by simp only [Tag.rk, bB]; omega)
    | _ => exact Bd.zero

end TensorEngine.Programs.Heads
