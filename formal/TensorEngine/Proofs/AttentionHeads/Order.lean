/- The multi-head attention program is well ordered: the forms of an instruction read only the G-vars and moments of
   instructions of smaller rank (`WellOrdered`), so the truncated rows the program sees are the full ones
   (`AttentionLimit/ExecGen.lean`). Adaptation of the single-head proof (`AttentionLimit/FormsOrder*.lean`).

   For a function F of the moment array (by tag) with values in forms: `Sup κ F` (the coefficient vanishes on tags of
   rank ≥ κ) and `Dep κ F` (F depends on the moments of tags of rank < κ only); `DepS` for scalars. Block t has base
   B = 16 (t + 1); the ranks of its tags are fz B+1, gh B+2, sc B+3, aa B+4, fo B+5, fm B+6, yy B+7, bo B+8, dp B+9,
   bz B+10, zz B+11. The bounds (Bd support dependence) of the forms of block t:
     Hf: (B, B); Z: (B+2, B+3); A: (B+2, B+4); Y: (B+6, B+5); v: (B, B); gy: (B, B+7);
     gA: (B+9, B+8); gZ: (B+9, B+10); gH: (B+11, B+12). -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Cases
import TensorEngine.Proofs.AttentionHeads.Forms
import TensorEngine.Proofs.AttentionLimit.ExecGen

open Finset

noncomputable section

namespace TensorEngine.Programs.Heads

open Programs.AttnNet (bs filterForm)

variable {H S d T : ℕ}

/-- The two moment arrays agree on the tags of rank < κ. -/
def Agree (κ : ℕ) (w w' : Tag H S d T → ℝ) : Prop := ∀ b : Tag H S d T, b.rk < κ → w b = w' b

def DepS (κ : ℕ) (f : (Tag H S d T → ℝ) → ℝ) : Prop := ∀ w w', Agree κ w w' → f w = f w'

def Dep (κ : ℕ) (F : (Tag H S d T → ℝ) → LF H S d T) : Prop := ∀ w w', Agree κ w w' → F w = F w'

def Sup (κ : ℕ) (F : (Tag H S d T → ℝ) → LF H S d T) : Prop := ∀ w (a : Tag H S d T), κ ≤ a.rk → F w a = 0

/-- Both bounds. -/
def Bd (κs κd : ℕ) (F : (Tag H S d T → ℝ) → LF H S d T) : Prop := Sup κs F ∧ Dep κd F

section Calc

variable {κ κ' : ℕ}

lemma Agree.mono {w w' : Tag H S d T → ℝ} (h : Agree κ' w w') (hk : κ ≤ κ') : Agree κ w w' :=
  fun b hb => h b (lt_of_lt_of_le hb hk)

lemma DepS.mono {f : (Tag H S d T → ℝ) → ℝ} (h : DepS κ f) (hk : κ ≤ κ') : DepS κ' f :=
  fun w w' hm => h w w' (hm.mono hk)

lemma Dep.mono {F : (Tag H S d T → ℝ) → LF H S d T} (h : Dep κ F) (hk : κ ≤ κ') : Dep κ' F :=
  fun w w' hm => h w w' (hm.mono hk)

lemma Sup.mono {F : (Tag H S d T → ℝ) → LF H S d T} (h : Sup κ F) (hk : κ ≤ κ') : Sup κ' F :=
  fun w a ha => h w a (le_trans hk ha)

lemma Bd.mono {F : (Tag H S d T → ℝ) → LF H S d T} {κs κd κs' κd' : ℕ} (h : Bd κs κd F) (hs : κs ≤ κs')
    (hd : κd ≤ κd') : Bd κs' κd' F := ⟨h.1.mono hs, h.2.mono hd⟩

lemma depS_const (c : ℝ) : DepS κ (fun _ : Tag H S d T → ℝ => c) := fun _ _ _ => rfl

lemma depS_proj (a : Tag H S d T) (h : a.rk < κ) : DepS κ (fun w => w a) := fun _ _ hm => hm a h

lemma DepS.add {f g : (Tag H S d T → ℝ) → ℝ} (hf : DepS κ f) (hg : DepS κ g) : DepS κ (fun w => f w + g w) :=
  fun w w' hm => by simp only [hf w w' hm, hg w w' hm]

lemma DepS.sub {f g : (Tag H S d T → ℝ) → ℝ} (hf : DepS κ f) (hg : DepS κ g) : DepS κ (fun w => f w - g w) :=
  fun w w' hm => by simp only [hf w w' hm, hg w w' hm]

lemma DepS.mul {f g : (Tag H S d T → ℝ) → ℝ} (hf : DepS κ f) (hg : DepS κ g) : DepS κ (fun w => f w * g w) :=
  fun w w' hm => by simp only [hf w w' hm, hg w w' hm]

lemma DepS.sum {ι : Type*} (s : Finset ι) {f : ι → (Tag H S d T → ℝ) → ℝ} (h : ∀ i ∈ s, DepS κ (f i)) :
    DepS κ (fun w => ∑ i ∈ s, f i w) :=
  fun w w' hm => Finset.sum_congr rfl fun i hi => h i hi w w' hm

lemma DepS.comp {f : (Tag H S d T → ℝ) → ℝ} (hf : DepS κ f) (g : ℝ → ℝ) : DepS κ (fun w => g (f w)) :=
  fun w w' hm => by simp only [hf w w' hm]

lemma Dep.zero : Dep κ (fun _ : Tag H S d T → ℝ => (0 : LF H S d T)) := fun _ _ _ => rfl

lemma Dep.const (F : LF H S d T) : Dep κ (fun _ : Tag H S d T → ℝ => F) := fun _ _ _ => rfl

lemma Dep.add {F G : (Tag H S d T → ℝ) → LF H S d T} (hF : Dep κ F) (hG : Dep κ G) :
    Dep κ (fun w => F w + G w) :=
  fun w w' hm => by simp only [hF w w' hm, hG w w' hm]

lemma Dep.sub {F G : (Tag H S d T → ℝ) → LF H S d T} (hF : Dep κ F) (hG : Dep κ G) :
    Dep κ (fun w => F w - G w) :=
  fun w w' hm => by simp only [hF w w' hm, hG w w' hm]

lemma Dep.smul {c : (Tag H S d T → ℝ) → ℝ} {F : (Tag H S d T → ℝ) → LF H S d T} (hc : DepS κ c) (hF : Dep κ F) :
    Dep κ (fun w => c w • F w) :=
  fun w w' hm => by simp only [hc w w' hm, hF w w' hm]

lemma Dep.sum {ι : Type*} (s : Finset ι) {F : ι → (Tag H S d T → ℝ) → LF H S d T} (h : ∀ i ∈ s, Dep κ (F i)) :
    Dep κ (fun w => ∑ i ∈ s, F i w) :=
  fun w w' hm => Finset.sum_congr rfl fun i hi => h i hi w w' hm

lemma Sup.zero : Sup κ (fun _ : Tag H S d T → ℝ => (0 : LF H S d T)) := fun _ _ _ => rfl

lemma Sup.bs (a : Tag H S d T) (h : a.rk < κ) : Sup κ (fun _ : Tag H S d T → ℝ => bs a) := by
  intro w b hb
  show Pi.single a 1 b = 0
  rw [Pi.single_apply, if_neg]
  rintro rfl
  exact absurd (lt_of_lt_of_le h hb) (lt_irrefl _)

lemma Sup.add {F G : (Tag H S d T → ℝ) → LF H S d T} (hF : Sup κ F) (hG : Sup κ G) :
    Sup κ (fun w => F w + G w) :=
  fun w a ha => by simp [hF w a ha, hG w a ha]

lemma Sup.sub {F G : (Tag H S d T → ℝ) → LF H S d T} (hF : Sup κ F) (hG : Sup κ G) :
    Sup κ (fun w => F w - G w) :=
  fun w a ha => by simp [hF w a ha, hG w a ha]

lemma Sup.smul (c : (Tag H S d T → ℝ) → ℝ) {F : (Tag H S d T → ℝ) → LF H S d T} (hF : Sup κ F) :
    Sup κ (fun w => c w • F w) :=
  fun w a ha => by simp [hF w a ha]

lemma Sup.sum {ι : Type*} (s : Finset ι) {F : ι → (Tag H S d T → ℝ) → LF H S d T} (h : ∀ i ∈ s, Sup κ (F i)) :
    Sup κ (fun w => ∑ i ∈ s, F i w) :=
  fun w a ha => by
    show (∑ i ∈ s, F i w) a = 0
    rw [Finset.sum_apply]
    exact Finset.sum_eq_zero fun i hi => h i hi w a ha

lemma Bd.zero : Bd κ κ' (fun _ : Tag H S d T → ℝ => (0 : LF H S d T)) := ⟨Sup.zero, Dep.zero⟩

lemma Bd.bs (a : Tag H S d T) (h : a.rk < κ) : Bd κ κ' (fun _ : Tag H S d T → ℝ => AttnNet.bs a) :=
  ⟨Sup.bs a h, Dep.const _⟩

lemma Bd.add {F G : (Tag H S d T → ℝ) → LF H S d T} (hF : Bd κ κ' F) (hG : Bd κ κ' G) :
    Bd κ κ' (fun w => F w + G w) := ⟨hF.1.add hG.1, hF.2.add hG.2⟩

lemma Bd.sub {F G : (Tag H S d T → ℝ) → LF H S d T} (hF : Bd κ κ' F) (hG : Bd κ κ' G) :
    Bd κ κ' (fun w => F w - G w) := ⟨hF.1.sub hG.1, hF.2.sub hG.2⟩

lemma Bd.smul {c : (Tag H S d T → ℝ) → ℝ} {F : (Tag H S d T → ℝ) → LF H S d T} (hc : DepS κ' c)
    (hF : Bd κ κ' F) : Bd κ κ' (fun w => c w • F w) := ⟨hF.1.smul c, hF.2.smul hc⟩

lemma Bd.smulc (r : ℝ) {F : (Tag H S d T → ℝ) → LF H S d T} (hF : Bd κ κ' F) : Bd κ κ' (fun w => r • F w) :=
  Bd.smul (c := fun _ => r) (depS_const r) hF

lemma Bd.sum {ι : Type*} (s : Finset ι) {F : ι → (Tag H S d T → ℝ) → LF H S d T} (h : ∀ i ∈ s, Bd κ κ' (F i)) :
    Bd κ κ' (fun w => ∑ i ∈ s, F i w) :=
  ⟨Sup.sum s fun i hi => (h i hi).1, Dep.sum s fun i hi => (h i hi).2⟩

end Calc

/-! ### The bounds of the forms, by induction over the blocks -/

variable (x : Fin S → Fin d → ℝ) (upd : Training) (dl : Fin S → ℝ → ℝ)

/-- The base rank of block t. -/
abbrev bB (t : Fin (T + 1)) : ℕ := 16 * (t.val + 1)

lemma Bd.congr {κs κd : ℕ} {F G : (Tag H S d T → ℝ) → LF H S d T} (h : ∀ w, F w = G w) (hF : Bd κs κd F) :
    Bd κs κd G := by
  have : F = G := funext h
  rwa [← this]

/-- The bounds of the forms of block t. -/
def LocBd (H : ℕ) (x : Fin S → Fin d → ℝ) (upd : Training) (dl : Fin S → ℝ → ℝ) (t : Fin (T + 1)) : Prop :=
  (∀ p, Bd (bB t) (bB t) fun m : Tag H S d T → ℝ => (sdFWith x upd dl m t).Hf p) ∧
  (∀ k hd p, Bd (bB t + 2) (bB t + 3) fun m : Tag H S d T → ℝ => (sdFWith x upd dl m t).Z k hd p) ∧
  (∀ hd p, Bd (bB t + 2) (bB t + 4) fun m : Tag H S d T → ℝ => (sdFWith x upd dl m t).A hd p) ∧
  (∀ hd p, Bd (bB t + 6) (bB t + 5) fun m : Tag H S d T → ℝ => (sdFWith x upd dl m t).Y hd p) ∧
  (Bd (bB t) (bB t) fun m : Tag H S d T → ℝ => (sdFWith x upd dl m t).v) ∧
  (∀ p, Bd (bB t) (bB t + 7) fun m : Tag H S d T → ℝ => (sdFWith x upd dl m t).gy p) ∧
  (∀ hd p, Bd (bB t + 9) (bB t + 8) fun m : Tag H S d T → ℝ => (sdFWith x upd dl m t).gA hd p) ∧
  (∀ k hd p, Bd (bB t + 9) (bB t + 10) fun m : Tag H S d T → ℝ => (sdFWith x upd dl m t).gZ k hd p) ∧
  (∀ p, Bd (bB t + 11) (bB t + 12) fun m : Tag H S d T → ℝ => (sdFWith x upd dl m t).gH p)

/-- What the later blocks read of block s. -/
def HistBd (H : ℕ) (x : Fin S → Fin d → ℝ) (upd : Training) (dl : Fin S → ℝ → ℝ) (s : Fin (T + 1)) : Prop :=
  (∀ p, Bd (bB s + 12) (bB s + 12) fun m : Tag H S d T → ℝ => (sdFWith x upd dl m s).Hf p) ∧
  (∀ hd p, Bd (bB s + 12) (bB s + 12) fun m : Tag H S d T → ℝ => (sdFWith x upd dl m s).A hd p) ∧
  (∀ hd p, Bd (bB s + 12) (bB s + 12) fun m : Tag H S d T → ℝ => (sdFWith x upd dl m s).Y hd p) ∧
  (∀ p, Bd (bB s + 12) (bB s + 12) fun m : Tag H S d T → ℝ => ytot (sdFWith x upd dl m s) p) ∧
  (∀ p, Bd (bB s + 12) (bB s + 12) fun m : Tag H S d T → ℝ => (sdFWith x upd dl m s).gy p) ∧
  (∀ k hd p, Bd (bB s + 12) (bB s + 12) fun m : Tag H S d T → ℝ => (sdFWith x upd dl m s).gZ k hd p) ∧
  (∀ p, Bd (bB s + 12) (bB s + 12) fun m : Tag H S d T → ℝ => (sdFWith x upd dl m s).gH p)

variable {x upd dl}

lemma LocBd.hist {t : Fin (T + 1)} (h : LocBd H x upd dl t) : HistBd H x upd dl t := by
  obtain ⟨hHf, -, hA, hY, -, hgy, -, hgZ, hgH⟩ := h
  refine ⟨fun p => (hHf p).mono (by omega) (by omega), fun hd p => (hA hd p).mono (by omega) (by omega),
    fun hd p => (hY hd p).mono (by omega) (by omega), fun p => ?_, fun p => (hgy p).mono (by omega) (by omega),
    fun k hd p => (hgZ k hd p).mono (by omega) (by omega), fun p => (hgH p).mono (by omega) (by omega)⟩
  have : Bd (bB t + 6) (bB t + 5) fun m : Tag H S d T → ℝ => ∑ hd, (sdFWith x upd dl m t).Y hd p :=
    Bd.sum _ fun hd _ => hY hd p
  exact this.mono (by omega) (by omega)

lemma depS_pw (t : Fin (T + 1)) (hd : Fin H) (p q : Fin S) :
    DepS (bB t + 4) fun m : Tag H S d T → ℝ => pw m t hd p q := by
  intro w w' hm
  have h : (fun j => w (Tag.sc hd t p j)) = fun j => w' (Tag.sc hd t p j) :=
    funext fun j => hm _ (by simp only [Tag.rk, bB]; omega)
  simp only [pw, h]

lemma depS_dp (t : Fin (T + 1)) (hd : Fin H) (p q : Fin S) :
    DepS (bB t + 10) fun m : Tag H S d T → ℝ => m (Tag.dp hd t p q) :=
  depS_proj _ (by simp only [Tag.rk, bB]; omega)

lemma depS_dSF (t : Fin (T + 1)) (hd : Fin H) (p q : Fin S) :
    DepS (bB t + 10) fun m : Tag H S d T → ℝ => dSF m t hd p q := by
  unfold dSF
  exact ((depS_pw t hd p q).mono (by omega)).mul
    ((depS_dp t hd p q).sub (DepS.sum _ fun j _ => (depS_dp t hd p j).mul ((depS_pw t hd p j).mono (by omega))))

private lemma Bd.filter {a b : ℕ} (u : LinearFilter) (t : ℕ) {F : (Tag H S d T → ℝ) → LF H S d T}
    {G : Fin t → (Tag H S d T → ℝ) → LF H S d T} (hF : Bd a b F) (hG : ∀ r, Bd a b (G r)) :
    Bd a b fun m => filterForm u t (F m) (fun r => G r m) :=
  Bd.sub (Bd.smulc _ hF) (Bd.sum _ fun r _ => Bd.smulc _ (hG r))

lemma locBd_of_hist (t : Fin (T + 1)) (hist : ∀ r : Fin t.val, HistBd H x upd dl (stp t r)) :
    LocBd H x upd dl t := by
  have hle : ∀ r : Fin t.val, bB (stp t r) + 12 ≤ bB t := fun r => by
    have := r.isLt
    simp only [bB, stp]
    omega
  have h0B : ∀ p, Bd (bB t) (bB t) fun _ : Tag H S d T → ℝ => h0 (H := H) (T := T) x p := fun p => by
    unfold h0
    exact Bd.sum _ fun c _ => Bd.smulc _ (Bd.bs _ (by simp only [Tag.rk, bB]; omega))
  have hHf : ∀ p, Bd (bB t) (bB t) fun m => hfFWith x upd t (fun r => sdFWith x upd dl m (stp t r)) p := fun p => by
    unfold hfFWith
    refine Bd.filter _ _ (h0B p) (fun r => Bd.sum _ fun p' _ => ?_)
    exact Bd.smulc _ (((hist r).2.2.2.2.2.2 p').mono (hle r) (hle r))
  have hZ : ∀ k (hd : Fin H) p, Bd (bB t + 2) (bB t + 3) fun m => zFWith upd m t (fun r => sdFWith x upd dl m (stp t r)) k hd p :=
    fun k hd p => by
      unfold zFWith
      refine Bd.filter _ _ (Bd.bs _ (by simp only [Tag.rk, bB]; omega)) (fun r => Bd.sum _ fun p' _ => ?_)
      exact Bd.smul (depS_proj _ (by simp only [Tag.rk, bB]; omega))
        (((hist r).2.2.2.2.2.1 k hd p').mono (by have := hle r; omega) (by have := hle r; omega))
  have hA : ∀ (hd : Fin H) p, Bd (bB t + 2) (bB t + 4) fun m => aFWith upd m t (fun r => sdFWith x upd dl m (stp t r)) hd p :=
    fun hd p => by
      unfold aFWith
      exact Bd.sum _ fun q _ => Bd.smul (depS_pw t hd p q) ((hZ 2 hd q).mono le_rfl (by omega))
  have hY : ∀ (hd : Fin H) p, Bd (bB t + 6) (bB t + 5) fun m => yFWith upd m t (fun r => sdFWith x upd dl m (stp t r)) hd p :=
    fun hd p => by
      unfold yFWith
      refine Bd.filter _ _ (Bd.bs _ (by simp only [Tag.rk, bB]; omega)) (fun r => Bd.sum _ fun p' _ => ?_)
      have hr := r.isLt
      exact Bd.smul (depS_proj _ (by simp only [Tag.rk, bB, stp]; omega))
        (((hist r).2.2.2.2.1 p').mono (by have := hle r; omega) (by have := hle r; omega))
  have hv : Bd (bB t) (bB t) fun m : Tag H S d T → ℝ => rdFWith upd dl m t (fun r => sdFWith x upd dl m (stp t r)) := by
    unfold rdFWith
    refine Bd.filter _ _ (Bd.bs _ (by simp only [Tag.rk, bB]; omega)) (fun r => Bd.sum _ fun p' _ => ?_)
    have hr := r.isLt
    exact Bd.smul (DepS.comp (depS_proj _ (by simp only [Tag.rk, bB, stp]; omega)) (dl p'))
      (((hist r).2.2.2.1 p').mono (hle r) (hle r))
  have hgy : ∀ p, Bd (bB t) (bB t + 7) fun m => gyFWith upd dl m t (fun r => sdFWith x upd dl m (stp t r)) p := fun p => by
    unfold gyFWith
    exact Bd.smul (DepS.comp (depS_proj _ (by simp only [Tag.rk, bB]; omega)) (dl p))
      (hv.mono le_rfl (by omega))
  have hgA : ∀ (hd : Fin H) p, Bd (bB t + 9) (bB t + 8) fun m => gAFWith upd m t (fun r => sdFWith x upd dl m (stp t r)) hd p :=
    fun hd p => by
      unfold gAFWith
      refine Bd.filter _ _ (Bd.bs _ (by simp only [Tag.rk, bB]; omega)) (fun r => Bd.sum _ fun p' _ => ?_)
      have hr := r.isLt
      exact Bd.smul (depS_proj _ (by simp only [Tag.rk, bB, stp]; omega))
        (((hist r).2.1 hd p').mono (by have := hle r; omega) (by have := hle r; omega))
  have hgV : ∀ (hd : Fin H) q, Bd (bB t + 9) (bB t + 8) fun m => gVFWith upd m t (fun r => sdFWith x upd dl m (stp t r)) hd q :=
    fun hd q => by
      unfold gVFWith
      exact Bd.sum _ fun p _ => Bd.smul ((depS_pw t hd p q).mono (by omega)) (hgA hd p)
  have hgQ : ∀ (hd : Fin H) p, Bd (bB t + 9) (bB t + 10) fun m => gQFWith upd m t (fun r => sdFWith x upd dl m (stp t r)) hd p :=
    fun hd p => by
      unfold gQFWith
      exact Bd.sum _ fun q _ => Bd.smul (depS_dSF t hd p q) ((hZ 1 hd q).mono (by omega) (by omega))
  have hgK : ∀ (hd : Fin H) q, Bd (bB t + 9) (bB t + 10) fun m => gKFWith upd m t (fun r => sdFWith x upd dl m (stp t r)) hd q :=
    fun hd q => by
      unfold gKFWith
      exact Bd.sum _ fun p _ => Bd.smul (depS_dSF t hd p q) ((hZ 0 hd p).mono (by omega) (by omega))
  have hgZ : ∀ k (hd : Fin H) p, Bd (bB t + 9) (bB t + 10) fun m => gZFWith upd m t (fun r => sdFWith x upd dl m (stp t r)) k hd p :=
    fun k hd p => by
      fin_cases k
      · exact hgQ hd p
      · exact hgK hd p
      · exact (hgV hd p).mono le_rfl (by omega)
  have hgH : ∀ p, Bd (bB t + 11) (bB t + 12) fun m => gHFWith upd m t (fun r => sdFWith x upd dl m (stp t r)) p :=
    fun p => by
      unfold gHFWith
      refine Bd.sum _ fun hd _ => Bd.sum _ fun k _ => Bd.filter _ _ (Bd.bs _ (by simp only [Tag.rk, bB]; omega)) (fun r => Bd.sum _ fun p' _ => ?_)
      have hr := r.isLt
      exact Bd.smul (depS_proj _ (by simp only [Tag.rk, bB, stp]; omega))
        (((hist r).1 p').mono (by have := hle r; omega) (by have := hle r; omega))
  exact ⟨fun p => (hHf p).congr fun w => (sdF_HfWith x upd dl w t p).symm,
    fun k hd p => (hZ k hd p).congr fun w => (sdF_ZWith x upd dl w t k hd p).symm,
    fun hd p => (hA hd p).congr fun w => (sdF_AWith x upd dl w t hd p).symm,
    fun hd p => (hY hd p).congr fun w => (sdF_YWith x upd dl w t hd p).symm,
    hv.congr fun w => (sdF_vWith x upd dl w t).symm,
    fun p => (hgy p).congr fun w => (sdF_gyWith x upd dl w t p).symm,
    fun hd p => (hgA hd p).congr fun w => (sdF_gAWith x upd dl w t hd p).symm,
    fun k hd p => (hgZ k hd p).congr fun w => (sdF_gZWith x upd dl w t k hd p).symm,
    fun p => (hgH p).congr fun w => (sdF_gHWith x upd dl w t p).symm⟩

theorem locBd (t : Fin (T + 1)) : LocBd H x upd dl t := by
  induction' hn : t.val using Nat.strong_induction_on with n ih generalizing t
  exact locBd_of_hist t fun r => (ih r.val (by rw [← hn]; exact r.isLt) (stp t r) rfl).hist

/-! ### Well-orderedness -/

lemma dep_apply {F : (Tag H S d T → ℝ) → LF H S d T} {κd κ : ℕ} (hD : Dep κd F) (h : κd ≤ κ)
    {w w' : Tag H S d T → ℝ} (hw : Agree κ w w') (c : Tag H S d T) : F w c = F w' c :=
  congrFun (hD w w' (hw.mono h)) c

lemma sup_apply {F : (Tag H S d T → ℝ) → LF H S d T} {κs : ℕ} (hS : Sup κs F) {a c : Tag H S d T}
    (h : κs ≤ a.rk) {w : Tag H S d T → ℝ} (hc : a.rk ≤ c.rk) : F w c = 0 :=
  hS w c (le_trans h hc)

theorem attn_wellOrderedWith (x : Fin S → Fin d → ℝ) :
    Programs.AttnNet.WellOrdered (numbering H S d T) (attnSpecWith x upd dl) := by
  have L := fun t : Fin (T + 1) => locBd (H := H) (x := x) (upd := upd) (dl := dl) t
  have Hs := fun t : Fin (T + 1) => (locBd (H := H) (x := x) (upd := upd) (dl := dl) t).hist
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro a w w' h
    rfl
  · intro a w w' h c
    have h' : Agree a.rk w w' := h
    show attnInpWith x upd dl a w c = attnInpWith x upd dl a w' c
    cases a with
    | fz k hd t p =>
        obtain ⟨hHf, -⟩ := L t
        exact dep_apply (hHf p).2 (by simp only [Tag.rk, bB]; omega) h' c
    | fo hd t p =>
        obtain ⟨-, -, hA, -⟩ := L t
        exact dep_apply (hA hd p).2 (by simp only [Tag.rk, bB]; omega) h' c
    | bo hd t p =>
        obtain ⟨-, -, -, -, -, hgy, -⟩ := L t
        exact dep_apply (hgy p).2 (by simp only [Tag.rk, bB]; omega) h' c
    | bz k hd t p =>
        obtain ⟨-, -, -, -, -, -, -, hgZ, -⟩ := L t
        exact dep_apply (hgZ k hd p).2 (by simp only [Tag.rk, bB]; omega) h' c
    | _ => rfl
  · intro a w c h
    have h' : a.rk ≤ c.rk := h
    show attnInpWith x upd dl a w c = 0
    cases a with
    | fz k hd t p =>
        obtain ⟨hHf, -⟩ := L t
        exact sup_apply (hHf p).1 (by simp only [Tag.rk, bB]; omega) h'
    | fo hd t p =>
        obtain ⟨-, -, hA, -⟩ := L t
        exact sup_apply (hA hd p).1 (by simp only [Tag.rk, bB]; omega) h'
    | bo hd t p =>
        obtain ⟨-, -, -, -, -, hgy, -⟩ := L t
        exact sup_apply (hgy p).1 (by simp only [Tag.rk, bB]; omega) h'
    | bz k hd t p =>
        obtain ⟨-, -, -, -, -, -, -, hgZ, -⟩ := L t
        exact sup_apply (hgZ k hd p).1 (by simp only [Tag.rk, bB]; omega) h'
    | _ => rfl
  · intro a w w' h c
    have h' : Agree a.rk w w' := h
    show attnPaWith x upd dl a w c = attnPaWith x upd dl a w' c
    cases a with
    | gh t r p' p =>
        by_cases hr : r.val < t.val
        · simp only [attnPaWith, if_pos hr]
          exact dep_apply ((Hs r).1 p').2 (by simp only [Tag.rk, bB]; omega) h' c
        · simp only [attnPaWith, if_neg hr, Pi.zero_apply]
    | sc hd t p q =>
        obtain ⟨-, hZ, -⟩ := L t
        exact dep_apply (hZ 0 hd p).2 (by simp only [Tag.rk, bB]; omega) h' c
    | aa hd t r p' p =>
        by_cases hr : r.val < t.val
        · simp only [attnPaWith, if_pos hr]
          exact dep_apply ((Hs r).2.1 hd p').2 (by simp only [Tag.rk, bB]; omega) h' c
        · simp only [attnPaWith, if_neg hr, Pi.zero_apply]
    | fm t p =>
        obtain ⟨-, -, -, -, hv, -⟩ := L t
        exact dep_apply hv.2 (by simp only [Tag.rk, bB]; omega) h' c
    | yy t r p' p =>
        by_cases hr : r.val < t.val
        · simp only [attnPaWith, if_pos hr]
          exact dep_apply ((Hs r).2.2.2.2.1 p').2 (by simp only [Tag.rk, bB]; omega) h' c
        · simp only [attnPaWith, if_neg hr, Pi.zero_apply]
    | dp hd t p q =>
        obtain ⟨-, -, -, -, -, -, hgA, -⟩ := L t
        exact dep_apply (hgA hd p).2 (by simp only [Tag.rk, bB]; omega) h' c
    | zz k hd t r p' p =>
        by_cases hr : r.val < t.val
        · simp only [attnPaWith, if_pos hr]
          exact dep_apply ((Hs r).2.2.2.2.2.1 k hd p').2 (by simp only [Tag.rk, bB]; omega) h' c
        · simp only [attnPaWith, if_neg hr, Pi.zero_apply]
    | _ => rfl
  · intro a w c h
    have h' : a.rk ≤ c.rk := h
    show attnPaWith x upd dl a w c = 0
    cases a with
    | gh t r p' p =>
        by_cases hr : r.val < t.val
        · simp only [attnPaWith, if_pos hr]
          exact sup_apply ((Hs r).1 p').1 (by simp only [Tag.rk, bB]; omega) h'
        · simp only [attnPaWith, if_neg hr, Pi.zero_apply]
    | sc hd t p q =>
        obtain ⟨-, hZ, -⟩ := L t
        exact sup_apply (hZ 0 hd p).1 (by simp only [Tag.rk, bB]; omega) h'
    | aa hd t r p' p =>
        by_cases hr : r.val < t.val
        · simp only [attnPaWith, if_pos hr]
          exact sup_apply ((Hs r).2.1 hd p').1 (by simp only [Tag.rk, bB]; omega) h'
        · simp only [attnPaWith, if_neg hr, Pi.zero_apply]
    | fm t p =>
        obtain ⟨-, -, -, -, hv, -⟩ := L t
        exact sup_apply hv.1 (by simp only [Tag.rk, bB]; omega) h'
    | yy t r p' p =>
        by_cases hr : r.val < t.val
        · simp only [attnPaWith, if_pos hr]
          exact sup_apply ((Hs r).2.2.2.2.1 p').1 (by simp only [Tag.rk, bB]; omega) h'
        · simp only [attnPaWith, if_neg hr, Pi.zero_apply]
    | dp hd t p q =>
        obtain ⟨-, -, -, -, -, -, hgA, -⟩ := L t
        exact sup_apply (hgA hd p).1 (by simp only [Tag.rk, bB]; omega) h'
    | zz k hd t r p' p =>
        by_cases hr : r.val < t.val
        · simp only [attnPaWith, if_pos hr]
          exact sup_apply ((Hs r).2.2.2.2.2.1 k hd p').1 (by simp only [Tag.rk, bB]; omega) h'
        · simp only [attnPaWith, if_neg hr, Pi.zero_apply]
    | _ => rfl
  · intro a w w' h c
    have h' : Agree a.rk w w' := h
    show attnPbWith x upd dl a w c = attnPbWith x upd dl a w' c
    cases a with
    | gh t r p' p =>
        by_cases hr : r.val < t.val
        · obtain ⟨hHf, -⟩ := L t
          simp only [attnPbWith, if_pos hr]
          exact dep_apply (hHf p).2 (by simp only [Tag.rk, bB]; omega) h' c
        · simp only [attnPbWith, if_neg hr, Pi.zero_apply]
    | sc hd t p q =>
        obtain ⟨-, hZ, -⟩ := L t
        exact dep_apply (hZ 1 hd q).2 (by simp only [Tag.rk, bB]; omega) h' c
    | aa hd t r p' p =>
        by_cases hr : r.val < t.val
        · obtain ⟨-, -, hA, -⟩ := L t
          simp only [attnPbWith, if_pos hr]
          exact dep_apply (hA hd p).2 (by simp only [Tag.rk, bB]; omega) h' c
        · simp only [attnPbWith, if_neg hr, Pi.zero_apply]
    | fm t p =>
        obtain ⟨-, -, -, hY, -⟩ := L t
        have hyt : Bd (bB t + 6) (bB t + 5) fun m : Tag H S d T → ℝ => ytot (sdFWith x upd dl m t) p :=
          Bd.sum _ fun hd _ => hY hd p
        exact dep_apply hyt.2 (by simp only [Tag.rk, bB]; omega) h' c
    | yy t r p' p =>
        by_cases hr : r.val < t.val
        · obtain ⟨-, -, -, -, -, hgy, -⟩ := L t
          simp only [attnPbWith, if_pos hr]
          exact dep_apply (hgy p).2 (by simp only [Tag.rk, bB]; omega) h' c
        · simp only [attnPbWith, if_neg hr, Pi.zero_apply]
    | dp hd t p q =>
        obtain ⟨-, hZ, -⟩ := L t
        exact dep_apply (hZ 2 hd q).2 (by simp only [Tag.rk, bB]; omega) h' c
    | zz k hd t r p' p =>
        by_cases hr : r.val < t.val
        · obtain ⟨-, -, -, -, -, -, -, hgZ, -⟩ := L t
          simp only [attnPbWith, if_pos hr]
          exact dep_apply (hgZ k hd p).2 (by simp only [Tag.rk, bB]; omega) h' c
        · simp only [attnPbWith, if_neg hr, Pi.zero_apply]
    | _ => rfl
  · intro a w c h
    have h' : a.rk ≤ c.rk := h
    show attnPbWith x upd dl a w c = 0
    cases a with
    | gh t r p' p =>
        by_cases hr : r.val < t.val
        · obtain ⟨hHf, -⟩ := L t
          simp only [attnPbWith, if_pos hr]
          exact sup_apply (hHf p).1 (by simp only [Tag.rk, bB]; omega) h'
        · simp only [attnPbWith, if_neg hr, Pi.zero_apply]
    | sc hd t p q =>
        obtain ⟨-, hZ, -⟩ := L t
        exact sup_apply (hZ 1 hd q).1 (by simp only [Tag.rk, bB]; omega) h'
    | aa hd t r p' p =>
        by_cases hr : r.val < t.val
        · obtain ⟨-, -, hA, -⟩ := L t
          simp only [attnPbWith, if_pos hr]
          exact sup_apply (hA hd p).1 (by simp only [Tag.rk, bB]; omega) h'
        · simp only [attnPbWith, if_neg hr, Pi.zero_apply]
    | fm t p =>
        obtain ⟨-, -, -, hY, -⟩ := L t
        have hyt : Bd (bB t + 6) (bB t + 5) fun m : Tag H S d T → ℝ => ytot (sdFWith x upd dl m t) p :=
          Bd.sum _ fun hd _ => hY hd p
        exact sup_apply hyt.1 (by simp only [Tag.rk, bB]; omega) h'
    | yy t r p' p =>
        by_cases hr : r.val < t.val
        · obtain ⟨-, -, -, -, -, hgy, -⟩ := L t
          simp only [attnPbWith, if_pos hr]
          exact sup_apply (hgy p).1 (by simp only [Tag.rk, bB]; omega) h'
        · simp only [attnPbWith, if_neg hr, Pi.zero_apply]
    | dp hd t p q =>
        obtain ⟨-, hZ, -⟩ := L t
        exact sup_apply (hZ 2 hd q).1 (by simp only [Tag.rk, bB]; omega) h'
    | zz k hd t r p' p =>
        by_cases hr : r.val < t.val
        · obtain ⟨-, -, -, -, -, -, -, hgZ, -⟩ := L t
          simp only [attnPbWith, if_pos hr]
          exact sup_apply (hgZ k hd p).1 (by simp only [Tag.rk, bB]; omega) h'
        · simp only [attnPbWith, if_neg hr, Pi.zero_apply]
    | _ => rfl

theorem attn_wellOrdered {η : ℝ} (x : Fin S → Fin d → ℝ) :
    Programs.AttnNet.WellOrdered (numbering H S d T) (attnSpec x η dl) :=
  attn_wellOrderedWith x

end TensorEngine.Programs.Heads
