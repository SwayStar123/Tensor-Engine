/- The attention program is well ordered: the forms of an instruction read only the G-vars and moments of
   instructions of smaller rank (`WellOrdered`), so the truncated rows the program sees are the full ones
   (`ExecGen.lean`).

   For a function F of the moment array (by tag) with values in forms: `Sup κ F` (the coefficient vanishes on tags of
   rank ≥ κ) and `Dep κ F` (F depends on the moments of tags of rank < κ only); `DepS` for scalars. Block t has base
   B = 16 (t + 1); its families sit at B + 1 (sc), B + 2 (aa), B + 3 (fo), B + 4 (fm), B + 5 (yy), B + 6 (bo),
   B + 7 (dp). The forms of block t are bounded by B + 8. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AttentionLimit.Forms
import TensorEngine.Proofs.AttentionLimit.ExecGen

open Finset

noncomputable section

namespace TensorEngine.Programs.AttnNet

variable {S d T : ℕ}

/-- The two moment arrays agree on the tags of rank < κ. -/
def Agree (κ : ℕ) (w w' : Tag S d T → ℝ) : Prop := ∀ b : Tag S d T, b.rk < κ → w b = w' b

def DepS (κ : ℕ) (f : (Tag S d T → ℝ) → ℝ) : Prop := ∀ w w', Agree κ w w' → f w = f w'

def Dep (κ : ℕ) (F : (Tag S d T → ℝ) → LF S d T) : Prop := ∀ w w', Agree κ w w' → F w = F w'

def Sup (κ : ℕ) (F : (Tag S d T → ℝ) → LF S d T) : Prop := ∀ w (a : Tag S d T), κ ≤ a.rk → F w a = 0

/-- Both bounds. -/
def Bd (κs κd : ℕ) (F : (Tag S d T → ℝ) → LF S d T) : Prop := Sup κs F ∧ Dep κd F

section Calc

variable {κ κ' : ℕ}

lemma Agree.mono (h : Agree κ' (S := S) (d := d) (T := T) w w') (hk : κ ≤ κ') : Agree κ w w' :=
  fun b hb => h b (lt_of_lt_of_le hb hk)

lemma DepS.mono {f : (Tag S d T → ℝ) → ℝ} (h : DepS κ f) (hk : κ ≤ κ') : DepS κ' f :=
  fun w w' hm => h w w' (hm.mono hk)

lemma Dep.mono {F : (Tag S d T → ℝ) → LF S d T} (h : Dep κ F) (hk : κ ≤ κ') : Dep κ' F :=
  fun w w' hm => h w w' (hm.mono hk)

lemma Sup.mono {F : (Tag S d T → ℝ) → LF S d T} (h : Sup κ F) (hk : κ ≤ κ') : Sup κ' F :=
  fun w a ha => h w a (le_trans hk ha)

lemma Bd.mono {F : (Tag S d T → ℝ) → LF S d T} {κs κd κs' κd' : ℕ} (h : Bd κs κd F) (hs : κs ≤ κs') (hd : κd ≤ κd') :
    Bd κs' κd' F := ⟨h.1.mono hs, h.2.mono hd⟩

lemma depS_const (c : ℝ) : DepS κ (fun _ : Tag S d T → ℝ => c) := fun _ _ _ => rfl

lemma depS_proj (a : Tag S d T) (h : a.rk < κ) : DepS κ (fun w => w a) := fun _ _ hm => hm a h

lemma DepS.add {f g : (Tag S d T → ℝ) → ℝ} (hf : DepS κ f) (hg : DepS κ g) : DepS κ (fun w => f w + g w) :=
  fun w w' hm => by simp only [hf w w' hm, hg w w' hm]

lemma DepS.sub {f g : (Tag S d T → ℝ) → ℝ} (hf : DepS κ f) (hg : DepS κ g) : DepS κ (fun w => f w - g w) :=
  fun w w' hm => by simp only [hf w w' hm, hg w w' hm]

lemma DepS.mul {f g : (Tag S d T → ℝ) → ℝ} (hf : DepS κ f) (hg : DepS κ g) : DepS κ (fun w => f w * g w) :=
  fun w w' hm => by simp only [hf w w' hm, hg w w' hm]

lemma DepS.sum {ι : Type*} (s : Finset ι) {f : ι → (Tag S d T → ℝ) → ℝ} (h : ∀ i ∈ s, DepS κ (f i)) :
    DepS κ (fun w => ∑ i ∈ s, f i w) :=
  fun w w' hm => Finset.sum_congr rfl fun i hi => h i hi w w' hm

lemma DepS.comp {f : (Tag S d T → ℝ) → ℝ} (hf : DepS κ f) (g : ℝ → ℝ) : DepS κ (fun w => g (f w)) :=
  fun w w' hm => by simp only [hf w w' hm]

lemma Dep.zero : Dep κ (fun _ : Tag S d T → ℝ => (0 : LF S d T)) := fun _ _ _ => rfl

lemma Dep.const (F : LF S d T) : Dep κ (fun _ : Tag S d T → ℝ => F) := fun _ _ _ => rfl

lemma Dep.add {F G : (Tag S d T → ℝ) → LF S d T} (hF : Dep κ F) (hG : Dep κ G) : Dep κ (fun w => F w + G w) :=
  fun w w' hm => by simp only [hF w w' hm, hG w w' hm]

lemma Dep.sub {F G : (Tag S d T → ℝ) → LF S d T} (hF : Dep κ F) (hG : Dep κ G) : Dep κ (fun w => F w - G w) :=
  fun w w' hm => by simp only [hF w w' hm, hG w w' hm]

lemma Dep.smul {c : (Tag S d T → ℝ) → ℝ} {F : (Tag S d T → ℝ) → LF S d T} (hc : DepS κ c) (hF : Dep κ F) :
    Dep κ (fun w => c w • F w) :=
  fun w w' hm => by simp only [hc w w' hm, hF w w' hm]

lemma Dep.sum {ι : Type*} (s : Finset ι) {F : ι → (Tag S d T → ℝ) → LF S d T} (h : ∀ i ∈ s, Dep κ (F i)) :
    Dep κ (fun w => ∑ i ∈ s, F i w) :=
  fun w w' hm => Finset.sum_congr rfl fun i hi => h i hi w w' hm

lemma Sup.zero : Sup κ (fun _ : Tag S d T → ℝ => (0 : LF S d T)) := fun _ _ _ => rfl

lemma Sup.bs (a : Tag S d T) (h : a.rk < κ) : Sup κ (fun _ : Tag S d T → ℝ => bs a) := by
  intro w b hb
  show Pi.single a 1 b = 0
  rw [Pi.single_apply, if_neg]
  rintro rfl
  exact absurd (lt_of_lt_of_le h hb) (lt_irrefl _)

lemma Sup.const (F : LF S d T) (h : ∀ a : Tag S d T, κ ≤ a.rk → F a = 0) : Sup κ (fun _ : Tag S d T → ℝ => F) :=
  fun _ a ha => h a ha

lemma Sup.add {F G : (Tag S d T → ℝ) → LF S d T} (hF : Sup κ F) (hG : Sup κ G) : Sup κ (fun w => F w + G w) :=
  fun w a ha => by simp [hF w a ha, hG w a ha]

lemma Sup.sub {F G : (Tag S d T → ℝ) → LF S d T} (hF : Sup κ F) (hG : Sup κ G) : Sup κ (fun w => F w - G w) :=
  fun w a ha => by simp [hF w a ha, hG w a ha]

lemma Sup.smul (c : (Tag S d T → ℝ) → ℝ) {F : (Tag S d T → ℝ) → LF S d T} (hF : Sup κ F) :
    Sup κ (fun w => c w • F w) :=
  fun w a ha => by simp [hF w a ha]

lemma Sup.sum {ι : Type*} (s : Finset ι) {F : ι → (Tag S d T → ℝ) → LF S d T} (h : ∀ i ∈ s, Sup κ (F i)) :
    Sup κ (fun w => ∑ i ∈ s, F i w) :=
  fun w a ha => by
    show (∑ i ∈ s, F i w) a = 0
    rw [Finset.sum_apply]
    exact Finset.sum_eq_zero fun i hi => h i hi w a ha

lemma Bd.zero : Bd κ κ' (fun _ : Tag S d T → ℝ => (0 : LF S d T)) := ⟨Sup.zero, Dep.zero⟩

lemma Bd.bs (a : Tag S d T) (h : a.rk < κ) : Bd κ κ' (fun _ : Tag S d T → ℝ => AttnNet.bs a) :=
  ⟨Sup.bs a h, Dep.const _⟩

lemma Bd.add {F G : (Tag S d T → ℝ) → LF S d T} (hF : Bd κ κ' F) (hG : Bd κ κ' G) :
    Bd κ κ' (fun w => F w + G w) := ⟨hF.1.add hG.1, hF.2.add hG.2⟩

lemma Bd.sub {F G : (Tag S d T → ℝ) → LF S d T} (hF : Bd κ κ' F) (hG : Bd κ κ' G) :
    Bd κ κ' (fun w => F w - G w) := ⟨hF.1.sub hG.1, hF.2.sub hG.2⟩

lemma Bd.smul {c : (Tag S d T → ℝ) → ℝ} {F : (Tag S d T → ℝ) → LF S d T} (hc : DepS κ' c) (hF : Bd κ κ' F) :
    Bd κ κ' (fun w => c w • F w) := ⟨hF.1.smul c, hF.2.smul hc⟩

lemma Bd.smulc (r : ℝ) {F : (Tag S d T → ℝ) → LF S d T} (hF : Bd κ κ' F) : Bd κ κ' (fun w => r • F w) :=
  Bd.smul (c := fun _ => r) (depS_const r) hF

lemma Bd.sum {ι : Type*} (s : Finset ι) {F : ι → (Tag S d T → ℝ) → LF S d T} (h : ∀ i ∈ s, Bd κ κ' (F i)) :
    Bd κ κ' (fun w => ∑ i ∈ s, F i w) :=
  ⟨Sup.sum s fun i hi => (h i hi).1, Dep.sum s fun i hi => (h i hi).2⟩

end Calc

end TensorEngine.Programs.AttnNet
