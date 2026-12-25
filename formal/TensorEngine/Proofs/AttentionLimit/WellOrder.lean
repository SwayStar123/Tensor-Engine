/- Well-orderedness of a linear-coefficient program from its reads (any tag type, any rank `rk`).

   For a function F of the moment array (by tag) with values in forms: `Sup rk κ F` (the coefficient vanishes on tags of
   rank ≥ κ: the G-vars read have rank < κ) and `Dep rk κ F` (F depends on the moments of tags of rank < κ only);
   `DepS` for scalars, `Bd` for both. `wellOrdered_of_bd`: a spec whose forms at tag a are bounded by `rk a` is
   `WellOrdered` (symbolic depth: the bounds come from the calculus, the rank comparisons from `Bd.mono` and `omega`).
   `wellOrdered_of_reads`: the same from read lists (`Spec.ReadsIn`) whose entries have smaller rank, a decidable
   condition (`decide` on a compiled list). `wellOrdered_ofRank`: both for `Numbering.ofRank rk`. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AttentionLimit.Classes
import TensorEngine.Proofs.AttentionLimit.ExecGen

open Finset

noncomputable section

namespace TensorEngine.Programs.AttnNet

variable {Tag : Type} (rk : Tag → ℕ)

/-- The two moment arrays agree on the tags of rank < κ. -/
def Agree (κ : ℕ) (w w' : Tag → ℝ) : Prop := ∀ b : Tag, rk b < κ → w b = w' b

def DepS (κ : ℕ) (f : (Tag → ℝ) → ℝ) : Prop := ∀ w w', Agree rk κ w w' → f w = f w'

def Dep (κ : ℕ) (F : (Tag → ℝ) → Tag → ℝ) : Prop := ∀ w w', Agree rk κ w w' → F w = F w'

def Sup (κ : ℕ) (F : (Tag → ℝ) → Tag → ℝ) : Prop := ∀ w (a : Tag), κ ≤ rk a → F w a = 0

/-- Both bounds. -/
def Bd (κs κd : ℕ) (F : (Tag → ℝ) → Tag → ℝ) : Prop := Sup rk κs F ∧ Dep rk κd F

section Calc

variable {rk} {κ κ' : ℕ}

lemma Agree.mono {w w' : Tag → ℝ} (h : Agree rk κ' w w') (hk : κ ≤ κ') : Agree rk κ w w' :=
  fun b hb => h b (lt_of_lt_of_le hb hk)

lemma DepS.mono {f : (Tag → ℝ) → ℝ} (h : DepS rk κ f) (hk : κ ≤ κ') : DepS rk κ' f :=
  fun w w' hm => h w w' (hm.mono hk)

lemma Dep.mono {F : (Tag → ℝ) → Tag → ℝ} (h : Dep rk κ F) (hk : κ ≤ κ') : Dep rk κ' F :=
  fun w w' hm => h w w' (hm.mono hk)

lemma Sup.mono {F : (Tag → ℝ) → Tag → ℝ} (h : Sup rk κ F) (hk : κ ≤ κ') : Sup rk κ' F :=
  fun w a ha => h w a (le_trans hk ha)

/-- Weakening of both bounds: the rank comparisons of a symbolic-depth program are its two `omega` side goals. -/
lemma Bd.mono {F : (Tag → ℝ) → Tag → ℝ} {κs κd κs' κd' : ℕ} (h : Bd rk κs κd F) (hs : κs ≤ κs') (hd : κd ≤ κd') :
    Bd rk κs' κd' F := ⟨h.1.mono hs, h.2.mono hd⟩

lemma depS_const (c : ℝ) : DepS rk κ (fun _ : Tag → ℝ => c) := fun _ _ _ => rfl

lemma depS_proj (a : Tag) (h : rk a < κ) : DepS rk κ (fun w => w a) := fun _ _ hm => hm a h

lemma DepS.add {f g : (Tag → ℝ) → ℝ} (hf : DepS rk κ f) (hg : DepS rk κ g) : DepS rk κ (fun w => f w + g w) :=
  fun w w' hm => by simp only [hf w w' hm, hg w w' hm]

lemma DepS.sub {f g : (Tag → ℝ) → ℝ} (hf : DepS rk κ f) (hg : DepS rk κ g) : DepS rk κ (fun w => f w - g w) :=
  fun w w' hm => by simp only [hf w w' hm, hg w w' hm]

lemma DepS.mul {f g : (Tag → ℝ) → ℝ} (hf : DepS rk κ f) (hg : DepS rk κ g) : DepS rk κ (fun w => f w * g w) :=
  fun w w' hm => by simp only [hf w w' hm, hg w w' hm]

lemma DepS.sum {ι : Type*} (s : Finset ι) {f : ι → (Tag → ℝ) → ℝ} (h : ∀ i ∈ s, DepS rk κ (f i)) :
    DepS rk κ (fun w => ∑ i ∈ s, f i w) :=
  fun w w' hm => Finset.sum_congr rfl fun i hi => h i hi w w' hm

lemma DepS.comp {f : (Tag → ℝ) → ℝ} (hf : DepS rk κ f) (g : ℝ → ℝ) : DepS rk κ (fun w => g (f w)) :=
  fun w w' hm => by simp only [hf w w' hm]

lemma Dep.zero : Dep rk κ (fun _ : Tag → ℝ => (0 : Tag → ℝ)) := fun _ _ _ => rfl

lemma Dep.const (F : Tag → ℝ) : Dep rk κ (fun _ : Tag → ℝ => F) := fun _ _ _ => rfl

lemma Dep.add {F G : (Tag → ℝ) → Tag → ℝ} (hF : Dep rk κ F) (hG : Dep rk κ G) : Dep rk κ (fun w => F w + G w) :=
  fun w w' hm => by simp only [hF w w' hm, hG w w' hm]

lemma Dep.sub {F G : (Tag → ℝ) → Tag → ℝ} (hF : Dep rk κ F) (hG : Dep rk κ G) : Dep rk κ (fun w => F w - G w) :=
  fun w w' hm => by simp only [hF w w' hm, hG w w' hm]

lemma Dep.smul {c : (Tag → ℝ) → ℝ} {F : (Tag → ℝ) → Tag → ℝ} (hc : DepS rk κ c) (hF : Dep rk κ F) :
    Dep rk κ (fun w => c w • F w) :=
  fun w w' hm => by simp only [hc w w' hm, hF w w' hm]

lemma Dep.sum {ι : Type*} (s : Finset ι) {F : ι → (Tag → ℝ) → Tag → ℝ} (h : ∀ i ∈ s, Dep rk κ (F i)) :
    Dep rk κ (fun w => ∑ i ∈ s, F i w) :=
  fun w w' hm => Finset.sum_congr rfl fun i hi => h i hi w w' hm

lemma Sup.zero : Sup rk κ (fun _ : Tag → ℝ => (0 : Tag → ℝ)) := fun _ _ _ => rfl

lemma Sup.bs [DecidableEq Tag] (a : Tag) (h : rk a < κ) : Sup rk κ (fun _ : Tag → ℝ => bs a) := by
  intro w b hb
  show Pi.single a 1 b = 0
  rw [Pi.single_apply, if_neg]
  rintro rfl
  exact absurd (lt_of_lt_of_le h hb) (lt_irrefl _)

lemma Sup.add {F G : (Tag → ℝ) → Tag → ℝ} (hF : Sup rk κ F) (hG : Sup rk κ G) : Sup rk κ (fun w => F w + G w) :=
  fun w a ha => by simp [hF w a ha, hG w a ha]

lemma Sup.sub {F G : (Tag → ℝ) → Tag → ℝ} (hF : Sup rk κ F) (hG : Sup rk κ G) : Sup rk κ (fun w => F w - G w) :=
  fun w a ha => by simp [hF w a ha, hG w a ha]

lemma Sup.smul (c : (Tag → ℝ) → ℝ) {F : (Tag → ℝ) → Tag → ℝ} (hF : Sup rk κ F) : Sup rk κ (fun w => c w • F w) :=
  fun w a ha => by simp [hF w a ha]

lemma Sup.sum {ι : Type*} (s : Finset ι) {F : ι → (Tag → ℝ) → Tag → ℝ} (h : ∀ i ∈ s, Sup rk κ (F i)) :
    Sup rk κ (fun w => ∑ i ∈ s, F i w) :=
  fun w a ha => by
    show (∑ i ∈ s, F i w) a = 0
    rw [Finset.sum_apply]
    exact Finset.sum_eq_zero fun i hi => h i hi w a ha

lemma Bd.zero : Bd rk κ κ' (fun _ : Tag → ℝ => (0 : Tag → ℝ)) := ⟨Sup.zero, Dep.zero⟩

lemma Bd.const (F : Tag → ℝ) (h : ∀ a, κ ≤ rk a → F a = 0) : Bd rk κ κ' (fun _ : Tag → ℝ => F) :=
  ⟨fun _ a ha => h a ha, Dep.const F⟩

lemma Bd.bs [DecidableEq Tag] (a : Tag) (h : rk a < κ) : Bd rk κ κ' (fun _ : Tag → ℝ => AttnNet.bs a) :=
  ⟨Sup.bs a h, Dep.const _⟩

lemma Bd.add {F G : (Tag → ℝ) → Tag → ℝ} (hF : Bd rk κ κ' F) (hG : Bd rk κ κ' G) : Bd rk κ κ' (fun w => F w + G w) :=
  ⟨hF.1.add hG.1, hF.2.add hG.2⟩

lemma Bd.sub {F G : (Tag → ℝ) → Tag → ℝ} (hF : Bd rk κ κ' F) (hG : Bd rk κ κ' G) : Bd rk κ κ' (fun w => F w - G w) :=
  ⟨hF.1.sub hG.1, hF.2.sub hG.2⟩

lemma Bd.smul {c : (Tag → ℝ) → ℝ} {F : (Tag → ℝ) → Tag → ℝ} (hc : DepS rk κ' c) (hF : Bd rk κ κ' F) :
    Bd rk κ κ' (fun w => c w • F w) := ⟨hF.1.smul c, hF.2.smul hc⟩

lemma Bd.smulc (r : ℝ) {F : (Tag → ℝ) → Tag → ℝ} (hF : Bd rk κ κ' F) : Bd rk κ κ' (fun w => r • F w) :=
  Bd.smul (c := fun _ => r) (depS_const r) hF

lemma Bd.sum {ι : Type*} (s : Finset ι) {F : ι → (Tag → ℝ) → Tag → ℝ} (h : ∀ i ∈ s, Bd rk κ κ' (F i)) :
    Bd rk κ κ' (fun w => ∑ i ∈ s, F i w) :=
  ⟨Sup.sum s fun i hi => (h i hi).1, Dep.sum s fun i hi => (h i hi).2⟩

/-- A form present under a condition that does not depend on the moments. -/
lemma Bd.ite (c : Prop) [Decidable c] {F : (Tag → ℝ) → Tag → ℝ} (h : c → Bd rk κ κ' F) :
    Bd rk κ κ' (fun w => if c then F w else 0) := by
  by_cases hc : c
  · simpa only [if_pos hc] using h hc
  · simpa only [if_neg hc] using Bd.zero

lemma Bd.congr {κs κd : ℕ} {F G : (Tag → ℝ) → Tag → ℝ} (h : ∀ w, F w = G w) (hF : Bd rk κs κd F) : Bd rk κs κd G := by
  have : F = G := funext h
  rwa [← this]

end Calc

/-! ### Well-orderedness -/

variable [Fintype Tag] {W : ℕ} {sp : Spec Tag W}

/-- Every form of tag a reads G-vars and moments of rank < rk a only. -/
theorem wellOrdered_of_bd (N : Numbering Tag) (hc : ∀ a, DepS N.rk (N.rk a) (sp.cst a))
    (hi : ∀ a, Bd N.rk (N.rk a) (N.rk a) (sp.inp a)) (ha : ∀ a, Bd N.rk (N.rk a) (N.rk a) (sp.pa a))
    (hb : ∀ a, Bd N.rk (N.rk a) (N.rk a) (sp.pb a)) : WellOrdered N sp where
  cst := fun a w w' h => hc a w w' h
  inp_dep := fun a w w' h c => congrFun ((hi a).2 w w' h) c
  inp_supp := fun a w c h => (hi a).1 w c h
  pa_dep := fun a w w' h c => congrFun ((ha a).2 w w' h) c
  pa_supp := fun a w c h => (ha a).1 w c h
  pb_dep := fun a w w' h c => congrFun ((hb a).2 w w' h) c
  pb_supp := fun a w c h => (hb a).1 w c h

/-- Read lists of a spec: the forms of tag a vanish on the G-vars outside `G a`, and its constant and forms depend on
    the moments of `M a` only. -/
structure Spec.ReadsIn (sp : Spec Tag W) (G M : Tag → List Tag) : Prop where
  inp_supp : ∀ a w c, c ∉ G a → sp.inp a w c = 0
  pa_supp : ∀ a w c, c ∉ G a → sp.pa a w c = 0
  pb_supp : ∀ a w c, c ∉ G a → sp.pb a w c = 0
  cst_dep : ∀ a w w', (∀ b ∈ M a, w b = w' b) → sp.cst a w = sp.cst a w'
  inp_dep : ∀ a w w', (∀ b ∈ M a, w b = w' b) → sp.inp a w = sp.inp a w'
  pa_dep : ∀ a w w', (∀ b ∈ M a, w b = w' b) → sp.pa a w = sp.pa a w'
  pb_dep : ∀ a w w', (∀ b ∈ M a, w b = w' b) → sp.pb a w = sp.pb a w'

/-- Every read has smaller rank: the condition is decidable, by `decide` for a compiled list. -/
theorem wellOrdered_of_reads (N : Numbering Tag) {G M : Tag → List Tag} (h : sp.ReadsIn G M)
    (hG : ∀ a, ∀ b ∈ G a, N.rk b < N.rk a) (hM : ∀ a, ∀ b ∈ M a, N.rk b < N.rk a) : WellOrdered N sp := by
  have hs : ∀ a c, N.rk a ≤ N.rk c → c ∉ G a := fun a c hc hm => absurd (hG a c hm) (not_lt.2 hc)
  have hd : ∀ a (w w' : Tag → ℝ), Agree N.rk (N.rk a) w w' → ∀ b ∈ M a, w b = w' b :=
    fun a w w' hw b hb => hw b (hM a b hb)
  exact wellOrdered_of_bd N (fun a w w' hw => h.cst_dep a w w' (hd a w w' hw))
    (fun a => ⟨fun w c hc => h.inp_supp a w c (hs a c hc), fun w w' hw => h.inp_dep a w w' (hd a w w' hw)⟩)
    (fun a => ⟨fun w c hc => h.pa_supp a w c (hs a c hc), fun w w' hw => h.pa_dep a w w' (hd a w w' hw)⟩)
    (fun a => ⟨fun w c hc => h.pb_supp a w c (hs a c hc), fun w w' hw => h.pb_dep a w w' (hd a w w' hw)⟩)

/-- `wellOrdered_of_reads` for the numbering by rank. -/
theorem wellOrdered_ofRank (rk : Tag → ℕ) {G M : Tag → List Tag} (h : sp.ReadsIn G M)
    (hG : ∀ a, ∀ b ∈ G a, rk b < rk a) (hM : ∀ a, ∀ b ∈ M a, rk b < rk a) :
    WellOrdered (Numbering.ofRank rk) sp := wellOrdered_of_reads _ h hG hM

/-- `wellOrdered_of_bd` for the numbering by rank. -/
theorem wellOrdered_ofRank_of_bd (rk : Tag → ℕ) (hc : ∀ a, DepS rk (rk a) (sp.cst a))
    (hi : ∀ a, Bd rk (rk a) (rk a) (sp.inp a)) (ha : ∀ a, Bd rk (rk a) (rk a) (sp.pa a))
    (hb : ∀ a, Bd rk (rk a) (rk a) (sp.pb a)) : WellOrdered (Numbering.ofRank rk) sp :=
  wellOrdered_of_bd _ hc hi ha hb

/-- A compiled two-instruction program (tag 1 reads the G-var and the moment of tag 0): the rank check is `decide`. -/
example : WellOrdered (Numbering.ofRank fun a : Fin 2 => a.val)
    (⟨fun _ => none, fun a w => if a = 1 then w 0 else 0, fun a w c => if a = 1 ∧ c = 0 then w 0 else 0,
      fun _ _ => 0, fun _ _ => 0⟩ : Spec (Fin 2) 0) := by
  refine wellOrdered_ofRank (G := fun a => if a = 1 then [0] else []) (M := fun a => if a = 1 then [0] else []) _
    ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ (by decide) (by decide)
  all_goals intro a
  all_goals fin_cases a
  all_goals simp +contextual

end TensorEngine.Programs.AttnNet
