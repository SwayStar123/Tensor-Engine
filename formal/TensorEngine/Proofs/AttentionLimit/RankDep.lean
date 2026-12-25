/- Rank bounds of a linear-coefficient program's forms, for any tag type with a rank: `Sup rk κ F` (the coefficient
   vanishes on tags of rank ≥ κ), `Dep rk κ F` (F depends on the moments of tags of rank < κ only), `DepS` for scalars,
   their calculus, and `WellOrdered.of_bd`: a spec whose forms of tag a are bounded by rk a is well ordered. -/
import TensorEngine.Proofs.AttentionLimit.ExecGen

open Finset

noncomputable section

namespace TensorEngine.Programs.RankDep

variable {Tag : Type} (rk : Tag → ℕ)

/-- The two moment arrays agree on the tags of rank < κ. -/
def Agree (κ : ℕ) (w w' : Tag → ℝ) : Prop := ∀ b, rk b < κ → w b = w' b

def DepS (κ : ℕ) (f : (Tag → ℝ) → ℝ) : Prop := ∀ w w', Agree rk κ w w' → f w = f w'

def Dep (κ : ℕ) (F : (Tag → ℝ) → Tag → ℝ) : Prop := ∀ w w', Agree rk κ w w' → F w = F w'

def Sup (κ : ℕ) (F : (Tag → ℝ) → Tag → ℝ) : Prop := ∀ w a, κ ≤ rk a → F w a = 0

/-- Both bounds. -/
def Bd (κs κd : ℕ) (F : (Tag → ℝ) → Tag → ℝ) : Prop := Sup rk κs F ∧ Dep rk κd F

variable {rk} {κ κ' : ℕ}

lemma Agree.mono {w w' : Tag → ℝ} (h : Agree rk κ' w w') (hk : κ ≤ κ') : Agree rk κ w w' :=
  fun b hb => h b (lt_of_lt_of_le hb hk)

lemma DepS.mono {f : (Tag → ℝ) → ℝ} (h : DepS rk κ f) (hk : κ ≤ κ') : DepS rk κ' f :=
  fun w w' hm => h w w' (hm.mono hk)

lemma Dep.mono {F : (Tag → ℝ) → Tag → ℝ} (h : Dep rk κ F) (hk : κ ≤ κ') : Dep rk κ' F :=
  fun w w' hm => h w w' (hm.mono hk)

lemma Sup.mono {F : (Tag → ℝ) → Tag → ℝ} (h : Sup rk κ F) (hk : κ ≤ κ') : Sup rk κ' F :=
  fun w a ha => h w a (le_trans hk ha)

lemma Bd.mono {F : (Tag → ℝ) → Tag → ℝ} {κs κd κs' κd' : ℕ} (h : Bd rk κs κd F) (hs : κs ≤ κs') (hd : κd ≤ κd') :
    Bd rk κs' κd' F := ⟨h.1.mono hs, h.2.mono hd⟩

lemma Bd.congr {κs κd : ℕ} {F G : (Tag → ℝ) → Tag → ℝ} (h : ∀ w, F w = G w) (hF : Bd rk κs κd F) :
    Bd rk κs κd G := funext h ▸ hF

lemma depS_const (c : ℝ) : DepS rk κ fun _ => c := fun _ _ _ => rfl

lemma depS_proj (a : Tag) (h : rk a < κ) : DepS rk κ fun w => w a := fun _ _ hm => hm a h

lemma DepS.sub {f g : (Tag → ℝ) → ℝ} (hf : DepS rk κ f) (hg : DepS rk κ g) : DepS rk κ fun w => f w - g w :=
  fun w w' hm => by simp only [hf w w' hm, hg w w' hm]

lemma DepS.mul {f g : (Tag → ℝ) → ℝ} (hf : DepS rk κ f) (hg : DepS rk κ g) : DepS rk κ fun w => f w * g w :=
  fun w w' hm => by simp only [hf w w' hm, hg w w' hm]

lemma DepS.sum {ι : Type*} (s : Finset ι) {f : ι → (Tag → ℝ) → ℝ} (h : ∀ i ∈ s, DepS rk κ (f i)) :
    DepS rk κ fun w => ∑ i ∈ s, f i w :=
  fun w w' hm => Finset.sum_congr rfl fun i hi => h i hi w w' hm

lemma DepS.comp {f : (Tag → ℝ) → ℝ} (hf : DepS rk κ f) (g : ℝ → ℝ) : DepS rk κ fun w => g (f w) :=
  fun w w' hm => by simp only [hf w w' hm]

lemma Dep.const (F : Tag → ℝ) : Dep rk κ fun _ => F := fun _ _ _ => rfl

lemma Dep.sub {F G : (Tag → ℝ) → Tag → ℝ} (hF : Dep rk κ F) (hG : Dep rk κ G) : Dep rk κ fun w => F w - G w :=
  fun w w' hm => by simp only [hF w w' hm, hG w w' hm]

lemma Dep.smul {c : (Tag → ℝ) → ℝ} {F : (Tag → ℝ) → Tag → ℝ} (hc : DepS rk κ c) (hF : Dep rk κ F) :
    Dep rk κ fun w => c w • F w :=
  fun w w' hm => by simp only [hc w w' hm, hF w w' hm]

lemma Dep.sum {ι : Type*} (s : Finset ι) {F : ι → (Tag → ℝ) → Tag → ℝ} (h : ∀ i ∈ s, Dep rk κ (F i)) :
    Dep rk κ fun w => ∑ i ∈ s, F i w :=
  fun w w' hm => Finset.sum_congr rfl fun i hi => h i hi w w' hm

lemma Dep.apply {F : (Tag → ℝ) → Tag → ℝ} {κd : ℕ} (hD : Dep rk κd F) (h : κd ≤ κ) {w w' : Tag → ℝ}
    (hw : Agree rk κ w w') (c : Tag) : F w c = F w' c :=
  congrFun (hD w w' (hw.mono h)) c

lemma Sup.const (F : Tag → ℝ) (h : ∀ a, κ ≤ rk a → F a = 0) : Sup rk κ fun _ => F := fun _ a ha => h a ha

lemma Sup.bs [DecidableEq Tag] (a : Tag) (h : rk a < κ) : Sup rk κ fun _ => AttnNet.bs a :=
  Sup.const _ fun _ hb => Pi.single_eq_of_ne (fun e => absurd (e ▸ h) (not_lt.2 hb)) 1

lemma Sup.sub {F G : (Tag → ℝ) → Tag → ℝ} (hF : Sup rk κ F) (hG : Sup rk κ G) : Sup rk κ fun w => F w - G w :=
  fun w a ha => by simp [hF w a ha, hG w a ha]

lemma Sup.smul (c : (Tag → ℝ) → ℝ) {F : (Tag → ℝ) → Tag → ℝ} (hF : Sup rk κ F) : Sup rk κ fun w => c w • F w :=
  fun w a ha => by simp [hF w a ha]

lemma Sup.sum {ι : Type*} (s : Finset ι) {F : ι → (Tag → ℝ) → Tag → ℝ} (h : ∀ i ∈ s, Sup rk κ (F i)) :
    Sup rk κ fun w => ∑ i ∈ s, F i w :=
  fun w a ha => by
    show (∑ i ∈ s, F i w) a = 0
    rw [Finset.sum_apply]
    exact Finset.sum_eq_zero fun i hi => h i hi w a ha

lemma Bd.zero : Bd rk κ κ' fun _ => 0 := ⟨Sup.const 0 fun _ _ => rfl, Dep.const 0⟩

lemma Bd.bs [DecidableEq Tag] (a : Tag) (h : rk a < κ) : Bd rk κ κ' fun _ => AttnNet.bs a := ⟨Sup.bs a h, Dep.const _⟩

lemma Bd.sub {F G : (Tag → ℝ) → Tag → ℝ} (hF : Bd rk κ κ' F) (hG : Bd rk κ κ' G) : Bd rk κ κ' fun w => F w - G w :=
  ⟨hF.1.sub hG.1, hF.2.sub hG.2⟩

lemma Bd.smul {c : (Tag → ℝ) → ℝ} {F : (Tag → ℝ) → Tag → ℝ} (hc : DepS rk κ' c) (hF : Bd rk κ κ' F) :
    Bd rk κ κ' fun w => c w • F w := ⟨hF.1.smul c, hF.2.smul hc⟩

lemma Bd.smulc (r : ℝ) {F : (Tag → ℝ) → Tag → ℝ} (hF : Bd rk κ κ' F) : Bd rk κ κ' fun w => r • F w :=
  Bd.smul (c := fun _ => r) (depS_const r) hF

lemma Bd.ite (P : Prop) [Decidable P] {F : (Tag → ℝ) → Tag → ℝ} (h : P → Bd rk κ κ' F) :
    Bd rk κ κ' fun w => if P then F w else 0 := by
  by_cases hP : P
  · simpa only [hP, ↓reduceIte] using h hP
  · simpa only [hP, ↓reduceIte] using Bd.zero

lemma Bd.sum {ι : Type*} (s : Finset ι) {F : ι → (Tag → ℝ) → Tag → ℝ} (h : ∀ i ∈ s, Bd rk κ κ' (F i)) :
    Bd rk κ κ' fun w => ∑ i ∈ s, F i w :=
  ⟨Sup.sum s fun i hi => (h i hi).1, Dep.sum s fun i hi => (h i hi).2⟩

end TensorEngine.Programs.RankDep

namespace TensorEngine.Programs.AttnNet

open RankDep

/-- A spec whose forms of tag a are bounded by rk a (support and dependence) and whose constants read lower ranks
    only is well ordered. -/
theorem WellOrdered.of_bd {Tag : Type} [Fintype Tag] {N : Numbering Tag} {W : ℕ} {sp : Spec Tag W}
    (hc : ∀ a, DepS N.rk (N.rk a) (sp.cst a)) (hi : ∀ a, Bd N.rk (N.rk a) (N.rk a) (sp.inp a))
    (ha : ∀ a, Bd N.rk (N.rk a) (N.rk a) (sp.pa a)) (hb : ∀ a, Bd N.rk (N.rk a) (N.rk a) (sp.pb a)) :
    WellOrdered N sp :=
  ⟨fun a _ _ h => hc a _ _ h, fun a _ _ h c => (hi a).2.apply le_rfl h c, fun a _ c h => (hi a).1 _ c h,
    fun a _ _ h c => (ha a).2.apply le_rfl h c, fun a _ c h => (ha a).1 _ c h,
    fun a _ _ h c => (hb a).2.apply le_rfl h c, fun a _ c h => (hb a).1 _ c h⟩

end TensorEngine.Programs.AttnNet
