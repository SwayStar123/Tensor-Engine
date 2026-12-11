/- Reverse-mode correctness of the generated AdamNet network `FNet.net` (G3 of the limit calculus).

   At every width n the generated gradients `gmgrad`, `gvgrad` are the gradients of the loss `FNet.lossW`: the
   directional derivative of the loss along a line W + s dW, w + s dw is Σ gradient · direction. Proof: forward
   tangents of every forward row and moment (rank induction), the expression-level chain rule with cotangents
   (`FE.chain`: ∂e · ē is the sum of the pushes `vjpRow`, `vjpVec`, `vjpMom`), and the telescoping of the pushes. -/
import TensorEngine.Proofs.AdamNet.Fwd

open Finset

set_option linter.unusedSectionVars false
set_option linter.unusedVariables false

noncomputable section

namespace TensorEngine.Programs.AdamNet

open GenX

variable {Tag Mat Vec G : Type}

/-! ### Reads, well-formedness, differentiability of a forward network -/

namespace FE

/-- Every row and moment read is of a tag in P. -/
def Reads (P : Tag → Prop) : FE Tag Vec → Prop
  | row a => P a
  | vpar _ => True
  | cst _ => True
  | sum es => ∀ i, (es i).Reads P
  | scl _ _ ms e => (∀ j, P (ms j)) ∧ e.Reads P
  | lip _ _ e => e.Reads P
  | vmul _ e => e.Reads P

/-- The derivatives of the maps are those given: g' for g, the partials dσ for σ. -/
def Diff : FE Tag Vec → Prop
  | row _ => True
  | vpar _ => True
  | cst _ => True
  | sum es => ∀ i, (es i).Diff
  | scl σ dσ _ e => (∀ u, HasFDerivAt σ (∑ j, dσ j u • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ => ℝ) j) u) ∧ e.Diff
  | lip g g' e => (∀ x, HasDerivAt g (g' x) x) ∧ e.Diff
  | vmul _ e => e.Diff

lemma reads_all {P : Tag → Prop} (h : ∀ b, P b) : ∀ e : FE Tag Vec, e.Reads P
  | row a => h a
  | vpar _ => trivial
  | cst _ => trivial
  | sum es => fun i => reads_all h (es i)
  | scl _ _ ms e => ⟨fun j => h _, reads_all h e⟩
  | lip _ _ e => reads_all h e
  | vmul _ e => reads_all h e

lemma toRE_reads {f : Tag → G} {Q : G → Prop} : ∀ e : FE Tag Vec, e.Reads (fun b => Q (f b)) → (e.toRE f).Reads Q
  | row a, h => h
  | vpar _, _ => trivial
  | cst _, _ => trivial
  | sum es, h => fun i => toRE_reads (es i) (h i)
  | scl _ _ ms e, h => ⟨h.1, toRE_reads e h.2⟩
  | lip _ _ e, h => toRE_reads e h
  | vmul _ e, h => toRE_reads e h

lemma toRE_reads_all {f : Tag → G} {Q : G → Prop} (hf : ∀ b, Q (f b)) (e : FE Tag Vec) : (e.toRE f).Reads Q :=
  toRE_reads e (reads_all hf e)

end FE

lemma RE.map_reads {f : Tag → G} {Q : G → Prop} : ∀ e : RE Tag Vec, e.Reads (fun b => Q (f b)) → (e.map f).Reads Q
  | .row a, h => h
  | .vpar _, _ => trivial
  | .cst _, _ => trivial
  | .sum es, h => fun i => RE.map_reads (es i) (h i)
  | .scl _ ms e, h => ⟨h.1, RE.map_reads e h.2⟩
  | .lip _ e, h => RE.map_reads e h
  | .bmul _ e e', h => ⟨RE.map_reads e h.1, RE.map_reads e' h.2⟩
  | .vmul _ e, h => RE.map_reads e h

namespace FIns

/-- Every row and moment read is of a tag in P. -/
def Reads (P : Tag → Prop) : FIns Tag Mat Vec → Prop
  | fwd _ e => e.Reads P
  | row e => e.Reads P
  | mom e e' => e.Reads P ∧ e'.Reads P

/-- Every map of the instruction is differentiable with the given derivative. -/
def Diff : FIns Tag Mat Vec → Prop
  | fwd _ e => e.Diff
  | row e => e.Diff
  | mom e e' => e.Diff ∧ e'.Diff

end FIns

section FNetDefs

variable [Fintype Tag] (F : FNet Tag Mat Vec)

/-- Every instruction reads rows and moments of strictly smaller rank only. -/
def FNet.WF : Prop := ∀ a, (F.ins a).Reads fun b => F.N.rk b < F.N.rk a

/-- Every map is differentiable with the declared derivatives, also the loss ℓ. -/
def FNet.Diff : Prop :=
  (∀ a, (F.ins a).Diff) ∧ ∀ u, HasFDerivAt F.ℓ (∑ i, F.dℓ i u • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ => ℝ) i) u

end FNetDefs

/-! ### Reads of the pushed cotangents -/

section VjpReads

variable [DecidableEq Tag] [DecidableEq Vec] {f : Tag → G} {Q : G → Prop}

lemma FE.vjpRow_reads (hf : ∀ b, Q (f b)) {P : Tag → Prop} (a : Tag) :
    ∀ (e : FE Tag Vec) (ē : RE G Vec), e.Reads P → (P a → ē.Reads Q) → (e.vjpRow f a ē).Reads Q
  | .row b, ē, h, hē => by
      by_cases hb : b = a
      · simp only [vjpRow, hb, ite_true]
        exact hē (hb ▸ h)
      · simp only [vjpRow, hb, ite_false, RE.Reads]
  | .vpar _, _, _, _ => trivial
  | .cst _, _, _, _ => trivial
  | .sum es, ē, h, hē => fun i => vjpRow_reads hf a (es i) ē (h i) hē
  | .scl σ _ ms e, ē, h, hē => vjpRow_reads hf a e _ h.2 fun hP => ⟨fun j => hf _, hē hP⟩
  | .lip _ g' e, ē, h, hē => vjpRow_reads hf a e _ h fun hP => ⟨toRE_reads_all hf e, hē hP⟩
  | .vmul v e, ē, h, hē => vjpRow_reads hf a e _ h hē

/-- The moments a push reads are those the expression reads. -/
lemma FE.vjpMom_b {P : Tag → Prop} :
    ∀ (e : FE Tag Vec) (ē : RE G Vec), e.Reads P → ∀ t ∈ e.vjpMom f ē, P t.b
  | .row _, _, _, t, ht => by simp [vjpMom] at ht
  | .vpar _, _, _, t, ht => by simp [vjpMom] at ht
  | .cst _, _, _, t, ht => by simp [vjpMom] at ht
  | .sum es, ē, h, t, ht => by
      simp only [vjpMom, List.mem_flatten, List.mem_ofFn] at ht
      obtain ⟨_, ⟨i, rfl⟩, ht⟩ := ht
      exact vjpMom_b (es i) ē (h i) t ht
  | .scl σ dσ ms e, ē, h, t, ht => by
      simp only [vjpMom, List.mem_append, List.mem_ofFn] at ht
      rcases ht with ⟨j, rfl⟩ | ht
      · exact h.1 j
      · exact vjpMom_b e _ h.2 t ht
  | .lip _ g' e, ē, h, t, ht => vjpMom_b e _ h t ht
  | .vmul v e, ē, h, t, ht => vjpMom_b e _ h t ht

/-- The factors of a pushed moment term read the forward rows and the cotangent. -/
lemma FE.vjpMom_reads (hf : ∀ b, Q (f b)) :
    ∀ (e : FE Tag Vec) (ē : RE G Vec), ē.Reads Q → ∀ t ∈ e.vjpMom f ē, t.l.Reads Q ∧ t.r.Reads Q
  | .row _, _, _, t, ht => by simp [vjpMom] at ht
  | .vpar _, _, _, t, ht => by simp [vjpMom] at ht
  | .cst _, _, _, t, ht => by simp [vjpMom] at ht
  | .sum es, ē, h, t, ht => by
      simp only [vjpMom, List.mem_flatten, List.mem_ofFn] at ht
      obtain ⟨_, ⟨i, rfl⟩, ht⟩ := ht
      exact vjpMom_reads hf (es i) ē h t ht
  | .scl σ dσ ms e, ē, h, t, ht => by
      simp only [vjpMom, List.mem_append, List.mem_ofFn] at ht
      rcases ht with ⟨j, rfl⟩ | ht
      · exact ⟨toRE_reads_all hf e, h⟩
      · exact vjpMom_reads hf e (.scl σ (f ∘ ms) ē) ⟨fun j => hf _, h⟩ t ht
  | .lip _ g' e, ē, h, t, ht => vjpMom_reads hf e (.bmul g' (e.toRE f) ē) ⟨toRE_reads_all hf e, h⟩ t ht
  | .vmul v e, ē, h, t, ht => vjpMom_reads hf e (.vmul v ē) h t ht

end VjpReads

/-! ### The generated network is well-formed -/

namespace FNet

variable [Fintype Tag] [DecidableEq Tag] [DecidableEq Vec] [DecidableEq Mat] (F : FNet Tag Mat Vec)

lemma rk_lt_R (a : Tag) : F.N.rk a < F.R := Nat.lt_succ_of_le (le_sup (f := F.N.rk) (mem_univ a))

variable {F}

lemma ins_fw_fwd {a : Tag} {k : Mat} {e : FE Tag Vec} (h : F.ins a = .fwd k e) :
    F.net.ins (.inl (.fw a)) = .fwd k (e.toRE F.fw) := by
  simp only [net, gins, h]

lemma ins_fw_row {a : Tag} {e : FE Tag Vec} (h : F.ins a = .row e) :
    F.net.ins (.inl (.fw a)) = .row (e.toRE F.fw) := by
  simp only [net, gins, h]

lemma ins_fw_mom {a : Tag} {e e' : FE Tag Vec} (h : F.ins a = .mom e e') :
    F.net.ins (.inl (.fw a)) = .mom (e.toRE F.fw) (e'.toRE F.fw) := by
  simp only [net, gins, h]

lemma ins_ad_fwd {a : Tag} {k : Mat} {e : FE Tag Vec} (h : F.ins a = .fwd k e) :
    F.net.ins (.inl (.ad a)) = .row (F.adRow a) := by
  simp only [net, gins, h]

lemma ins_ad_row {a : Tag} {e : FE Tag Vec} (h : F.ins a = .row e) :
    F.net.ins (.inl (.ad a)) = .row (F.adRow a) := by
  simp only [net, gins, h]

lemma ins_ad_mom {a : Tag} {e e' : FE Tag Vec} (h : F.ins a = .mom e e') :
    F.net.ins (.inl (.ad a)) = .mom (.cst 1) (F.adMom a) := by
  simp only [net, gins, h]

lemma ins_tu_fwd {a : Tag} {k : Mat} {e : FE Tag Vec} (h : F.ins a = .fwd k e) :
    F.net.ins (.inl (.tu a)) = .bwd k (.row (.inl (.ad a))) := by
  simp only [net, gins, h]

lemma cots_fwd {c : Tag} {k : Mat} {e : FE Tag Vec} (h : F.ins c = .fwd k e) : F.cots c = [(e, .row (.tu c))] := by
  simp only [cots, h]

lemma cots_row {c : Tag} {e : FE Tag Vec} (h : F.ins c = .row e) : F.cots c = [(e, .row (.ad c))] := by
  simp only [cots, h]

lemma cots_mom {c : Tag} {e e' : FE Tag Vec} (h : F.ins c = .mom e e') :
    F.cots c = [(e, .scl (fun u : Fin 1 → ℝ => u 0) (fun _ => .ad c) (e'.toRE .fw)),
      (e', .scl (fun u : Fin 1 → ℝ => u 0) (fun _ => .ad c) (e.toRE .fw))] := by
  simp only [cots, h]

/-- The expression of a push of c reads the forward rows and backward tags of rank below B. -/
lemma cots_reads (c : Tag) {B : ℕ} (hB : F.R + 3 * (F.R - F.N.rk c) + 1 < B) :
    ∀ p ∈ F.cots c, p.2.Reads fun g : BTag Tag => F.grk (.inl g) < B := by
  have hc := F.rk_lt_R c
  have hf : ∀ b, F.grk (.inl (.fw b)) < B := fun b => by
    have := F.rk_lt_R b
    simp only [grk]
    omega
  intro p hp
  rcases h : F.ins c with ⟨k, e⟩ | e | ⟨e, e'⟩
  · rw [cots_fwd h] at hp
    rw [List.mem_singleton.1 hp]
    exact hB
  · rw [cots_row h] at hp
    rw [List.mem_singleton.1 hp]
    show F.R + 3 * (F.R - F.N.rk c) < B
    omega
  · rw [cots_mom h] at hp
    have hs : ∀ e : FE Tag Vec, (RE.scl (fun u : Fin 1 → ℝ => u 0) (fun _ => BTag.ad c) (e.toRE BTag.fw)).Reads
        fun g : BTag Tag => F.grk (.inl g) < B := fun e =>
      ⟨fun _ => by
        show F.R + 3 * (F.R - F.N.rk c) < B
        omega, FE.toRE_reads_all hf e⟩
    rcases List.mem_pair.1 hp with rfl | rfl
    · exact hs e'
    · exact hs e

/-- The moment terms of c: the moment read is below c; the factors read forward and backward tags below B. -/
lemma momTerms_mem {c : Tag} {t : MomTerm (BTag Tag) Tag Vec} (ht : t ∈ F.momTerms c) :
    ∃ p ∈ F.cots c, t ∈ p.1.vjpMom BTag.fw p.2 := by
  simp only [momTerms, List.mem_flatten, List.mem_map] at ht
  obtain ⟨_, ⟨p, hp, rfl⟩, ht⟩ := ht
  exact ⟨p, hp, ht⟩

lemma cots_fe_reads (hwf : F.WF) (c : Tag) : ∀ p ∈ F.cots c, p.1.Reads fun b => F.N.rk b < F.N.rk c := by
  intro p hp
  have hw := hwf c
  rcases h : F.ins c with ⟨k, e⟩ | e | ⟨e, e'⟩
  · rw [cots_fwd h] at hp
    rw [List.mem_singleton.1 hp]
    rw [h] at hw
    exact hw
  · rw [cots_row h] at hp
    rw [List.mem_singleton.1 hp]
    rw [h] at hw
    exact hw
  · rw [cots_mom h] at hp
    rw [h] at hw
    rcases List.mem_pair.1 hp with rfl | rfl
    · exact hw.1
    · exact hw.2

lemma term_mem (c : Tag) (j : Fin (F.nmt c)) : ∃ t ∈ F.momTerms c, F.term c j = t.map Sum.inl :=
  ⟨_, List.get_mem _ _, rfl⟩

lemma term_b_lt (hwf : F.WF) (c : Tag) (j : Fin (F.nmt c)) : F.N.rk (F.term c j).b < F.N.rk c := by
  obtain ⟨t, ht, h⟩ := F.term_mem c j
  obtain ⟨p, hp, hpt⟩ := momTerms_mem ht
  rw [h]
  exact FE.vjpMom_b p.1 p.2 (cots_fe_reads hwf c p hp) t hpt


lemma adRow_reads (hwf : F.WF) (a : Tag) : (F.adRow a).Reads fun g => F.grk g < F.grk (.inl (.ad a)) := by
  have ha := F.rk_lt_R a
  intro c i
  have hp : (F.cots ((Fintype.equivFin Tag).symm c)).get i ∈ F.cots ((Fintype.equivFin Tag).symm c) :=
    List.get_mem _ _
  refine FE.vjpRow_reads (fun b => ?_) a _ _ (cots_fe_reads hwf _ _ hp) fun hlt => ?_
  · have := F.rk_lt_R b
    simp only [grk]
    omega
  · have := F.rk_lt_R ((Fintype.equivFin Tag).symm c)
    refine RE.map_reads _ (cots_reads _ (B := F.grk (.inl (.ad a))) ?_ _ hp)
    simp only [grk]
    omega

lemma adMom_reads (hwf : F.WF) (b : Tag) : (F.adMom b).Reads fun g => F.grk g < F.grk (.inl (.ad b)) := by
  have hb := F.rk_lt_R b
  have hf : ∀ x, F.grk (F.fw x) < F.grk (.inl (.ad b)) := fun x => by
    have := F.rk_lt_R x
    simp only [grk]
    omega
  refine Fin.forall_fin_two.2 ⟨⟨fun j => hf _, trivial⟩, fun c j => ?_⟩
  dsimp only
  split_ifs with ht
  · refine ⟨fun jj => ?_, trivial⟩
    have hlt := term_b_lt hwf ((Fintype.equivFin Tag).symm c) j
    rw [ht] at hlt
    have := F.rk_lt_R ((Fintype.equivFin Tag).symm c)
    refine Fin.lastCases ?_ (fun i => ?_) jj
    · simp only [Fin.snoc_last, grk]
      omega
    · simp only [Fin.snoc_castSucc]
      exact hf _
  · trivial

/-- The generated network is well-formed. -/
lemma net_wf (hwf : F.WF) : F.net.WF := by
  intro g
  rcases g with (a | a | a) | ⟨c, j⟩
  · show (F.net.ins (.inl (.fw a))).Reads fun b => F.grk b < F.grk (.inl (.fw a))
    have hw := hwf a
    rcases h : F.ins a with ⟨k, e⟩ | e | ⟨e, e'⟩ <;> rw [h] at hw
    · rw [ins_fw_fwd h]
      exact FE.toRE_reads e hw
    · rw [ins_fw_row h]
      exact FE.toRE_reads e hw
    · rw [ins_fw_mom h]
      exact ⟨FE.toRE_reads e hw.1, FE.toRE_reads e' hw.2⟩
  · show (F.net.ins (.inl (.ad a))).Reads fun b => F.grk b < F.grk (.inl (.ad a))
    rcases h : F.ins a with ⟨k, e⟩ | e | ⟨e, e'⟩
    · rw [ins_ad_fwd h]
      exact adRow_reads hwf a
    · rw [ins_ad_row h]
      exact adRow_reads hwf a
    · rw [ins_ad_mom h]
      exact ⟨trivial, adMom_reads hwf a⟩
  · show (F.net.ins (.inl (.tu a))).Reads fun b => F.grk b < F.grk (.inl (.tu a))
    rcases h : F.ins a with ⟨k, e⟩ | e | ⟨e, e'⟩
    · rw [ins_tu_fwd h]
      show F.grk (.inl (.ad a)) < F.grk (.inl (.tu a))
      simp only [grk]
      omega
    · have : F.net.ins (.inl (.tu a)) = .row (.cst 0) := by simp only [net, gins, h]
      rw [this]
      trivial
    · have : F.net.ins (.inl (.tu a)) = .row (.cst 0) := by simp only [net, gins, h]
      rw [this]
      trivial
  · show ((F.term c j).l.Reads fun b => F.grk b < F.grk (.inr ⟨c, j⟩)) ∧
      ((F.term c j).r.Reads fun b => F.grk b < F.grk (.inr ⟨c, j⟩))
    have hc := F.rk_lt_R c
    obtain ⟨t, ht, h⟩ := term_mem c j
    obtain ⟨p, hp, hpt⟩ := momTerms_mem ht
    have hr := cots_reads c (B := F.grk (.inr ⟨c, j⟩)) (by simp only [grk]; omega) p hp
    have := FE.vjpMom_reads (f := BTag.fw) (Q := fun g' : BTag Tag => F.grk (.inl g') < F.grk (.inr ⟨c, j⟩))
      (fun b => by
        have := F.rk_lt_R b
        simp only [grk]
        omega) p.1 p.2 hr t hpt
    rw [h]
    exact ⟨RE.map_reads _ this.1, RE.map_reads _ this.2⟩

end FNet


/-! ### The loss along a line, and its forward tangents -/

/-- A line s ↦ (W + s dW, w + s dw) in the parameters at width n. -/
structure Line (Mat Vec : Type) (n : ℕ) where
  W : Mat → Fin n → Fin n → ℝ
  dW : Mat → Fin n → Fin n → ℝ
  w : Vec → Fin n → ℝ
  dw : Vec → Fin n → ℝ

lemma sum_get (l : List G) (f : G → ℝ) : ∑ i : Fin l.length, f (l.get i) = (l.map f).sum := by
  induction l with
  | nil => simp
  | cons a l ih => simp [Fin.sum_univ_succ]

namespace FNet

variable [Fintype Tag] [DecidableEq Tag] [DecidableEq Vec] [DecidableEq Mat] [Fintype Vec] [Fintype Mat]
  (F : FNet Tag Mat Vec) {n : ℕ} (L : Line Mat Vec n)

/-- A row expression of the generated network at coordinate i, at the point s of the line. -/
def val (e : RE F.GTag Vec) (i : Fin n) (s : ℝ) : ℝ := F.net.reW (L.W + s • L.dW) (L.w + s • L.dw) e i

/-- The moment of a generated tag at the point s of the line. -/
def mval (g : F.GTag) (s : ℝ) : ℝ := F.net.momW (L.W + s • L.dW) (L.w + s • L.dw) g

/-- The tangent of forward row a at coordinate i. -/
def rowT (a : Tag) (i : Fin n) : ℝ := deriv (F.val L (.row (F.fw a)) i) 0

/-- The tangent of forward moment a. -/
def momT (a : Tag) : ℝ := deriv (F.mval L (F.fw a)) 0

/-- Every forward row and moment is differentiable along the line at 0. -/
def Diffble : Prop :=
  (∀ a i, DifferentiableAt ℝ (F.val L (.row (F.fw a)) i) 0) ∧ ∀ a, DifferentiableAt ℝ (F.mval L (F.fw a)) 0

variable {F L}

lemma val_zero (e : RE F.GTag Vec) (i : Fin n) : F.val L e i 0 = F.net.reW L.W L.w e i := by
  simp [val]

lemma mval_zero (g : F.GTag) : F.mval L g 0 = F.net.momW L.W L.w g := by
  simp [mval]

lemma val_sum {k : ℕ} (es : Fin k → RE F.GTag Vec) (i : Fin n) (s : ℝ) :
    F.val L (.sum es) i s = ∑ j, F.val L (es j) i s := rfl

lemma val_cst (c : ℝ) (i : Fin n) (s : ℝ) : F.val L (.cst c) i s = c := rfl

lemma val_scl {k : ℕ} (σ : (Fin k → ℝ) → ℝ) (ms : Fin k → F.GTag) (e : RE F.GTag Vec) (i : Fin n) (s : ℝ) :
    F.val L (.scl σ ms e) i s = σ (fun j => F.mval L (ms j) s) * F.val L e i s := rfl

lemma val_lip (g : ℝ → ℝ) (e : RE F.GTag Vec) (i : Fin n) (s : ℝ) :
    F.val L (.lip g e) i s = g (F.val L e i s) := rfl

lemma val_bmul (g : ℝ → ℝ) (e e' : RE F.GTag Vec) (i : Fin n) (s : ℝ) :
    F.val L (.bmul g e e') i s = g (F.val L e i s) * F.val L e' i s := rfl

lemma val_vpar (v : Vec) (i : Fin n) (s : ℝ) : F.val L (.vpar v) i s = L.w v i + s * L.dw v i := by
  show (L.w + s • L.dw) v i = _
  simp

lemma val_vmul (v : Vec) (e : RE F.GTag Vec) (i : Fin n) (s : ℝ) :
    F.val L (.vmul v e) i s = (L.w v i + s * L.dw v i) * F.val L e i s := by
  have : F.val L (.vmul v e) i s = (L.w + s • L.dw) v i * F.val L e i s := rfl
  rw [this]
  simp

lemma hasDerivAt_vpar (v : Vec) (i : Fin n) : HasDerivAt (F.val L (.vpar v) i) (L.dw v i) 0 := by
  have : F.val L (.vpar v) i = fun s => L.w v i + s * L.dw v i := funext (val_vpar v i)
  rw [this]
  simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (L.dw v i)).const_add (L.w v i)

/-- The expressions reading differentiable tags are differentiable. -/
lemma diffAt {P : Tag → Prop} (hu : ∀ a, P a → ∀ i, DifferentiableAt ℝ (F.val L (.row (F.fw a)) i) 0)
    (hm : ∀ a, P a → DifferentiableAt ℝ (F.mval L (F.fw a)) 0) (i : Fin n) :
    ∀ e : FE Tag Vec, e.Diff → e.Reads P → DifferentiableAt ℝ (F.val L (e.toRE F.fw) i) 0
  | .row a, _, h => hu a h i
  | .vpar v, _, _ => (hasDerivAt_vpar v i).differentiableAt
  | .cst c, _, _ => differentiableAt_const _
  | .sum es, hd, h => by
      have e1 : F.val L ((FE.sum es).toRE F.fw) i = fun s => ∑ j, F.val L ((es j).toRE F.fw) i s := rfl
      rw [e1]
      exact DifferentiableAt.fun_sum fun j _ => diffAt hu hm i (es j) (hd j) (h j)
  | .scl σ dσ ms e, hd, h => by
      have hmm : DifferentiableAt ℝ (fun s => fun j => F.mval L (F.fw (ms j)) s) 0 :=
        differentiableAt_pi.2 fun j => hm _ (h.1 j)
      exact ((hd.1 (fun j => F.mval L (F.fw (ms j)) 0)).differentiableAt.comp 0 hmm).mul
        (diffAt hu hm i e hd.2 h.2)
  | .lip g g' e, hd, h => (hd.1 _).differentiableAt.comp 0 (diffAt hu hm i e hd.2 h)
  | .vmul v e, hd, h => (hasDerivAt_vpar (F := F) (L := L) v i).differentiableAt.mul (diffAt hu hm i e hd h)


section Inst

variable (hwf : F.WF) {a : Tag}
include hwf

lemma val_row_row {e : FE Tag Vec} (h : F.ins a = .row e) (i : Fin n) (s : ℝ) :
    F.val L (.row (F.fw a)) i s = F.val L (e.toRE F.fw) i s :=
  Net.reW_row_row _ _ (net_wf hwf) (ins_fw_row h) i

lemma val_row_fwd {k : Mat} {e : FE Tag Vec} (h : F.ins a = .fwd k e) (i : Fin n) (s : ℝ) :
    F.val L (.row (F.fw a)) i s =
      (∑ j, (L.W k i j + s * L.dW k i j) * F.val L (e.toRE F.fw) j s) * (1 / Real.sqrt n) := by
  show F.net.reW _ _ (.row (F.fw a)) i = _
  rw [Net.reW_row_fwd _ _ (net_wf hwf) (ins_fw_fwd h)]
  simp [Ops.linear_apply, val]

lemma val_row_mom {e e' : FE Tag Vec} (h : F.ins a = .mom e e') (i : Fin n) (s : ℝ) :
    F.val L (.row (F.fw a)) i s = 0 :=
  Net.rowVal_of_mom (net := F.net) (ins_fw_mom h) _ _ _

lemma mval_row {e : FE Tag Vec} (h : F.ins a = .row e) (s : ℝ) : F.mval L (F.fw a) s = 0 := by
  show (F.net.pass _ _ (F.fw a)).2 = 0
  rw [Net.pass_row _ _ (ins_fw_row h)]

lemma mval_fwd {k : Mat} {e : FE Tag Vec} (h : F.ins a = .fwd k e) (s : ℝ) : F.mval L (F.fw a) s = 0 := by
  show (F.net.pass _ _ (F.fw a)).2 = 0
  rw [Net.pass_fwd (net_wf hwf) _ _ (ins_fw_fwd h)]

lemma mval_mom {e e' : FE Tag Vec} (h : F.ins a = .mom e e') (s : ℝ) :
    F.mval L (F.fw a) s =
      (∑ i, F.val L (e.toRE F.fw) i s * F.val L (e'.toRE F.fw) i s) / n :=
  Net.momW_mom _ _ (net_wf hwf) (ins_fw_mom h)

lemma hasDerivAt_row_fwd {k : Mat} {e : FE Tag Vec} (h : F.ins a = .fwd k e)
    (hx : ∀ j, DifferentiableAt ℝ (F.val L (e.toRE F.fw) j) 0) (i : Fin n) :
    HasDerivAt (F.val L (.row (F.fw a)) i)
      ((∑ j, (L.dW k i j * F.val L (e.toRE F.fw) j 0 + L.W k i j * deriv (F.val L (e.toRE F.fw) j) 0)) *
        (1 / Real.sqrt n)) 0 := by
  rw [show F.val L (.row (F.fw a)) i = _ from funext (val_row_fwd hwf h i)]
  have hj : ∀ j ∈ (univ : Finset (Fin n)), HasDerivAt
      (fun s => (L.W k i j + s * L.dW k i j) * F.val L (e.toRE F.fw) j s)
      (L.dW k i j * F.val L (e.toRE F.fw) j 0 + L.W k i j * deriv (F.val L (e.toRE F.fw) j) 0) 0 := fun j _ => by
    have h1 : HasDerivAt (fun s => L.W k i j + s * L.dW k i j) (L.dW k i j) 0 := by
      simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (L.dW k i j)).const_add (L.W k i j)
    exact (h1.mul (hx j).hasDerivAt).congr_deriv (by simp)
  exact (HasDerivAt.fun_sum hj).mul_const _

lemma hasDerivAt_mom {e e' : FE Tag Vec} (h : F.ins a = .mom e e')
    (hx : ∀ j, DifferentiableAt ℝ (F.val L (e.toRE F.fw) j) 0)
    (hx' : ∀ j, DifferentiableAt ℝ (F.val L (e'.toRE F.fw) j) 0) :
    HasDerivAt (F.mval L (F.fw a))
      ((∑ i, (deriv (F.val L (e.toRE F.fw) i) 0 * F.val L (e'.toRE F.fw) i 0 +
        F.val L (e.toRE F.fw) i 0 * deriv (F.val L (e'.toRE F.fw) i) 0)) / n) 0 := by
  rw [show F.mval L (F.fw a) = _ from funext (mval_mom hwf h)]
  exact (HasDerivAt.fun_sum fun i _ => (hx i).hasDerivAt.mul (hx' i).hasDerivAt).div_const _

end Inst

/-- Every forward row and moment is differentiable along the line (rank induction). -/
lemma diffble (hwf : F.WF) (hd : F.Diff) : F.Diffble L := by
  have key : ∀ r a, F.N.rk a = r →
      (∀ i, DifferentiableAt ℝ (F.val L (.row (F.fw a)) i) 0) ∧ DifferentiableAt ℝ (F.mval L (F.fw a)) 0 := by
    intro r
    induction r using Nat.strong_induction_on with
    | _ r ih =>
    intro a hr
    have hu : ∀ b, F.N.rk b < F.N.rk a → ∀ i, DifferentiableAt ℝ (F.val L (.row (F.fw b)) i) 0 :=
      fun b hb => (ih _ (hr ▸ hb) b rfl).1
    have hm : ∀ b, F.N.rk b < F.N.rk a → DifferentiableAt ℝ (F.mval L (F.fw b)) 0 :=
      fun b hb => (ih _ (hr ▸ hb) b rfl).2
    have hw := hwf a
    have hda := hd.1 a
    rcases h : F.ins a with ⟨k, e⟩ | e | ⟨e, e'⟩ <;> rw [h] at hw hda
    · exact ⟨fun i => (hasDerivAt_row_fwd hwf h (fun j => diffAt hu hm j e hda hw) i).differentiableAt,
        by rw [show F.mval L (F.fw a) = fun _ => 0 from funext (mval_fwd hwf h)]; exact differentiableAt_const _⟩
    · exact ⟨fun i => by
          rw [show F.val L (.row (F.fw a)) i = _ from funext (val_row_row hwf h i)]
          exact diffAt hu hm i e hda hw,
        by rw [show F.mval L (F.fw a) = fun _ => 0 from funext (mval_row hwf h)]; exact differentiableAt_const _⟩
    · exact ⟨fun i => by
          rw [show F.val L (.row (F.fw a)) i = fun _ => 0 from funext (val_row_mom hwf h i)]
          exact differentiableAt_const _,
        (hasDerivAt_mom hwf h (fun j => diffAt hu hm j e hda.1 hw.1) fun j => diffAt hu hm j e' hda.2 hw.2).differentiableAt⟩
  exact ⟨fun a i => (key _ a rfl).1 i, fun a => (key _ a rfl).2⟩


/-! ### The chain rule with cotangents -/

lemma sum_flatten_ofFn {k : ℕ} (Ls : Fin k → List G) (h : G → ℝ) :
    ((List.ofFn Ls).flatten.map h).sum = ∑ j, ((Ls j).map h).sum := by
  simp [List.map_flatten, List.sum_flatten, List.map_ofFn, List.sum_ofFn, Function.comp_def]

lemma sum_ite_list {q : G} (c : Prop) [Decidable c] (h : G → ℝ) :
    (((if c then [q] else []) : List G).map h).sum = if c then h q else 0 := by
  split_ifs <;> simp

/-- The pushes of the cotangent ē of e account for ∂e · ē, coordinate by coordinate. -/
lemma chain (hT : F.Diffble L) (i : Fin n) :
    ∀ e : FE Tag Vec, e.Diff → ∀ ē : RE F.GTag Vec,
      deriv (F.val L (e.toRE F.fw) i) 0 * F.val L ē i 0 =
        ∑ a, F.val L (e.vjpRow F.fw a ē) i 0 * F.rowT L a i +
        ∑ v, ((e.vjpVec F.fw v ē).map fun q => F.val L q.1 i 0 * F.val L q.2 i 0).sum * L.dw v i +
        ((e.vjpMom F.fw ē).map fun t => t.c (fun j => F.mval L (F.fw (t.ms j)) 0) *
          (F.val L t.l i 0 * F.val L t.r i 0) * F.momT L t.b).sum
  | .row b, _, ē => by
      have : ∀ a, F.val L (if b = a then ē else .cst 0) i 0 = if b = a then F.val L ē i 0 else 0 := fun a => by
        split_ifs <;> simp [val_cst]
      simp [FE.vjpRow, FE.vjpVec, FE.vjpMom, this, ite_mul, rowT, FE.toRE, mul_comm]
  | .vpar v', _, ē => by
      have h1 := (hasDerivAt_vpar (F := F) (L := L) v' i).deriv
      simp only [FE.toRE, h1]
      simp [FE.vjpRow, FE.vjpVec, FE.vjpMom, val_cst, sum_ite_list, ite_mul, mul_comm]
  | .cst c, _, ē => by
      have : F.val L (.cst c) i = fun _ => c := rfl
      simp [FE.toRE, this, FE.vjpRow, FE.vjpVec, FE.vjpMom, val_cst]
  | .sum es, hd, ē => by
      have hx : ∀ j, HasDerivAt (F.val L ((es j).toRE F.fw) i) (deriv (F.val L ((es j).toRE F.fw) i) 0) 0 :=
        fun j => (diffAt (fun a _ => hT.1 a) (fun a _ => hT.2 a) i (es j) (hd j) (FE.reads_all (fun _ => trivial) _)).hasDerivAt
      have hs := (HasDerivAt.fun_sum (u := univ) fun j _ => hx j).deriv
      have e1 : F.val L ((FE.sum es).toRE F.fw) i = fun s => ∑ j, F.val L ((es j).toRE F.fw) i s := rfl
      rw [e1, hs, Finset.sum_mul]
      have ih := fun j => chain hT i (es j) (hd j) ē
      rw [Finset.sum_congr rfl fun j _ => ih j]
      simp only [FE.vjpRow, FE.vjpVec, FE.vjpMom, val_sum, sum_flatten_ofFn, Finset.sum_mul, Finset.sum_add_distrib]
      rw [Finset.sum_comm (t := (univ : Finset Tag)), Finset.sum_comm (t := (univ : Finset Vec))]
  | .scl σ dσ ms e, hd, ē => by
      have hX := (diffAt (fun a _ => hT.1 a) (fun a _ => hT.2 a) i e hd.2 (FE.reads_all (fun _ => trivial) e)).hasDerivAt
      have hpi : HasDerivAt (fun s j => F.mval L (F.fw (ms j)) s) (fun j => F.momT L (ms j)) 0 :=
        hasDerivAt_pi.2 fun j => (hT.2 _).hasDerivAt
      have hS := (hd.1 (fun j => F.mval L (F.fw (ms j)) 0)).comp_hasDerivAt (0 : ℝ) hpi
      have hS' : HasDerivAt (fun s => σ (fun j => F.mval L (F.fw (ms j)) s))
          (∑ j, dσ j (fun j => F.mval L (F.fw (ms j)) 0) * F.momT L (ms j)) 0 := hS.congr_deriv (by simp)
      have e1 : F.val L ((FE.scl σ dσ ms e).toRE F.fw) i =
          fun s => σ (fun j => F.mval L (F.fw (ms j)) s) * F.val L (e.toRE F.fw) i s := rfl
      have hE : HasDerivAt (fun s => σ (fun j => F.mval L (F.fw (ms j)) s) * F.val L (e.toRE F.fw) i s) _ 0 :=
        hS'.mul hX
      rw [e1, hE.deriv]
      have ih := chain hT i e hd.2 (.scl σ (F.fw ∘ ms) ē)
      rw [val_scl] at ih
      simp only [FE.vjpRow, FE.vjpVec, FE.vjpMom, List.map_append, List.sum_append, List.map_ofFn, List.sum_ofFn]
      simp only [Function.comp_apply] at ih ⊢
      have hsum : ∑ j, (dσ j fun j => F.mval L (F.fw (ms j)) 0) *
          (F.val L (e.toRE F.fw) i 0 * F.val L ē i 0) * F.momT L (ms j) =
          (∑ j, (dσ j fun j => F.mval L (F.fw (ms j)) 0) * F.momT L (ms j)) * F.val L (e.toRE F.fw) i 0 *
            F.val L ē i 0 := by
        rw [Finset.sum_mul, Finset.sum_mul]
        exact Finset.sum_congr rfl fun j _ => by ring
      linear_combination ih - hsum
  | .lip g g' e, hd, ē => by
      have hX := (diffAt (fun a _ => hT.1 a) (fun a _ => hT.2 a) i e hd.2 (FE.reads_all (fun _ => trivial) e)).hasDerivAt
      have e1 : F.val L ((FE.lip g g' e).toRE F.fw) i = g ∘ F.val L (e.toRE F.fw) i := rfl
      rw [e1, ((hd.1 (F.val L (e.toRE F.fw) i 0)).comp 0 hX).deriv]
      have ih := chain hT i e hd.2 (.bmul g' (e.toRE F.fw) ē)
      rw [val_bmul] at ih
      simp only [FE.vjpRow, FE.vjpVec, FE.vjpMom]
      linear_combination ih
  | .vmul v' e, hd, ē => by
      have hX := (diffAt (fun a _ => hT.1 a) (fun a _ => hT.2 a) i e hd (FE.reads_all (fun _ => trivial) e)).hasDerivAt
      have e1 : F.val L ((FE.vmul v' e).toRE F.fw) i =
          fun s => F.val L (.vpar v') i s * F.val L (e.toRE F.fw) i s := funext fun s => by
        show F.val L (.vmul v' (e.toRE F.fw)) i s = _
        rw [val_vmul, val_vpar]
      have hE : HasDerivAt (fun s => F.val L (.vpar v') i s * F.val L (e.toRE F.fw) i s) _ 0 :=
        (hasDerivAt_vpar (F := F) (L := L) v' i).mul hX
      rw [e1, hE.deriv]
      have ih := chain hT i e hd (.vmul v' ē)
      rw [val_vmul] at ih
      simp only [FE.vjpRow, FE.vjpVec, FE.vjpMom]
      simp only [List.map_append, List.sum_append, sum_ite_list, add_mul, Finset.sum_add_distrib, ite_mul, zero_mul,
        Finset.sum_ite_eq, Finset.mem_univ, ite_true, val_vpar]
      linear_combination ih

end FNet

/-! ### Pushing cotangents commutes with renaming tags -/

namespace FE

variable {H : Type} [DecidableEq Tag] [DecidableEq Vec] {f : Tag → G}

lemma toRE_map (g : G → H) : ∀ e : FE Tag Vec, (e.toRE f).map g = e.toRE (g ∘ f)
  | row _ => rfl
  | vpar _ => rfl
  | cst _ => rfl
  | sum es => by
      simp only [toRE, RE.map]
      congr 1
      funext i
      exact toRE_map g (es i)
  | scl σ _ ms e => by
      simp only [toRE, RE.map, toRE_map g e]
      rfl
  | lip _ _ e => by simp only [toRE, RE.map, toRE_map g e]
  | vmul _ e => by simp only [toRE, RE.map, toRE_map g e]

lemma vjpMom_map (g : G → H) : ∀ (e : FE Tag Vec) (ē : RE G Vec),
    e.vjpMom (g ∘ f) (ē.map g) = (e.vjpMom f ē).map (MomTerm.map g)
  | row _, _ => rfl
  | vpar _, _ => rfl
  | cst _, _ => rfl
  | sum es, ē => by
      simp only [vjpMom, List.map_flatten, List.map_ofFn]
      congr 2
      funext i
      exact vjpMom_map g (es i) ē
  | scl σ dσ ms e, ē => by
      have ih := vjpMom_map g e (.scl σ (f ∘ ms) ē)
      simp only [vjpMom, List.map_append, List.map_ofFn]
      congr 1
      congr 1
      funext j
      simp only [Function.comp_apply, MomTerm.map, toRE_map]
  | lip _ g' e, ē => by
      have ih := vjpMom_map g e (.bmul g' (e.toRE f) ē)
      simp only [RE.map, toRE_map] at ih
      exact ih
  | vmul v e, ē => vjpMom_map g e (.vmul v ē)

end FE

namespace FNet

variable [Fintype Tag] [DecidableEq Tag] [DecidableEq Vec] [DecidableEq Mat] [Fintype Vec] [Fintype Mat]
  (F : FNet Tag Mat Vec) {n : ℕ} (L : Line Mat Vec n)

/-! ### The backward quantities at the point 0 -/

/-- ∂L/∂m_b at the point s: the loss partial plus the coefficient-weighted pair moments of the terms of b. -/
def adMomV (b : Tag) (s : ℝ) : ℝ :=
  (∑ q, if F.loss q = b then F.dℓ q (fun r => F.mval L (F.fw (F.loss r)) s) else 0) +
    ∑ c, ∑ j : Fin (F.nmt c), if (F.term c j).b = b then
      (F.term c j).c (fun r => F.mval L (F.fw ((F.term c j).ms r)) s) * F.mval L (.inr ⟨c, j⟩) s else 0

/-- Coordinate i of the adjoint row of c at 0. -/
def adV (c : Tag) (i : Fin n) : ℝ := F.val L (.row (.inl (.ad c))) i 0

/-- The adjoint moment of c at 0. -/
def yV (c : Tag) : ℝ := F.mval L (.inl (.ad c)) 0

/-- The tangent of the forward expression e at coordinate i. -/
def eT (e : FE Tag Vec) (i : Fin n) : ℝ := deriv (F.val L (e.toRE F.fw) i) 0

variable {F L}

section Adjoint

variable (hwf : F.WF) {c : Tag}
include hwf

lemma val_ad_row {e : FE Tag Vec} (h : F.ins c = .row e) (i : Fin n) (s : ℝ) :
    F.val L (.row (.inl (.ad c))) i s = F.val L (F.adRow c) i s :=
  Net.reW_row_row _ _ (net_wf hwf) (ins_ad_row h) i

lemma val_ad_fwd {k : Mat} {e : FE Tag Vec} (h : F.ins c = .fwd k e) (i : Fin n) (s : ℝ) :
    F.val L (.row (.inl (.ad c))) i s = F.val L (F.adRow c) i s :=
  Net.reW_row_row _ _ (net_wf hwf) (ins_ad_fwd h) i

lemma val_ad_mom {e e' : FE Tag Vec} (h : F.ins c = .mom e e') (i : Fin n) (s : ℝ) :
    F.val L (.row (.inl (.ad c))) i s = 0 :=
  Net.rowVal_of_mom (net := F.net) (ins_ad_mom h) _ _ _

lemma mval_ad_row {e : FE Tag Vec} (h : F.ins c = .row e) (s : ℝ) : F.mval L (.inl (.ad c)) s = 0 := by
  show (F.net.pass _ _ (.inl (.ad c))).2 = 0
  rw [Net.pass_row _ _ (ins_ad_row h)]

lemma mval_ad_fwd {k : Mat} {e : FE Tag Vec} (h : F.ins c = .fwd k e) (s : ℝ) :
    F.mval L (.inl (.ad c)) s = 0 := by
  show (F.net.pass _ _ (.inl (.ad c))).2 = 0
  rw [Net.pass_row _ _ (ins_ad_fwd h)]

lemma mval_ad_mom {e e' : FE Tag Vec} (h : F.ins c = .mom e e') (s : ℝ) :
    F.mval L (.inl (.ad c)) s = (∑ i, F.val L (F.adMom c) i s) / n := by
  rw [mval, Net.momW_mom _ _ (net_wf hwf) (ins_ad_mom h)]
  simp [val, Net.reW_cst]

lemma val_tu {k : Mat} {e : FE Tag Vec} (h : F.ins c = .fwd k e) (i : Fin n) (s : ℝ) :
    F.val L (.row (.inl (.tu c))) i s =
      (∑ j, F.val L (.row (.inl (.ad c))) j s * (L.W k j i + s * L.dW k j i)) * (1 / Real.sqrt n) := by
  show F.net.reW _ _ (.row (.inl (.tu c))) i = _
  rw [Net.reW_row_bwd _ _ (net_wf hwf) (ins_tu_fwd h)]
  simp [Ops.linearT_apply, val]

lemma mval_pm (c : Tag) (j : Fin (F.nmt c)) (s : ℝ) :
    F.mval L (.inr ⟨c, j⟩) s = (∑ i, F.val L (F.term c j).l i s * F.val L (F.term c j).r i s) / n :=
  Net.momW_mom _ _ (net_wf hwf) (rfl : F.net.ins (.inr ⟨c, j⟩) = .mom (F.term c j).l (F.term c j).r)

end Adjoint

lemma val_adMom (b : Tag) (i : Fin n) (s : ℝ) : F.val L (F.adMom b) i s = F.adMomV L b s := by
  unfold val adMom adMomV
  rw [Net.reW_sum2]
  congr 1
  · rw [Net.reW_scl, Net.reW_cst, mul_one]
    rfl
  · rw [Net.reW_sum]
    refine Eq.trans ?_ ((Fintype.equivFin Tag).symm.sum_comp (fun c => ∑ j : Fin (F.nmt c),
      if (F.term c j).b = b then (F.term c j).c (fun r => F.mval L (F.fw ((F.term c j).ms r)) s) *
        F.mval L (.inr ⟨c, j⟩) s else 0))
    refine Finset.sum_congr rfl fun c _ => ?_
    rw [Net.reW_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    dsimp only
    split_ifs with ht
    · simp [Net.reW_scl, Net.reW_cst, Fin.snoc_castSucc, Fin.snoc_last, mval]
    · rfl

lemma yV_mom (hwf : F.WF) (hn : 0 < n) {c : Tag} {e e' : FE Tag Vec} (h : F.ins c = .mom e e') :
    yV F L c = F.adMomV L c 0 := by
  rw [yV, mval_ad_mom hwf h]
  simp only [val_adMom, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
  have : (n : ℝ) ≠ 0 := by positivity
  field_simp


lemma diffAt_all (hT : F.Diffble L) (i : Fin n) (e : FE Tag Vec) (hd : e.Diff) :
    DifferentiableAt ℝ (F.val L (e.toRE F.fw) i) 0 :=
  diffAt (fun a _ => hT.1 a) (fun a _ => hT.2 a) i e hd (FE.reads_all (fun _ => trivial) e)

/-! ### The identity of one instruction -/

variable (F L)

/-- The pairing Σ_i ∂e_i ē_i of one push. -/
def pair (p : FE Tag Vec × RE (BTag Tag) Vec) : ℝ := ∑ i, F.eT L p.1 i * F.val L (p.2.map Sum.inl) i 0

/-- The pairing of all pushes of c. -/
def S (c : Tag) : ℝ := ((F.cots c).map (F.pair L)).sum

/-- The matrix part of c: √n times the gradient pairing of a forward use. -/
def gV (c : Tag) : ℝ :=
  match F.ins c with
  | .fwd k e => (∑ i, ∑ j, F.adV L c i * F.val L (e.toRE F.fw) j 0 * L.dW k i j) / Real.sqrt n
  | _ => 0

variable {F L}

lemma gV_fwd {c : Tag} {k : Mat} {e : FE Tag Vec} (h : F.ins c = .fwd k e) :
    F.gV L c = (∑ i, ∑ j, F.adV L c i * F.val L (e.toRE F.fw) j 0 * L.dW k i j) / Real.sqrt n := by
  simp only [gV, h]

lemma gV_row {c : Tag} {e : FE Tag Vec} (h : F.ins c = .row e) : F.gV L c = 0 := by
  simp only [gV, h]

lemma gV_mom {c : Tag} {e e' : FE Tag Vec} (h : F.ins c = .mom e e') : F.gV L c = 0 := by
  simp only [gV, h]

lemma fwd_alg (a x e : Fin n → ℝ) (W dW : Fin n → Fin n → ℝ) (c0 : ℝ) :
    ∑ i, a i * ((∑ j, (dW i j * x j + W i j * e j)) * c0) =
      c0 * ∑ i, ∑ j, a i * x j * dW i j + ∑ i, e i * ((∑ j, a j * W j i) * c0) := by
  have h1 : ∑ i, e i * ((∑ j, a j * W j i) * c0) = c0 * ∑ i, ∑ j, a i * W i j * e j := by
    simp only [Finset.sum_mul, Finset.mul_sum]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
  have h0 : ∀ i, a i * ((∑ j, (dW i j * x j + W i j * e j)) * c0) =
      c0 * (∑ j, a i * x j * dW i j + ∑ j, a i * W i j * e j) := fun i => by
    simp only [← Finset.sum_add_distrib, Finset.sum_mul, Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by ring
  rw [Finset.sum_congr rfl fun i _ => h0 i, ← Finset.mul_sum, Finset.sum_add_distrib]
  rw [h1]
  ring

lemma val_cot_scl (c : Tag) (e' : FE Tag Vec) (i : Fin n) :
    F.val L ((RE.scl (fun u : Fin 1 → ℝ => u 0) (fun _ => BTag.ad c) (e'.toRE BTag.fw)).map Sum.inl) i 0 =
      F.yV L c * F.val L (e'.toRE F.fw) i 0 := by
  rw [RE.map, val_scl, FE.toRE_map]
  rfl

/-- One instruction: ⟨ad_c, u̇_c⟩ + n ȳ_c ṁ_c is its matrix part plus the pairing of its pushes. -/
lemma id1 (hwf : F.WF) (hd : F.Diff) (hn : 0 < n) (c : Tag) :
    (∑ i, F.adV L c i * F.rowT L c i) + n * (F.yV L c * F.momT L c) = F.gV L c + F.S L c := by
  have hT := diffble (L := L) hwf hd
  have hw := hwf c
  have hdc := hd.1 c
  rcases h : F.ins c with ⟨k, e⟩ | e | ⟨e, e'⟩ <;> rw [h] at hw hdc
  · have hx := fun j => diffAt_all hT j e hdc
    have hy : F.yV L c = 0 := mval_ad_fwd hwf h 0
    have hm : F.momT L c = 0 := by
      simp [momT, show F.mval L (F.fw c) = fun _ => 0 from funext (mval_fwd hwf h)]
    have hrow : ∀ i, F.rowT L c i = (∑ j, (L.dW k i j * F.val L (e.toRE F.fw) j 0 +
        L.W k i j * F.eT L e j)) * (1 / Real.sqrt n) := fun i => (hasDerivAt_row_fwd hwf h hx i).deriv
    simp only [S, pair, cots_fwd h, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, RE.map, val_tu hwf h,
      hy, hm, gV_fwd h, hrow, mul_zero, add_zero, zero_mul]
    have key := fwd_alg (fun i => F.adV L c i) (fun j => F.val L (e.toRE F.fw) j 0) (fun j => F.eT L e j)
      (L.W k) (L.dW k) (1 / Real.sqrt n)
    simp only [adV] at key ⊢
    rw [key]
    ring
  · have hy : F.yV L c = 0 := mval_ad_row hwf h 0
    have hm : F.momT L c = 0 := by
      simp [momT, show F.mval L (F.fw c) = fun _ => 0 from funext (mval_row hwf h)]
    have hrow : ∀ i, F.rowT L c i = F.eT L e i := fun i => by
      unfold rowT eT
      rw [show F.val L (.row (F.fw c)) i = F.val L (e.toRE F.fw) i from funext (val_row_row hwf h i)]
    simp only [S, pair, cots_row h, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, RE.map, hy, hm,
      gV_row h, hrow, mul_zero, add_zero, zero_add, adV]
    exact Finset.sum_congr rfl fun i _ => mul_comm _ _
  · have hx := fun j => diffAt_all hT j e hdc.1
    have hx' := fun j => diffAt_all hT j e' hdc.2
    have hrow : ∀ i, F.rowT L c i = 0 := fun i => by
      unfold rowT
      rw [show F.val L (.row (F.fw c)) i = fun _ => 0 from funext (val_row_mom hwf h i)]
      simp
    have hm : F.momT L c = (∑ i, (F.eT L e i * F.val L (e'.toRE F.fw) i 0 +
        F.val L (e.toRE F.fw) i 0 * F.eT L e' i)) / n := (hasDerivAt_mom hwf h hx hx').deriv
    have hn' : (n : ℝ) ≠ 0 := by positivity
    have hsum : F.yV L c * ∑ i, (F.eT L e i * F.val L (e'.toRE F.fw) i 0 +
        F.val L (e.toRE F.fw) i 0 * F.eT L e' i) = ∑ i, F.eT L e i * (F.yV L c * F.val L (e'.toRE F.fw) i 0) +
        ∑ i, F.eT L e' i * (F.yV L c * F.val L (e.toRE F.fw) i 0) := by
      rw [Finset.mul_sum, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun i _ => by ring
    simp only [S, pair, cots_mom h, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, val_cot_scl, hm,
      gV_mom h, hrow, mul_zero, Finset.sum_const_zero, zero_add, add_zero]
    rw [← hsum]
    field_simp


/-! ### The pushes of an instruction, summed over its coordinates -/

lemma list_sum_sum {ι : Type} [Fintype ι] (l : List G) (f : G → ι → ℝ) :
    (l.map fun p => ∑ a, f p a).sum = ∑ a, (l.map fun p => f p a).sum := by
  induction l with
  | nil => simp
  | cons p l ih => simp [ih, Finset.sum_add_distrib]

lemma list_sum_add (l : List G) (f g : G → ℝ) :
    (l.map fun p => f p + g p).sum = (l.map f).sum + (l.map g).sum := by
  induction l with
  | nil => simp
  | cons p l ih =>
    simp only [List.map_cons, List.sum_cons, ih]
    ring

lemma list_sum_mul (l : List G) (f : G → ℝ) (r : ℝ) : (l.map fun p => f p * r).sum = (l.map f).sum * r := by
  induction l with
  | nil => simp
  | cons p l ih => simp [ih, add_mul]

lemma sum_flatten_map (l : List (List G)) (g : G → ℝ) :
    ((l.flatten).map g).sum = (l.map fun m => (m.map g).sum).sum := by
  simp [List.map_flatten, List.sum_flatten, Function.comp_def]

lemma cots_fe_diff (hd : F.Diff) (c : Tag) : ∀ p ∈ F.cots c, p.1.Diff := by
  intro p hp
  have hdc := hd.1 c
  rcases h : F.ins c with ⟨k, e⟩ | e | ⟨e, e'⟩ <;> rw [h] at hdc
  · rw [cots_fwd h] at hp
    rw [List.mem_singleton.1 hp]
    exact hdc
  · rw [cots_row h] at hp
    rw [List.mem_singleton.1 hp]
    exact hdc
  · rw [cots_mom h] at hp
    rcases List.mem_pair.1 hp with rfl | rfl
    · exact hdc.1
    · exact hdc.2

variable (F L)

/-- The moment term t of a push at coordinate i, weighted by the tangent of its moment. -/
def mt (t : MomTerm F.GTag Tag Vec) (i : Fin n) : ℝ :=
  t.c (fun r => F.mval L (F.fw (t.ms r)) 0) * (F.val L t.l i 0 * F.val L t.r i 0) * F.momT L t.b

/-- The pushes of the cotangents of c to the row a at coordinate i. -/
def Rc (c a : Tag) (i : Fin n) : ℝ :=
  ((F.cots c).map fun p => F.val L (p.1.vjpRow F.fw a (p.2.map Sum.inl)) i 0).sum

/-- The pushes of the cotangents of c to the vector parameter v at coordinate i. -/
def Yc (c : Tag) (v : Vec) (i : Fin n) : ℝ :=
  ((F.cots c).map fun p => ((p.1.vjpVec F.fw v (p.2.map Sum.inl)).map
    fun q => F.val L q.1 i 0 * F.val L q.2 i 0).sum).sum

/-- The pushes of the cotangents of c to the moments at coordinate i. -/
def Mc (c : Tag) (i : Fin n) : ℝ :=
  ((F.cots c).map fun p => ((p.1.vjpMom F.fw (p.2.map Sum.inl)).map fun t => F.mt L t i).sum).sum

/-- The moment terms of c: coefficient times pair moment times the tangent of the moment. -/
def Zc (c : Tag) : ℝ :=
  ∑ j : Fin (F.nmt c), (F.term c j).c (fun r => F.mval L (F.fw ((F.term c j).ms r)) 0) *
    F.mval L (.inr ⟨c, j⟩) 0 * F.momT L (F.term c j).b

variable {F L}

lemma S_eq (hwf : F.WF) (hd : F.Diff) (c : Tag) :
    F.S L c = ∑ i, (∑ a, F.Rc L c a i * F.rowT L a i + ∑ v, F.Yc L c v i * L.dw v i + F.Mc L c i) := by
  have hT := diffble (L := L) hwf hd
  have hp : ∀ p ∈ F.cots c, F.pair L p = ∑ i, (∑ a, F.val L (p.1.vjpRow F.fw a (p.2.map Sum.inl)) i 0 * F.rowT L a i +
      ∑ v, ((p.1.vjpVec F.fw v (p.2.map Sum.inl)).map fun q => F.val L q.1 i 0 * F.val L q.2 i 0).sum * L.dw v i +
      ((p.1.vjpMom F.fw (p.2.map Sum.inl)).map fun t => F.mt L t i).sum) := fun p hp =>
    Finset.sum_congr rfl fun i _ => chain hT i p.1 (cots_fe_diff hd c p hp) (p.2.map Sum.inl)
  rw [S, List.map_congr_left hp, list_sum_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [list_sum_add, list_sum_sum, list_sum_mul]
  rfl

lemma val_adRow (a : Tag) (i : Fin n) (s : ℝ) :
    F.val L (F.adRow a) i s = ∑ c, ((F.cots c).map fun p => F.val L (p.1.vjpRow F.fw a (p.2.map Sum.inl)) i s).sum := by
  unfold val adRow
  rw [Net.reW_sum]
  refine Eq.trans ?_ ((Fintype.equivFin Tag).symm.sum_comp (fun c =>
    ((F.cots c).map fun p => F.val L (p.1.vjpRow F.fw a (p.2.map Sum.inl)) i s).sum))
  refine Finset.sum_congr rfl fun c _ => ?_
  rw [Net.reW_sum]
  exact sum_get (F.cots _) (fun p => F.val L (p.1.vjpRow F.fw a (p.2.map Sum.inl)) i s)

lemma vOuter_eq (v : Vec) (i : Fin n) : F.net.vOuterW L.W L.w v i = ∑ c, F.Yc L c v i := by
  show ∑ p : Fin (F.vpairs v).length, F.net.reW L.W L.w ((F.vpairs v).get p).1 i *
    F.net.reW L.W L.w ((F.vpairs v).get p).2 i = _
  rw [sum_get (F.vpairs v) (fun q => F.net.reW L.W L.w q.1 i * F.net.reW L.W L.w q.2 i)]
  simp only [vpairs, sum_flatten_map, List.map_map, Yc, val_zero]
  rw [← Fin.sum_univ_def]
  refine Eq.trans (Finset.sum_congr rfl fun c _ => ?_) ((Fintype.equivFin Tag).symm.sum_comp (fun c => ((F.cots c).map fun p => ((p.1.vjpVec F.fw v (p.2.map Sum.inl)).map
    fun q => F.net.reW L.W L.w q.1 i * F.net.reW L.W L.w q.2 i).sum).sum))
  simp only [Function.comp_apply, sum_flatten_map, List.map_map, Function.comp_def]

lemma Mc_eq (hwf : F.WF) (hn : 0 < n) (c : Tag) : ∑ i, F.Mc L c i = n * F.Zc L c := by
  have hn' : (n : ℝ) ≠ 0 := by positivity
  have hZ : F.Zc L c = ∑ j : Fin (F.nmt c), (∑ i, F.mt L (F.term c j) i) / n :=
    Finset.sum_congr rfl fun j _ => by
      rw [mval_pm hwf c j 0]
      simp only [mt, ← Finset.sum_mul, ← Finset.mul_sum]
      ring
  have hmap : ∀ p ∈ F.cots c, ∑ i, ((p.1.vjpMom F.fw (p.2.map Sum.inl)).map fun t => F.mt L t i).sum =
      ((p.1.vjpMom BTag.fw p.2).map fun t0 => ∑ i, F.mt L (t0.map Sum.inl) i).sum := fun p _ => by
    rw [show p.1.vjpMom F.fw (p.2.map Sum.inl) = (p.1.vjpMom BTag.fw p.2).map (MomTerm.map Sum.inl) from
      FE.vjpMom_map Sum.inl p.1 p.2, ← list_sum_sum, List.map_map]
    rfl
  rw [hZ, ← Finset.sum_div, mul_div_cancel₀ _ hn']
  calc ∑ i, F.Mc L c i
      = ((F.cots c).map fun p => ∑ i, ((p.1.vjpMom F.fw (p.2.map Sum.inl)).map fun t => F.mt L t i).sum).sum :=
        (list_sum_sum _ _).symm
    _ = ((F.cots c).map fun p => ((p.1.vjpMom BTag.fw p.2).map fun t0 => ∑ i, F.mt L (t0.map Sum.inl) i).sum).sum := by
        rw [List.map_congr_left hmap]
    _ = ∑ j : Fin (F.nmt c), ∑ i, F.mt L (F.term c j) i := by
        refine Eq.trans ?_ (sum_get (F.momTerms c) (fun t0 => ∑ i, F.mt L (t0.map Sum.inl) i)).symm
        rw [momTerms, sum_flatten_map, List.map_map]
        rfl


/-! ### Moments, the matrix and vector gradients -/

lemma momT_of_ne_mom (hwf : F.WF) {c : Tag} (h : ∀ e e', F.ins c ≠ .mom e e') : F.momT L c = 0 := by
  rcases h' : F.ins c with ⟨k, e⟩ | e | ⟨e, e'⟩
  · simp [momT, show F.mval L (F.fw c) = fun _ => 0 from funext (mval_fwd hwf h')]
  · simp [momT, show F.mval L (F.fw c) = fun _ => 0 from funext (mval_row hwf h')]
  · exact absurd h' (h e e')

lemma yV_momT (hwf : F.WF) (hn : 0 < n) (c : Tag) :
    F.yV L c * F.momT L c = F.adMomV L c 0 * F.momT L c := by
  rcases h : F.ins c with ⟨k, e⟩ | e | ⟨e, e'⟩
  · rw [momT_of_ne_mom hwf (by simp [h]), mul_zero, mul_zero]
  · rw [momT_of_ne_mom hwf (by simp [h]), mul_zero, mul_zero]
  · rw [yV_mom hwf hn h]

lemma adMomV_sum : ∑ c, F.adMomV L c 0 * F.momT L c =
    ∑ q, F.dℓ q (fun r => F.mval L (F.fw (F.loss r)) 0) * F.momT L (F.loss q) + ∑ c, F.Zc L c := by
  unfold adMomV Zc
  simp only [add_mul, Finset.sum_add_distrib, Finset.sum_mul]
  congr 1
  · rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun q _ => ?_
    simp [ite_mul]
  · rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun c _ => ?_
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun j _ => ?_
    simp [ite_mul]

variable (F L)

/-- The part of n√n ∂L/∂W_k coming from the forward use c. -/
def mterm (k : Mat) (c : Tag) (i j : Fin n) : ℝ :=
  match F.ins c with
  | .fwd k' e => if k' = k then F.adV L c i * F.val L (e.toRE F.fw) j 0 else 0
  | _ => 0

variable {F L}

lemma mOuter_eq (k : Mat) (i j : Fin n) : F.net.mOuterW L.W L.w k i j = ∑ c, F.mterm L k c i j := by
  show ∑ p : Fin (Fintype.card Tag), F.net.reW L.W L.w ((F.gmgrad k).l p) i * F.net.reW L.W L.w ((F.gmgrad k).r p) j = _
  refine Eq.trans ((Fintype.equivFin Tag).symm.sum_comp (fun c =>
    F.net.reW L.W L.w (match F.ins c with
      | .fwd k' _ => (if k' = k then .row (.inl (.ad c)) else .cst 0)
      | _ => .cst 0) i *
    F.net.reW L.W L.w (match F.ins c with
      | .fwd _ e => e.toRE F.fw
      | _ => .cst 0) j)) ?_
  refine Finset.sum_congr rfl fun c _ => ?_
  rcases h : F.ins c with ⟨k', e⟩ | e | ⟨e, e'⟩
  · by_cases hk : k' = k
    · simp [mterm, h, hk, adV, ← val_zero]
    · simp [mterm, h, hk, Net.reW_cst]
  · simp [mterm, h, Net.reW_cst]
  · simp [mterm, h, Net.reW_cst]

lemma mterm_sum (hn : 0 < n) (c : Tag) :
    ∑ k, ∑ i, ∑ j, F.mterm L k c i j / (n * Real.sqrt n) * L.dW k i j = F.gV L c / n := by
  rcases h : F.ins c with ⟨k', e⟩ | e | ⟨e, e'⟩
  · have h1 : ∑ k, ∑ i, ∑ j, F.mterm L k c i j / (n * Real.sqrt n) * L.dW k i j =
        ∑ i, ∑ j, F.mterm L k' c i j / (n * Real.sqrt n) * L.dW k' i j :=
      Finset.sum_eq_single k' (fun k _ hk => by simp [mterm, h, Ne.symm hk]) (fun hh => absurd (mem_univ _) hh)
    rw [h1, gV_fwd h]
    simp only [Finset.sum_div]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
    have : (n : ℝ) ≠ 0 := by positivity
    have : Real.sqrt n ≠ 0 := by positivity
    simp only [mterm, h, ite_true]
    field_simp
  · simp [mterm, h, gV_row h]
  · simp [mterm, h, gV_mom h]

lemma mOuter_sum (hn : 0 < n) :
    ∑ k, ∑ i, ∑ j, F.net.mOuterW L.W L.w k i j / (n * Real.sqrt n) * L.dW k i j = (∑ c, F.gV L c) / n := by
  simp only [mOuter_eq, Finset.sum_div, Finset.sum_mul]
  have sum4 : ∀ (f : Mat → Fin n → Fin n → Tag → ℝ),
      ∑ a, ∑ b, ∑ c, ∑ d, f a b c d = ∑ d, ∑ a, ∑ b, ∑ c, f a b c d := fun f => by
    rw [Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => Finset.sum_comm,
      Finset.sum_congr rfl fun a _ => Finset.sum_comm, Finset.sum_comm]
  rw [sum4]
  exact Finset.sum_congr rfl fun c _ => mterm_sum hn c

lemma adRow_rowT (hwf : F.WF) (a : Tag) (i : Fin n) :
    F.val L (F.adRow a) i 0 * F.rowT L a i = F.adV L a i * F.rowT L a i := by
  rcases h : F.ins a with ⟨k, e⟩ | e | ⟨e, e'⟩
  · rw [adV, val_ad_fwd hwf h]
  · rw [adV, val_ad_row hwf h]
  · rw [rowT, show F.val L (.row (F.fw a)) i = fun _ => 0 from funext (val_row_mom hwf h i)]
    simp

/-- The tangent of the loss along the line. -/
lemma hasDerivAt_loss (hwf : F.WF) (hd : F.Diff) :
    HasDerivAt (fun s : ℝ => F.lossW (L.W + s • L.dW) (L.w + s • L.dw))
      (∑ q, F.dℓ q (fun r => F.mval L (F.fw (F.loss r)) 0) * F.momT L (F.loss q)) 0 := by
  have hT := diffble (L := L) hwf hd
  have hm : HasDerivAt (fun s q => F.mval L (F.fw (F.loss q)) s) (fun q => F.momT L (F.loss q)) 0 :=
    hasDerivAt_pi.2 fun q => (hT.2 _).hasDerivAt
  exact ((hd.2 (fun q => F.mval L (F.fw (F.loss q)) 0)).comp_hasDerivAt (0 : ℝ) hm).congr_deriv (by simp)


lemma sum3 {α β γ : Type} [Fintype α] [Fintype β] [Fintype γ] (f : α → β → γ → ℝ) :
    ∑ a, ∑ b, ∑ c, f a b c = ∑ c, ∑ b, ∑ a, f a b c := by
  rw [Finset.sum_congr rfl fun a _ => Finset.sum_comm, Finset.sum_comm]
  exact Finset.sum_congr rfl fun c _ => Finset.sum_comm

lemma final_alg {n Q G B R Z : ℝ} (hn : n ≠ 0) (h : R + n * (Q + Z) = G + (R + B + n * Z)) : Q = G / n + B / n := by
  rw [← add_div, eq_div_iff hn]
  linarith

/-- The generated gradients are the gradient of the loss at every width: along any line of parameters, the loss
    changes at the rate Σ gradient · direction, the matrix gradient n√n ∂L/∂W_k being `mOuterW` and the vector one
    n ∂L/∂w_v being `vOuterW`. -/
theorem hasDerivAt_lossW (hwf : F.WF) (hd : F.Diff) {n : ℕ} (hn : 0 < n)
    (W dW : Mat → Fin n → Fin n → ℝ) (w dw : Vec → Fin n → ℝ) :
    HasDerivAt (fun s : ℝ => F.lossW (W + s • dW) (w + s • dw))
      ((∑ k, ∑ i, ∑ j, F.net.mOuterW W w k i j / (n * Real.sqrt n) * dW k i j) +
        ∑ v, ∑ i, F.net.vOuterW W w v i / n * dw v i) 0 := by
  let L : Line Mat Vec n := ⟨W, dW, w, dw⟩
  refine (hasDerivAt_loss (L := L) hwf hd).congr_deriv ?_
  have hn' : (n : ℝ) ≠ 0 := by positivity
  have hid : ∑ c, ((∑ i, F.adV L c i * F.rowT L c i) + n * (F.yV L c * F.momT L c)) =
      ∑ c, (F.gV L c + F.S L c) := Finset.sum_congr rfl fun c _ => id1 hwf hd hn c
  have hS : ∑ c, F.S L c = ∑ a, ∑ i, F.adV L a i * F.rowT L a i +
      ∑ v, ∑ i, F.net.vOuterW W w v i * dw v i + n * ∑ c, F.Zc L c := by
    simp only [S_eq hwf hd, Finset.sum_add_distrib]
    congr 1
    congr 1
    · rw [sum3]
      refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun i _ => ?_
      rw [← Finset.sum_mul, ← adRow_rowT hwf a i, val_adRow]
      rfl
    · rw [sum3]
      refine Finset.sum_congr rfl fun v _ => Finset.sum_congr rfl fun i _ => ?_
      rw [← Finset.sum_mul]
      exact congrArg (· * dw v i) (vOuter_eq (L := L) v i).symm
    · rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun c _ => Mc_eq hwf hn c
  have hyz : ∑ c, F.yV L c * F.momT L c = ∑ q, F.dℓ q (fun r => F.mval L (F.fw (F.loss r)) 0) * F.momT L (F.loss q) +
      ∑ c, F.Zc L c := by
    rw [← adMomV_sum]
    exact Finset.sum_congr rfl fun c _ => yV_momT hwf hn c
  have hV : ∑ v, ∑ i, F.net.vOuterW W w v i / n * dw v i = (∑ v, ∑ i, F.net.vOuterW W w v i * dw v i) / n := by
    simp only [Finset.sum_div]
    exact Finset.sum_congr rfl fun v _ => Finset.sum_congr rfl fun i _ => by ring
  have hM : ∑ k, ∑ i, ∑ j, F.net.mOuterW W w k i j / (n * Real.sqrt n) * dW k i j = (∑ c, F.gV L c) / n :=
    mOuter_sum (L := L) hn
  rw [hM, hV]
  simp only [Finset.sum_add_distrib, ← Finset.mul_sum] at hid
  rw [hS, hyz] at hid
  exact final_alg hn' hid

end FNet

end TensorEngine.Programs.AdamNet
