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
      simp only [vjpMom, List.mem_flatten, List.mem_ofFn, Set.mem_range] at ht
      obtain ⟨_, ⟨i, rfl⟩, ht⟩ := ht
      exact vjpMom_b (es i) ē (h i) t ht
  | .scl σ dσ ms e, ē, h, t, ht => by
      simp only [vjpMom, List.mem_append, List.mem_ofFn, Set.mem_range] at ht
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
      simp only [vjpMom, List.mem_flatten, List.mem_ofFn, Set.mem_range] at ht
      obtain ⟨_, ⟨i, rfl⟩, ht⟩ := ht
      exact vjpMom_reads hf (es i) ē h t ht
  | .scl σ dσ ms e, ē, h, t, ht => by
      simp only [vjpMom, List.mem_append, List.mem_ofFn, Set.mem_range] at ht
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
    simp only [grk, fw]
    omega
  · have := F.rk_lt_R ((Fintype.equivFin Tag).symm c)
    refine RE.map_reads _ (cots_reads _ (B := F.grk (.inl (.ad a))) ?_ _ hp)
    simp only [grk]
    omega

lemma adMom_reads (hwf : F.WF) (b : Tag) : (F.adMom b).Reads fun g => F.grk g < F.grk (.inl (.ad b)) := by
  have hb := F.rk_lt_R b
  have hf : ∀ x, F.grk (F.fw x) < F.grk (.inl (.ad b)) := fun x => by
    have := F.rk_lt_R x
    simp only [grk, fw]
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
  | cons a l ih => simp [Fin.sum_univ_succ, ih]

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
  | .vmul v e, hd, h => by
      have h1 : DifferentiableAt ℝ (fun s => L.w v i + s * L.dw v i) 0 := by
        simpa [val_vpar] using (hasDerivAt_vpar (F := F) (L := L) v i).differentiableAt
      exact h1.mul (diffAt hu hm i e hd h)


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
      simp [FE.vjpRow, FE.vjpVec, FE.vjpMom, val_cst, sum_ite_list, ite_mul, val_vpar, mul_comm]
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
        Finset.sum_ite_eq, Finset.mem_univ, if_true, val_vpar]
      linear_combination ih

end FNet

end TensorEngine.Programs.AdamNet
