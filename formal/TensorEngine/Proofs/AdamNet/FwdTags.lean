/- The tags of the generated network by kind: only forward tags carry matrix uses of the forward instructions, only
   transposed-use tags carry backward uses, and the forward tags come first in the numbering. The adjoint row of a
   row that no row or moment reads reads only forward tags, transposed uses and moment adjoints, and no moment term
   targets an unread moment. -/
import TensorEngine.Proofs.AdamNet.FwdGrad
import TensorEngine.Proofs.AdamNet.Support
import TensorEngine.Proofs.AdamNet.Close

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet

open GenX

variable {Tag Mat Vec G : Type}

namespace FE

/-- The vector parameter v is not read. -/
def NoVpar (v : Vec) : FE Tag Vec → Prop
  | row _ => True
  | vpar v' => v' ≠ v
  | cst _ => True
  | sum es => ∀ i, NoVpar v (es i)
  | scl _ _ _ e => NoVpar v e
  | lip _ _ e => NoVpar v e
  | vmul v' e => v' ≠ v ∧ NoVpar v e

/-- No moment map occurs. -/
def NoScl : FE Tag Vec → Prop
  | row _ => True
  | vpar _ => True
  | cst _ => True
  | sum es => ∀ i, (es i).NoScl
  | scl .. => False
  | lip _ _ e => e.NoScl
  | vmul _ e => e.NoScl

variable [DecidableEq Tag] [DecidableEq Vec] {f : Tag → G}

omit [DecidableEq Tag] in
/-- An expression that does not read the vector parameter v pushes nothing to it. -/
lemma vjpVec_of_not {v : Vec} : ∀ (e : FE Tag Vec) (ē : RE G Vec), NoVpar v e → e.vjpVec f v ē = []
  | row _, _, _ => rfl
  | vpar v', _, h => by simp [vjpVec, show v' ≠ v from h]
  | cst _, _, _ => rfl
  | sum es, ē, h => by simp [vjpVec, vjpVec_of_not (es _) ē (h _)]
  | scl σ _ ms e, ē, h => vjpVec_of_not e (.scl σ (f ∘ ms) ē) h
  | lip _ p e, ē, h => vjpVec_of_not e (.bmul p (e.toRE f) ē) h
  | vmul v' e, ē, h => by simp [vjpVec, h.1, vjpVec_of_not e (.vmul v' ē) h.2]

omit [DecidableEq Tag] [DecidableEq Vec] in
/-- An expression without moment maps pushes nothing to the moments. -/
lemma vjpMom_of_not : ∀ (e : FE Tag Vec) (ē : RE G Vec), e.NoScl → e.vjpMom f ē = []
  | row _, _, _ => rfl
  | vpar _, _, _ => rfl
  | cst _, _, _ => rfl
  | sum es, ē, h => by simp [vjpMom, vjpMom_of_not (es _) ē (h _)]
  | scl .., _, h => h.elim
  | lip _ p e, ē, h => vjpMom_of_not e (.bmul p (e.toRE f) ē) h
  | vmul v e, ē, h => vjpMom_of_not e (.vmul v ē) h

omit [DecidableEq Tag] [DecidableEq Vec] in
lemma toRE_readsV {v : Vec} : ∀ e : FE Tag Vec, e.NoVpar v → (e.toRE f).ReadsV (· ≠ v)
  | row _, _ => trivial
  | vpar _, h => h
  | cst _, _ => trivial
  | sum es, h => fun i => toRE_readsV (es i) (h i)
  | scl _ _ _ e, h => toRE_readsV e h
  | lip _ _ e, h => toRE_readsV e h
  | vmul _ e, h => ⟨h.1, toRE_readsV e h.2⟩

omit [DecidableEq Vec] in
/-- A push to the row a reads no vector parameter but v if the cotangent does and the expression does not read v, or
    the expression does not read a. -/
lemma vjpRow_readsV {v : Vec} (a : Tag) :
    ∀ (e : FE Tag Vec) (ē : RE G Vec), e.Reads (· ≠ a) ∨ (e.NoVpar v ∧ ē.ReadsV (· ≠ v)) →
      (e.vjpRow f a ē).ReadsV (· ≠ v)
  | row b, ē, h => by
    unfold vjpRow
    split_ifs with hb
    · exact (h.resolve_left fun h => h hb).2
    · trivial
  | vpar _, _, _ => trivial
  | cst _, _, _ => trivial
  | sum es, ē, h => fun i => vjpRow_readsV a (es i) ē (h.imp (· i) fun h => ⟨h.1 i, h.2⟩)
  | scl σ _ ms e, ē, h => vjpRow_readsV a e _ (h.imp (·.2) id)
  | lip _ p e, ē, h => vjpRow_readsV a e _ (h.imp id fun h => ⟨h.1, toRE_readsV e h.1, h.2⟩)
  | vmul v' e, ē, h => vjpRow_readsV a e _ (h.imp id fun h => ⟨h.1.2, h.1.1, h.2⟩)

end FE

namespace Net

variable [Fintype Tag] [Fintype Vec] [Fintype Mat] {net : Net Tag Mat Vec} {T : ℕ} {Of : net.OuterFns}

lemma momR_zStar {b : Tag} {e e' : RE Tag Vec} (h : net.ins b = .mom e e') (ξ : Fin (net.K T) → ℝ) :
    net.momR (net.zStar T Of ξ) 0 b = net.mStar T Of (net.slot b 0) := by
  unfold momR
  rw [h]
  exact zStar_mom h 0 ξ

omit [Fintype Mat] in
lemma reR_bmul (u z : ℕ → ℝ) (t : ℕ) (p : NonSmooth.PExpr 1) (e e' : RE Tag Vec) :
    net.reR u z t (.bmul p e e') = p.eval ![net.reR u z t e] * net.reR u z t e' := rfl

omit [Fintype Mat] in
lemma reR_ite (u z : ℕ → ℝ) (t : ℕ) (P : Prop) [Decidable P] (e e' : RE Tag Vec) :
    net.reR u z t (if P then e else e') = if P then net.reR u z t e else net.reR u z t e' :=
  apply_ite (net.reR u z t) P e e'

end Net

namespace FNet

variable [Fintype Tag] [DecidableEq Tag] [DecidableEq Vec] [DecidableEq Mat] {F : FNet Tag Mat Vec}

/-- The generated network of a scaled forward network is the scaled generated network. -/
lemma net_scaleLr (F : FNet Tag Mat Vec) (η : ℝ) : (F.scaleLr η).net = F.net.scaleLr η := by
  have hg : (F.scaleLr η).grk = F.grk := by
    funext a
    rcases a with (a | a | a) | a <;> rfl
  have hi : (F.scaleLr η).gins = F.gins := by
    funext a
    rcases a with (a | a | a) | a <;> rfl
  have hm : (F.scaleLr η).gmgrad = F.gmgrad := rfl
  have hv : (F.scaleLr η).gvgrad = F.gvgrad := rfl
  unfold FNet.net Net.scaleLr
  simp only [hg, hi, hm, hv]
  rfl

/-- The matrix uses of the generated network are the forward instructions' uses. -/
lemma ins_fwd_eq {b : F.GTag} {k : Mat} {e : RE F.GTag Vec} (h : F.net.ins b = .fwd k e) :
    ∃ a e₀, b = F.fw a ∧ F.ins a = .fwd k e₀ ∧ e = e₀.toRE F.fw := by
  rcases b with (a | a | a) | ⟨a, j⟩ <;> simp only [net, gins] at h
  · rcases ha : F.ins a with ⟨k', e₀⟩ | e₀ | ⟨e₀, e₀'⟩ <;> simp only [ha, Ins.fwd.injEq, reduceCtorEq] at h
    obtain ⟨rfl, rfl⟩ := h
    exact ⟨a, e₀, rfl, ha, rfl⟩
  · rcases ha : F.ins a with _ | _ | _ <;> simp [ha] at h
  · rcases ha : F.ins a with _ | _ | _ <;> simp [ha] at h
  · cases h

/-- The backward uses of the generated network are the transposed uses of the forward uses. -/
lemma ins_bwd_eq {b : F.GTag} {k : Mat} {e : RE F.GTag Vec} (h : F.net.ins b = .bwd k e) :
    ∃ a e₀, b = .inl (.tu a) ∧ F.ins a = .fwd k e₀ ∧ e = .row (.inl (.ad a)) := by
  rcases b with (a | a | a) | ⟨a, j⟩ <;> simp only [net, gins] at h
  · rcases ha : F.ins a with _ | _ | _ <;> simp [ha] at h
  · rcases ha : F.ins a with _ | _ | _ <;> simp [ha] at h
  · rcases ha : F.ins a with ⟨k', e₀⟩ | e₀ | ⟨e₀, e₀'⟩ <;> simp only [ha, Ins.bwd.injEq, reduceCtorEq] at h
    obtain ⟨rfl, rfl⟩ := h
    exact ⟨a, e₀, rfl, ha, rfl⟩
  · cases h

omit [DecidableEq Tag] [DecidableEq Vec] [DecidableEq Mat] in
/-- Forward ranks are below every non-forward rank. -/
lemma rk_lt_grk {b : F.GTag} (hb : ∀ a', b ≠ F.fw a') (a : Tag) : F.N.rk a < F.grk b := by
  have := rk_lt_R (F := F) a
  rcases b with (a' | a' | a') | ⟨a', j⟩
  · exact absurd rfl (hb a')
  all_goals simp only [grk]; omega

/-- Forward tags come before every other tag. -/
lemma idx_fw_lt (a : Tag) {b : F.GTag} (hb : ∀ a', b ≠ F.fw a') : F.net.N.idx (F.fw a) < F.net.N.idx b :=
  F.net.N.mono _ _ (rk_lt_grk hb a)

/-- The rows of the generated network by kind. -/
lemma ins_row_eq {b : F.GTag} {e : RE F.GTag Vec} (h : F.net.ins b = .row e) :
    (∃ a e₀, b = F.fw a ∧ F.ins a = .row e₀ ∧ e = e₀.toRE F.fw) ∨
      (∃ a, b = .inl (.ad a) ∧ (∀ e e', F.ins a ≠ .mom e e') ∧ e = F.adRow a) ∨ ∃ a, b = .inl (.tu a) ∧ e = .cst 0 := by
  rcases b with (a | a | a) | ⟨a, j⟩ <;> simp only [net, gins] at h
  · rcases ha : F.ins a with _ | e₀ | _ <;> simp only [ha, Ins.row.injEq, reduceCtorEq] at h
    obtain rfl := h
    exact Or.inl ⟨a, e₀, rfl, ha, rfl⟩
  · rcases ha : F.ins a with _ | e₀ | _ <;> simp only [ha, Ins.row.injEq, reduceCtorEq] at h
    all_goals obtain rfl := h
    all_goals exact Or.inr (Or.inl ⟨a, rfl, by simp [ha], rfl⟩)
  · rcases ha : F.ins a with _ | e₀ | _ <;> simp only [ha, Ins.row.injEq, reduceCtorEq] at h
    all_goals obtain rfl := h
    all_goals exact Or.inr (Or.inr ⟨a, rfl, rfl⟩)
  · cases h

omit [DecidableEq Tag] [DecidableEq Vec] [DecidableEq Mat] in
/-- No moment term targets a tag that no instruction reads. -/
lemma term_b_ne {b : Tag} (h : ∀ c, (F.ins c).Reads (· ≠ b)) (c : Tag) (j : Fin (F.nmt c)) : (F.term c j).b ≠ b := by
  obtain ⟨p, hp, ht⟩ := mem_momTerms (List.get_mem (F.momTerms c) j)
  exact FE.vjpMom_tag p.1 p.2 (cots_reads (fun _ => id) (h c) p hp) _ ht

omit [DecidableEq Vec] [DecidableEq Mat] in
/-- The adjoint row of a row that no row or moment reads reads P and no vector parameter but v, if the forward tags
    and transposed uses are in P and the forward uses read no v. -/
lemma adRow_closed {P : F.GTag → Prop} {v : Vec} (hf : ∀ a, P (F.fw a)) (htu : ∀ a, P (.inl (.tu a))) (a : Tag)
    (hr : ∀ c e, F.ins c = .row e → e.Reads (· ≠ a))
    (hm : ∀ c e e', F.ins c = .mom e e' → e.Reads (· ≠ a) ∧ e'.Reads (· ≠ a))
    (hN : ∀ c k e, F.ins c = .fwd k e → e.NoVpar v) : (F.adRow a).Reads P ∧ (F.adRow a).ReadsV (· ≠ v) := by
  have h : ∀ c, ∀ p ∈ F.cots c, p.1.Reads (· ≠ a) ∨
      (p.1.NoVpar v ∧ (p.2.map (Sum.inl : BTag Tag → F.GTag)).Reads P ∧
        (p.2.map (Sum.inl : BTag Tag → F.GTag)).ReadsV (· ≠ v)) := by
    intro c p hp
    rcases hi : F.ins c with ⟨k, e⟩ | e | ⟨e, e'⟩
    · obtain rfl := List.mem_singleton.1 (cots_fwd hi ▸ hp)
      exact Or.inr ⟨hN c k e hi, htu c, trivial⟩
    · obtain rfl := List.mem_singleton.1 (cots_row hi ▸ hp)
      exact Or.inl (hr c e hi)
    · rcases List.mem_cons.1 (cots_mom hi ▸ hp) with rfl | hp
      · exact Or.inl (hm c e e' hi).1
      · obtain rfl := List.mem_singleton.1 hp
        exact Or.inl (hm c e e' hi).2
  refine ⟨fun c i => ?_, fun c i => ?_⟩ <;> have := h _ _ (List.get_mem _ i)
  · exact this.elim (FE.vjpRow_reads_of_not _ _ _) fun h => FE.vjpRow_reads hf a _ _ h.2.1
  · exact FE.vjpRow_readsV a _ _ (this.imp id fun h => ⟨h.1, h.2.2⟩)

/-! ### The limit values of the adjoints -/

section Limit

variable [Fintype Vec] [Fintype Mat]

/-- **The step-0 limit rows of a family P that reads no v do not move with v's free init**: the forward uses are the
    uses that come before the transposed uses. -/
theorem reR0_indep_fw (hz : F.net.ZeroLr) (v : Vec) {P : F.GTag → Prop} (hP : F.net.RowClosed P (· ≠ v))
    (hf : ∀ a, P (F.fw a)) (hN : ∀ a k e, F.ins a = .fwd k e → e.NoVpar v) {T : ℕ} {Of : F.net.OuterFns}
    {e : RE F.GTag Vec} (he : e.Reads P) (heV : e.ReadsV (· ≠ v)) {ξ ξ' : Fin (F.net.K T) → ℝ}
    (hξ : ∀ j : Fin (F.net.K T), (j : ℕ) ≠ F.net.vslot v → ξ j = ξ' j) :
    F.net.reR (F.net.uStar T Of ξ) (F.net.zStar T Of ξ) 0 e =
      F.net.reR (F.net.uStar T Of ξ') (F.net.zStar T Of ξ') 0 e := by
  have hfwd : ∀ {b k e}, F.net.ins b = .fwd k e → ∃ a, b = F.fw a ∧ ∃ k e, F.ins a = .fwd k e := fun h => by
    obtain ⟨a, e₀, rfl, h, -⟩ := ins_fwd_eq h
    exact ⟨a, rfl, _, _, h⟩
  refine Net.reR0_indep hz v (Dt := fun b => ∃ a, b = F.fw a ∧ ∃ k e, F.ins a = .fwd k e) hP ?_ ?_ ?_ he heV hξ
  · rintro b k e ⟨a, rfl, -⟩ (h | h)
    · obtain ⟨a', e₀, h1, h2, rfl⟩ := ins_fwd_eq h
      obtain rfl : a = a' := BTag.fw.inj (Sum.inl.inj h1)
      exact ⟨hf _, FE.toRE_reads_all _ hf _, FE.toRE_readsV _ (hN _ _ _ h2)⟩
    · obtain ⟨a', -, h1, -⟩ := ins_bwd_eq h
      simp [fw] at h1
  · rintro b b' k e e' ⟨a, rfl, -⟩ (h | h) -
    · exact hfwd h.2
    · obtain ⟨a', -, h1, -⟩ := ins_bwd_eq h.1
      simp [fw] at h1
  · rintro b b' k e e' - (h | h) hlt
    · obtain ⟨a, rfl, -⟩ := hfwd h.1
      obtain ⟨a', -, rfl, -⟩ := ins_bwd_eq h.2
      exact absurd hlt (not_lt_of_gt (idx_fw_lt a (by simp)))
    · exact hfwd h.2

omit [Fintype Mat] in
lemma reR_adRow (u z : ℕ → ℝ) (t : ℕ) (a : Tag) :
    F.net.reR u z t (F.adRow a) =
      ∑ c, ((F.cots c).map fun p => F.net.reR u z t (p.1.vjpRow F.fw a (p.2.map Sum.inl))).sum := by
  unfold adRow
  rw [Net.reR_sum]
  refine Eq.trans ?_ ((Fintype.equivFin Tag).symm.sum_comp (fun c =>
    ((F.cots c).map fun p => F.net.reR u z t (p.1.vjpRow F.fw a (p.2.map Sum.inl))).sum))
  refine Finset.sum_congr rfl fun c _ => ?_
  rw [Net.reR_sum]
  exact Fin.sum_univ_fun_getElem (F.cots _) (fun p => F.net.reR u z t (p.1.vjpRow F.fw a (p.2.map Sum.inl)))

omit [Fintype Mat] in
/-- The limit adjoint row of a non-moment instruction: the pushes of every instruction's cotangents to it. -/
lemma reR_ad (hwf : F.WF) {a : Tag} (h : ∀ e e', F.ins a ≠ .mom e e') (u z : ℕ → ℝ) (t : ℕ) :
    F.net.reR u z t (.row (.inl (.ad a))) =
      ∑ c, ((F.cots c).map fun p => F.net.reR u z t (p.1.vjpRow F.fw a (p.2.map Sum.inl))).sum := by
  rcases h' : F.ins a with ⟨k, e⟩ | e | ⟨e, e'⟩
  · rw [Net.reR_row_row _ _ _ (net_wf hwf) (ins_ad_fwd h'), reR_adRow]
  · rw [Net.reR_row_row _ _ _ (net_wf hwf) (ins_ad_row h'), reR_adRow]
  · exact absurd h' (h e e')

omit [Fintype Mat] in
/-- The limit adjoint of a moment no moment term targets is its loss partial. -/
lemma reR_adMom (u z : ℕ → ℝ) (t : ℕ) {b : Tag} (hb : ∀ c j, (F.term c j).b ≠ b) :
    F.net.reR u z t (F.adMom b) =
      ∑ q, if F.loss q = b then F.dℓ q (fun r => F.net.momR z t (F.fw (F.loss r))) else 0 := by
  simp [adMom, Net.reR_sum, Fin.sum_univ_two, Net.reR_scl, Net.reR_cst, hb]

/-- **The limit moment of the adjoint of a loss moment no moment term targets is its loss partial.** -/
lemma mStar_ad (hreg : F.net.Reg) (hwf : F.WF) (T : ℕ) {b : Tag} {e e' : FE Tag Vec} (h : F.ins b = .mom e e')
    (hb : ∀ c j, (F.term c j).b ≠ b) (hl : ∀ q, ∃ e e', F.ins (F.loss q) = .mom e e') :
    F.net.mStar T (F.net.Ostar T) (F.net.slot (.inl (.ad b)) 0) =
      ∑ q, if F.loss q = b then F.dℓ q (fun r => F.net.mStar T (F.net.Ostar T) (F.net.slot (F.fw (F.loss r)) 0))
        else 0 := by
  have hm : ∀ ξ r, F.net.momR (F.net.zStar T (F.net.Ostar T) ξ) 0 (F.fw (F.loss r)) =
      F.net.mStar T (F.net.Ostar T) (F.net.slot (F.fw (F.loss r)) 0) := fun ξ r => by
    obtain ⟨e, e', h⟩ := hl r
    exact Net.momR_zStar (ins_fw_mom h) ξ
  rw [Net.mStar_int (net_wf hwf) hreg.pw (Net.outerPL_star T hreg.pw) (Net.NoAtom.of_reg hreg T _)
    (Net.slot_lt_K (Nat.zero_le T) _)]
  simp_rw [Net.psiR_mom (ins_ad_mom h), Net.reR_cst, one_mul, reR_adMom _ _ _ hb, hm]
  simp

end Limit

/-- Every forward use comes before every transposed use. -/
lemma idx_fwd_lt_bwd {b b' : F.GTag} {k k' : Mat} {e e' : RE F.GTag Vec} (h : F.net.ins b = .fwd k e)
    (h' : F.net.ins b' = .bwd k' e') : F.net.N.idx b < F.net.N.idx b' := by
  obtain ⟨a, -, rfl, -⟩ := ins_fwd_eq h
  obtain ⟨-, -, rfl, -⟩ := ins_bwd_eq h'
  exact idx_fw_lt a (by simp)

section Grads

variable {M : Type} [AddCommMonoid M]

omit [DecidableEq Tag] [DecidableEq Vec] in
/-- A sum over the pairs of matrix k's gradient is a sum over the tags: forward uses of k carry (ad a, input), every
    other tag the zero pair. -/
lemma sum_gmgrad (k : Mat) (f : RE F.GTag Vec → RE F.GTag Vec → M) (hf : ∀ r, f (.cst 0) r = 0) :
    ∑ c : Fin (Fintype.card Tag), f ((F.gmgrad k).l c) ((F.gmgrad k).r c) = ∑ a : Tag, match F.ins a with
      | .fwd k' e => if k' = k then f (.row (.inl (.ad a))) (e.toRE F.fw) else 0
      | _ => 0 := by
  refine Eq.trans ?_ ((Fintype.equivFin Tag).symm.sum_comp (fun a : Tag => match F.ins a with
      | .fwd k' e => if k' = k then f (.row (.inl (.ad a))) (e.toRE F.fw) else 0
      | _ => 0))
  refine sum_congr rfl fun c _ => ?_
  simp only [gmgrad]
  rcases F.ins ((Fintype.equivFin Tag).symm c) with ⟨k', e⟩ | _ | _
  · by_cases h : k' = k <;> simp [h, hf]
  all_goals simp [hf]

omit [DecidableEq Tag] [DecidableEq Mat] in
/-- A sum over the pairs of vector parameter v's gradient is a sum over the tags and the cotangents of their
    instructions. -/
lemma sum_gvgrad (v : Vec) (f : RE F.GTag Vec → RE F.GTag Vec → M) :
    ∑ i : Fin (F.vpairs v).length, f ((F.vpairs v).get i).1 ((F.vpairs v).get i).2 =
      ∑ a : Tag, ((F.cots a).map fun p => ((p.1.vjpVec F.fw v (p.2.map Sum.inl)).map fun q => f q.1 q.2).sum).sum := by
  simp only [List.get_eq_getElem]
  rw [Fin.sum_univ_fun_getElem (F.vpairs v) fun q => f q.1 q.2, vpairs]
  simp only [List.map_flatten, List.sum_flatten, List.map_map]
  refine Eq.trans ?_ ((Fintype.equivFin Tag).symm.sum_comp (fun a : Tag => ((F.cots a).map fun p =>
    ((p.1.vjpVec F.fw v (p.2.map Sum.inl)).map fun q => f q.1 q.2).sum).sum))
  rw [Fin.sum_univ_def]
  refine congrArg List.sum (List.map_congr_left fun c _ => ?_)
  simp only [Function.comp_apply, List.map_flatten, List.sum_flatten, List.map_map]
  rfl

end Grads

end FNet

end TensorEngine.Programs.AdamNet
