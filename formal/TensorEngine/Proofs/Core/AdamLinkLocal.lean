/- One induction on the original SSA graph. The induction hypothesis is
   uniform over all stable coordinate maps, so a gather, contraction or
   predicate may use any of the checked local axes. -/
import TensorEngine.Core.AdamLink
import TensorEngine.Proofs.Core.AdamLinkEinsum
import TensorEngine.Proofs.Core.AdamLinkSoftmax
import TensorEngine.Proofs.Core.AdamLinkViews

noncomputable section
namespace TensorEngine.Core.AdamCompile.Link

open Term
variable {S : ℕ} {k : Kernel} {q : Query k S} {f : Floor} {t : Valued} {ε τ : ℝ}

lemma Program.earlier (p : Program k f t) :
    ∀ j < t.term.nodes.size, ∀ a ∈ (t.nd j).operands, a < j := by
  intro j hj
  have h := p.rules j hj
  simp only [check, Bool.and_eq_true, List.all_eq_true,decide_eq_true_eq] at h
  exact h.1.1.1

theorem Program.distinct (p : Program k f t) {j : ℕ} (hj : j < t.term.nodes.size) :
    (t.labelsOf j).Nodup := by
  have h := p.rules j hj
  simp only [check, Bool.and_eq_true,decide_eq_true_eq] at h
  exact h.1.1.2

def values (t : Valued) (ε τ : ℝ) (w : World q) : Values :=
  Jet.read t (w.env t ε τ) w.dir

private lemma ratio_local {C : Coords q} {ls ds : List ℕ} {l a b : ℕ}
    (p : Program k f t) (h : Aligned C ls) (hs : k.small l) (hl : l ∈ ls)
    (hb : b < t.term.nodes.size) (hn : t.nd b = .red ds [l] a true) (hv : t.val b = .how .sum)
    (hx : ∀ B : Coords q, Aligned B ls → Mass (fun w => values t ε τ w a (B w))) :
    Reg (fun w => quotient (values t ε τ w a (C w)) (values t ε τ w b (C w))) := by
  obtain ⟨i,hi,he⟩ := h l hl
  let z := fun (r : Fin (count S (k.axes l))) (w : World q) =>
    values t ε τ w a ((C w).set l r)
  have hz (r) : Mass (z r) := hx _ ((h.set hs r.isLt).sub fun _ hu => List.mem_cons_of_mem _ hu)
  have self (w) : z ⟨i,hi⟩ w = values t ε τ w a (C w) := by
    have eq : (C w).set l i = C w := by
      funext m
      by_cases hm : m = l
      · subst m
        rw [Coord.set_same,he,(little hs _).2,zero_add]
      · simp [Coord.set_apply,hm]
    simp [z,eq]
  have den (w : World q) : values t ε τ w b (C w) =
      ⟨∑ r, (z r w).x,∑ r, (z r w).d,true⟩ := by
    have hh : values t ε τ w b = Jet.step t (w.env t ε τ) w.dir (values t ε τ w) b :=
      Jet.fix t _ _ p.earlier hb
    rw [hh]
    simp only [Jet.step,Jet.extra,Valued.step,Jet.diff,hn,hv,ite_self,World.env,boxSum,
      (little hs _).1,oneSum,z]
  simp_rw [den]
  simpa only [self] using normalized z hz ⟨i,hi⟩

private lemma plain_stop {W : Type} [Scope W] {v : W → Jet} {a : Grade}
    (hv : Good ε v a) (ok : (a.reg || a == .peak) = true) :
    Reg (fun w => ⟨(v w).x,0,true⟩) := by
  refine ⟨?_,D.zero,fun _ => rfl⟩
  simp only [Bool.or_eq_true,beq_iff_eq] at ok
  rcases ok with h|rfl
  · exact (hv.reg h).val
  · exact hv

private lemma move_ok {v : World q → Values} {C : Coords q} {ls axes : List ℕ} {a j : ℕ}
    {act : Action} {d : Grade}
    (hc : Aligned C ls) (hn : t.nd j = .move ls [(a,axes,act)]) (ho : t.nodeOk j)
    (hm : motion k axes act) (hd : d.reg)
    (hx : ∀ B : Coords q, Aligned B (t.labelsOf a) → Good ε (fun w => v w a (B w)) d) :
    Good ε (fun w => ⟨readAt (t.pull (ext w.p k) j a axes act) (fun c => (v w a c).x) (C w),
      readAt (t.pull (ext w.p k) j a axes act) (fun c => (v w a c).d) (C w),true⟩) (keep d) := by
  simp only [Valued.nodeOk,hn,Bool.and_eq_true,List.all_eq_true,Bool.or_eq_true,List.contains_iff_mem] at ho
  obtain ⟨B,hb,hs⟩ := pull_local (n := j) hc hm ho.1.2 ho.2
  have H := hx B hs
  convert H.keep hd using 1
  funext w
  simp only [readAt,hb]
  exact (by have he := (H.reg hd).live w; rw [← he])

set_option maxHeartbeats 2500000 in
theorem Program.local (p : Program k f t) (he : Uses f ε) (τ : ℝ)
    {j : ℕ} (hj : j < t.term.nodes.size) (C : Coords q) (hc : Aligned C (t.labelsOf j)) :
    Good ε (fun w => values t ε τ w j (C w)) (p.grade j) := by
  induction j using Nat.strong_induction_on generalizing C with
  | h j ih =>
    have H := Program.rule k f t j p hj
    have ok := p.rules j hj
    simp only [check,Bool.and_eq_true] at ok
    have chk := ok.1.2
    have stepj (w : World q) : values t ε τ w j =
        Jet.step t (w.env t ε τ) w.dir (values t ε τ w) j := Jet.fix t _ _ p.earlier hj
    have prev (a) (ha : a ∈ (t.nd j).operands) := ih a (p.earlier j hj a ha)
      ((p.earlier j hj a ha).trans hj)
    have co (ls fn args) (h : t.nd j = .co ls fn args) (a) (ha : a ∈ args) :
        Good ε (fun w => values t ε τ w a (C w)) (p.grade a) := by
      apply prev a (by simp [h,Node.operands,ha])
      simp only [h,List.all_eq_true,List.contains_iff_mem] at chk
      simp only [Valued.labelsOf,h,Node.labels] at hc
      exact hc.sub (chk a ha)
    have red (ls a over add) (h : t.nd j = .red ls over a add)
        (B : Coords q) (hb : Aligned B (ls ++ over)) :
        Good ε (fun w => values t ε τ w a (B w)) (p.grade a) := by
      apply prev a (by simp [h,Node.operands])
      rw [h] at chk
      exact hb.sub (fun l hl => List.mem_append.mpr ((t.red_ok chk h).choose_spec.2.2 _ |>.mp hl))
    simp_rw [stepj]
    unfold Valued.labelsOf at hc
    generalize hg : p.grade j = d at H ⊢
    generalize hn : t.nd j = nd at H hc prev chk
    cases H <;> simp only [Node.labels] at hc <;>
      simp only [Jet.step,Jet.extra,Valued.step,Jet.diff,hn]
    case input h => exact input h hc
    case literal hv =>
      simp only [hv]
      exact literal he _
    case buffer hv h =>
      simp only [hv,World.env,World.dir,Dir.single]
      exact buffer h
    case factor hv =>
      simp only [hv,World.env,World.dir,Dir.single]
      exact ⟨τ,fun _ => rfl⟩
    case masked => exact fun _ => rfl
    case pred hv ix =>
      obtain ⟨u,hu,lh⟩ := t.pred_ok chk hn
      rw [hv] at hu
      cases hu
      obtain ⟨r,hr⟩ := ix_fixed ix (hc.sub lh)
      simp only [hv,World.env,hr]
      exact ⟨_,fun _ => rfl⟩
    case stop ok' =>
      exact plain_stop (prev _ (by simp [Node.operands]) C (hc.sub (t.stop_ok chk hn))) ok'
    case move ok' hm =>
      exact move_ok (v := values t ε τ) hc hn chk hm ok' (prev _ (by simp [Node.operands]))
    case ein ls args ok' hs =>
      refine ein hc hs args (values t ε τ) (fun i hi B hB => ?_)
      apply Good.reg (a := p.grade i) (ε := ε) _ (List.all_eq_true.mp ok' i hi)
      apply prev i hi
      apply hB.sub
      intro l hl
      by_cases hl' : l ∈ ls
      · exact List.mem_append_left _ hl'
      exact List.mem_append_right _ ((t.mem_summed).mpr ⟨⟨i,hi,hl⟩,hl'⟩)
    case sum ls a over hv hs ok' =>
      simp only [hv,ite_self]
      simpa only [Bool.false_eq_true,ite_false,div_one,World.env] using
        reduce hc hs (fun w => values t ε τ w a) (red _ _ _ _ hn) ok' false
    case mean ls a over hv hs ok' =>
      simp only [hv,ite_self]
      exact reduce hc hs (fun w => values t ε τ w a) (red _ _ _ _ hn) ok' true
    case max ls a l hv hs ok' =>
      by_cases ev : t.evaluable
      · simp only [hv,ev,ite_true]
        exact peak hc hs (fun w c => (values t ε τ w a c).x)
          (fun B hB => ((red _ _ _ _ hn B hB).visible ok').val)
      · simp only [hv,ite_eq_right ev]
        exact masked_peak hc hs (fun w c => values t ε τ w a c)
          (fun B hB => (red _ _ _ _ hn B hB).visible ok')
    case den => trivial
    all_goals
      have args := co _ _ _ hn
      simp only [List.mem_cons,List.not_mem_nil,or_false] at args
    case add ha hb => exact plus (args _ (Or.inl rfl)) (args _ (Or.inr rfl)) ha hb
    case mul ha hb =>
      refine times (args _ (Or.inl rfl)) (args _ (Or.inr rfl)) ha hb (same := _ == _) ?_
      simp only [beq_iff_eq]
      rintro rfl
      rfl
    case sub ha hb => exact minus (args _ (Or.inl rfl)) ((args _ (Or.inr rfl)).reg hb) ha
    case neg ha => exact negative (args _ rfl) ha
    case sq ha => exact square ((args _ rfl).reg ha)
    case sqrt ha => exact Link.root he.1 (ha ▸ args _ rfl)
    case rsqrt ha => exact inverseRoot he.1 (ha ▸ args _ rfl)
    case div ha hb => exact divide (args _ (Or.inl rfl)) ha (args _ (Or.inr rfl)) hb
    case inv ha hb =>
      have Y := args _ (Or.inr rfl)
      rw [hb] at Y
      exact quotient_reg ((args _ (Or.inl rfl)).reg ha) Y.1 Y.2
    case pow ha hb =>
      obtain ⟨u,hu⟩ := (args _ (Or.inl rfl)).fixed (by cases h : p.grade _ <;> simp_all [Grade.pos,Grade.fixed])
      obtain ⟨v,hv⟩ := (args _ (Or.inr rfl)).fixed hb
      exact ⟨u ^ v,fun w => by simp [Fn.ofName,Fn.apply,Fn.partial,List.zipIdx,hu w,hv w]⟩
    case sin ha =>
      obtain ⟨u,hu⟩ := (args _ rfl).fixed ha
      exact ⟨Real.sin u,fun w => by simp [Fn.ofName,Fn.apply,Fn.partial,List.zipIdx,hu w]⟩
    case cos ha =>
      obtain ⟨u,hu⟩ := (args _ rfl).fixed ha
      exact ⟨Real.cos u,fun w => by simp [Fn.ofName,Fn.apply,Fn.partial,List.zipIdx,hu w]⟩
    case select ha hb hc' =>
      exact branching (args _ (Or.inl rfl)) (args _ (.inr (.inl rfl))) (args _ (.inr (.inr rfl))) ha hb hc'
    case hide ha hb hc' =>
      have Z := args _ (.inr (.inr rfl))
      rw [hc'] at Z
      exact hide (args _ (Or.inl rfl)) ((args _ (.inr (.inl rfl))).reg hb) Z ha
    case exp ha => exact exp_mass ((args _ rfl).visible ha)
    case ratio ls a b l ds ha hb hv hs hl =>
      change Reg (fun w => quotient (values t ε τ w a (C w)) (values t ε τ w b (C w)))
      refine ratio_local p hc hs hl ((p.earlier j hj b (by simp [hn,Node.operands])).trans hj)
        hb hv (fun B hB => ?_)
      simp only [List.all_eq_true,List.contains_iff_mem] at chk
      have X := prev a (by simp [Node.operands]) B (hB.sub (chk a (by simp)))
      rw [ha] at X
      exact X
    case id a ha =>
      have X := args _ rfl
      convert X using 1
      funext w
      simp [Fn.ofName,Fn.apply,Fn.partial,List.zipIdx]
      exact (by have ee := (X.reg ha).live w; rw [← ee])

/-- Neither the grade nor the location of the bound leaf is a hypothesis.
    Follow the references of any checked shifted inverse root. -/
theorem Program.floor_source (p : Program k f t) {j a u v l : ℕ} {ls ds : List ℕ}
    (hj : j < t.term.nodes.size) (hr : t.nd j = .co ls "rsqrt" [a])
    (hs : t.nd a = .co ds "add" [u,v]) (hl : l ∈ [u,v]) (hn : t.nd l = .leaf []) :
    (t.val l = .buffer ∧ f = .runtime) ∨
      ∃ q, t.val l = .lit q ∧ ∀ ε, Uses f ε → (ofRat q : ℝ) = ε := by
  have ha := (p.earlier j hj a (by simp [hr,Node.operands])).trans hj
  have hlt := (p.earlier a ha l (by rw [hs]; exact hl)).trans ha
  have tag : p.grade a = .raised := by
    have H := Program.rule k f t j p hj
    generalize t.nd j = n at H hr
    generalize p.grade j = d at H
    cases H <;> simp at hr
    grind
  have pair : plusType (p.grade u) (p.grade v) = .raised := by
    have H := Program.rule k f t a p ha
    generalize t.nd a = n at H hs
    generalize e : p.grade a = d at H tag
    cases H <;> simp at hs
    grind
  have ltg : p.grade l = .nn ∨ p.grade l = .floor := by
    unfold plusType at pair
    split at pair
    · rename_i h
      simp only [Bool.or_eq_true,Bool.and_eq_true,beq_iff_eq] at h
      simp only [List.mem_cons] at hl
      grind
    · split at pair <;> contradiction
  have H := Program.rule k f t l p hlt
  rw [hn] at H
  generalize p.grade l = d at H ltg
  cases H with
  | factor => simp at ltg
  | buffer hv h =>
    exact Or.inl ⟨hv,by cases f <;> first | rfl | contradiction⟩
  | literal hv =>
    refine Or.inr ⟨_,hv,fun ε he => literal_floor he _ ?_⟩
    exact ltg.resolve_left (by cases f <;> simp only [litType,beq_iff_eq] <;> split_ifs <;> simp)

end TensorEngine.Core.AdamCompile.Link
