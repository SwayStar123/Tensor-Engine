import TensorEngine.Proofs.DyckTower.Route

open MeasureTheory ProbabilityTheory Finset Filter
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim.Tower

open Programs Programs.Measurable
open Real VardimReal VardimReal.Forward VardimRate
open GenX

variable {C : Type} [Fintype C] {M k r : ℕ} {U : Usage C M}
variable (n : PosProfile C) {K : ℕ} (E : Fin (Width n) → Row K)

/-- Extract a cropped innovation from the common independent array. -/
def takeCol (o : C) (i : ℕ) := crop (le_outerWidth n.1 o) (colOf E i)

/-- Reassociate the innovations of a Dyck block according to its tree. -/
def pack {j i : ℕ} : (D : Derivation U j i) → (o : C) → ((forest D).draws n o).Ω
  | .leaf _, o => takeCol n E o i
  | .node (s := s) _ _ l p, o => (pack p o, pack l (U.skeleton.inputClass s), takeCol n E o s)

lemma packFirst {j i : ℕ} (D : Derivation U j i) (o : C) :
    ((forest D).run n o (pack n E D o)).1 = takeCol n E o i := by
  induction D with
  | leaf => rfl
  | node _ _ _ _ _ ih => exact ih

namespace Witness

variable [DecidableEq C] [Nonempty C] (W : Witness U k r)
variable (Z : W.Array n) {i j : ℕ}

omit [Fintype C] [DecidableEq C] [Nonempty C] in
lemma noPrevious (ho : U.Opp i j) (hj : j < W.stop) (t : ℕ) (ht : t < i)
    (hm : U.skeleton.mat t = U.skeleton.mat i) : False := by
  obtain ⟨hm',ht'⟩ := (cls_eq_opp_iff ..).mp ho.2
  have hne : U.skeleton.tr t ≠ U.skeleton.tr i :=
    fun h => W.simple i (ho.1.trans hj) t ht ((cls_eq_iff ..).mpr ⟨hm,h⟩)
  apply W.simple j hj t (ht.trans ho.1)
  apply (cls_eq_iff ..).mpr
  exact ⟨hm.trans hm',by cases h : U.skeleton.tr i <;> simp [h] at hne ht' <;> simp [hne,ht']⟩

omit [Fintype C] [DecidableEq C] [Nonempty C] in
lemma cleanStep (hi : i ∈ W.path) (t : ℕ) (ht : t < i) (hm : U.skeleton.mat t = U.skeleton.mat i) :
    t ∉ W.route := by
  intro h
  rcases List.mem_append.mp h with h | h
  · exact W.clean i hi t h hm.symm
  exact ht.ne ((List.nodup_map_iff_inj_on (W.fresh.of_map _)).mp W.fresh t h i hi hm)

lemma opening (ho : U.Opp i j) (hj : j ∈ W.route) (hi : i ∈ W.route) :
    colOf (W.rows n Z) i = rms (W.feed n Z i) • colOf Z i := by
  apply freshColumn W.simple Z (W.before hi)
  intro t ht he
  exact (W.noPrevious ho (W.before hj) t ht ((cls_eq_opp_iff ..).mp he).1).elim

lemma freshStep (hi : i ∈ W.path) :
    colOf (W.rows n Z) i = rms (W.feed n Z i) • colOf Z i := by
  apply freshColumn W.simple Z (W.before (List.mem_append_right _ hi))
  intro t ht he
  exact W.feedZero n Z (W.cleanStep hi t ht ((cls_eq_opp_iff ..).mp he).1)

private lemma edgeFeed (h : [i,j] <:+: W.tree.chain) :
    W.feed n Z j = pad (Width n) (takeCol n (W.rows n Z) (U.skeleton.inputClass j) i) := by
  have hj := W.treeLe (h.subset (by simp : j ∈ [i,j]))
  rw [W.read n Z (h.trans (List.prefix_append _ W.path).isInfix)]
  simp only [hj, ite_true]
  rfl

omit [Fintype C] [DecidableEq C] [Nonempty C] in
lemma swapClass (ho : U.Opp i j) : U.skeleton.inputClass i = U.skeleton.outputClass j := by
  obtain ⟨hm,htr⟩ := (cls_eq_opp_iff ..).mp ho.2
  cases h₁ : U.skeleton.tr i <;> cases h₂ : U.skeleton.tr j <;> simp_all [inputClass_eq,outputClass_eq]

omit [Fintype C] [DecidableEq C] [Nonempty C] in
lemma parts {s t : ℕ} {hs : s ∈ U.reads j} {ht : U.Opp t s}
    {l : Derivation U s t} {p : Derivation U t i}
    (h : (Derivation.node hs ht l p).chain ++ [j] <:+: W.tree.chain) :
    l.chain ++ [s] <:+: W.tree.chain ∧ p.chain ++ [t] <:+: W.tree.chain ∧ [s,j] <:+: W.tree.chain := by
  obtain ⟨u,hu⟩ := headD l
  exact ⟨List.IsInfix.trans ⟨p.chain,[j],by simp [Derivation.chain]⟩ h,
    List.IsInfix.trans ⟨[],u ++ [s,j],by simp [Derivation.chain,hu]⟩ h,
    List.IsInfix.trans ⟨p.chain ++ l.chain,[],by simp [Derivation.chain]⟩ h⟩

lemma interior (D : Derivation U j i)
    (hf : colOf (W.rows n Z) i = rms (W.feed n Z i) • colOf Z i)
    (h : D.chain ++ [j] <:+: W.tree.chain) (o : C) (he : U.skeleton.inputClass j = o) :
    W.feed n Z j = pad (Width n)
      (rms (W.feed n Z i) • ((forest D).run n o (pack n Z D o)).2) := by
  induction D generalizing o with
  | @leaf j i _ =>
    subst o
    rw [W.edgeFeed n Z h]
    rw [takeCol, hf]
    rfl
  | @node j i s t hs ht l p ihl ihp =>
    have he' := (swapClass ht).trans ((U.causal _ _ hs).2.trans he)
    obtain ⟨hl,hp,hsj⟩ := W.parts h
    have hj := W.before (j := s) (List.mem_append_left _ (hsj.subset (by simp)))
    let x := ((forest p).run n o (pack n Z p o)).2
    let a := U.skeleton.inputClass s
    let y := ((forest l).run n a (pack n Z l a)).2
    have hx : W.feed n Z t = pad (Width n) (rms (W.feed n Z i) • x) := ihp hf hp o he'
    have htmem : t ∈ W.route := List.mem_append_left _ (hp.subset (by simp))
    have htopen := W.opening n Z ht (List.mem_append_left _ (hsj.subset (by simp))) htmem
    have hy : W.feed n Z s = pad (Width n) (rms (W.feed n Z t) • y) := ihl htopen hl a rfl
    have hc : colOf (W.rows n Z) s =
        (ip (colOf Z t) (W.feed n Z s) / rms (W.feed n Z t)) • W.feed n Z t +
        rms (W.feed n Z s) • perp (W.feed n Z t) (colOf Z s) :=
      Tower.returnColumn W.simple Z hj ht.1 ht.2
    rw [W.edgeFeed n Z hsj, he, takeCol, hc, hy, hx]
    have hz := unpad (n.2 o) (le_outerWidth n.1 o) (n.2 a) (le_outerWidth n.1 a)
      x y (colOf Z t) (colOf Z s) (show 0 ≤ rms (W.feed n Z i) from sqrt_nonneg _)
    change pad _ _ = pad _ (rms (W.feed n Z i) •
      Forest.close x ((forest l).run n a (pack n Z l a)).1 y (takeCol n Z o s))
    rw [packFirst]
    exact congrArg (pad (Width n)) hz

end Witness

end TensorEngine.BorelFeedback.VarDim.Tower
