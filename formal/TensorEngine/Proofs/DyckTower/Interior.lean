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

lemma opening (ho : U.Opp i j) (hj : j ∈ W.route) (hi : i ∈ W.route) :
    colOf (W.rows n Z) i = rms (W.feed n Z i) • colOf Z i := by
  apply freshColumn W.simple Z (W.before hi)
  intro t ht he
  obtain ⟨hm,htr⟩ := (cls_eq_opp_iff ..).mp ho.2
  obtain ⟨hm',htr'⟩ := (cls_eq_opp_iff ..).mp he
  apply False.elim
  apply W.simple j (W.before hj) t (ht.trans ho.1)
  exact (cls_eq_iff ..).mpr ⟨hm'.trans hm, by cases h : U.skeleton.tr i <;>
    simp [h] at htr htr' <;> simp [htr,htr']⟩

lemma freshStep (hi : i ∈ W.path) :
    colOf (W.rows n Z) i = rms (W.feed n Z i) • colOf Z i := by
  apply freshColumn W.simple Z (W.before (List.mem_append_right _ hi))
  intro t ht he
  apply W.feedZero
  have hm := ((cls_eq_opp_iff ..).mp he).1
  intro h
  rcases List.mem_append.mp h with h | h
  · exact W.clean i hi t h hm.symm
  exact ht.ne ((List.nodup_map_iff_inj_on (W.fresh.of_map _)).mp W.fresh t h i hi hm)

private lemma edgeFeed (h : [i,j] <:+: W.tree.chain) :
    W.feed n Z j = pad (Width n) (takeCol n (W.rows n Z) (U.skeleton.inputClass j) i) := by
  have hj := W.treeLe (h.subset (by simp : j ∈ [i,j]))
  rw [W.read n Z (h.trans (List.prefix_append _ W.path).isInfix)]
  simp only [hj, ite_true]
  rfl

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
    have he' : U.skeleton.inputClass t = o := by
      obtain ⟨hm,htr⟩ := (cls_eq_opp_iff ..).mp ht.2
      have hh := (U.causal _ _ hs).2.trans he
      cases h₁ : U.skeleton.tr t <;> cases h₂ : U.skeleton.tr s <;>
        simp_all [inputClass_eq, outputClass_eq]
    have hl : l.chain ++ [s] <:+: W.tree.chain := by
      apply List.IsInfix.trans _ h
      exact ⟨p.chain,[j],by simp [Derivation.chain]⟩
    have hp : p.chain ++ [t] <:+: W.tree.chain := by
      apply List.IsInfix.trans _ h
      obtain ⟨u,hu⟩ := headD l
      exact ⟨[],u ++ [s,j],by simp [Derivation.chain,hu]⟩
    have hsj : [s,j] <:+: W.tree.chain :=
      List.IsInfix.trans ⟨p.chain ++ l.chain,[],by simp [Derivation.chain]⟩ h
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
