import TensorEngine.Proofs.DyckTower.Root

open MeasureTheory ProbabilityTheory Finset Filter
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim.Tower

open Programs Programs.Measurable
open Real VardimReal VardimReal.Forward VardimRate
open GenX

namespace Witness

variable {C : Type} {M k r : ℕ} {U : Usage C M 0} (W : Witness U k r)

private lemma bit_sq (b : Bool) (x d s : ℝ) :
    bit b (d+s*x) * bit b (d+s*x) = (gate b d s).indicator 1 x := by
  cases b <;> simp [bit,gate,Set.indicator]

variable [Fintype C] [DecidableEq C] [Nonempty C] (n : PosProfile C) (Z : W.Array n)

private lemma path_eval (as : List ℕ) (i : ℕ) (b : Bool) (d s : ℝ)
    (he : i :: as <:+: W.route) (hp : as <:+: W.path) (hL : as.getLastD i = W.last)
    (hb : ∀ j l, as = j :: l → b = (j == W.first)) (hl : as = [] → b = false)
    (hrow : ∀ o, U.skeleton.outputClass i = o →
      takeCol n (W.rows n Z) o i = fun x => d + s * standardize b (takeCol n Z o i) x) :
    nonzero (takeCol n (W.rows n Z) W.out W.last) =
      readout (W.terminal n) (as.map fun j => n.1 (U.skeleton.inputClass j)) b d s
        (suffix U.skeleton.inputClass W.out n Z as b i) := by
  induction as generalizing i b d s with
  | nil =>
    change i = W.last at hL
    subst i
    rw [hl rfl] at hrow ⊢
    rw [hrow W.out rfl]
    rfl
  | cons j as ih =>
    have h : [i,j] <:+: W.route := (show [i,j] <:+: i :: j :: as from ⟨[],as,rfl⟩).trans he
    have hj := hp.subset (by simp : j ∈ j :: as)
    have ho := (U.causal _ _ (List.isChain_pair.mp (W.links.infix h))).2
    let o := U.skeleton.inputClass j
    let x := standardize b (takeCol n Z o i)
    have hq : rms (W.feed n Z j) = √(hits (gate b d s) x / n.1 o) := by
      rw [W.read n Z h]
      simp only [not_le.mpr (W.later hj), ite_false, ← hb j as rfl]
      rw [padRms (n.2 _) (le_outerWidth n.1 _)]
      change rms (fun l => bit b (takeCol n (W.rows n Z) o i l)) = _
      rw [hrow _ ho]
      simp only [rms,ip,bit_sq,hits,x,o]
    have ha : as <:+: W.path := (show as <:+: j::as from ⟨[j],[],by simp⟩).trans hp
    have he' : j :: as <:+: W.route := (show j :: as <:+: i :: j :: as from ⟨[i],[],by simp⟩).trans he
    have hne : ∀ a l, as = a::l → false = (a == W.first) := by
      rintro a l rfl
      have hlt : j < a := (List.pairwise_cons.mp (W.sorted.sublist
        (hp.trans (show W.path <:+: W.route from ⟨W.tree.chain,[],by simp [route]⟩)).sublist)).1 _ (by simp)
      have hpath := (List.pairwise_append.mp W.sorted).2.1
      have hle : W.first ≤ j := by
        rcases List.mem_cons.mp hj with hh | hh
        · exact hh.ge
        exact ((List.pairwise_cons.mp hpath).1 _ hh).le
      simp [ne_of_gt (hle.trans_lt hlt)]
    rw [List.getLastD_cons] at hL
    refine ih j false 0 (√(hits (gate b d s) x / n.1 o)) he' ha hL hne (fun _ => rfl) ?_
    intro c _
    rw [takeCol, W.freshStep n Z hj,hq]
    funext l
    rw [zero_add]
    rfl

lemma tests_eq (hm : 2 ≤ n.1 (U.skeleton.outputClass k)) :
    W.tests n (W.collect n Z) =
      ((∑ i, takeCol n (W.rows n Z) (U.skeleton.outputClass k) k i) /
        (n.1 (U.skeleton.outputClass k) : ℝ), nonzero (takeCol n (W.rows n Z) W.out W.last)) := by
  rw [W.actualMean n Z]
  refine Prod.ext rfl (Eq.symm ?_)
  exact W.path_eval n Z W.path k true (W.dHat n Z)
    (√(W.qHat n Z) * √(1 - (n.1 (U.skeleton.outputClass k):ℝ)⁻¹))
    ⟨W.tree.derive.chain,[],by simp [route,Refocusing.chain]⟩ (List.infix_refl _) rfl
    (by simp [path]) (by simp [path]) fun o ho => W.standardized n Z ho (ho ▸ hm)

end Witness

end TensorEngine.BorelFeedback.VarDim.Tower
