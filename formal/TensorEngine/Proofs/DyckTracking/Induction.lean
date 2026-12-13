/- P479 H_k: ordinary and signed tracking and null-set avoidance on every class. -/
import TensorEngine.Proofs.DyckTracking.Adaptive
import TensorEngine.Proofs.DyckTracking.Support

open MeasureTheory ProbabilityTheory Finset Filter Real
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k t : ℕ} {R : ℝ} {U : Usage C M}
local notation "outC" => U.skeleton.outputClass k
local notation "inC" => U.skeleton.inputClass k

private lemma tracks_empty (U : Usage C M) (K : ℕ) (R : ℝ) : Tracks U K R 0 := by
  have he (i : Region U K R) : laws U K R 0 i = Measure.dirac Fin.elim0 := rfl
  refine ⟨?_,fun _ _ hj => (Nat.not_lt_zero _ hj).elim,?_⟩
  · intro a I _ v hv A hA p F hf ε he'
    refine Eventually.of_forall fun x j => ?_
    have hrow (i) : rows x i = Fin.elim0 := Subsingleton.elim _ _
    simp only [follows,emp,pop,he,integral_dirac,hrow,
      winAvg_const (x.i.val.property a) (le_outerWidth _ _), sub_self,abs_zero]
    positivity
  · intro a F hm hr hz
    refine Eventually.of_forall fun x j _ => ?_
    have h := hz x.i
    rw [he] at h
    rw [Subsingleton.elim (rows x j) Fin.elim0]
    exact (ae_dirac_iff (measurableSet_eq_fun (hm x.i) measurable_const)).mp h

private lemma advance_all (H : Step U K R k t) (a : C) :
    Plain U K R (k+1) a ∧ Avoids U K R (k+1) a ∧
    ∀ j < k+1, U.skeleton.outputClass j = a → U.partners j = ∅ → Signed U K R (k+1) a j := by
  by_cases hs : Skip U K R k a
  · exact ⟨skip_plain H hs,skip_avoid H hs,fun _ => skip_signed H hs⟩
  obtain rfl : a = outC := of_not_not fun h => hs (skip_other h)
  obtain ⟨b⟩ := H.cases.resolve_right (fun hz => hs (H.skip_zero hz))
  refine ⟨live_plain H b,live_avoid H b,fun j hj ha h0 => ?_⟩
  rcases Nat.lt_succ_iff_lt_or_eq.mp hj with hj | he
  · exact live_signed H b hj ha h0
  · subst j
    exact live_opening H b h0

theorem dyck_tracks (h : Admissible U K) (hR : 0 ≤ R) (hk : k ≤ K) : Tracks U K R k := by
  induction k with
  | zero => exact tracks_empty U K R
  | succ k ih =>
    obtain ⟨t,ht⟩ : ∃ t, Link U k t := by
      rcases (U.partners k).eq_empty_or_nonempty with he | ⟨t,ht⟩
      · exact ⟨k,.inl ⟨rfl,he⟩⟩
      · exact ⟨t,.inr (U.mem_partners.mp ht)⟩
    have H := advance_all (show Step U K R k t from ⟨h,ht,hk,hR,ih (Nat.le_of_succ_le hk)⟩)
    exact ⟨fun a => (H a).1,fun a => (H a).2.2,fun a => (H a).2.1⟩

end TensorEngine.DyckTracking
