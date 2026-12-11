-- owner: S-G5b
import TensorEngine.Proofs.ParamControlled.RankPreimages
import TensorEngine.Proofs.ParamControlled.Clamp

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate

variable {M : ℕ} (p : Spec M) {I : (ℕ → ℝ≥0∞) → Prop}

lemma global_to_local (hA : p.Global) : ClassALoc p := by
  sorry

lemma degMomentFree_clamped (hMF : DegMomentFree p.mat p.tr p.σ p.φ p.ψ p.K)
    {δ : ℝ} (hδ : 0 < δ) :
    DegMomentFree (p.clamped δ).mat (p.clamped δ).tr (p.clamped δ).σ
      (p.clamped δ).φ (p.clamped δ).ψ (p.clamped δ).K := by
  sorry

lemma exact_transfer_from_clamp (hI : RateIdeal I 2) {δ : ℝ} (hδ : 0 < δ)
    (hA : (p.clamped δ).Global)
    (he : ∀ u < p.K, (p.clamped δ).pivotStar u = 0 → ∃ β, ExactInI (p.clamped δ) I u β) :
    ∀ u < p.K, p.pivotStar u = 0 → ∃ β, ExactInI p I u β := by
  sorry

lemma exactInI_global (hI : RateIdeal I 2) (hA : p.Global)
    (hMF : DegMomentFree p.mat p.tr p.σ p.φ p.ψ p.K) :
    ∀ u < p.K, p.pivotStar u = 0 → ∃ β, ExactInI p I u β := by
  classical
  intro u
  induction u using Nat.strong_induction_on with
  | h u ih =>
    intro hu hz
    have hprev : ∀ a, a < u → p.pivotStar a = 0 → ∃ β, ExactInI p I a β :=
      fun a ha hp => ih a ha (ha.trans hu) hp
    let β : ℕ → ℕ → ℝ := fun a =>
      if h : a < u ∧ p.pivotStar a = 0 then (hprev a h.1 h.2).choose else 0
    have hb : ∀ a < u, p.pivotStar a = 0 → ExactInI p I a (β a) := by
      intro a ha hp
      simpa only [β, dif_pos (And.intro ha hp)] using (hprev a ha hp).choose_spec
    have hpiv : p.pivots I u := by
      intro a j haj hj ha hm
      by_cases hp : p.pivotStar a = 0
      · exact Or.inr (exactInI_implies_pivot p hI (hb a ha hp))
      · exact Or.inl hp
    have hL : EarlierLimitRelations p u β :=
      fun a ha hp => limit_grel_A p hI hA (ha.trans hu)
        (fun v j hv hj hv' hm => hpiv v j hv hj (hv'.trans_le (Nat.succ_le_of_lt ha)) hm)
        (hb a ha hp)
    obtain ⟨c, hc⟩ := limit_span_A p (global_to_local p hA) hu hz
    exact ⟨c, exact_from_preimages p hI hA hu hMF hz c
      (gaussian_preimages_off_rate p hI hA hu hpiv β hb hL) hc⟩

lemma exactInI_A (hI : RateIdeal I 2) (hA : ClassALoc p)
    (hMF : DegMomentFree p.mat p.tr p.σ p.φ p.ψ p.K) :
    ∀ u < p.K, p.pivotStar u = 0 → ∃ β, ExactInI p I u β := by
  obtain ⟨δ, hδ, hr⟩ := exists_commonRadius p hA
  have hg := classA_clamp p hA hδ hr
  exact exact_transfer_from_clamp p hI hδ hg
    (exactInI_global (p.clamped δ) hI hg (degMomentFree_clamped p hMF hδ))

/-- P447b Thm 3.1: moment-free degenerate inputs provide the inverse-square rank rate. -/
theorem rankStableI_invSq_of_degMomentFree_A (hA : ClassALoc p)
    (hMF : DegMomentFree p.mat p.tr p.σ p.φ p.ψ p.K) : p.rank InvSqRate := by
  intro u j hu hj _ hz
  obtain ⟨β, hb⟩ := exactInI_A p rateIdeal_invSqRate hA hMF u (hu.trans hj) hz
  exact exactInI_implies_pivot p rateIdeal_invSqRate hb

#print axioms rankStableI_invSq_of_degMomentFree_A

end TensorEngine.Programs.GenX.ParamControlled
