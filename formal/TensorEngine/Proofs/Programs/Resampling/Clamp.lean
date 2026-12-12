/- Pivot transfer across clipping and terminal readouts under rank stability. -/
import TensorEngine.Proofs.Programs.Resampling.Readouts

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

variable {order : ℕ}

open Rate NonSmooth
variable {M : ℕ} (p : Spec M) {I : (ℕ → ℝ≥0∞) → Prop}

lemma escapeI_of_moments (hI : RateIdeal I order) {q : Spec M} {k u : ℕ} {δ : ℝ} (hδ : 0 < δ)
    (hm : ∀ b < u, CvI I (matsLaw M) (q.moment k b) (p.mstar b)) :
    I (fun n => matsLaw M n (escape p q k u δ n)) := by
  refine hI.mono (fun n => ?_) (hI.finset_sum (Finset.range u) fun b hb => hm b (Finset.mem_range.1 hb) δ hδ)
  refine (measure_mono (s := escape p q k u δ n)
    (t := ⋃ b ∈ Finset.range u, {W | δ ≤ |q.moment k b n W - p.mstar b|}) ?_).trans
    (measure_biUnion_finset_le _ _)
  rintro W ⟨b, hb, h⟩
  exact Set.mem_iUnion₂.2 ⟨b, Finset.mem_range.2 hb, h⟩

/-- At step u use only the moments strictly before u, then transfer the next pivot. -/
lemma pivotsOKI_clamp_prefix (hI : RateIdeal I order) (hG : GlobalStage I) {δ : ℝ} (hδ : 0 < δ)
    (hA : (p.clamped δ).Global) :
    ∀ u ≤ p.K, p.pivots I u → (p.clamped δ).pivots I u ∧ I (fun n => matsLaw M n (escape p (p.clamped δ) u u δ n)) := by
  let q := p.clamped δ
  have ok : ∀ u ≤ p.K, p.pivots I u → q.pivots I u := by
    intro u
    induction u with
    | zero => exact fun _ _ _ _ _ _ h => (Nat.not_lt_zero _ h).elim
    | succ u ih =>
      intro hu hR
      have hp := ih (Nat.le_of_succ_le hu) (fun a j haj hj ha hm => hR a j haj hj (ha.trans_le (Nat.le_succ u)) hm)
      intro a j haj hj ha hmat
      rcases Nat.lt_succ_iff_lt_or_eq.1 ha with hlt | rfl
      · exact hp a j haj hj hlt hmat
      by_cases hz : q.pivotStar a = 0
      · apply Or.inr
        have he := escapeI_of_moments p hI hδ (fun b hb =>
          ((hG q hA a (Nat.le_of_succ_le hu) hp).1 b hb.le).congr_lim ((thetaStarG_clamp p hδ).2 b (hb.le.trans (Nat.le_of_succ_le hu))))
        have hz' : p.pivotStar a = 0 := (pivotStar_clamp p hδ (Nat.le_of_succ_le hu)).symm.trans hz
        have hR' := (hR a j haj hj (Nat.lt_succ_self a) hmat).resolve_left fun h => h hz'
        refine hI.mono (fun n => (measure_mono fun W hW => ?_).trans (measure_union_le _ _)) (hI.add he hR')
        by_cases hE : W ∈ escape p q a a δ n
        · exact Or.inl hE
        · exact Or.inr fun h => hW ((exec_eq_clamp_of_not_bad p hδ (Nat.le_of_succ_le hu) hE).2.2.trans h)
      · exact Or.inl hz
  intro u hu hR
  have hp := ok u hu hR
  exact ⟨hp, escapeI_of_moments p hI hδ (fun b hb =>
    ((hG q hA u hu hp).1 b hb.le).congr_lim ((thetaStarG_clamp p hδ).2 b (hb.le.trans hu)))⟩

lemma pivotsOKI_clamp (hI : RateIdeal I order) (hG : GlobalStage I) {δ : ℝ} (hδ : 0 < δ)
    (hA : (p.clamped δ).Global) (hR : p.rank I) :
    ∀ u ≤ p.K, (p.clamped δ).pivots I u ∧ I (fun n => matsLaw M n (escape p (p.clamped δ) u u δ n)) := by
  intro u hu
  apply pivotsOKI_clamp_prefix p hI hG hδ hA u hu
  intro a j haj hj _ hm
  by_cases h : p.pivotStar a = 0
  · exact Or.inr (hR a j haj hj hm h)
  · exact Or.inl h

lemma rank_of_top_pivots (q : Spec M) (hP : q.pivots I q.K) : q.rank I := by
  intro u j hu hj hm hz
  exact (hP u j hu hj (hu.trans hj) hm).resolve_left (fun h => h hz)

/-- Moment and test readouts under local growth in a rate ideal. -/
theorem local_master_rate (hI : RateIdeal I order) (h : ClassALoc p) (hR : p.rank I) :
    LocalConclusion p I :=
  let hP := pivotsOKI_of_rankStableI p.mat p.tr p.σ hR p.K
  ⟨master_moments hI p h le_rfl hP, (master hI p h le_rfl hP).2⟩

/-- Convergence in probability under local growth and rank stability. -/
theorem local_master_prob (h : ClassALoc p) (hR : RankStableG p.mat p.tr p.σ p.φ p.ψ p.K) :
    LocalConclusion p ProbRate :=
  local_master_rate p rateIdeal_probRate h hR

/-- A common clamp radius and reduction to the abstract global stage theorem. -/
theorem clamp_reduction (hI : RateIdeal I order) (hG : GlobalStage I)
    (h : ClassALoc p) (hR : p.rank I) :
    (∃ δ > 0, CommonRadius p δ ∧ (p.clamped δ).Global ∧ (p.clamped δ).rank I ∧
      (∀ k ≤ p.K, (p.clamped δ).star k = p.star k ∧ (p.clamped δ).row k = p.row k) ∧
      I (fun n => matsLaw M n (escape p (p.clamped δ) p.K p.K δ n)) ∧
      ∀ n W, W ∉ escape p (p.clamped δ) p.K p.K δ n →
        (p.clamped δ).rows p.K n W = p.rows p.K n W ∧
        ∀ b ≤ p.K, (p.clamped δ).moment p.K b n W = p.moment p.K b n W) ∧
    LocalConclusion p I := by
  obtain ⟨δ, hδ, hr⟩ := exists_commonRadius p h
  have hA := classA_clamp p h hδ hr
  obtain ⟨hP, hE⟩ := pivotsOKI_clamp p hI hG hδ hA hR p.K le_rfl
  refine ⟨⟨δ, hδ, hr, hA, rank_of_top_pivots _ hP, (thetaStarG_clamp p hδ).1, hE, ?_⟩,
    local_master_rate p hI h hR⟩
  intro n W hW
  exact ⟨(exec_eq_clamp_of_not_bad p hδ le_rfl hW).1,
    (exec_eq_clamp_of_not_bad p hδ le_rfl hW).2.1⟩

#print axioms clamp_reduction
#print axioms local_master_rate
#print axioms local_master_prob

end TensorEngine.Programs.GenX.ParamControlled
