/- Moment escape bounds and terminal readouts under rank stability. -/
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

/-- Before the original moments escape, clamping never changes the executed inputs. -/
lemma escape_clamped_subset {δ : ℝ} (hδ : 0 < δ) (n : ℕ) :
    escape p (p.clamped δ) p.K p.K δ n ⊆ escape p p p.K p.K δ n := by
  intro W hW
  by_contra h
  have he := RatesGen.exec_agree_at p.mat p.tr p.σ (K := p.K) (φ := p.φ) (ψ := p.ψ)
    (φ' := (p.clamped δ).φ) (ψ' := (p.clamped δ).ψ) W
  have hm := he fun k hk x => by
    have hb : ‖(fun b : Fin k => p.moment p.K b n W) - (fun b : Fin k => p.mstar b)‖ ≤ δ :=
      (pi_norm_le_iff_of_nonneg hδ.le).2 fun b => by
        rw [Real.norm_eq_abs]
        exact le_of_not_gt fun hb => h ⟨b, b.isLt.trans_le hk, hb.le⟩
    exact ⟨congrArg (fun m => p.φ k m x) (clampBox_eq hb).symm,
      congrArg (fun m => p.ψ k m x) (clampBox_eq hb).symm⟩
  obtain ⟨b, hb, hbad⟩ := hW
  have heq : (p.clamped δ).moment p.K b n W = p.moment p.K b n W := hm.2 b hb.le
  exact h ⟨b, hb, heq ▸ hbad⟩

/-- All prefix pivots agree on the same terminal non-escape event. -/
lemma pivot_clamp_of_not_escape {δ : ℝ} (hδ : 0 < δ) {n a : ℕ} (ha : a ≤ p.K)
    {W : Idx M n → ℝ} (hW : W ∉ escape p (p.clamped δ) p.K p.K δ n) :
    (p.clamped δ).pivot n a W = p.pivot n a W := by
  let q := p.clamped δ
  obtain ⟨hr, hm⟩ := exec_rows_clamp p hδ hW
  change empPivot p.mat p.tr p.σ q.φ q.ψ n a W = empPivot p.mat p.tr p.σ p.φ p.ψ n a W
  rw [← empPivot_stage p.mat p.tr p.σ q.φ q.ψ ha W, ← empPivot_stage p.mat p.tr p.σ p.φ p.ψ ha W]
  exact cholRec_congr _ a (fun b c hb hc => congrArg₂ ip
    (exec_xin_clamp p hδ hW hr hm (hb.trans ha))
    (exec_xin_clamp p hδ hW hr hm (hc.trans ha))) a

/-- Local regularity and rank stability give a global clamp with the same limit and rank rate. -/
theorem clamp_reduction (hI : RateIdeal I order) (h : ClassALoc p) (hR : p.rank I) :
    (∃ δ > 0, CommonRadius p δ ∧ (p.clamped δ).Global ∧ (p.clamped δ).rank I ∧
      (∀ k ≤ p.K, (p.clamped δ).star k = p.star k ∧ (p.clamped δ).row k = p.row k) ∧
      I (fun n => matsLaw M n (escape p (p.clamped δ) p.K p.K δ n)) ∧
      ∀ n W, W ∉ escape p (p.clamped δ) p.K p.K δ n →
        (p.clamped δ).rows p.K n W = p.rows p.K n W ∧
        ∀ b ≤ p.K, (p.clamped δ).moment p.K b n W = p.moment p.K b n W) ∧
    LocalConclusion p I := by
  have hL := local_master_rate p hI h hR
  obtain ⟨δ, hδ, hr⟩ := exists_commonRadius p h
  have hE := hI.mono (fun n => measure_mono (μ := matsLaw M n) (escape_clamped_subset p hδ n))
    (escapeI_of_moments p hI hδ fun b hb => hL.1 b hb.le)
  refine ⟨⟨δ, hδ, hr, classA_clamp p h hδ hr, ?_, (thetaStarG_clamp p hδ).1, hE,
    fun _ _ hW => exec_rows_clamp p hδ hW⟩, hL⟩
  intro a j haj hj hm hz
  have ha : a ≤ p.K := (haj.trans hj).le
  have hz' : p.pivotStar a = 0 := (pivotStar_clamp p hδ ha).symm.trans hz
  refine hI.mono (fun n => (measure_mono fun W hbad => ?_).trans (measure_union_le _ _))
    (hI.add hE (hR a j haj hj hm hz'))
  by_cases hW : W ∈ escape p (p.clamped δ) p.K p.K δ n
  · exact Or.inl hW
  · exact Or.inr fun h0 => hbad ((pivot_clamp_of_not_escape p hδ ha hW).trans h0)

#print axioms local_master_rate
#print axioms local_master_prob

end TensorEngine.Programs.GenX.ParamControlled
