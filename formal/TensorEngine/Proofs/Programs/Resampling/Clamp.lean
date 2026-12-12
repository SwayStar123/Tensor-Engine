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

#print axioms local_master_rate
#print axioms local_master_prob

end TensorEngine.Programs.GenX.ParamControlled
