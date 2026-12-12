import TensorEngine.Proofs.ParamControlled.OffRankEvents

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open NonSmooth

variable {M l : ℕ} (e : ExtSpec M l)

/-- A parameter slice is a measurable GenX input map. -/
lemma extSlice_meas (he : ExtLocal e) (θ : Fin l → ℝ) :
    Meas (xM e.σ (e.atParam θ).φ (e.atParam θ).ψ) :=
  meas_xM_of_meas e.σ
    (fun a => (he.measPhi a).comp ((measurable_fst.prodMk measurable_const).prodMk measurable_snd))
    (fun b => (he.measPsi b).comp ((measurable_fst.prodMk measurable_const).prodMk measurable_snd))

/-- Transfer an arbitrary Borel prefix event with the original-horizon rank mask. -/
lemma prefix_off_rank_transport (he : ExtLocal e) (θ : Fin l → ℝ) {j n : ℕ}
    (hj : j ≤ e.K) (S : Set (Fin n → Fin j → ℝ)) (hS : MeasurableSet S) :
    matsLaw M n (((e.atParam θ).rows j n) ⁻¹' S \ e.badRank θ j n) =
    Limits.weightLaw n j
      (resGen e.mat e.tr (xM e.σ (e.atParam θ).φ (e.atParam θ).ψ) j ⁻¹' S \ resampledRank e θ j n) := by
  let p := e.atParam θ
  let X : InMap := fun {d} => xM e.σ p.φ p.ψ (n := d)
  let F := gvarsT e.mat e.tr X n j
  let G := resGen e.mat e.tr X j (n := n)
  let B : Set (Fin n → Fin j → ℝ) := ⋃ a : Fin j, {g |
    usedLater e.mat e.K a ∧ e.limit.pivotStar a = 0 ∧
      cholRec (cls e.mat e.tr) (empGram X g) a a ≠ 0}
  have hX : Meas X := extSlice_meas e he θ
  have hB : MeasurableSet B := by
    apply MeasurableSet.iUnion
    intro a
    by_cases h : usedLater e.mat e.K a ∧ e.limit.pivotStar a = 0
    · have hp := measurable_cholRec (cls e.mat e.tr) (Γ := fun g : Fin n → Fin j → ℝ => empGram X g)
        (fun b c => measurable_empGram_of _ hX measurable_id b c) a a
      have hne : MeasurableSet {g : Fin n → Fin j → ℝ |
          cholRec (cls e.mat e.tr) (empGram X g) a a ≠ 0} :=
        (measurableSet_singleton (0 : ℝ)).compl.preimage hp
      simpa only [h.1, h.2, true_and] using hne
    · convert MeasurableSet.empty using 1
      ext g
      exact ⟨fun hg => (h ⟨hg.1,hg.2.1⟩).elim, fun hg => hg.elim⟩
  have hF : F ⁻¹' B = e.badRank θ j n := by
    ext W
    simp only [B, Set.mem_preimage, Set.mem_iUnion, Set.mem_ofPred_eq, ExtSpec.badRank]
    constructor
    · rintro ⟨a, hl, hz, hn⟩
      refine ⟨a, a.isLt, hl, hz, ?_⟩
      exact fun h => hn ((empPivot_stage e.mat e.tr e.σ p.φ p.ψ a.isLt.le W).trans h)
    · rintro ⟨a, ha, hl, hz, hn⟩
      refine ⟨⟨a,ha⟩, hl, hz, ?_⟩
      exact fun h => hn ((empPivot_stage e.mat e.tr e.σ p.φ p.ψ ha.le W).symm.trans h)
  have hG : G ⁻¹' B = resampledRank e θ j n := by
    ext E
    have hv := rowInv_all e.mat e.tr e.σ p.φ p.ψ j hj E
    have hp (a : Fin j) :
        cholRec (cls e.mat e.tr) (empGram X (G E)) a a =
          thetaHatG e.mat e.tr e.σ p.φ p.ψ e.K j E a a 0 := by
      change cholRec _ (empGram _ (resGen e.mat e.tr (xM e.σ p.φ p.ψ) j E)) a a = _
      rw [hv.1, ← hv.2.2.2.1 a a.isLt, pg, dite_eq_left a.isLt, dite_eq_left a.isLt]
    simp only [B, Set.mem_preimage, Set.mem_iUnion, Set.mem_ofPred_eq, resampledRank, hp] <;> rfl
  change matsLaw M n (F ⁻¹' S \ e.badRank θ j n) =
    Limits.weightLaw n j (G ⁻¹' S \ resampledRank e θ j n)
  rw [← hF, ← hG]
  change matsLaw M n (F ⁻¹' (S \ B)) = Limits.weightLaw n j (G ⁻¹' (S \ B))
  calc
    _ = ((matsLaw M n).map F) (S \ B) :=
      (Measure.map_apply (measurable_gvarsTM e.mat e.tr e.σ hX j) (hS.diff hB)).symm
    _ = ((Limits.weightLaw n j).map G) (S \ B) :=
      congrArg (fun μ : Measure _ => μ (S \ B)) (resampleGen_law e.mat e.tr _ hX j)
    _ = _ := Measure.map_apply (measurable_resGen e.mat e.tr _ hX j) (hS.diff hB)

/-- Moment j computed from the resampled j-column prefix. -/
def prefixMoment (j : ℕ) (θ : Fin l → ℝ) (n : ℕ) (E : Fin n → Fin j → ℝ) : ℝ :=
  momF (e.atParam θ).ψ (resGen e.mat e.tr (xM e.σ (e.atParam θ).φ (e.atParam θ).ψ) j E) j

lemma prefixMoment_transport (he : ExtLocal e) (θ : Fin l → ℝ) {j n : ℕ} (hj : j ≤ e.K)
    (ε c : ℝ) :
    matsLaw M n ({W | ε ≤ |(e.atParam θ).moment j j n W - c|} \ e.badRank θ j n) =
      Limits.weightLaw n j ({E | ε ≤ |prefixMoment e j θ n E - c|} \ resampledRank e θ j n) := by
  have hψ (a : ℕ) : Measurable (fun x : (Fin a → ℝ) × (Fin a → ℝ) => (e.atParam θ).ψ a x.1 x.2) :=
    (he.measPsi a).comp ((measurable_fst.prodMk measurable_const).prodMk measurable_snd)
  exact prefix_off_rank_transport e he θ hj
    {G | ε ≤ |momF (e.atParam θ).ψ G j - c|}
    (measurableSet_le measurable_const (((measurable_momF_of_meas hψ j).sub_const c).abs))

/-- A resampled rank mask is Borel: the diagonal slot is the pivot of the resampled inputs. -/
lemma measurable_resampledRank (he : ExtLocal e) {k : ℕ} (hk : k ≤ e.K)
    (θ : Fin l → ℝ) (n : ℕ) : MeasurableSet (resampledRank e θ k n) := by
  let p := e.atParam θ
  have hX : Meas (xM e.σ p.φ p.ψ) := extSlice_meas e he θ
  let R := fun (E : Fin n → Fin k → ℝ) => resGen e.mat e.tr (xM e.σ p.φ p.ψ) k E
  have hr : Measurable R := measurable_resGen e.mat e.tr _ hX k
  have hslot (a : Fin k) :
      Measurable (fun (E : Fin n → Fin k → ℝ) => thetaHatG e.mat e.tr e.σ p.φ p.ψ e.K k E a a 0) := by
    have hEq : (fun (E : Fin n → Fin k → ℝ) => thetaHatG e.mat e.tr e.σ p.φ p.ψ e.K k E a a 0) =
        fun E => cholRec (cls e.mat e.tr) (empGram (xM e.σ p.φ p.ψ) (R E)) a a := by
      funext E
      have hv := rowInv_all e.mat e.tr e.σ p.φ p.ψ k hk E
      unfold R
      rw [hv.1, ← hv.2.2.2.1 a a.isLt, pg, dite_eq_left a.isLt, dite_eq_left a.isLt]
    rw [hEq]
    exact measurable_cholRec (cls e.mat e.tr)
      (Γ := fun E => empGram (xM e.σ p.φ p.ψ) (R E))
      (fun b c => measurable_empGram_of _ hX hr b c) a a
  have hs : resampledRank e θ k n = ⋃ a : Fin k, {E | usedLater e.mat e.K a ∧
      e.limit.pivotStar a = 0 ∧ thetaHatG e.mat e.tr e.σ p.φ p.ψ e.K k E a a 0 ≠ 0} := by
    ext E
    simp only [resampledRank, Set.mem_ofPred_eq, Set.mem_iUnion] <;> rfl
  rw [hs]
  refine MeasurableSet.iUnion fun a => ?_
  by_cases ha : usedLater e.mat e.K a ∧ e.limit.pivotStar a = 0
  · have hne : MeasurableSet {E : Fin n → Fin k → ℝ |
        thetaHatG e.mat e.tr e.σ p.φ p.ψ e.K k E a a 0 ≠ 0} :=
      (measurableSet_singleton (0 : ℝ)).compl.preimage (hslot a)
    simpa only [ha.1, ha.2, true_and] using hne
  · convert MeasurableSet.empty using 1
    ext E
    exact ⟨fun h => (ha ⟨h.1, h.2.1⟩).elim, fun h => h.elim⟩

#print axioms prefix_off_rank_transport

end TensorEngine.Programs.GenX.ParamControlled
