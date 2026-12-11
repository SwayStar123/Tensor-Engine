import TensorEngine.Proofs.ParamControlled.OffRankStages
import TensorEngine.Proofs.ParamControlled.OffRankTerminal

open Filter MeasureTheory Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate NonSmooth

variable {M l : ℕ} (e : ExtSpec M l)

set_option maxHeartbeats 2000000 in
/-- The terminal prefix moment is a regular row average even though it is not in the stored array. -/
lemma prefixMoment_uniform (he : ExtLocal e) {r : ℝ} (hr : 0 < r)
    (hg : GlobalNear e r) {j : ℕ} (hj : j ≤ e.K) (hs : UniformStageOff e j) :
    UniformOff e j (prefixMoment e j) (e.limit.mstar j) := by
  have reg := extStageLocReg_of_local e he hr hg hj
  have h := UniformOff.average e
    (X := fun θ _ E => (thetaHatG e.mat e.tr e.σ (e.atParam θ).φ (e.atParam θ).ψ e.K j E, θ))
    (UniformOff.withCovariate e hs) reg.moment
  have h0 : clampBox e.center r e.center = e.center := clampBox_eq (by simpa using hr.le)
  simp only [h0] at h
  refine UniformOff.congrNear e h hr fun θ hθ n E => ?_
  let p := e.atParam θ
  have hv := rowInv_all e.mat e.tr e.σ p.φ p.ψ j hj E
  simp only [clampBox_eq hθ.le]
  unfold prefixMoment
  rw [hv.1, momF_eq, dite_eq_left le_rfl]
  simp only [Fin.castLE_refl]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  congr 1
  funext b
  exact hv.2.2.2.2.2.2 b b.isLt

/-- The augmented parameter contains the array, the covariate, and the terminal moment. -/
private lemma terminalParam_uniform (he : ExtLocal e) {r : ℝ} (hr : 0 < r)
    (hg : GlobalNear e r) (hs : UniformStageOff e e.K) :
    UniformOff e e.K (fun θ n E => ‖terminalParam e θ n E - terminalCenter e‖) 0 := by
  intro ε hε
  obtain ⟨δ, hδ, C, hC, hv⟩ := (UniformOff.withCovariate e hs) ε hε
  obtain ⟨δ', hδ', D, hD, hy⟩ := prefixMoment_uniform e he hr hg le_rfl hs ε hε
  refine ⟨min δ δ', lt_min hδ hδ', C + D, ENNReal.add_ne_top.2 ⟨hC,hD⟩, ?_⟩
  intro θ hθ n hn
  let V := {E | ε ≤ ‖(terminalHat e θ n E, θ) - (e.limit.star e.K, e.center)‖} \ resampledRank e θ e.K n
  let Y := {E | ε ≤ |terminalMoment e θ n E - e.limit.mstar e.K|} \ resampledRank e θ e.K n
  have hsub : ({E | ε ≤ |‖terminalParam e θ n E - terminalCenter e‖ - 0|} \ resampledRank e θ e.K n) ⊆ V ∪ Y := by
    intro E h
    have hc : ε ≤ max ‖(terminalHat e θ n E, θ) - (e.limit.star e.K, e.center)‖
        |terminalMoment e θ n E - e.limit.mstar e.K| := by
      have hh : ε ≤ ‖terminalParam e θ n E - terminalCenter e‖ := by
        simpa only [Set.mem_ofPred_eq, sub_zero, abs_of_nonneg (norm_nonneg _)] using h.1
      exact hh
    exact (le_max_iff.1 hc).imp (fun hv => ⟨hv,h.2⟩) (fun hy => ⟨hy,h.2⟩)
  have hV : Limits.weightLaw n e.K V ≤ C / (n : ℝ≥0∞)^2 := by
    simpa only [V, sub_zero, abs_of_nonneg (norm_nonneg _)] using hv θ (hθ.trans_le (min_le_left _ _)) n hn
  have hY : Limits.weightLaw n e.K Y ≤ D / (n : ℝ≥0∞)^2 := hy θ (hθ.trans_le (min_le_right _ _)) n hn
  exact (measure_mono hsub).trans ((measure_union_le _ _).trans
    ((add_le_add hV hY).trans_eq (by rw [ENNReal.add_div])))

set_option maxHeartbeats 2000000 in
/-- The final readout adds the terminal moment by the regular LLN, then removes both test clamps. -/
theorem uniform_readout_of_stage (he : ExtLocal e) {r : ℝ} (hr : 0 < r) (hg : GlobalNear e r)
    (hs : UniformStageOff e e.K) (f : e.Test) (hf : e.LocalTest f) :
    UniformOff e e.K (fun θ n E => resampledAverage e f θ n E) (e.expect f) := by
  obtain ⟨δ, hδ, C, p, hC, hfbound⟩ := hf.growth
  have reg := extStageLocReg_of_local e he hr hg (le_rfl : e.K ≤ e.K)
  obtain ⟨hm, hc⟩ := clippedReadout_reg e f hf hδ hC hfbound
  have hP := terminalParam_uniform e he hr hg hs
  have hLoc := clippedTerminal_locReg e r δ f reg hm hc hr
  have h := UniformOff.average e hP hLoc
  have h0 : clampBox e.center r e.center = e.center := clampBox_eq (by simpa using hr.le)
  have h1 : clampBox e.center δ e.center = e.center := clampBox_eq (by simpa using hδ.le)
  have hexp : (∫ ξ, clippedTerminal e r δ f (terminalCenter e) ξ ∂(stdPi e.K)) = e.expect f := by
    have hm0 : clampBox (fun b : Fin (e.K+1) => e.limit.mstar b) δ
        (fun b : Fin (e.K+1) => e.limit.mstar b) = (fun b : Fin (e.K+1) => e.limit.mstar b) :=
      clampBox_eq (by simpa only [sub_self, norm_zero] using hδ.le)
    unfold ExtSpec.expect Spec.expect
    apply integral_congr_ae
    apply ae_of_all
    intro ξ
    simp only [clippedTerminal, terminalCenter, terminalMoments_center, h0, h1, hm0] <;> rfl
  rw [hexp] at h
  intro ε hε
  obtain ⟨η, hη, A, hA, hb⟩ := h ε hε
  obtain ⟨ρ, hρ, B, hB, hp⟩ := hP (min r δ) (lt_min hr hδ)
  refine ⟨min η ρ, lt_min hη hρ, A+B, ENNReal.add_ne_top.2 ⟨hA,hB⟩, ?_⟩
  intro θ hθ n hn
  let D := {E | ε ≤ |(∑ i, clippedTerminal e r δ f (terminalParam e θ n E) (E i)) / n - e.expect f|}
    \ resampledRank e θ e.K n
  let B' := {E | min r δ ≤ ‖terminalParam e θ n E - terminalCenter e‖} \ resampledRank e θ e.K n
  have hsub : ({E | ε ≤ |resampledAverage e f θ n E - e.expect f|} \ resampledRank e θ e.K n)
      ⊆ D ∪ B' := by
    rintro E ⟨hE, hRank⟩
    by_cases hbad : min r δ ≤ ‖terminalParam e θ n E - terminalCenter e‖
    · exact Or.inr ⟨hbad,hRank⟩
    · have hv := (lt_of_not_ge hbad).le
      have hθv : ‖θ-e.center‖ ≤ ‖terminalParam e θ n E - terminalCenter e‖ :=
        (norm_snd_le (terminalParam e θ n E - terminalCenter e).1).trans
          (norm_fst_le (terminalParam e θ n E - terminalCenter e))
      have hθr := clampBox_eq ((hθv.trans hv).trans (min_le_left _ _))
      have hθδ := clampBox_eq ((hθv.trans hv).trans (min_le_right _ _))
      have hmδ := clampBox_eq (((terminalMoments_lip e (terminalParam e θ n E) (terminalCenter e)).trans hv).trans
        (min_le_right _ _))
      have hmδ' : clampBox (fun b : Fin (e.K+1) => e.limit.mstar b) δ
          (terminalMoments e (terminalParam e θ n E)) = terminalMoments e (terminalParam e θ n E) := by
        rw [← terminalMoments_center e]
        exact hmδ
      let p := e.atParam θ
      let G := resGen e.mat e.tr (xM e.σ p.φ p.ψ) e.K E
      have hv := rowInv_all e.mat e.tr e.σ p.φ p.ψ e.K le_rfl E
      have heval (i : Fin n) : clippedTerminal e r δ f (terminalParam e θ n E) (E i) =
          f (terminalMoments e (terminalParam e θ n E), θ) (G i) := by
        have hrow : zG e.mat e.tr e.σ p.φ e.K (terminalHat e θ n E) (E i) = G i :=
          (congrFun hv.1 i).symm
        unfold clippedTerminal
        change f (clampBox (fun b => e.limit.mstar b) δ (terminalMoments e (terminalParam e θ n E)),
          clampBox e.center δ θ) (zG e.mat e.tr e.σ (e.atParam (clampBox e.center r θ)).φ e.K
            (terminalHat e θ n E) (E i)) = _
        rw [hmδ', hθr, hθδ]
        exact congrArg (f (terminalMoments e (terminalParam e θ n E), θ)) hrow
      have havg : (∑ i, clippedTerminal e r δ f (terminalParam e θ n E) (E i)) / n =
          resampledAverage e f θ n E := by
        unfold resampledAverage
        simp only [heval, terminalMoments_eq] <;> rfl
      refine Or.inl ⟨?_, hRank⟩
      change ε ≤ |(∑ i, clippedTerminal e r δ f (terminalParam e θ n E) (E i)) / n - e.expect f|
      rw [havg]
      exact hE
  exact (measure_mono hsub).trans ((measure_union_le _ _).trans
    ((add_le_add (hb θ (hθ.trans_le (min_le_left _ _)) n hn)
      (by simpa only [B', sub_zero, abs_of_nonneg (norm_nonneg _)] using hp θ (hθ.trans_le (min_le_right _ _)) n hn)).trans_eq
      (by rw [ENNReal.add_div])))

#print axioms uniform_readout_of_stage

end TensorEngine.Programs.GenX.ParamControlled
