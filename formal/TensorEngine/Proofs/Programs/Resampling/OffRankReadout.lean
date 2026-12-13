/- Uniform off-rank estimates for tests of the prefix row and all its moments. -/
import TensorEngine.Proofs.Programs.Resampling.OffRankStages
import TensorEngine.Proofs.Programs.Resampling.TerminalMoment

open Filter MeasureTheory Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate NonSmooth

variable {M l : ℕ} (e : ExtSpec M l) {order : ℕ}

private lemma prefixMoment_eval {j : ℕ} (hj : j ≤ e.K) (θ : Fin l → ℝ) (n : ℕ)
    (E : Fin n → Fin j → ℝ) :
    (∑ i, (e.atParam θ).ψ j (fun b => pg (terminalHat e j θ n E) 4 b b)
      (zG e.mat e.tr e.σ (e.atParam θ).φ j (terminalHat e j θ n E) (E i))) / n =
        prefixMoment e j θ n E := by
  let p := e.atParam θ
  have hv := rowInv_all e.mat e.tr e.σ p.φ p.ψ j hj E
  unfold prefixMoment
  rw [hv.1, momF_eq, dite_eq_left le_rfl]
  simp only [Fin.castLE_refl]
  apply congrArg (· / (n : ℝ))
  refine Finset.sum_congr rfl fun i _ => ?_
  apply congrArg (fun m => p.ψ j m (zG e.mat e.tr e.σ p.φ j (terminalHat e j θ n E) (E i)))
  funext b
  exact hv.2.2.2.2.2.2 b b.isLt

set_option maxHeartbeats 1000000 in
/-- The terminal prefix moment is a regular row average even though it is not in the stored array. -/
lemma prefixMoment_uniform {r : ℝ} (hr : 0 < r)
    {j : ℕ} (reg : ExtStageLocReg e j (localized e r)) (hj : j ≤ e.K) (hs : UniformStageOff e order j) :
    UniformOff e order j (prefixMoment e j) (e.limit.mstar j) := by
  have h := UniformOff.average e
    (X := fun θ _ E => (thetaHatG e.mat e.tr e.σ (e.atParam θ).φ (e.atParam θ).ψ e.K j E, θ))
    (UniformOff.withCovariate e hs) reg.moment
  simp only [localized_center e hr] at h
  refine UniformOff.congrNear e (T := fun θ n E => (terminalHat e j θ n E, θ))
    (v := (e.limit.star j, e.center)) h (UniformOff.withCovariate e hs) hr fun θ n E hθ => ?_
  simp only [localized_eq e hθ]
  exact prefixMoment_eval e hj θ n E

/-- The augmented parameter contains the array, the covariate, and the terminal moment. -/
private lemma terminalParam_uniform {k : ℕ} (hk : k ≤ e.K) {r : ℝ} (hr : 0 < r)
    (reg : ExtStageLocReg e k (localized e r)) (hs : UniformStageOff e order k) :
    UniformOff e order k (fun θ n E => ‖terminalParam e k θ n E - terminalCenter e k‖) 0 := by
  intro ε hε
  obtain ⟨δ, hδ, C, hC, hv⟩ := (UniformOff.withCovariate e hs) ε hε
  obtain ⟨δ', hδ', D, hD, hy⟩ := prefixMoment_uniform e hr reg hk hs ε hε
  refine ⟨min δ δ', lt_min hδ hδ', C + D, ENNReal.add_ne_top.2 ⟨hC,hD⟩, ?_⟩
  intro θ hθ n hn
  let V := {E | ε ≤ ‖(terminalHat e k θ n E, θ) - (e.limit.star k, e.center)‖} \ resampledRank e θ k n
  let Y := {E | ε ≤ |terminalMoment e k θ n E - e.limit.mstar k|} \ resampledRank e θ k n
  have hsub : ({E | ε ≤ |‖terminalParam e k θ n E - terminalCenter e k‖ - 0|} \ resampledRank e θ k n) ⊆ V ∪ Y := by
    intro E h
    have hc : ε ≤ max ‖(terminalHat e k θ n E, θ) - (e.limit.star k, e.center)‖
        |terminalMoment e k θ n E - e.limit.mstar k| := by
      have hh : ε ≤ ‖terminalParam e k θ n E - terminalCenter e k‖ := by
        simpa only [Set.mem_ofPred_eq, sub_zero, abs_of_nonneg (norm_nonneg _)] using h.1
      exact hh
    exact (le_max_iff.1 hc).imp (fun hv => ⟨hv,h.2⟩) (fun hy => ⟨hy,h.2⟩)
  have hV : Limits.weightLaw n k V ≤ C / (n : ℝ≥0∞)^order := by
    simpa only [V, sub_zero, abs_of_nonneg (norm_nonneg _)] using hv θ (hθ.trans (min_le_left _ _)) n hn
  have hY : Limits.weightLaw n k Y ≤ D / (n : ℝ≥0∞)^order := hy θ (hθ.trans (min_le_right _ _)) n hn
  exact (measure_mono hsub).trans ((measure_union_le _ _).trans
    ((add_le_add hV hY).trans_eq (by rw [ENNReal.add_div])))

set_option maxHeartbeats 1000000 in
/-- The final readout adds the terminal moment by the regular LLN, then removes both test clamps. -/
theorem uniform_readout_of_stage (he : ExtLocal e) {k : ℕ} (hk : k ≤ e.K)
    (hs : UniformStageOff e order k) (f : StageTest l k) (hf : LocalRegAt f ((fun b => e.limit.mstar b), e.center) (e.limit.row k)) :
    UniformOff e order k (fun θ n E => resampledAverage e k f θ n E) (stageExpect e k f) := by
  obtain ⟨δ, hδ, C, p, hC, hfbound⟩ := hf.growth
  obtain ⟨r, hr, hreg⟩ := localized_regular e he
  have reg := hreg k hk
  obtain ⟨hm, hc⟩ := clippedReadout_reg e k f hf hδ hC hfbound
  have hP := terminalParam_uniform e hk hr reg hs
  have hLoc := clippedTerminal_locReg e k r δ f reg hm hc hr
  have h := UniformOff.average e hP hLoc
  have h0 := localized_center e hr k
  have h1 : clampBox e.center δ e.center = e.center := clampBox_eq (by simpa using hδ.le)
  have hexp : (∫ ξ, clippedTerminal e k r δ f (terminalCenter e k) ξ ∂(stdPi k)) = stageExpect e k f := by
    have hm0 : clampBox (fun b : Fin (k+1) => e.limit.mstar b) δ
        (fun b : Fin (k+1) => e.limit.mstar b) = (fun b : Fin (k+1) => e.limit.mstar b) :=
      clampBox_eq (by simpa only [sub_self, norm_zero] using hδ.le)
    unfold stageExpect
    apply integral_congr_ae
    apply ae_of_all
    intro ξ
    simp only [clippedTerminal, terminalCenter, terminalMoments_center, h0, h1, hm0] <;> rfl
  rw [hexp] at h
  refine UniformOff.congrNear e h hP (lt_min hr hδ) fun θ n E hv => ?_
  have hθv : ‖θ-e.center‖ ≤ ‖terminalParam e k θ n E - terminalCenter e k‖ :=
    (norm_snd_le (terminalParam e k θ n E - terminalCenter e k).1).trans
      (norm_fst_le (terminalParam e k θ n E - terminalCenter e k))
  have hθr := localized_eq e (v := (terminalHat e k θ n E, θ))
    (((norm_fst_le (terminalParam e k θ n E - terminalCenter e k)).trans hv).trans (min_le_left _ _))
  have hθδ := clampBox_eq ((hθv.trans hv).trans (min_le_right _ _))
  have hmδ := clampBox_eq (((terminalMoments_lip l k (terminalParam e k θ n E) (terminalCenter e k)).trans hv).trans
    (min_le_right _ _))
  have hmδ' : clampBox (fun b : Fin (k+1) => e.limit.mstar b) δ
      (terminalMoments l k (terminalParam e k θ n E)) = terminalMoments l k (terminalParam e k θ n E) := by
    rw [← terminalMoments_center e k]
    exact hmδ
  let p := e.atParam θ
  let G := resGen e.mat e.tr (xM e.σ p.φ p.ψ) k E
  have hv := rowInv_all e.mat e.tr e.σ p.φ p.ψ k hk E
  have heval (i : Fin n) : clippedTerminal e k r δ f (terminalParam e k θ n E) (E i) =
      f (terminalMoments l k (terminalParam e k θ n E), θ) (G i) := by
    have hrow : zG e.mat e.tr e.σ p.φ k (terminalHat e k θ n E) (E i) = G i :=
      (congrFun hv.1 i).symm
    unfold clippedTerminal
    change f (clampBox (fun b => e.limit.mstar b) δ (terminalMoments l k (terminalParam e k θ n E)),
      clampBox e.center δ θ) (zG e.mat e.tr e.σ (localized e r (terminalHat e k θ n E, θ)).φ k
        (terminalHat e k θ n E) (E i)) = _
    rw [hmδ', hθr, hθδ]
    exact congrArg (f (terminalMoments l k (terminalParam e k θ n E), θ)) hrow
  unfold resampledAverage
  simp only [heval, terminalMoments_eq e k hk] <;> rfl

#print axioms uniform_readout_of_stage

end TensorEngine.Programs.GenX.ParamControlled
