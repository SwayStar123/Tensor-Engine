import TensorEngine.Proofs.ParamControlled.DrivenDefs
import TensorEngine.Proofs.ParamControlled.Mixed
import TensorEngine.Proofs.Programs.Resampling.ClampLimit
import TensorEngine.Proofs.Programs.Resampling.ClassInclusions
import TensorEngine.Proofs.Programs.Resampling.External
import TensorEngine.Proofs.Programs.Resampling.JointRow

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate NonSmooth

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
  {M l : ℕ} (e : ExtSpec M l) (W : Coupling M Ω P) (Θ : ℕ → Ω → Fin l → ℝ)

abbrev drivenRows (a n : ℕ) (ω : Ω) := (e.atParam (Θ n ω)).rows a n (W.weights n ω)
abbrev drivenFrozen (a n : ℕ) (ω : Ω) := e.limit.frozenRows a n (W.weights n ω)
abbrev drivenParams (a n : ℕ) (ω : Ω) : (Fin a → ℝ) × (Fin l → ℝ) :=
  ((fun b => (e.atParam (Θ n ω)).moment a b n (W.weights n ω)), Θ n ω)

/-- Freezing the external parameter leaves a locally regular fixed program. -/
lemma extLocal_freeze (he : ExtLocal e) : ClassALoc e.limit := by
  let atCenter {k : ℕ} (x : (Fin k → ℝ) × (Fin k → ℝ)) := ((x.1, e.center), x.2)
  have hm {k : ℕ} : Measurable (atCenter (k := k)) :=
    (measurable_fst.prodMk measurable_const).prodMk measurable_snd
  have hc {k : ℕ} : Continuous (atCenter (k := k)) :=
    (continuous_fst.prodMk continuous_const).prodMk continuous_snd
  have tails {k : ℕ} {f : (Fin k → ℝ) × (Fin l → ℝ) → (Fin k → ℝ) → ℝ}
      (hf : Measurable (Function.uncurry f)) :
      Measurable (stacked (fun m u => f (m, e.center) u)) := by
    let pair (v : Fin (k + k) → ℝ) :=
      ((fun b : Fin k => v (Fin.castAdd k b)), (fun b : Fin k => v (Fin.natAdd k b)))
    have hpair : Measurable pair :=
      (measurable_pi_iff.2 fun b => measurable_pi_apply (Fin.castAdd k b)).prodMk
        (measurable_pi_iff.2 fun b => measurable_pi_apply (Fin.natAdd k b))
    change Measurable ((Function.uncurry f ∘ atCenter) ∘ pair)
    exact (hf.comp hm).comp hpair
  have loc {k : ℕ} {f : (Fin k → ℝ) × (Fin l → ℝ) → (Fin k → ℝ) → ℝ}
      {c : Fin k → ℝ} {z : (Fin k → ℝ) → Fin k → ℝ} (hf : LocalRegAt f (c, e.center) z) :
      LocalRegAt (fun m u => f (m, e.center) u) c z := by
    refine ⟨hf.measurable.comp hm, ?_, ?_⟩
    · filter_upwards [hf.continuous] with ξ hξ
      exact hξ.comp (x := (c, z ξ)) hc.continuousAt
    · obtain ⟨δ, hδ, C, q, hC, hb⟩ := hf.growth
      refine ⟨δ, hδ, C, q, hC, fun m u hmu => hb (m, e.center) u ?_⟩
      simpa only [Prod.norm_def, Prod.fst_sub, Prod.snd_sub, sub_self, norm_zero, max_eq_left (norm_nonneg _)] using hmu
  exact ⟨fun a _ => tails (he.measPhi a), fun b _ => tails (he.measPsi b),
    fun a ha => loc (he.inputs a ha), fun b hb => loc (he.moments b hb)⟩

/-- Frozen row readout depends only on the one-width weight marginal. -/
lemma coupled_frozen_readout {a : ℕ} (hA : ClassALoc e.limit)
    (hf : FrozenReadout (matsLaw M) (e.limit.frozenRows a) (e.limit.row a)) :
    FrozenReadout (fun _ => P) (drivenFrozen e W a) (e.limit.row a) := by
  intro f h
  exact (hf f h).transport rateClosed_probRate W.measurable W.marginal

/-- Finite-dimensional parameter convergence follows from the moment and external tails. -/
lemma driven_params_close (hΘ : ParamCvI ProbRate P Θ e.center) {S : Set ℕ} {a : ℕ}
    (h : DrivenStage e W Θ S a) :
    ParamClose (fun _ => P) (drivenParams e W Θ a) ((fun b => e.limit.mstar b), e.center) := by
  have hm := CvI.norm_pi rateClosed_probRate fun b : Fin a => h.1 b b.isLt.le
  intro ε hε
  refine rateClosed_probRate.mono (fun n => (measure_mono fun ω hω => ?_).trans (measure_union_le _ _))
    (rateClosed_probRate.add (hm ε hε) (hΘ ε hε))
  have heω : ε ≤ ‖drivenParams e W Θ a n ω - ((fun b : Fin a => e.limit.mstar b), e.center)‖ := hω
  rw [Prod.norm_def, le_max_iff] at heω
  simpa only [drivenParams, Prod.fst_sub, Prod.snd_sub, Set.mem_union, Set.mem_ofPred_eq, sub_zero,
    abs_of_nonneg (norm_nonneg _)] using heω

/-- Starred regular rows have finite polynomial moments. -/
lemma limit_row_integrable {a : ℕ} (ha : a ≤ e.K) (hA : ClassALoc e.limit) (q : ℕ) :
    Integrable (fun ξ => (1 + ‖e.limit.row a ξ‖)^q) (stdPi a) := by
  obtain ⟨δ, hδ, hrad⟩ := exists_commonRadius e.limit hA
  let p := e.limit.clamped δ
  have hp : p.Global := classA_clamp e.limit hA hδ hrad
  have hrow : p.row a = e.limit.row a := ((thetaStarG_clamp e.limit hδ).1 a ha).2
  rw [← hrow]
  have hcont := contAt_star p.mat p.tr p.σ hp ha
  have hPB (i : Fin a) : PB (fun ξ => p.row a ξ i) := by
    obtain ⟨hm, C, r, D, hC, hb, _⟩ :=
      locReg_stGA p.mat p.tr p.σ hp.1 a (p.star a) hcont i 0
    exact ⟨hm, C, r, hC, fun ξ => hb _ ξ (by simp)⟩
  have hQ : PB (fun u : Fin a → ℝ => (1 + ‖u‖)^q) :=
    ⟨((continuous_const.add continuous_norm).pow q).measurable, 1, q, zero_le_one, fun u => by
      rw [abs_of_nonneg (by positivity), one_mul]⟩
  obtain ⟨hm, C, r, _, hb⟩ := pb_comp_pb hPB hQ
  exact integrable_stdPi_of_growth hm.aestronglyMeasurable hb

/-- Apply the mixed split to the unscaled input map. -/
lemma driven_raw_input_close (he : ExtLocal e) (hΘ : ParamCvI ProbRate P Θ e.center)
    {S : Set ℕ} {a : ℕ} (ha : a < e.K) (h : DrivenStage e W Θ S a)
    (hi : Admissible S 2 (e.φ a) ((fun b => e.limit.mstar b), e.center) (e.limit.row a)) :
    CvI ProbRate (fun _ => P) (fun n ω => (∑ i,
      readError 2 (e.φ a) (drivenParams e W Θ a) ((fun b => e.limit.mstar b), e.center)
        (drivenRows e W Θ a) (drivenFrozen e W a) n ω i) / n) 0 := by
  have hA := extLocal_freeze e he
  exact goodBad_split_mixed (Or.inr rfl) hi
    (coupled_frozen_readout e W hA (frozen_readout e.limit hA ha.le))
    (limit_row_integrable e ha.le hA) (driven_params_close e W Θ hΘ h) h.2.1 h.2.2

end TensorEngine.Programs.GenX.ParamControlled
