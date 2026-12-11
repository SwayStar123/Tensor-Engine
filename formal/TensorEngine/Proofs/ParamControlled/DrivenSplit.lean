-- owner: S-G5b
import TensorEngine.Proofs.ParamControlled.DrivenDefs

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
  {M l : ℕ} (e : ExtSpec M l) (W : Coupling M Ω P) (Θ : ℕ → Ω → Fin l → ℝ)

abbrev drivenRows (a n : ℕ) (ω : Ω) := (e.atParam (Θ n ω)).rows a n (W.weights n ω)
abbrev drivenFrozen (a n : ℕ) (ω : Ω) := e.limit.frozenRows a n (W.weights n ω)
abbrev drivenParams (a n : ℕ) (ω : Ω) : (Fin a → ℝ) × (Fin l → ℝ) :=
  ((fun b => (e.atParam (Θ n ω)).moment a b n (W.weights n ω)), Θ n ω)

/-- Freezing the external parameter leaves a locally regular fixed program. -/
lemma extLocal_freeze (he : ExtLocal e) : ClassALoc e.limit := by
  sorry

/-- Frozen row readout depends only on the one-width weight marginal. -/
lemma coupled_frozen_readout {a : ℕ} (hA : ClassALoc e.limit)
    (hf : FrozenReadout (matsLaw M) (e.limit.frozenRows a) (e.limit.row a)) :
    FrozenReadout (fun _ => P) (drivenFrozen e W a) (e.limit.row a) := by
  sorry

/-- Finite-dimensional parameter convergence follows from the moment and external tails. -/
lemma driven_params_close (hΘ : ParamCvI ProbRate P Θ e.center) {S : Set ℕ} {a : ℕ}
    (h : DrivenStage e W Θ S a) :
    ParamClose (fun _ => P) (drivenParams e W Θ a) ((fun b => e.limit.mstar b), e.center) := by
  sorry

/-- Starred regular rows have finite polynomial moments. -/
lemma limit_row_integrable {a : ℕ} (ha : a ≤ e.K) (hA : ClassALoc e.limit) (q : ℕ) :
    Integrable (fun ξ => (1 + ‖e.limit.row a ξ‖)^q) (stdPi a) := by
  sorry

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
