/- Off-rank estimates for deterministic and independent external parameters. -/
import TensorEngine.Proofs.Programs.Resampling.OffRankReadout
import TensorEngine.Proofs.Programs.Resampling.JointLaw

open Filter MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate

variable {M l : ℕ} (e : ExtSpec M l) {order : ℕ}

/-- Uniform off-rank bound for deterministic covariates (including the parameter-free case). -/
theorem uniform_off_rank (he : ExtLocal e) (f : e.Test) (hf : e.LocalTest f) (ε : ℝ) (hε : 0 < ε) :
    ∃ δ > 0, ∃ C : ℝ≥0∞, C ≠ ∞ ∧ ∀ θ, ‖θ - e.center‖ < δ → ∀ n ≥ 1,
      matsLaw M n ({W | ε ≤ |e.average f θ n W - e.expect f|} \ e.badRank θ e.K n)
        ≤ C / (n : ℝ≥0∞)^order := by
  have hs := uniform_stage_off_rank (order := order) e he e.K le_rfl
  obtain ⟨δ, hδ, C, hC, hb⟩ := uniform_readout_of_stage e he le_rfl hs f hf ε hε
  refine ⟨δ, hδ, C, hC, fun θ hθ n hn => ?_⟩
  let S := {G : Fin n → Fin e.K → ℝ |
    ε ≤ |(∑ i, f ((fun b => momF (e.atParam θ).ψ G b), θ) (G i)) / n - e.expect f|}
  have hS : MeasurableSet S := by
    refine measurableSet_le measurable_const (Measurable.abs ?_)
    refine Measurable.sub_const ((Finset.measurable_sum _ fun i _ => ?_).div_const _) _
    have hm : Measurable fun G : Fin n → Fin e.K → ℝ => fun b : Fin (e.K + 1) => momF (e.atParam θ).ψ G b :=
      measurable_pi_iff.2 fun b => measurable_momF_of_meas (fun a =>
        (he.measPsi a).comp ((measurable_fst.prodMk measurable_const).prodMk measurable_snd)) b
    exact hf.measurable.comp ((hm.prodMk (measurable_const (a := θ))).prodMk (measurable_pi_apply i))
  exact (prefix_off_rank_transport e he θ le_rfl S hS).le.trans (hb θ hθ.le n hn)

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
  (W : Coupling M Ω P) (Θ : ℕ → Ω → Fin l → ℝ)

/-- Off-rank bound for independent covariates, with no independence required across widths. -/
theorem independent_off_rank (he : ExtLocal e) (hΘ : ∀ n, Measurable (Θ n))
    (hInd : ∀ n, IndepFun (Θ n) (W.weights n) P)
    (f : e.Test) (hf : e.LocalTest f) (ε : ℝ) (hε : 0 < ε) :
    ∃ δ > 0, ∃ C : ℝ≥0∞, C ≠ ∞ ∧ ∀ n ≥ 1,
      P ({ω | ε ≤ |e.average f (Θ n ω) n (W.weights n ω) - e.expect f|} \
        ({ω | W.weights n ω ∈ e.badRank (Θ n ω) e.K n} ∪ {ω | δ ≤ ‖Θ n ω - e.center‖}))
        ≤ C / (n : ℝ≥0∞)^order := by
  obtain ⟨δ, hδ, C, hC, hb⟩ := uniform_off_rank (order := order) e he f hf ε hε
  exact ⟨δ, hδ, C, hC, integrate_off_rank_joint e W Θ he hΘ hInd f hf ε δ C hb⟩

#print axioms uniform_off_rank
#print axioms independent_off_rank

end TensorEngine.Programs.GenX.ParamControlled
