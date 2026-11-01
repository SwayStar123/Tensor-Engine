/- Coherence and the output change at depth two (`coherence_two`, `outChange_two`), hence Stage 1 at k = 2: the row
   model's limits transfer to the draw through the tuple's law (`law_k2`), off the NonDeg bad set. -/
import TensorEngine.Soundness.K2LlnC
import TensorEngine.Soundness.K2StepBasic
import TensorEngine.Soundness.StageK

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

open Programs (CvP)

section Targets

variable {d : ℕ} (S : Setup 2 d)

/-- No layer gradient vanishes (`nonDeg_all 2`, probability 0 at every n ≥ 1). -/
lemma tendsto_k2BadZ (hS : Hyp S) : Tendsto (fun n => law 2 d n (k2BadZ S n)) atTop (𝓝 0) := by
  refine tendsto_of_null ?_
  filter_upwards [eventually_gt_atTop 0] with n hn
  have : k2BadZ S n = ⋃ l, {z | layerRms (S.grad (S.init (xstar 2) z)) l = 0} := by
    ext z
    simp [k2BadZ]
  rw [this]
  exact measure_iUnion_null fun l => (nonDeg_all 2 d S hS n hn _).1 l

/-- The rows' bad set has the law of the draw's (`law_k2`, `k2Map_bad`). -/
lemma tendsto_pm_bad (hS : Hyp S) : Tendsto (fun n => rowLaw d n (k2Of S ⁻¹' k2Bad S)) atTop (𝓝 0) := by
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds (tendsto_k2BadZ S hS)
    (Eventually.of_forall fun n => zero_le) ?_
  filter_upwards [eventually_gt_atTop 0] with n hn
  have hm := congrArg (fun m => m (k2Bad S)) (law_k2 S hS hn)
  simp only [Measure.map_apply (measurable_k2Map S hS) (measurableSet_k2Bad S hS),
    Measure.map_apply (measurable_k2Of S hS) (measurableSet_k2Bad S hS)] at hm
  rw [← hm]
  exact measure_mono fun z hz => k2Map_bad S hS hn z hz

/-- The rows' `|Φ|` is bounded away from 0 when `Φ` is one of two averages with nonzero limits off the bad set. -/
private lemma aboveP_rows (hS : Hyp S) {Φ : ∀ n, X2 d n → ℝ} {Y : ℝ → ∀ n, JRows d n × IRows n → ℝ} {c : ℝ → ℝ}
    (hY : ∀ σ : ℝ, (σ = 1 ∨ σ = -1) → CvP (rowLaw d) (Y σ) (c σ)) (hc : ∀ σ : ℝ, (σ = 1 ∨ σ = -1) → c σ ≠ 0)
    (hΦ : ∀ n, 0 < n → ∀ q : JRows d n × IRows n, k2Of S q ∉ k2Bad S →
      Φ n (k2Of S q) = Y (k2sgn S (k2Of S q).1.1.1 (k2Of S q).1.1.2) n q) :
    AboveP (rowLaw d) (fun n q => |Φ n (k2Of S q)|) fun _ _ => 1 := by
  refine aboveP_abs_of_two (B := fun n => k2Of S ⁻¹' k2Bad S) (tendsto_pm_bad S hS) (hY 1 (Or.inl rfl))
    (hY (-1) (Or.inr rfl)) (hc 1 (Or.inl rfl)) (hc (-1) (Or.inr rfl)) ?_
  filter_upwards [eventually_gt_atTop 0] with n hn q hq
  rw [hΦ n hn q hq]
  rcases k2sgn_of S q hq with h | h
  · exact Or.inl (by rw [h])
  · exact Or.inr (by rw [h])

theorem coherence_two : Coherence 2 := by
  intro d S hS
  refine aboveP_of_model (ν := rowLaw d) (f := fun n => k2Map S (n := n)) (g := fun n => k2Of S (n := n))
    (fun n => measurable_k2Map S hS) (fun n => measurable_k2Of S hS) ?_ (Φ := fun n => k2coh S (n := n))
    (fun n => measurable_k2coh S hS) (tendsto_k2BadZ S hS) ?_ ?_
  · filter_upwards [eventually_gt_atTop 0] with n hn using law_k2 S hS hn
  · filter_upwards [eventually_gt_atTop 0] with n hn z hz using coh_k2 S hS hn z hz
  · refine aboveP_rows S hS (Y := fun σ n q => mCoh S σ q) (c := cohS S) (fun σ hσ => cvP_mCoh S hS hσ)
      (fun σ hσ => right_ne_zero_of_mul (sigma_cohS_neg S hS hσ).ne) ?_
    intro n hn q hq
    exact k2coh_of S hS hn q hq

theorem outChange_two : OutChange 2 := by
  intro d S hS
  refine aboveP_of_model (ν := rowLaw d) (f := fun n => k2Map S (n := n)) (g := fun n => k2Of S (n := n))
    (fun n => measurable_k2Map S hS) (fun n => measurable_k2Of S hS) ?_ (Φ := fun n => k2out S (n := n))
    (fun n => measurable_k2out S hS) (tendsto_k2BadZ S hS) ?_ ?_
  · filter_upwards [eventually_gt_atTop 0] with n hn using law_k2 S hS hn
  · filter_upwards [eventually_gt_atTop 0] with n hn z hz using f1_sub_f0_k2 S hS hn z hz
  · refine aboveP_rows S hS (Y := fun σ n q => mOut S σ q)
      (c := fun σ => S.c (Fin.last 2, .sigma) * cohS S σ - S.c (Fin.last 2, .mu) * σ * outTS S σ)
      (fun σ hσ => cvP_mOut S hS hσ) (fun σ hσ => outS_ne S hS hσ) ?_
    intro n hn q hq
    exact k2out_of S hS hn q hq

/-- Stage 1 at depth two, unconditionally: `stage1At_of_step 2 coherence_two _ outChange_two` (`ChangeLower 2` is
    vacuous). -/
theorem stage1At_two : Stage1At 2 :=
  stage1At_of_step 2 coherence_two (changeLower_of_le_two le_rfl) outChange_two

end Targets

end TensorEngine.Soundness
