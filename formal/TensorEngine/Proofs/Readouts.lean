/- Proofs of the Readouts claims (`tensor_engine/claims/readouts.py`): the identity of each claim is the tuple of
   the theorems in `Proofs/Readouts/` it states; the witnesses instantiate those theorems' hypotheses. -/
import TensorEngine.Generated.Readouts
import TensorEngine.Proofs.Readouts.AlignedUpdate
import TensorEngine.Proofs.Readouts.AlignedAsymptotics
import TensorEngine.Proofs.Readouts.CompositionProb
import TensorEngine.Proofs.Readouts.Transfer
import TensorEngine.Proofs.Readouts.Certificate
import TensorEngine.Proofs.Readouts.GaussianField

namespace TensorEngine

open MeasureTheory Filter Topology

namespace Readouts

/-- Constant alignment 1 on a point mass satisfies the hypotheses of the `a > 1/2` vanishing theorem. -/
theorem aligned_vanishes_witness :
    TendstoInMeasure (Measure.dirac () : Measure Unit)
      (fun (d : ℕ) (_ : Unit) => (d : ℝ) ^ (1 / 2 - 1 : ℝ) * 1) atTop (fun _ => 0) :=
  aligned_change_vanishes (μ := (Measure.dirac () : Measure Unit)) (fun _ _ => 1)
    (fun _ => measurable_const) aligned_witness 1 (by norm_num)

/-- The same alignment, with limit 1, satisfies the hypotheses of the `a < 1/2` non-tightness theorem. -/
theorem aligned_not_tight_witness :
    ¬ BoundedInProb (Measure.dirac () : Measure Unit)
      (fun (d : ℕ) (_ : Unit) => (d : ℝ) ^ (1 / 2 - 0 : ℝ) * 1) :=
  aligned_change_not_tight (μ := (Measure.dirac () : Measure Unit)) (fun _ _ => 1)
    (fun _ => measurable_const) (fun _ => 1) measurable_const
    (tendsto_const_nhds.congr fun _ => rfl) (by simp) 0 (by norm_num)

/-- ... and the hypotheses of the divergence theorem (limit bounded away from 0 by c = 1). -/
theorem aligned_diverges_witness (A : ℝ) :
    Tendsto (fun d : ℕ => (Measure.dirac () : Measure Unit) {_ω : Unit | A < |(d : ℝ) ^ (1 / 2 - 0 : ℝ) * 1|})
      atTop (𝓝 1) :=
  aligned_change_diverges (μ := (Measure.dirac () : Measure Unit)) (fun _ _ => 1)
    (fun _ => measurable_const) (fun _ => 1) measurable_const
    (tendsto_const_nhds.congr fun _ => rfl) 1 one_pos (Filter.Eventually.of_forall fun _ => by simp) 0
    (by norm_num) A

/-- The mean-transfer theorem applies to equal zero laws (p = 2, C = δ = 0, M = 1). -/
theorem mean_diff_hypotheses_witness :
    |∫ _ : Unit, (0 : ℝ) ∂(Measure.dirac () : Measure Unit) -
        ∫ _ : Unit, (0 : ℝ) ∂(Measure.dirac () : Measure Unit)| ≤ 1 * 0 + 2 * 0 * 1 ^ (1 - 2 : ℝ) :=
  mean_diff_le_of_bl (Measure.dirac () : Measure Unit) (Measure.dirac () : Measure Unit)
    (fun _ => 0) (fun _ => 0) measurable_const measurable_const 2 0 0 1 (by norm_num) le_rfl
    (by simp) (by simp) (by simp) (by simp) (fun f _ _ => by simp)

/-- Equal constant objectives and a minimiser satisfy the approximate-minimiser hypotheses. -/
theorem approximate_minimizer_hypotheses_witness :
    ∃ (md m : Unit → ℝ) (eps eps' : ℝ) (hstar hd : Unit),
      (∀ h, |md h - m h| ≤ eps) ∧ (∀ h, m hstar ≤ m h) ∧ md hd ≤ sInf (Set.range md) + eps' :=
  ⟨fun _ => 0, fun _ => 0, 0, 0, (), (), fun _ => by simp, fun _ => le_rfl, by simp⟩

/-- Zero stage maps satisfy the hypotheses of the causal-run error bound. -/
theorem causalRun_hypotheses_witness :
    ∃ (T T' : Fin 1 → (Fin 1 → ℝ) → ℝ) (L α : Fin 1 → ℝ), (∀ r, 0 ≤ L r) ∧
      (∀ r (z w : Fin 1 → ℝ),
        |T r z - T r w| ≤ L r * ∑ j ∈ Finset.univ.filter (· < r), |z j - w j|) ∧
      (∀ r z, |T' r z - T r z| ≤ α r) :=
  ⟨fun _ _ => 0, fun _ _ => 0, fun _ => 0, fun _ => 0, fun _ => le_rfl,
    fun _ _ _ => by simp, fun _ _ => by simp⟩

end Readouts

theorem aligned_readout_exponent_identity_holds : aligned_readout_exponent_identity :=
  ⟨Readouts.aligned_readout_identity, Readouts.aligned_change_vanishes, Readouts.aligned_change_not_tight,
    Readouts.aligned_change_diverges⟩

theorem adam_damping_executed_identity_holds : adam_damping_executed_identity :=
  ⟨Readouts.adamUpdate_scale_damping, Readouts.adamStep_scale, Readouts.damped_ratio_linear_error⟩

theorem readout_transfer_identity_holds : readout_transfer_identity :=
  ⟨fun T Tl Z₀ Zl hTm hZ₀m hp hZ₀ r =>
      Readouts.tendstoInMeasure_causalExecution T Tl Z₀ Zl hTm hZ₀m hp hZ₀ r,
    Readouts.mean_diff_le_of_bl, Readouts.approximate_minimizer_transfer, Readouts.causalRun_sum_dist_le⟩

theorem readout_certificate_steps_identity_holds : readout_certificate_steps_identity :=
  ⟨Readouts.uniform_limit_in_probability, Readouts.charFun_tendsto_of_conditional_gaussian,
    Readouts.integral_sup_le_card_rpow, Readouts.gaussian_characteristic_limit,
    Readouts.interpolation_chaining_bound, Readouts.geometric_interpolation_chaining_bound⟩

end TensorEngine
