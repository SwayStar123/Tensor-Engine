/- A matched Gaussian model separates the two depth scalings after two executed SGD steps, relative to the first-order term. -/
import TensorEngine.Proofs.BlockDepthTwo.HalfTwoStepRelative
import TensorEngine.Proofs.BlockDepthTwo.OneTwoStepRelative
import TensorEngine.Proofs.BlockDepthTwo.BoundaryRates

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Programs Programs.ResNet

/-- The alpha-one relative discrepancy remains between positive finite constants on the quartic width ray. -/
theorem one_secondSGD_relative_quartic_theta :
    Tendsto (fun N => matsLaw (2 * (N + 1)) ((N + 1) ^ 4)
      {W | |oneSecondLinear (1 / 68719476736) 1 (fun _ => 1) W| < 3 / 8796093022208 ∨
        oneSecondRelativeGap (1 / 68719476736) 1 (fun _ => 1) W < 1 / 13107200 ∨
        (16777216 / 3 : ℝ) < oneSecondRelativeGap (1 / 68719476736) 1 (fun _ => 1) W}) atTop (𝓝 0) := by
  have hones : ∀ L, 0 < L → Stab.ms (fun _ : Fin (L ^ 4) => (1 : ℝ)) = 1 := by
    intro L hL
    rw [← nrm_sq, ones_nrm (pow_pos hL 4)]
    norm_num
  have hb := probability_boundaryEvent_quartic_ray_tendsto
    (fun L _ => 1) (fun L _ => 1) hones hones (by norm_num : (0 : ℝ) < 1 / 1024)
  have hlim : Tendsto (fun L => matsLaw (2 * L) (L ^ 4)
      {W | |oneSecondLinear (1 / 68719476736) 1 (fun _ => 1) W| < 3 / 8796093022208 ∨
        oneSecondRelativeGap (1 / 68719476736) 1 (fun _ => 1) W < 1 / 13107200 ∨
        (16777216 / 3 : ℝ) < oneSecondRelativeGap (1 / 68719476736) 1 (fun _ => 1) W}) atTop (𝓝 0) := by
    apply tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hb
      (Eventually.of_forall fun _ => zero_le) ?_
    filter_upwards [eventually_gt_atTop 0] with L hL
    apply measure_mono
    intro W hbad hW
    have hg := one_secondSGD_relative_bounds_on_boundary (c0 := 1 / 68719476736)
      (a := 1) (R := 8) (δ := 1 / 1048576) (r := 1 / 1024)
      (pow_pos hL 4) hL (by norm_num) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num) (fun _ => 1) (ones_nrm (pow_pos hL 4)) hW
      (by convert twoStep_witness_constants.1 using 1; norm_num)
      twoStep_witness_constants.2.1 twoStep_witness_constants.2.2
    norm_num only at hg
    exact hbad.elim (not_lt_of_ge hg.1) (fun h => h.elim (not_lt_of_ge hg.2.1) (not_lt_of_ge hg.2.2))
  exact hlim.comp (tendsto_add_atTop_nat 1)

/-- Same Gaussian model, loss, data, residual base factor, and rate base: relative to the true first-order term, alpha-half vanishes while alpha-one stays Θ(1). -/
theorem secondSGD_depth_scale_separation :
    (∀ ε : ℝ, 0 < ε →
      Tendsto (fun N => matsLaw (2 * (N + 1)) ((N + 1) ^ 4)
        {W | |halfSecondLinear (1 / 68719476736) 68719476736 id (fun _ => 1) (fun _ => 1) W|
            < 1 / 16384 * (1 / 68719476736) ∨
          ε ≤ halfSecondRelativeGap (1 / 68719476736) 68719476736 id (fun _ => 1) (fun _ => 1) W})
        atTop (𝓝 0)) ∧
    Tendsto (fun N => matsLaw (2 * (N + 1)) ((N + 1) ^ 4)
      {W | |oneSecondLinear (1 / 68719476736) 1 (fun _ => 1) W| < 3 / 8796093022208 ∨
        oneSecondRelativeGap (1 / 68719476736) 1 (fun _ => 1) W < 1 / 13107200 ∨
        (16777216 / 3 : ℝ) < oneSecondRelativeGap (1 / 68719476736) 1 (fun _ => 1) W})
      atTop (𝓝 0) :=
  ⟨half_secondSGD_relative_quartic_ray, one_secondSGD_relative_quartic_theta⟩

#print axioms one_secondSGD_relative_quartic_theta
#print axioms secondSGD_depth_scale_separation

end TensorEngine.BlockDepthTwo
