/- The alpha = 1/2 first-order second-step term stays bounded below, so its gap is also small relative to it. -/
import TensorEngine.Proofs.BlockDepthTwo.BoundaryRates
import TensorEngine.Proofs.BlockDepthTwo.HalfIntervals
import TensorEngine.Proofs.BlockDepthTwo.HalfLinearTail
import TensorEngine.Proofs.BlockDepthTwo.HalfTwoStepLimit
import TensorEngine.Proofs.BlockDepthTwo.HalfTwoStepLinear

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Programs Programs.ResNet

/-- On n = L⁴ the absolute true first-order term of the alpha-half model stays above a fixed constant with probability tending to one. -/
theorem half_secondSGD_linear_quartic_ray :
    Tendsto (fun N => matsLaw (2 * (N + 1)) ((N + 1) ^ 4)
      {W | |halfSecondLinear (1 / 68719476736) 68719476736 id (fun _ => 1) (fun _ => 1) W|
        < 1 / 16384 * (1 / 68719476736)}) atTop (𝓝 0) := by
  have hq : (1 + 2 / (1 / 4 : ℝ)) ^ 2 * Real.exp (-(4 ^ 2 / 2)) < 1 := by
    norm_num only
    exact lt_of_le_of_lt witness_q (by norm_num)
  have hones : ∀ L, 0 < L → Stab.ms (fun _ : Fin (L ^ 4) => (1 : ℝ)) = 1 := by
    intro L hL
    rw [← nrm_sq, ones_nrm (pow_pos hL 4)]
    norm_num
  have hE1 : Tendsto (fun L : ℕ => matsLaw (2 * L) (L ^ 4)
      {W | (¬ ∀ k, Stab.OpNormLe (fun i j => DepthRay.wOf W k i j / Real.sqrt (L ^ 4 : ℕ)) 8) ∨
        W ∈ intervalBad (initBlockOp (1 / 68719476736 / Real.sqrt L))
          (intervalGain (1 / 68719476736) 8 (8 * (1 / 68719476736) * 8)) L}) atTop (𝓝 0) := by
    have hspec : Tendsto (fun L : ℕ => (id L : ℝ) *
        ((1 + 2 / (1 / 4 : ℝ)) ^ 2 * Real.exp (-(4 ^ 2 / 2))) ^ L ^ 4) atTop (𝓝 0) := by
      simpa only [id_eq, pow_one] using weighted_geometric_quartic_tendsto (by positivity) hq 1
    have hint : Tendsto (fun L : ℕ => (id L : ℝ) ^ 2 * (5 * Real.exp (-4)) ^ L ^ 4) atTop (𝓝 0) :=
      weighted_geometric_quartic_tendsto (by positivity) five_exp_neg_four_lt_one 2
    have htot := half_total_tail_joint_tendsto (nN := fun L => L ^ 4) (LN := id)
      (c0 := 1 / 68719476736) (R := 8) (by norm_num) (by norm_num)
      (tendsto_pow_atTop (by decide)) tendsto_id hspec hint 0
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds htot
      (Eventually.of_forall fun _ => zero_le) ?_
    filter_upwards [eventually_gt_atTop 0] with L hL
    have h := gaussian_intervals_and_op_bound (pow_pos hL 4) hL (c0 := 1 / 68719476736)
      (anet := 1 / 4) (t := 4) (s := 8 * (1 / 68719476736) * 8) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num)
    dsimp only at h
    rw [show (4 : ℝ) / (1 - 2 * (1 / 4)) = 8 by norm_num] at h
    exact h.trans (le_add_right le_rfl)
  have hE2 := probability_boundaryEvent_quartic_ray_tendsto
    (fun L _ => 1) (fun L _ => 1) hones hones (by norm_num : (0 : ℝ) < 1 / 1024)
  have hE3 : Tendsto (fun L : ℕ => matsLaw (2 * L) (L ^ 4)
      {W | 1 / 8 ≤ 1 / 68719476736 / Real.sqrt L *
        rawCorrSum (1 / 68719476736 / Real.sqrt L) (fun _ => 1) (fun _ => 1) W}) atTop (𝓝 0) :=
    rawCorrSum_quartic_ray_tendsto (u := fun L _ => 1) (by norm_num) (1 / 8) (by norm_num) hones
  have hE4 : Tendsto (fun L : ℕ => matsLaw (2 * L) (L ^ 4)
      {W | (∀ k, Stab.OpNormLe (fun i j => DepthRay.wOf W k i j / Real.sqrt (L ^ 4 : ℕ)) 8) ∧
        ∃ l < L, 1 / 8 ≤ |1 / 68719476736 / Real.sqrt L| *
          backCorrSum (1 / 68719476736 / Real.sqrt L) (fun _ => 1) W l}) atTop (𝓝 0) :=
    backCorrSum_quartic_ray_tendsto (u := fun L _ => 1) (by norm_num) (by norm_num) (1 / 8)
      (by norm_num) hones
  have hE5 : Tendsto (fun L : ℕ => matsLaw (2 * L) (L ^ 4)
      {W | 1 / 8 ≤ 1 / 68719476736 / Real.sqrt L *
        uBackCorrSum (1 / 68719476736 / Real.sqrt L) (fun _ => 1) W}) atTop (𝓝 0) :=
    uBackCorrSum_quartic_ray_tendsto (u := fun L _ => 1) (by norm_num) (1 / 8) (by norm_num) hones
  have hsum := (((hE1.add hE2).add hE3).add hE4).add hE5
  rw [add_zero, add_zero, add_zero, add_zero] at hsum
  have hlim : Tendsto (fun L : ℕ => matsLaw (2 * L) (L ^ 4)
      {W | |halfSecondLinear (1 / 68719476736) 68719476736 id (fun _ => 1) (fun _ => 1) W|
        < 1 / 16384 * (1 / 68719476736)}) atTop (𝓝 0) := by
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hsum
      (Eventually.of_forall fun _ => zero_le) ?_
    filter_upwards [eventually_ge_atTop 16777216] with L hL
    have hL0 : 0 < L := by omega
    have hLr : (0 : ℝ) < Real.sqrt L := Real.sqrt_pos.2 (Nat.cast_pos.2 hL0)
    refine le_trans (measure_mono ?h1) ((measure_union_le _ _).trans (add_le_add
      ((measure_union_le _ _).trans (add_le_add ((measure_union_le _ _).trans
        (add_le_add (measure_union_le _ _) le_rfl)) le_rfl)) le_rfl))
    case h1 =>
      intro W hW
      by_contra hno
      simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le, not_and, not_exists] at hno hW
      obtain ⟨⟨⟨⟨⟨hop, hint⟩, hbd⟩, hfwd⟩, hback⟩, hinput⟩ := hno
      have hop' := not_not.1 hop
      have hbd' := not_not.1 hbd
      have hpos : 0 < 1 / 68719476736 / Real.sqrt L := by positivity
      refine absurd (halfSecondLinear_matched (by positivity) hL hop' hint
        (fun l hl => (hbd'.2 l hl).2.1) hinput.le hfwd.le ?_) (not_le.2 hW)
      intro l hl
      have h := hback hop' l hl
      rw [abs_of_pos hpos] at h
      exact h.le
  exact hlim.comp (tendsto_add_atTop_nat 1)

/-- Relative to the true first-order term, the alpha-half second-step gap vanishes on n = L⁴. -/
theorem half_secondSGD_relative_quartic_ray (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun N => matsLaw (2 * (N + 1)) ((N + 1) ^ 4)
      {W | |halfSecondLinear (1 / 68719476736) 68719476736 id (fun _ => 1) (fun _ => 1) W|
          < 1 / 16384 * (1 / 68719476736) ∨
        ε ≤ halfSecondRelativeGap (1 / 68719476736) 68719476736 id (fun _ => 1) (fun _ => 1) W})
      atTop (𝓝 0) := by
  have hgap := half_secondSGD_matched_quartic_ray (ε * (1 / 16384 * (1 / 68719476736)))
    (by positivity)
  have hsum := half_secondSGD_linear_quartic_ray.add hgap
  rw [add_zero] at hsum
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hsum
    (Eventually.of_forall fun _ => zero_le) (Eventually.of_forall fun N => ?_)
  refine le_trans (measure_mono ?_) (measure_union_le _ _)
  intro W hW
  by_cases hs : |halfSecondLinear (1 / 68719476736) 68719476736 id (fun _ => 1) (fun _ => 1) W|
      < 1 / 16384 * (1 / 68719476736)
  · exact Or.inl hs
  · right
    have hrel := hW.resolve_left hs
    have hpos : 0 < |halfSecondLinear (1 / 68719476736) 68719476736 id (fun _ => 1)
        (fun _ => 1) W| := lt_of_lt_of_le (by positivity) (not_lt.1 hs)
    have h := (le_div_iff₀ hpos).1 hrel
    calc ε * (1 / 16384 * (1 / 68719476736)) ≤ ε * |halfSecondLinear (1 / 68719476736)
          68719476736 id (fun _ => 1) (fun _ => 1) W| :=
        mul_le_mul_of_nonneg_left (not_lt.1 hs) hε.le
      _ ≤ _ := h

#print axioms half_secondSGD_linear_quartic_ray
#print axioms half_secondSGD_relative_quartic_ray

end TensorEngine.BlockDepthTwo
