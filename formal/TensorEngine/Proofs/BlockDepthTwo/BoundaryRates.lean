/- Gaussian initialization failure rates on polynomial width/depth rays. -/
import TensorEngine.Proofs.BlockDepthTwo.BoundaryEvent

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Programs Programs.ResNet

variable {n L : ℕ}

/-- A finite-width boundary-event failure bound with a useful joint width/depth ratio. -/
lemma probability_boundaryEvent_unit_le (hn : 0 < n) (u v : Vec n)
    (hu : Stab.ms u = 1) (hv : Stab.ms v = 1) {r : ℝ} (hr : 0 < r) :
    (matsLaw (2 * L) n).real {W | ¬ boundaryEvent 8 r u v W} ≤
      (66 + 1 / r ^ 2) * L / n := by
  have hbase := probability_boundaryEvent_compl_le (L := L) hn u v (by rw [hu]; norm_num)
    (by rw [hv]; norm_num) hr (anet := 1 / 4) (t := 4) (by norm_num) (by norm_num) (by norm_num)
  norm_num only [show (4 : ℝ) / (1 - 2 * (1 / 4)) = 8 by norm_num,
    show ((1 : ℝ) + 2 / (1 / 4)) ^ 2 = 81 by norm_num,
    show -((4 : ℝ) ^ 2 / 2) = -8 by norm_num, hu, hv, one_mul] at hbase
  have hnR : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have hop : (81 * Real.exp (-8)) ^ n ≤ 1 / (n : ℝ) := by
    calc (81 * Real.exp (-8)) ^ n ≤ Real.exp (-1) ^ n := by gcongr; exact boundary_operator_base
      _ = Real.exp (-(n : ℝ)) := by rw [← Real.exp_nat_mul]; congr 1; ring
      _ ≤ _ := exp_neg_le_div _ hnR
  have hen : Real.exp (-(n : ℝ) / 32) ≤ 32 / n := by
    have h := exp_neg_le_div ((n : ℝ) / 32) (by positivity)
    convert h using 1 <;> ring
  have he0 : 0 ≤ Real.exp (-(n : ℝ) / 32) := (Real.exp_pos _).le
  have hc0 : 0 ≤ 1 / (n : ℝ) / r ^ 2 := by positivity
  have heq : L • (ENNReal.ofReal (Real.exp (-(n : ℝ) / 32)) +
      (ENNReal.ofReal (Real.exp (-(n : ℝ) / 32)) + ENNReal.ofReal (1 / (n : ℝ) / r ^ 2))) =
      ENNReal.ofReal ((L : ℝ) * (2 * Real.exp (-(n : ℝ) / 32) + 1 / (n : ℝ) / r ^ 2)) := by
    rw [nsmul_eq_mul, ← ENNReal.ofReal_add he0 hc0, ← ENNReal.ofReal_add he0 (add_nonneg he0 hc0),
      ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (Nat.cast_nonneg L)]
    congr 1
    ring
  rw [heq, ← ENNReal.ofReal_add (by positivity) (by positivity)] at hbase
  have hb := ENNReal.toReal_mono (by finiteness) hbase
  rw [ENNReal.toReal_ofReal (by positivity)] at hb
  refine hb.trans ?_
  have h1 := mul_le_mul_of_nonneg_left hop (show 0 ≤ 2 * (L : ℝ) by positivity)
  have h2 := mul_le_mul_of_nonneg_left hen (show 0 ≤ 2 * (L : ℝ) by positivity)
  have he : (66 + 1 / r ^ 2) * (L : ℝ) / n =
      2 * L * (1 / (n : ℝ)) + 2 * L * (32 / (n : ℝ)) + L * (1 / (n : ℝ) / r ^ 2) := by ring
  rw [he]
  nlinarith

/-- The same initial event holds with probability tending to one on n = L⁴. -/
theorem probability_boundaryEvent_quartic_ray_tendsto
    (u v : (L : ℕ) → Vec (L ^ 4)) (hu : ∀ L, 0 < L → Stab.ms (u L) = 1)
    (hv : ∀ L, 0 < L → Stab.ms (v L) = 1) {r : ℝ} (hr : 0 < r) :
    Tendsto (fun L => matsLaw (2 * L) (L ^ 4) {W | ¬ boundaryEvent 8 r (u L) (v L) W})
      atTop (𝓝 0) := by
  have ht : Tendsto (fun L : ℕ => ENNReal.ofReal ((66 + 1 / r ^ 2) / (L : ℝ) ^ 3))
      atTop (𝓝 0) := by
    simpa using ENNReal.tendsto_ofReal
      (tendsto_const_nhds.div_atTop ((tendsto_pow_atTop (by decide : 3 ≠ 0)).comp
        (tendsto_natCast_atTop_atTop (R := ℝ))))
  apply tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds ht
    (Eventually.of_forall fun _ => zero_le) ?_
  filter_upwards [eventually_gt_atTop 0] with L hL
  have hLr : (0 : ℝ) < L := Nat.cast_pos.mpr hL
  have hp := probability_boundaryEvent_unit_le (L := L) (pow_pos hL 4)
    (u L) (v L) (hu L hL) (hv L hL) hr
  have he : (66 + 1 / r ^ 2) * (L : ℝ) / (L ^ 4 : ℕ) = (66 + 1 / r ^ 2) / (L : ℝ) ^ 3 := by
    push_cast
    field_simp
  rw [he] at hp
  rw [← ofReal_measureReal]
  exact ENNReal.ofReal_le_ofReal hp

#print axioms probability_boundaryEvent_unit_le
#print axioms probability_boundaryEvent_quartic_ray_tendsto

end TensorEngine.BlockDepthTwo
