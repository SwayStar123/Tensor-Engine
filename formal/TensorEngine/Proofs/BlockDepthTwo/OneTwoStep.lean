/- A nonvanishing full-network second-step remainder at alpha = 1, from Gaussian initialization. -/
import TensorEngine.Proofs.BlockDepthTwo.TwoStepGap
import TensorEngine.Proofs.BlockDepthTwo.BoundaryEvent
import TensorEngine.Proofs.BlockDepthTwo.Witness

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Programs Programs.ResNet

variable {n L : ℕ}

/-- Alpha-one residual factor and maximal matrix-update scale, with two actual linear-loss SGD steps. -/
def oneSecondGap (c0 a : ℝ) (u : Vec n) (W : Idx (2 * L) n → ℝ) : ℝ :=
  |dot u (secondSGD (c0 / L) (a * L / c0) L id (gaussA W) (gaussB W) u u) -
    dot u (secondTangent (c0 / L) (a * L / c0) L id (gaussA W) (gaussB W) u u)|

/-- Initial Gaussian events and scalar budgets force a full-network discrepancy after two executed updates. -/
theorem one_secondSGD_gap_on_boundary {c0 a R δ r : ℝ}
    (hn : 0 < n) (hL : 0 < L) (hc0 : 0 < c0) (ha : 0 ≤ a) (hR : 0 ≤ R)
    (hδ : 0 ≤ δ) (hδsmall : δ ≤ 1 / 8) (hr : 0 ≤ r)
    (u : Vec n) (hu : nrm u = 1) {W : Idx (2 * L) n → ℝ}
    (hW : boundaryEvent R r u u W)
    (hsmall : Real.exp (c0 * ((R + 4 * a * R) + 4 * a * (R + 4 * a * R)) ^ 2) - 1 ≤ δ)
    (henergy : R ^ 2 * (2 * δ + δ ^ 2) ≤ 1 / 32)
    (herror : (1 + 16 * a ^ 2) * (r + R ^ 2 * (2 * δ + δ ^ 2)) +
      (R + 4 * a * R) ^ 2 * (8 * δ + 4 * δ ^ 2) ≤ a / 32) :
    c0 * a ^ 3 / 256 ≤ oneSecondGap c0 a u W := by
  have hLr : (0 : ℝ) < L := Nat.cast_pos.mpr hL
  have hrate : (a * (L : ℝ) / c0) * (c0 / L) = a := by field_simp
  have hms : Stab.ms u = 1 := by
    rw [← nrm_sq, hu]
    norm_num
  have hscale : |c0 / (L : ℝ)| * ((R + 4 * a * R) + 4 * a * (R + 4 * a * R)) ^ 2 * L =
      c0 * ((R + 4 * a * R) + 4 * a * (R + 4 * a * R)) ^ 2 := by
    rw [abs_of_pos (div_pos hc0 hLr)]
    field_simp
  have h := secondSGD_gap_initial_event hn (div_pos hc0 hLr).le ha hrate hR hδ hδsmall hr
    L (gaussA W) (gaussB W) u (fun l _ => hW.1 (2 * l)) (fun l _ => hW.1 (2 * l + 1)) hu
    (fun l hl => by have he := (hW.2 l hl).1; rw [hms] at he; linarith)
    (fun l hl => by have he := (hW.2 l hl).2.1; rw [hms] at he; linarith)
    (fun l hl => (hW.2 l hl).2.2) (by rwa [hscale]) henergy herror
  have he : -(L : ℝ) * (c0 / L) * a ^ 3 / 256 = -(c0 * a ^ 3 / 256) := by field_simp
  rw [he] at h
  unfold oneSecondGap
  linarith [neg_le_abs (dot u (secondSGD (c0 / L) (a * L / c0) L id (gaussA W) (gaussB W) u u) -
    dot u (secondTangent (c0 / L) (a * L / c0) L id (gaussA W) (gaussB W) u u))]

/-- The full-output nonlinearity lower bound fails only on explicit initialization tails. -/
theorem one_secondSGD_probability_lt_le {c0 a δ r anet t : ℝ}
    (hn : 0 < n) (hL : 0 < L) (hc0 : 0 < c0) (ha : 0 ≤ a)
    (hδ : 0 ≤ δ) (hδsmall : δ ≤ 1 / 8) (hr : 0 < r)
    (hnet : 0 < anet) (hnet2 : 2 * anet < 1) (ht : 0 ≤ t)
    (u : Vec n) (hu : nrm u = 1)
    (hsmall : let R := t / (1 - 2 * anet)
      Real.exp (c0 * ((R + 4 * a * R) + 4 * a * (R + 4 * a * R)) ^ 2) - 1 ≤ δ)
    (henergy : let R := t / (1 - 2 * anet)
      R ^ 2 * (2 * δ + δ ^ 2) ≤ 1 / 32)
    (herror : let R := t / (1 - 2 * anet)
      (1 + 16 * a ^ 2) * (r + R ^ 2 * (2 * δ + δ ^ 2)) +
        (R + 4 * a * R) ^ 2 * (8 * δ + 4 * δ ^ 2) ≤ a / 32) :
    matsLaw (2 * L) n {W | oneSecondGap c0 a u W < c0 * a ^ 3 / 256}
      ≤ ENNReal.ofReal (2 * (L : ℝ) * ((1 + 2 / anet) ^ 2 * Real.exp (-(t ^ 2 / 2))) ^ n) +
        L • (ENNReal.ofReal (Real.exp (-(n : ℝ) / 32)) +
          (ENNReal.ofReal (Real.exp (-(n : ℝ) / 32)) + ENNReal.ofReal (1 / n / r ^ 2))) := by
  let R := t / (1 - 2 * anet)
  have hR : 0 ≤ R := div_nonneg ht (by linarith)
  have hms : Stab.ms u = 1 := by
    rw [← nrm_sq, hu]
    norm_num
  have hsub : {W : Idx (2 * L) n → ℝ | oneSecondGap c0 a u W < c0 * a ^ 3 / 256} ⊆
      {W | ¬ boundaryEvent R r u u W} := by
    intro W hgap hW
    exact (not_lt_of_ge (one_secondSGD_gap_on_boundary hn hL hc0 ha hR hδ hδsmall hr.le u hu hW
      hsmall henergy herror)) hgap
  refine (measure_mono hsub).trans ?_
  simpa only [hms, one_mul] using probability_boundaryEvent_compl_le hn u u
    (by rw [hms]; norm_num) (by rw [hms]; norm_num) hr hnet hnet2 ht

/-- On n = L² the lower-bound failure probability has an explicit inverse-depth bound. -/
theorem one_secondSGD_probability_square_ray {c0 a δ r : ℝ}
    (hL : 0 < L) (hc0 : 0 < c0) (ha : 0 ≤ a)
    (hδ : 0 ≤ δ) (hδsmall : δ ≤ 1 / 8) (hr : 0 < r)
    (u : Vec (L ^ 2)) (hu : nrm u = 1)
    (hsmall : Real.exp (c0 * (((8 : ℝ) + 4 * a * 8) + 4 * a * (8 + 4 * a * 8)) ^ 2) - 1 ≤ δ)
    (henergy : (8 : ℝ) ^ 2 * (2 * δ + δ ^ 2) ≤ 1 / 32)
    (herror : (1 + 16 * a ^ 2) * (r + 8 ^ 2 * (2 * δ + δ ^ 2)) +
      (8 + 4 * a * 8) ^ 2 * (8 * δ + 4 * δ ^ 2) ≤ a / 32) :
    matsLaw (2 * L) (L ^ 2) {W | oneSecondGap c0 a u W < c0 * a ^ 3 / 256}
      ≤ ENNReal.ofReal ((66 + 1 / r ^ 2) / (L : ℝ)) := by
  have hms : Stab.ms u = 1 := by
    rw [← nrm_sq, hu]
    norm_num
  have hsub : {W : Idx (2 * L) (L ^ 2) → ℝ | oneSecondGap c0 a u W < c0 * a ^ 3 / 256} ⊆
      {W | ¬ boundaryEvent 8 r u u W} := by
    intro W hgap hW
    exact (not_lt_of_ge (one_secondSGD_gap_on_boundary (pow_pos hL 2) hL hc0 ha (by norm_num)
      hδ hδsmall hr.le u hu hW hsmall henergy herror)) hgap
  exact (measure_mono hsub).trans (probability_boundaryEvent_square_ray hL u u hms hms hr)

/-- The alpha-one full-network remainder stays above a positive constant with probability tending to one. -/
theorem one_secondSGD_nonvanishing_square_ray {c0 a δ r : ℝ}
    (hc0 : 0 < c0) (ha : 0 < a) (hδ : 0 ≤ δ) (hδsmall : δ ≤ 1 / 8) (hr : 0 < r)
    (u : (L : ℕ) → Vec (L ^ 2)) (hu : ∀ L, 0 < L → nrm (u L) = 1)
    (hsmall : Real.exp (c0 * (((8 : ℝ) + 4 * a * 8) + 4 * a * (8 + 4 * a * 8)) ^ 2) - 1 ≤ δ)
    (henergy : (8 : ℝ) ^ 2 * (2 * δ + δ ^ 2) ≤ 1 / 32)
    (herror : (1 + 16 * a ^ 2) * (r + 8 ^ 2 * (2 * δ + δ ^ 2)) +
      (8 + 4 * a * 8) ^ 2 * (8 * δ + 4 * δ ^ 2) ≤ a / 32) :
    0 < c0 * a ^ 3 / 256 ∧
    Tendsto (fun L => matsLaw (2 * L) (L ^ 2)
      {W | oneSecondGap c0 a (u L) W < c0 * a ^ 3 / 256}) atTop (𝓝 0) := by
  refine ⟨by positivity, ?_⟩
  have ht : Tendsto (fun L : ℕ => ENNReal.ofReal ((66 + 1 / r ^ 2) / (L : ℝ))) atTop (𝓝 0) := by
    simpa using ENNReal.tendsto_ofReal
      (tendsto_const_nhds.div_atTop (tendsto_natCast_atTop_atTop (R := ℝ)))
  apply tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds ht
    (Eventually.of_forall fun _ => zero_le) ?_
  filter_upwards [eventually_gt_atTop 0] with L hL
  exact one_secondSGD_probability_square_ray hL hc0 ha.le hδ hδsmall hr (u L) (hu L hL)
    hsmall henergy herror

/-- A nonempty scalar budget with a unit matrix-update scale and a fixed positive output discrepancy. -/
theorem one_secondSGD_gaussian_nonvanishing :
    0 < (1 / 17592186044416 : ℝ) ∧
    Tendsto (fun N => matsLaw (2 * (N + 1)) ((N + 1) ^ 2)
      {W | oneSecondGap (1 / 68719476736) 1 (fun _ => 1) W < 1 / 17592186044416}) atTop (𝓝 0) := by
  have h := one_secondSGD_nonvanishing_square_ray
    (c0 := 1 / 68719476736) (a := 1) (δ := 1 / 1048576) (r := 1 / 1024)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (fun L _ => 1) (fun L hL => ones_nrm (pow_pos hL 2))
    (by
      convert twoStep_witness_constants.1 using 1
      norm_num)
    twoStep_witness_constants.2.1 twoStep_witness_constants.2.2
  constructor
  · norm_num
  · norm_num only at h
    exact h.2.comp (tendsto_add_atTop_nat 1)

#print axioms one_secondSGD_probability_square_ray
#print axioms one_secondSGD_nonvanishing_square_ray
#print axioms one_secondSGD_gaussian_nonvanishing
#print axioms one_secondSGD_gap_on_boundary
#print axioms one_secondSGD_probability_lt_le

end TensorEngine.BlockDepthTwo
