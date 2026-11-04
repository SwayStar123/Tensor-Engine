/- A relative full-network second-step discrepancy with a certified nonzero first-order denominator. -/
import TensorEngine.Proofs.BlockDepthTwo.OneTwoStep
import TensorEngine.Proofs.BlockDepthTwo.TwoStepLinear

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Programs Programs.ResNet

variable {n L : ℕ}

/-- The simultaneous first-order output change in the actual second SGD direction. -/
def oneSecondLinear (c0 a : ℝ) (u : Vec n) (W : Idx (2 * L) n → ℝ) : ℝ :=
  secondSGDLinear (c0 / L) (a * L / c0) L id (gaussA W) (gaussB W) u u

/-- The composed blockwise-linearization error relative to the true simultaneous first-order term. -/
def oneSecondRelativeGap (c0 a : ℝ) (u : Vec n) (W : Idx (2 * L) n → ℝ) : ℝ :=
  oneSecondGap c0 a u W / |oneSecondLinear c0 a u W|

/-- Initialization controls both the nonzero linear denominator and the relative whole-network discrepancy. -/
theorem one_secondSGD_relative_on_boundary {c0 a R δ r : ℝ}
    (hn : 0 < n) (hL : 0 < L) (hc0 : 0 < c0) (ha : 0 < a) (hR : 0 < R)
    (hδ : 0 ≤ δ) (hδsmall : δ ≤ 1 / 8) (hr : 0 ≤ r)
    (u : Vec n) (hu : nrm u = 1) {W : Idx (2 * L) n → ℝ}
    (hW : boundaryEvent R r u u W)
    (hsmall : Real.exp (c0 * ((R + 4 * a * R) + 4 * a * (R + 4 * a * R)) ^ 2) - 1 ≤ δ)
    (henergy : R ^ 2 * (2 * δ + δ ^ 2) ≤ 1 / 32)
    (herror : (1 + 16 * a ^ 2) * (r + R ^ 2 * (2 * δ + δ ^ 2)) +
      (R + 4 * a * R) ^ 2 * (8 * δ + 4 * δ ^ 2) ≤ a / 32) :
    3 * c0 * a ^ 2 / 128 ≤ |oneSecondLinear c0 a u W| ∧
    |oneSecondLinear c0 a u W| ≤ 32 * c0 * a * (R + 4 * a * R) ^ 2 ∧
    a ^ 2 / (8192 * (R + 4 * a * R) ^ 2) ≤ oneSecondRelativeGap c0 a u W := by
  have hLr : (0 : ℝ) < L := Nat.cast_pos.mpr hL
  have hrate : (a * (L : ℝ) / c0) * (c0 / L) = a := by field_simp
  have hms : Stab.ms u = 1 := by
    rw [← nrm_sq, hu]
    norm_num
  have hS : 0 < R + 4 * a * R := by positivity
  have hST : R + 4 * a * R ≤ (R + 4 * a * R) + 4 * a * (R + 4 * a * R) := by nlinarith
  have hsmallS : Real.exp (|c0 / L| * (R + 4 * a * R) ^ 2 * L) - 1 ≤ δ := by
    have he : |c0 / (L : ℝ)| * (R + 4 * a * R) ^ 2 * L = c0 * (R + 4 * a * R) ^ 2 := by
      rw [abs_of_pos (div_pos hc0 hLr)]
      field_simp
    rw [he]
    refine le_trans ?_ hsmall
    gcongr
  have hlin := secondSGDLinear_initial_event hn (div_pos hc0 hLr).le ha.le hrate hR.le hδ hδsmall hr
    L (gaussA W) (gaussB W) u (fun l _ => hW.1 (2 * l)) (fun l _ => hW.1 (2 * l + 1)) hu
    (fun l hl => by have he := (hW.2 l hl).1; rw [hms] at he; linarith)
    (fun l hl => by have he := (hW.2 l hl).2.1; rw [hms] at he; linarith)
    (fun l hl => (hW.2 l hl).2.2) hsmallS henergy herror
  have hlo : (L : ℝ) * (c0 / L) * a ^ 2 * 3 / 128 = 3 * c0 * a ^ 2 / 128 := by field_simp
  have hhi : 32 * (L : ℝ) * (c0 / L) * a * (R + 4 * a * R) ^ 2 =
      32 * c0 * a * (R + 4 * a * R) ^ 2 := by field_simp
  rw [hlo, hhi] at hlin
  have hgap := one_secondSGD_gap_on_boundary hn hL hc0 ha.le hR.le hδ hδsmall hr u hu hW
    hsmall henergy herror
  change 3 * c0 * a ^ 2 / 128 ≤ |oneSecondLinear c0 a u W| ∧
    |oneSecondLinear c0 a u W| ≤ 32 * c0 * a * (R + 4 * a * R) ^ 2 at hlin
  refine ⟨hlin.1, hlin.2, ?_⟩
  have hpos : 0 < |oneSecondLinear c0 a u W| := lt_of_lt_of_le (by positivity) hlin.1
  unfold oneSecondRelativeGap
  apply (le_div_iff₀ hpos).mpr
  calc a ^ 2 / (8192 * (R + 4 * a * R) ^ 2) * |oneSecondLinear c0 a u W|
      ≤ a ^ 2 / (8192 * (R + 4 * a * R) ^ 2) * (32 * c0 * a * (R + 4 * a * R) ^ 2) :=
        mul_le_mul_of_nonneg_left hlin.2 (by positivity)
    _ = c0 * a ^ 3 / 256 := by field_simp; ring
    _ ≤ _ := hgap

/-- The relative second-step discrepancy is bounded on both sides, and its true first-order denominator is positive. -/
theorem one_secondSGD_relative_bounds_on_boundary {c0 a R δ r : ℝ}
    (hn : 0 < n) (hL : 0 < L) (hc0 : 0 < c0) (ha : 0 < a) (hR : 0 < R)
    (hδ : 0 ≤ δ) (hδsmall : δ ≤ 1 / 8) (hr : 0 ≤ r)
    (u : Vec n) (hu : nrm u = 1) {W : Idx (2 * L) n → ℝ}
    (hW : boundaryEvent R r u u W)
    (hsmall : Real.exp (c0 * ((R + 4 * a * R) + 4 * a * (R + 4 * a * R)) ^ 2) - 1 ≤ δ)
    (henergy : R ^ 2 * (2 * δ + δ ^ 2) ≤ 1 / 32)
    (herror : (1 + 16 * a ^ 2) * (r + R ^ 2 * (2 * δ + δ ^ 2)) +
      (R + 4 * a * R) ^ 2 * (8 * δ + 4 * δ ^ 2) ≤ a / 32) :
    3 * c0 * a ^ 2 / 128 ≤ |oneSecondLinear c0 a u W| ∧
    a ^ 2 / (8192 * (R + 4 * a * R) ^ 2) ≤ oneSecondRelativeGap c0 a u W ∧
    oneSecondRelativeGap c0 a u W ≤ (2 * δ) / (3 * c0 * a ^ 2 / 128) := by
  have hg := one_secondSGD_relative_on_boundary hn hL hc0 ha hR hδ hδsmall hr u hu hW
    hsmall henergy herror
  have hLr : (0 : ℝ) < L := Nat.cast_pos.mpr hL
  have hrate : (a * (L : ℝ) / c0) * (c0 / L) = a := by field_simp
  have hscale : |c0 / (L : ℝ)| * ((R + 4 * a * R) + 4 * a * (R + 4 * a * R)) ^ 2 * L =
      c0 * ((R + 4 * a * R) + 4 * a * (R + 4 * a * R)) ^ 2 := by
    rw [abs_of_pos (div_pos hc0 hLr)]
    field_simp
  have hup : oneSecondGap c0 a u W ≤ 2 * δ :=
    secondSGD_gap_initial_event_upper hn ha.le hrate hR.le hδsmall L (gaussA W) (gaussB W) u
      (fun l _ => hW.1 (2 * l)) (fun l _ => hW.1 (2 * l + 1)) hu (by rwa [hscale])
  refine ⟨hg.1, hg.2.2, ?_⟩
  unfold oneSecondRelativeGap
  exact (div_le_div_of_nonneg_right hup (abs_nonneg _)).trans
    (div_le_div_of_nonneg_left (by positivity) (by positivity) hg.1)

/-- The same explicit Gaussian failure bound controls a positive finite relative gap and a nonzero denominator. -/
theorem one_secondSGD_relative_theta_probability_square_ray {c0 a δ r : ℝ}
    (hL : 0 < L) (hc0 : 0 < c0) (ha : 0 < a)
    (hδ : 0 ≤ δ) (hδsmall : δ ≤ 1 / 8) (hr : 0 < r)
    (u : Vec (L ^ 2)) (hu : nrm u = 1)
    (hsmall : Real.exp (c0 * (((8 : ℝ) + 4 * a * 8) + 4 * a * (8 + 4 * a * 8)) ^ 2) - 1 ≤ δ)
    (henergy : (8 : ℝ) ^ 2 * (2 * δ + δ ^ 2) ≤ 1 / 32)
    (herror : (1 + 16 * a ^ 2) * (r + 8 ^ 2 * (2 * δ + δ ^ 2)) +
      (8 + 4 * a * 8) ^ 2 * (8 * δ + 4 * δ ^ 2) ≤ a / 32) :
    matsLaw (2 * L) (L ^ 2) {W | |oneSecondLinear c0 a u W| < 3 * c0 * a ^ 2 / 128 ∨
      oneSecondRelativeGap c0 a u W < a ^ 2 / (8192 * (8 + 4 * a * 8) ^ 2) ∨
      (2 * δ) / (3 * c0 * a ^ 2 / 128) < oneSecondRelativeGap c0 a u W}
      ≤ ENNReal.ofReal ((66 + 1 / r ^ 2) / (L : ℝ)) := by
  have hms : Stab.ms u = 1 := by
    rw [← nrm_sq, hu]
    norm_num
  have hsub : {W : Idx (2 * L) (L ^ 2) → ℝ |
      |oneSecondLinear c0 a u W| < 3 * c0 * a ^ 2 / 128 ∨
      oneSecondRelativeGap c0 a u W < a ^ 2 / (8192 * (8 + 4 * a * 8) ^ 2) ∨
      (2 * δ) / (3 * c0 * a ^ 2 / 128) < oneSecondRelativeGap c0 a u W} ⊆
      {W | ¬ boundaryEvent 8 r u u W} := by
    intro W hbad hW
    have hg := one_secondSGD_relative_bounds_on_boundary (pow_pos hL 2) hL hc0 ha (by norm_num)
      hδ hδsmall hr.le u hu hW hsmall henergy herror
    exact hbad.elim (not_lt_of_ge hg.1) (fun hb => hb.elim (not_lt_of_ge hg.2.1) (not_lt_of_ge hg.2.2))
  exact (measure_mono hsub).trans (probability_boundaryEvent_square_ray hL u u hms hms hr)

/-- A genuine two-step Gaussian model has a depth-independent positive finite relative discrepancy with probability tending to one. -/
theorem one_secondSGD_relative_gaussian_theta :
    Tendsto (fun N => matsLaw (2 * (N + 1)) ((N + 1) ^ 2)
      {W | |oneSecondLinear (1 / 68719476736) 1 (fun _ => 1) W| < 3 / 8796093022208 ∨
        oneSecondRelativeGap (1 / 68719476736) 1 (fun _ => 1) W < 1 / 13107200 ∨
        (16777216 / 3 : ℝ) < oneSecondRelativeGap (1 / 68719476736) 1 (fun _ => 1) W}) atTop (𝓝 0) := by
  have ht : Tendsto (fun L : ℕ => ENNReal.ofReal ((66 + 1 / (1 / 1024 : ℝ) ^ 2) / (L : ℝ)))
      atTop (𝓝 0) := by
    simpa using ENNReal.tendsto_ofReal
      (tendsto_const_nhds.div_atTop (tendsto_natCast_atTop_atTop (R := ℝ)))
  have hlim : Tendsto (fun L => matsLaw (2 * L) (L ^ 2)
      {W | |oneSecondLinear (1 / 68719476736) 1 (fun _ => 1) W| < 3 / 8796093022208 ∨
        oneSecondRelativeGap (1 / 68719476736) 1 (fun _ => 1) W < 1 / 13107200 ∨
        (16777216 / 3 : ℝ) < oneSecondRelativeGap (1 / 68719476736) 1 (fun _ => 1) W}) atTop (𝓝 0) := by
    apply tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds ht
      (Eventually.of_forall fun _ => zero_le) ?_
    filter_upwards [eventually_gt_atTop 0] with L hL
    have h := one_secondSGD_relative_theta_probability_square_ray (c0 := 1 / 68719476736)
      (a := 1) (δ := 1 / 1048576) (r := 1 / 1024) hL
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (fun _ => 1) (ones_nrm (pow_pos hL 2))
      (by convert twoStep_witness_constants.1 using 1; norm_num)
      twoStep_witness_constants.2.1 twoStep_witness_constants.2.2
    norm_num only at h ⊢
    exact h
  exact hlim.comp (tendsto_add_atTop_nat 1)

#print axioms one_secondSGD_relative_bounds_on_boundary
#print axioms one_secondSGD_relative_theta_probability_square_ray
#print axioms one_secondSGD_relative_gaussian_theta
#print axioms one_secondSGD_relative_on_boundary

end TensorEngine.BlockDepthTwo
