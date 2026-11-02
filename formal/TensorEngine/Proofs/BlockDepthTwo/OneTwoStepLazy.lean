/- Gaussian probability bounds for every block's genuine second-step local Taylor ratio. -/
import TensorEngine.Proofs.BlockDepthTwo.OneTwoStep
import TensorEngine.Proofs.BlockDepthTwo.TwoStepLazy

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Programs Programs.ResNet

variable {n L : ℕ}

/-- All local parameter-pair derivatives at the actual first update are nonzero and have a positive Taylor ratio. -/
def oneSecondLocalGood (c0 a κ : ℝ) (u : Vec n) (W : Idx (2 * L) n → ℝ) : Prop :=
  let c := c0 / L
  let η := a * L / c0
  let A₁ := sgdMatricesA c η L id (gaussA W) (gaussB W) u u
  let B₁ := sgdMatricesB c η L id (gaussA W) (gaussB W) u u
  ∀ l < L,
    let x := netX c A₁ B₁ u l
    let d := downstream c L A₁ B₁ u l
    HasDerivAt (fun t => netOut c L (vary A₁ l (deltaA a 1 (B₁ l) x d) t)
      (vary B₁ l (deltaB a 1 (A₁ l) x d) t) u u)
      (c * localSlope a 1 (A₁ l) (B₁ l) x d) 0 ∧
    c * localSlope a 1 (A₁ l) (B₁ l) x d ≠ 0 ∧
    κ ≤ localLazyRatio a 1 (A₁ l) (B₁ l) x d

/-- No learned-correlation assumption is needed for any block's second-step local Taylor diagnosis. -/
theorem one_secondSGD_local_good_on_boundary {c0 a R δ r : ℝ}
    (hn : 0 < n) (hL : 0 < L) (hc0 : 0 < c0) (ha : 0 < a) (hR : 0 < R)
    (hδ : 0 ≤ δ) (hδsmall : δ ≤ 1 / 8) (hr : 0 ≤ r)
    (u : Vec n) (hu : nrm u = 1) {W : Idx (2 * L) n → ℝ}
    (hW : boundaryEvent R r u u W)
    (hsmall : Real.exp (c0 * (R + 4 * a * R) ^ 2) - 1 ≤ δ)
    (henergy : R ^ 2 * (2 * δ + δ ^ 2) ≤ 1 / 32)
    (herror : (1 + 16 * a ^ 2) * (r + R ^ 2 * (2 * δ + δ ^ 2)) +
      (R + 4 * a * R) ^ 2 * (8 * δ + 4 * δ ^ 2) ≤ a / 32) :
    oneSecondLocalGood c0 a (a ^ 2 / (128 * (R + 4 * a * R) ^ 2)) u W := by
  have hLr : (0 : ℝ) < L := Nat.cast_pos.mpr hL
  have hrate : (a * (L : ℝ) / c0) * (c0 / L) = a := by field_simp
  have hms : Stab.ms u = 1 := by
    rw [← nrm_sq, hu]
    norm_num
  have hscale : |c0 / (L : ℝ)| * (R + 4 * a * R) ^ 2 * L = c0 * (R + 4 * a * R) ^ 2 := by
    rw [abs_of_pos (div_pos hc0 hLr)]
    field_simp
  exact secondStep_localLazyRatio_initial_event hn (div_pos hc0 hLr).ne' ha hrate hR hδ hδsmall hr
    L (gaussA W) (gaussB W) u (fun l _ => hW.1 (2 * l)) (fun l _ => hW.1 (2 * l + 1)) hu
    (fun l hl => by have he := (hW.2 l hl).1; rw [hms] at he; linarith)
    (fun l hl => by have he := (hW.2 l hl).2.1; rw [hms] at he; linarith)
    (fun l hl => (hW.2 l hl).2.2) (by rwa [hscale]) henergy herror

/-- Every block simultaneously has a nonzero true derivative and a fixed positive Taylor ratio with high probability. -/
theorem one_secondSGD_local_probability_square_ray {c0 a δ r : ℝ}
    (hL : 0 < L) (hc0 : 0 < c0) (ha : 0 < a)
    (hδ : 0 ≤ δ) (hδsmall : δ ≤ 1 / 8) (hr : 0 < r)
    (u : Vec (L ^ 2)) (hu : nrm u = 1)
    (hsmall : Real.exp (c0 * ((8 : ℝ) + 4 * a * 8) ^ 2) - 1 ≤ δ)
    (henergy : (8 : ℝ) ^ 2 * (2 * δ + δ ^ 2) ≤ 1 / 32)
    (herror : (1 + 16 * a ^ 2) * (r + 8 ^ 2 * (2 * δ + δ ^ 2)) +
      (8 + 4 * a * 8) ^ 2 * (8 * δ + 4 * δ ^ 2) ≤ a / 32) :
    matsLaw (2 * L) (L ^ 2) {W | ¬ oneSecondLocalGood c0 a (a ^ 2 / (128 * (8 + 4 * a * 8) ^ 2)) u W}
      ≤ ENNReal.ofReal ((66 + 1 / r ^ 2) / (L : ℝ)) := by
  have hms : Stab.ms u = 1 := by
    rw [← nrm_sq, hu]
    norm_num
  have hsub : {W : Idx (2 * L) (L ^ 2) → ℝ |
      ¬ oneSecondLocalGood c0 a (a ^ 2 / (128 * (8 + 4 * a * 8) ^ 2)) u W} ⊆
      {W | ¬ boundaryEvent 8 r u u W} := by
    intro W hbad hW
    exact hbad (one_secondSGD_local_good_on_boundary (pow_pos hL 2) hL hc0 ha (by norm_num)
      hδ hδsmall hr.le u hu hW hsmall henergy herror)
  exact (measure_mono hsub).trans (probability_boundaryEvent_square_ray hL u u hms hms hr)

/-- Non-lazy local Taylor behavior after actual training on a concrete Gaussian growing model. -/
theorem one_secondSGD_local_gaussian_nonvanishing :
    Tendsto (fun N => matsLaw (2 * (N + 1)) ((N + 1) ^ 2)
      {W | ¬ oneSecondLocalGood (1 / 68719476736) 1 (1 / 204800) (fun _ => 1) W}) atTop (𝓝 0) := by
  have ht : Tendsto (fun L : ℕ => ENNReal.ofReal ((66 + 1 / (1 / 1024 : ℝ) ^ 2) / (L : ℝ)))
      atTop (𝓝 0) := by
    simpa using ENNReal.tendsto_ofReal
      (tendsto_const_nhds.div_atTop (tendsto_natCast_atTop_atTop (R := ℝ)))
  have hsmall : Real.exp ((1 / 68719476736 : ℝ) * (8 + 4 * 1 * 8) ^ 2) - 1 ≤ 1 / 1048576 := by
    refine le_trans ?_ twoStep_witness_constants.1
    gcongr
    norm_num
  have hlim : Tendsto (fun L => matsLaw (2 * L) (L ^ 2)
      {W | ¬ oneSecondLocalGood (1 / 68719476736) 1 (1 / 204800) (fun _ => 1) W}) atTop (𝓝 0) := by
    apply tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds ht
      (Eventually.of_forall fun _ => zero_le) ?_
    filter_upwards [eventually_gt_atTop 0] with L hL
    have h := one_secondSGD_local_probability_square_ray (c0 := 1 / 68719476736)
      (a := 1) (δ := 1 / 1048576) (r := 1 / 1024) hL
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (fun _ => 1) (ones_nrm (pow_pos hL 2)) hsmall
      twoStep_witness_constants.2.1 twoStep_witness_constants.2.2
    norm_num only at h ⊢
    exact h
  exact hlim.comp (tendsto_add_atTop_nat 1)

#print axioms one_secondSGD_local_good_on_boundary
#print axioms one_secondSGD_local_probability_square_ray
#print axioms one_secondSGD_local_gaussian_nonvanishing

end TensorEngine.BlockDepthTwo
