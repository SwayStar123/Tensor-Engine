import TensorEngine.Proofs.Core.MomentActs
import Mathlib.Analysis.Calculus.Deriv.Slope
import Mathlib.MeasureTheory.Measure.Portmanteau
import TensorEngine.Proofs.CLT.HomogeneousRelu
import TensorEngine.Proofs.TP4bLimits.Dichotomy.Regimes

open MeasureTheory ProbabilityTheory Filter Topology
open scoped BigOperators
noncomputable section

namespace TensorEngine.TP4bLimits

open Programs (stdPi)
open Programs.OuterAS (primitiveLaw)

/- [defn:faithful, TP4b:1498–1502] "the input
to $Q_{_{t}}^{l}$ is $\Theta(1)$ for every $l \in [L]$."
Setup 2.3.1 permits the identically zero error signal (a constant loss suffices).
This example applies even to a nonzero input, positive η, nonlinear activation, and NTP. -/
/-- A permitted zero error signal gives exactly zero current optimizer inputs [eqn:abcdupdate]. -/
theorem zero_signal_gradient {H d B : ℕ} (E : Experiment H d B) (p : AbcdParam (H+1))
    (S : Schedule B) (t : ℕ) (hs : S.error t = fun _ => 0) (l : Layer H) (n : ℕ)
    (z : Draw H d n) : E.gradSize p S t l n z = 0 := by
  simp [Experiment.gradSize, optimizerInput, Experiment.routine, hs, layerMeanSq, layerSum]

private def probeLogit {n : ℕ} (χ : ℝ) (t : ℕ) (z : Draw 0 1 n) : ℝ :=
  let R : Routine 0 1 := ⟨1, fun _ s g => g (Fin.last s), fun _ _ _ => χ⟩
  NT.output (fun x => (max x 0)^2) (fun _ _ => 1) R t z 0

/-- Squaring the positive part removes its kink at zero. -/
private theorem probe_hasDerivAt (x : ℝ) :
    HasDerivAt (fun y : ℝ => (max y 0)^2) (2 * max x 0) x := by
  rcases lt_trichotomy x 0 with hx | rfl | hx
  · rw [max_eq_right hx.le, mul_zero]
    apply (hasDerivAt_const x (0 : ℝ)).congr_of_eventuallyEq
    filter_upwards [Iio_mem_nhds hx] with y hy
    simp [max_eq_right (Set.mem_Iio.mp hy).le]
  · have hs : slope (fun y : ℝ => (max y 0)^2) 0 = fun y => max y 0 := by
      funext y
      rw [slope_fun_def_field]
      rcases le_or_gt y 0 with hy | hy
      · simp [max_eq_right hy]
      · simp only [max_eq_left hy.le, max_self, zero_pow (by decide : (2 : ℕ) ≠ 0), sub_zero]
        field_simp [hy.ne']
    rw [max_self, mul_zero, hasDerivAt_iff_tendsto_slope, hs]
    have hc : ContinuousWithinAt (fun y : ℝ => max y 0) ({0} : Set ℝ)ᶜ 0 :=
      (continuous_id.max continuous_const).continuousAt.continuousWithinAt
    simpa only [ContinuousWithinAt, max_self] using hc
  · rw [max_eq_left hx.le]
    have hd : HasDerivAt (fun y : ℝ => y^2) (2 * x) x := by
      simpa using hasDerivAt_pow 2 x
    apply hd.congr_of_eventuallyEq
    filter_upwards [Ioi_mem_nhds hx] with y hy
    simp [max_eq_left (Set.mem_Ioi.mp hy).le]

/-- The forward pass at initialization is a scaled sum of independent row contributions. -/
private theorem probeLogit_zero {n : ℕ} (χ : ℝ) (z : Draw 0 1 n) :
    probeLogit χ 0 z = (n : ℝ) ^ (-(1/2 : ℝ)) * ∑ i, z.1 i 1 * (max (z.1 i 0) 0)^2 := by
  unfold probeLogit NT.output logits
  simp only [trained, history, preact, Ops.linear_apply, Fin.sum_univ_one, mul_one]
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  have hout : (AbcdParam.ntp (0+1)).a (Fin.last (0+1)) + (AbcdParam.ntp (0+1)).b (Fin.last (0+1)) =
      1/2 := by
    norm_num [AbcdParam.ntp, AbcdParam.uniform]
  have hin : (AbcdParam.ntp (0+1)).a 0 + (AbcdParam.ntp (0+1)).b 0 = 0 := by
    have h : (0 : Fin (0+1+1)) ≠ Fin.last (0+1) := by decide
    have h' : ((0 : Fin (0+1+1)) : ℕ) = 0 := rfl
    norm_num [AbcdParam.ntp, AbcdParam.uniform, h, h']
  simp only [initial, Edge.layer, Edge.noise, hout, hin, neg_zero, Real.rpow_zero, one_mul]
  change (n : ℝ) ^ (-(1/2 : ℝ)) * z.1 i 1 * max (z.1 i 0) 0 ^ 2 = _
  ring

/-- The physical first step updates each row from its own two Gaussian draws. -/
private theorem probeLogit_one {n : ℕ} (hn : 0 < n) (χ : ℝ) (z : Draw 0 1 n) :
    let s := (n : ℝ) ^ (-(1/2 : ℝ))
    probeLogit χ 1 z = ∑ i, (s * z.1 i 1 - (n : ℝ)⁻¹ * χ * (max (z.1 i 0) 0)^2) *
      (max (z.1 i 0 - χ * (2 * s * z.1 i 1) * max (z.1 i 0) 0) 0)^2 := by
  have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have hs : (n : ℝ) ^ (-(1/2 : ℝ)) * (n : ℝ) ^ (1/2 : ℝ) = 1 := by
    rw [← Real.rpow_add hn', neg_add_cancel, Real.rpow_zero]
  unfold probeLogit NT.output logits
  simp only [trained, history, Fin.snoc_last, Ops.linear_apply, preact, Fin.sum_univ_one, one_mul, mul_one]
  apply Finset.sum_congr rfl
  intro i _
  have hin : (n : ℝ) ^ (-(1/2 : ℝ)) * ((n : ℝ) ^ (1/2 : ℝ) *
      (χ * ((n : ℝ) ^ (-(1/2 : ℝ)) * z.1 i 1 * (2 * max (z.1 i 0) 0)))) =
      χ * (2 * (n : ℝ) ^ (-(1/2 : ℝ)) * z.1 i 1) * max (z.1 i 0) 0 := by
    rw [← mul_assoc, hs, one_mul]
    ring
  have hne : (0 : Fin (0+1+1)) ≠ Fin.last (0+1) := by decide
  have h0 : ((0 : Fin (0+1+1)) : ℕ) = 0 := rfl
  have hlast : (Fin.last 1 : Fin 2) = 1 := rfl
  have hcast : (Fin.castSucc (0 : Fin 1) : Fin 2) = 0 := rfl
  have ha0 : (AbcdParam.ntp (0+1)).a 0 = 0 := by norm_num [AbcdParam.ntp, AbcdParam.uniform, hne, h0]
  have hb0 : (AbcdParam.ntp (0+1)).b 0 = 0 := by norm_num [AbcdParam.ntp, AbcdParam.uniform, hne, h0]
  have hc0 : (AbcdParam.ntp (0+1)).c 0 = 1/2 := by norm_num [AbcdParam.ntp, AbcdParam.uniform, hne, h0]
  have hd0 : (AbcdParam.ntp (0+1)).d 0 = 1/2 := by norm_num [AbcdParam.ntp, AbcdParam.uniform, hne, h0]
  have ha1 : (AbcdParam.ntp (0+1)).a 1 = 1/2 := by
    change (AbcdParam.ntp (0+1)).a (Fin.last (0+1)) = _
    norm_num [AbcdParam.ntp, AbcdParam.uniform]
  have hb1 : (AbcdParam.ntp (0+1)).b 1 = 0 := by
    change (AbcdParam.ntp (0+1)).b (Fin.last (0+1)) = _
    norm_num [AbcdParam.ntp, AbcdParam.uniform]
  have hc1 : (AbcdParam.ntp (0+1)).c 1 = 1/2 := by
    change (AbcdParam.ntp (0+1)).c (Fin.last (0+1)) = _
    norm_num [AbcdParam.ntp, AbcdParam.uniform]
  have hd1 : (AbcdParam.ntp (0+1)).d 1 = 1/2 := by
    change (AbcdParam.ntp (0+1)).d (Fin.last (0+1)) = _
    norm_num [AbcdParam.ntp, AbcdParam.uniform]
  simp only [rawUpdate, optimizerInput, jacobian, sensitivity, Nat.sub_self, upstream, preact,
    Ops.linear_apply, Fin.sum_univ_one, initial, plain, Edge.layer, Edge.noise, hlast, hcast,
    ha0, hb0, hc0, hd0, ha1, hb1, hc1, hd1, fun x => (probe_hasDerivAt x).deriv]
  have e : (n : ℝ) ^ (-(1/2 + 1/2 : ℝ)) = (n : ℝ)⁻¹ := by
    rw [show -(1/2 + 1/2 : ℝ) = -1 by norm_num, Real.rpow_neg_one]
  norm_num [e, hin]
  left
  rw [Real.rpow_neg_one]
  ring

/-- The positive part of a coordinate is a degree-zero PL test. -/
private theorem posPart_pl {k : ℕ} (i : Fin k) : Blocks.PLx (fun r : Fin k → ℝ => max (r i) 0) := by
  refine ⟨1, 0, fun u v => ?_⟩
  simp only [pow_zero, mul_one, one_mul]
  have h := norm_le_pi_norm (u - v) i
  simp only [Pi.sub_apply, Real.norm_eq_abs] at h
  refine (abs_max_sub_max_le_max _ _ _ _).trans (max_le h ?_)
  simpa only [sub_self, abs_zero] using norm_nonneg (u - v)

/-- Squared ReLU is ReLU-like with ReLU asymptote power two. -/
theorem squared_relu_like :
    ReluLike (fun x : ℝ => (max x 0)^2) ∧ ReluAsymptote (fun x : ℝ => (max x 0)^2) 2 := by
  have hpos : Blocks.PLx (fun z : Rows 1 => max (z 0) 0) := posPart_pl 0
  have hasym : ReluAsymptote (fun x : ℝ => (max x 0)^2) 2 := by
    refine ⟨two_pos, fun ε hε => ⟨1, one_pos, fun t ht _ x => ?_⟩⟩
    have hmax : t * max (x / t) 0 = max x 0 := by
      rw [mul_max_of_nonneg _ _ ht.le, mul_zero, mul_div_cancel₀ x ht.ne']
    show |t ^ (2 : ℝ) * max (x / t) 0 ^ 2 - max x 0 ^ (2 : ℝ)| < ε
    rw [Real.rpow_two, Real.rpow_two, ← mul_pow, hmax, sub_self, abs_zero]
    exact hε
  refine ⟨⟨fun x => (probe_hasDerivAt x).differentiableAt, ?_, ?_, fun x => ⟨sq_nonneg _, ?_⟩,
    fun x hx => ?_, ⟨2, hasym⟩⟩, hasym⟩
  · simpa only [pow_two] using hpos.mul hpos
  · have hd : deriv (fun y : ℝ => (max y 0)^2) = fun x => 2 * max x 0 :=
      funext fun x => (probe_hasDerivAt x).deriv
    simpa only [hd] using hpos.const_mul 2
  · rw [(probe_hasDerivAt x).deriv]
    exact mul_nonneg zero_le_two (le_max_right x 0)
  · show 0 < (max x 0)^2
    rw [max_eq_left hx.le]
    exact pow_pos hx 2

/-- A two-hidden-layer squared-ReLU MLP with unit scalar input and SGD. -/
def squaredReluExperiment : Experiment 1 1 1 where
  φ := fun x => (max x 0)^2
  data := fun _ _ => 1
  Q := fun _ t g => g (Fin.last t)
  activation := squared_relu_like.1
  optimizer := ⟨fun _ t => Blocks.PLx.coord (Fin.last t), fun _ _ => rfl⟩
  nonzero := ⟨0, 0, one_ne_zero⟩

/-- The two coordinates of each Gaussian row are independent. -/
private theorem probe_row_integral {F G : ℝ → ℝ} (hF : Continuous F) (hG : Continuous G) :
    ∫ r, F (r 0) * G (r 1) ∂(stdPi 2) =
      (∫ u, F u ∂(gaussianReal 0 1)) * ∫ v, G v ∂(gaussianReal 0 1) := by
  have hi : iIndepFun (fun (i : Fin 2) (r : Fin 2 → ℝ) => r i) (stdPi 2) :=
    iIndepFun_pi (μ := fun _ : Fin 2 => gaussianReal 0 1) (X := fun _ => id)
      (fun _ => measurable_id.aemeasurable)
  have hc (i : Fin 2) (J : ℝ → ℝ) (hJ : Continuous J) :
      ∫ r, J (r i) ∂(stdPi 2) = ∫ u, J u ∂(gaussianReal 0 1) := by
    have he := measurePreserving_eval (fun _ : Fin 2 => gaussianReal 0 1) i
    rw [← he.map_eq, integral_map he.measurable.aemeasurable hJ.aestronglyMeasurable]
    rfl
  have h := (hi.indepFun (by decide : (0 : Fin 2) ≠ 1)).integral_fun_comp_mul_comp
    (measurable_pi_apply (0 : Fin 2)).aemeasurable (measurable_pi_apply (1 : Fin 2)).aemeasurable
    hF.aestronglyMeasurable hG.aestronglyMeasurable
  exact h.trans (congrArg₂ (· * ·) (hc 0 F hF) (hc 1 G hG))

/-- The unused square tensors do not affect the row marginal. -/
private theorem probe_rows_law (n : ℕ) :
    MeasurePreserving (Prod.fst : Draw 0 1 n → Fin n → Fin 2 → ℝ)
      (primitiveLaw 0 2 n) (Limits.weightLaw n 2) :=
  measurePreserving_fst

/-- The row average uses the executed width as its divisor. -/
private def probeAvg {n : ℕ} (F : (Fin 2 → ℝ) → ℝ) (z : Draw 0 1 n) : ℝ :=
  (∑ i, F (z.1 i)) / n

/-- The fourth-moment row bound is summable along the executed widths. -/
private theorem probe_avg_ae {F : (Fin 2 → ℝ) → ℝ} (hF : Blocks.PLx F) :
    ∀ᵐ z ∂widthLaw 0 1,
      Tendsto (fun n => probeAvg F (z n)) atTop (𝓝 (∫ r, F r ∂(stdPi 2))) := by
  obtain ⟨C, p, hp⟩ := hF
  have h := Rate.lln_rows_I Rate.rateIdeal_summableRate hp
  have hm (n : ℕ) := (probe_rows_law n).comp
    (measurePreserving_eval_infinitePi (fun k => primitiveLaw 0 2 k) n)
  exact ProgramsAS.ae_tendsto_of_summable h (widthLaw 0 1) _
    (fun n => (hm n).measurable) (fun n => (hm n).map_eq)

/-- Positive multiplicative changes preserve the activation branch. -/
private theorem probe_rescale (u a : ℝ) (ha : 0 ≤ 1 - a) :
    max (u - a * max u 0) 0 = max u 0 * (1 - a) := by
  rcases le_total 0 u with hu | hu
  · simp only [max_eq_left hu]
    rw [show u - a * u = u * (1 - a) by ring, max_eq_left (mul_nonneg hu ha)]
  · simp [max_eq_right hu]

/-- Both first steps eventually stay on the original activation branches. -/
private theorem probe_small_step {n : ℕ} (hn : 64 < n) (z : Draw 0 1 n)
    (h : probeAvg (fun r => (r 1)^4) z < 4) (i : Fin n) :
    |2 * (n : ℝ) ^ (-(1/2 : ℝ)) * z.1 i 1| ≤ 1 := by
  have hn' : (64 : ℝ) < n := by exact_mod_cast hn
  have hn₀ : (0 : ℝ) < n := by linarith
  have hs : ((n : ℝ) ^ (-(1/2 : ℝ)))^2 = (n : ℝ)⁻¹ := by
    rw [pow_two, ← Real.rpow_add hn₀, show -(1/2 : ℝ) + -(1/2 : ℝ) = -1 by norm_num,
      Real.rpow_neg_one]
  have hout : (z.1 i 1)^4 ≤ ∑ j, (z.1 j 1)^4 :=
    Finset.single_le_sum (f := fun j => (z.1 j 1)^4) (fun j _ => by positivity) (Finset.mem_univ i)
  have hsum : (∑ j, (z.1 j 1)^4) < 4 * (n : ℝ) := (div_lt_iff₀ hn₀).mp h
  have hp : (2 * (n : ℝ) ^ (-(1/2 : ℝ)) * z.1 i 1)^4 < 1 := by
    calc
      _ = 16 * (((n : ℝ) ^ (-(1/2 : ℝ)))^2)^2 * (z.1 i 1)^4 := by ring
      _ = 16 * (z.1 i 1)^4 / (n : ℝ)^2 := by
        rw [hs, inv_pow, div_eq_mul_inv]
        ring
      _ < 1 := by
        rw [div_lt_iff₀ (by positivity), one_mul]
        have hn₂ := mul_pos hn₀ (sub_pos.mpr hn')
        have hlarge : 64 * (n : ℝ) < (n : ℝ)^2 := by nlinarith only [hn₂]
        exact (show 16 * (z.1 i 1)^4 < 64 * (n : ℝ) by linarith).trans hlarge
  by_contra! habs
  have hpow := pow_le_pow_left₀ (by norm_num : (0 : ℝ) ≤ 1) habs.le 4
  rw [one_pow, Even.pow_abs (by decide : Even 4)] at hpow
  exact (not_le_of_gt hp) hpow

/-- Subtracting the two outputs leaves the tangent term and an inverse-width correction. -/
private theorem probe_difference {n : ℕ} (hn : 0 < n) (z : Draw 0 1 n)
    (hsmall : ∀ i, |2 * (n : ℝ) ^ (-(1/2 : ℝ)) * z.1 i 1| ≤ 1) :
    probeLogit 1 1 z - probeLogit (-1) 1 z =
      -8 * probeAvg (fun r => (max (r 0) 0)^2 * (r 1)^2) z -
      2 * probeAvg (fun r => (max (r 0) 0)^4) z -
      8 * probeAvg (fun r => (max (r 0) 0)^4 * (r 1)^2) z * (n : ℝ)⁻¹ := by
  have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  set s := (n : ℝ) ^ (-(1/2 : ℝ)) with hs
  have hs₂ : s^2 = (n : ℝ)⁻¹ := by
    rw [hs, pow_two, ← Real.rpow_add hn', show -(1/2 : ℝ) + -(1/2 : ℝ) = -1 by norm_num,
      Real.rpow_neg_one]
  rw [probeLogit_one hn 1 z, probeLogit_one hn (-1) z]
  simp only [← hs]
  simp only [probeAvg, div_eq_mul_inv, Finset.mul_sum, Finset.sum_mul, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  have hi : -1 ≤ 2 * s * z.1 i 1 ∧ 2 * s * z.1 i 1 ≤ 1 := abs_le.mp (hsmall i)
  have hpos := probe_rescale (z.1 i 0) (1 * (2 * s * z.1 i 1))
    (by simpa using sub_nonneg.mpr hi.2)
  have hneg := probe_rescale (z.1 i 0) (-1 * (2 * s * z.1 i 1))
    (by linarith only [hi.1])
  rw [hpos, hneg, ← hs₂]
  ring

/-- The readout variance is the fourth positive-part moment of a standard Gaussian. -/
private theorem probe_relu_fourth :
    (∫ u : ℝ, (max u 0)^4 ∂(gaussianReal 0 1)) = 3 / 2 := by
  simpa [Ops.relu] using CLT.gaussian_relu_fourth 1

/-- The Gaussian limit has positive mass above each cutoff. -/
private theorem probe_initial_frequently (b : ℕ) :
    ∀ᵐ z ∂widthLaw 0 1, ∃ᶠ n in atTop, (b : ℝ) < |probeLogit 1 0 (z n)| := by
  let F : (Fin 2 → ℝ) → ℝ := fun r => (max (r 0) 0)^2 * r 1
  have hF : Blocks.PLx F := by
    simpa only [F, pow_two] using ((posPart_pl 0).mul (posPart_pl 0)).mul (Blocks.PLx.coord (1 : Fin 2))
  obtain ⟨C, p, hpl⟩ := hF
  have hm := hpl.continuous.measurable
  have hL : MemLp F 2 (stdPi 2) := (Rate.memLp_four_of_pl hpl).mono_exponent (by norm_num)
  have hm₀ : (∫ r, F r ∂(stdPi 2)) = 0 := by
    change (∫ r, (max (r 0) 0)^2 * r 1 ∂(stdPi 2)) = 0
    rw [probe_row_integral (F := fun u => (max u 0)^2) (G := fun v : ℝ => v) (by fun_prop)
      (by fun_prop)]
    simp [integral_id_gaussianReal]
  have hsq : (∫ r, F r ^ 2 ∂(stdPi 2)) = 3 / 2 := by
    calc
      _ = ∫ r, (max (r 0) 0)^4 * (r 1)^2 ∂(stdPi 2) := by
        congr 1
        funext r
        dsimp [F]
        ring
      _ = 3 / 2 := by
        rw [probe_row_integral (F := fun u => (max u 0)^4) (G := fun v => v^2)
          (by fun_prop) (by fun_prop), probe_relu_fourth, integral_sq_gaussianReal_zero]
        norm_num
  have hvar : Var[F; stdPi 2] = 3 / 2 := by
    rw [variance_eq_sub hL]
    simp only [Pi.pow_apply]
    rw [hsq, hm₀]
    norm_num
  have hclt := CLT.iid_clt (stdPi 2) hm hL
  rw [hvar] at hclt
  let G : Set ℝ := Set.Ioi (b : ℝ)
  have hG : IsOpen G := isOpen_Ioi
  let A (n : ℕ) : Set (Fin n → Fin 2 → ℝ) := CLT.fluctuation (stdPi 2) F n ⁻¹' G
  have hX (n : ℕ) : Measurable (CLT.fluctuation (stdPi 2) F n) :=
    (Finset.measurable_sum _ (fun i _ => hm.comp (measurable_pi_apply i))).sub_const _ |>.const_mul _
  have hA (n : ℕ) : MeasurableSet (A n) := hX n hG.measurableSet
  have hport := ProbabilityMeasure.le_liminf_measure_open_of_tendsto hclt.tendsto hG
  change (Measure.map id (gaussianReal 0 (3 / 2 : ℝ).toNNReal)) G ≤ atTop.liminf
    (fun n => (Measure.map (CLT.fluctuation (stdPi 2) F n) (Limits.weightLaw n 2)) G) at hport
  have hmap (n : ℕ) : (Measure.map (CLT.fluctuation (stdPi 2) F n) (Limits.weightLaw n 2)) G =
      Limits.weightLaw n 2 (A n) := Measure.map_apply (hX n) hG.measurableSet
  rw [Measure.map_id] at hport
  simp_rw [hmap] at hport
  have hv : (3 / 2 : ℝ).toNNReal ≠ 0 := (Real.toNNReal_pos.mpr (by norm_num)).ne'
  have hmass : 0 < gaussianReal 0 (3 / 2 : ℝ).toNNReal G := by
    refine pos_iff_ne_zero.mpr fun hzero => hG.measure_ne_zero volume ?_
      (gaussianReal_absolutelyContinuous' 0 hv hzero)
    refine ⟨(b : ℝ) + 1, ?_⟩
    change (b : ℝ) < b + 1
    linarith
  have hsum : (∑' n, Limits.weightLaw n 2 (A n)) = ⊤ := by
    by_contra hne
    have hz := ENNReal.tendsto_atTop_zero_of_tsum_ne_top hne
    exact (not_le_of_gt hmass) (hport.trans_eq hz.liminf_eq)
  have hwidth : (∑' n, primitiveLaw 0 2 n (Prod.fst ⁻¹' A n)) = ⊤ := by
    convert hsum using 1
    exact tsum_congr fun n => (probe_rows_law n).measure_preimage (hA n).nullMeasurableSet
  filter_upwards [ProgramsAS.ae_frequently_product (fun n => measurable_fst (hA n)) hwidth] with z hz
  apply hz.mono
  intro n hn
  have heq : probeLogit 1 0 (z n) = CLT.fluctuation (stdPi 2) F n (z n).1 := by
    rw [probeLogit_zero, CLT.fluctuation, hm₀, mul_zero, sub_zero, Real.sqrt_eq_rpow,
      Real.rpow_neg (Nat.cast_nonneg n)]
    simp only [F, mul_comm]
  rw [heq]
  exact (show (b : ℝ) < CLT.fluctuation (stdPi 2) F n (z n).1 from hn).trans_le (le_abs_self _)

/-- The two tangent moments give the limit of the signed first-step difference. -/
private theorem probe_difference_ae :
    ∀ᵐ z ∂widthLaw 0 1,
      Tendsto (fun n => probeLogit 1 1 (z n) - probeLogit (-1) 1 (z n)) atTop (𝓝 (-7)) := by
  have hU₂ : Blocks.PLx (fun r : Fin 2 → ℝ => (max (r 0) 0)^2) := by
    simpa only [pow_two] using (posPart_pl 0).mul (posPart_pl 0)
  have hV₂ : Blocks.PLx (fun r : Fin 2 → ℝ => (r 1)^2) := by
    simpa only [pow_two] using (Blocks.PLx.coord (1 : Fin 2)).mul (Blocks.PLx.coord (1 : Fin 2))
  have hU₄ : Blocks.PLx (fun r : Fin 2 → ℝ => (max (r 0) 0)^4) := by
    have e : (fun r : Fin 2 → ℝ => (max (r 0) 0)^4) =
        fun r => (max (r 0) 0)^2 * (max (r 0) 0)^2 := by
      funext r
      ring
    rw [e]
    exact hU₂.mul hU₂
  have hV₄ : Blocks.PLx (fun r : Fin 2 → ℝ => (r 1)^4) := by
    have e : (fun r : Fin 2 → ℝ => (r 1)^4) = fun r => (r 1)^2 * (r 1)^2 := by
      funext r
      ring
    rw [e]
    exact hV₂.mul hV₂
  have hmV₄ : (∫ r, (r 1)^4 ∂(stdPi 2)) = 3 := by
    simpa [Limits.integral_pow_four_gaussianReal] using
      (probe_row_integral (show Continuous (fun _ : ℝ => (1 : ℝ)) by fun_prop)
        (show Continuous (fun v : ℝ => v^4) by fun_prop))
  have hmU₄ : (∫ r, (max (r 0) 0)^4 ∂(stdPi 2)) = 3 / 2 := by
    simpa [probe_relu_fourth] using
      (probe_row_integral (show Continuous (fun u : ℝ => (max u 0)^4) by fun_prop)
        (show Continuous (fun _ : ℝ => (1 : ℝ)) by fun_prop))
  have hm₂₂ : (∫ r, (max (r 0) 0)^2 * (r 1)^2 ∂(stdPi 2)) = 1 / 2 := by
    have hU : (∫ u : ℝ, (max u 0)^2 ∂(gaussianReal 0 1)) = 1 / 2 := by
      simpa [Ops.relu] using Core.Moment.relu_second 1
    rw [probe_row_integral (F := fun u => (max u 0)^2) (G := fun v => v^2)
      (by fun_prop) (by fun_prop), hU, integral_sq_gaussianReal_zero]
    norm_num
  have hinv : Tendsto (fun n : ℕ => (n : ℝ)⁻¹) atTop (𝓝 0) :=
    tendsto_inv_atTop_zero.comp tendsto_natCast_atTop_atTop
  have ha := probe_avg_ae (hU₂.mul hV₂)
  have hb := probe_avg_ae hU₄
  have hc := probe_avg_ae (hU₄.mul hV₂)
  have hd := probe_avg_ae hV₄
  rw [hm₂₂] at ha
  rw [hmU₄] at hb
  rw [hmV₄] at hd
  filter_upwards [ha, hb, hc, hd] with z ha hb hc hd
  have hlim := ((ha.const_mul (-8)).sub (hb.const_mul 2)).sub ((hc.const_mul 8).mul hinv)
  have hlim' : Tendsto (fun n =>
      -8 * probeAvg (fun r => (max (r 0) 0)^2 * (r 1)^2) (z n) -
      2 * probeAvg (fun r => (max (r 0) 0)^4) (z n) -
      8 * probeAvg (fun r => (max (r 0) 0)^4 * (r 1)^2) (z n) * (n : ℝ)⁻¹)
      atTop (𝓝 (-7)) := by convert hlim using 1 <;> norm_num
  apply hlim'.congr'
  filter_upwards [eventually_gt_atTop (64 : ℕ), (tendsto_order.1 hd).2 4 (by norm_num)] with n hn havg
  exact (probe_difference (by omega) (z n) (probe_small_step hn (z n) havg)).symm

/- [eq:initstable, TP4b:1482–1496] "\hh_{0}^{l},\xx_{0}^{l}=\Theta(1),\forall l\in[L],\quad\text{and}\quad \ff_{0}=O(1)."
[defn:BigO, TP4b:417–428] uses "almost surely" and "for sufficiently large $n$".
One hidden layer, one input 1, squared ReLU, independent Gaussian NTP init.
The derivative 2 max(x,0) is Lipschitz. The activation is nonnegative, preserves
positivity, and has the exact uniform scaled ReLU-square limit. SGD satisfies the
optimizer hypotheses. NTP has r₁=1/2, r_out=0, outInit=1/2 and both d's equal 1/2.
These satisfy actlogitinit, faithful_init, stable_faithful and nontrivial.

[eqn:kernelupdate, TP4b:1593,1595]
  we say an abcd-parametrization of an $L$-hidden layer MLP \emph{is in the operator regime} if there exists a function $\calK: \R^{\NN} \to \R^\NN$, which we call an \emph{operator}, such that for all training routines and every $t \ge 0$, as width $n\to\infty$,
    \ff_{t+1} - \ff_t - \eta \calK(\ff_t) \asto 0.
The two smooth constant errors share f₀ exactly. At unit rate the first-step difference
tends to −2 times the tangent coefficient E[(U₊)⁴]+E[V²(2U₊)²]=3/2+2. -/
/-- NTP witnesses both the a.s. upper-bound obstruction and the need to supply the error to the operator. -/
theorem ntp_initial_logits_unbounded :
    ∀ᵐ z ∂widthLaw 0 1,
      (∀ b : ℕ, ∃ᶠ n in atTop, (b : ℝ) < |probeLogit 1 0 (z n)|) ∧
      Tendsto (fun n => probeLogit 1 1 (z n) - probeLogit (-1) 1 (z n)) atTop (𝓝 (-7)) := by
  exact (ae_all_iff.2 probe_initial_frequently).and probe_difference_ae

end TensorEngine.TP4bLimits
