/- A signed learned mean after the genuine first SGD step, with rare Gaussian matrices included. -/
import Mathlib.MeasureTheory.Order.Group.Lattice
import TensorEngine.Proofs.BlockDepthTwo.BoundaryRates
import TensorEngine.Proofs.BlockDepthTwo.EventMean
import TensorEngine.Proofs.BlockDepthTwo.GaussianUI
import TensorEngine.Proofs.BlockDepthTwo.LearnedTail
import TensorEngine.Proofs.BlockDepthTwo.TwoStepLower

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Programs Programs.ResNet

variable {n L : ℕ}

def initialOpEvent (R : ℝ) (W : Idx (2 * L) n → ℝ) : Prop :=
  ∀ k, Stab.OpNormLe (fun i j => DepthRay.wOf W k i j / Real.sqrt n) R

lemma measurableSet_initialOpEvent (R : ℝ) :
    MeasurableSet {W : Idx (2 * L) n → ℝ | initialOpEvent R W} := by
  simp only [initialOpEvent, Set.ofPred_forall]
  apply MeasurableSet.iInter
  intro k
  exact DepthRay.isClosed_opNormLe.measurableSet.preimage
    (Measurable.of_eval fun i => Measurable.of_eval fun j => DepthRay.measurable_wOf k i j)

lemma measurableSet_boundaryEvent (R r : ℝ) (u v : Vec n) :
    MeasurableSet {W : Idx (2 * L) n → ℝ | boundaryEvent R r u v W} := by
  have hOp := measurableSet_initialOpEvent (n := n) (L := L) R
  have hx (l : ℕ) (i : Fin n) : Measurable fun W : Idx (2 * L) n → ℝ => mv (gaussA W l) u i :=
    Finset.measurable_sum _ fun j _ => (measurable_gaussA l i j).mul_const _
  have hd (l : ℕ) (i : Fin n) : Measurable fun W : Idx (2 * L) n → ℝ => mv (trans (gaussB W l)) v i :=
    Finset.measurable_sum _ fun j _ => (measurable_gaussB l j i).mul_const _
  have hm (l : ℕ) : Measurable fun W : Idx (2 * L) n → ℝ => corr (gaussA W l) (gaussB W l) u v :=
    (Finset.measurable_sum _ fun i _ => (hx l i).mul (hd l i)).div_const _
  change MeasurableSet ({W : Idx (2 * L) n → ℝ | initialOpEvent R W} ∩
    {W | ∀ l < L, Stab.ms u ≤ 2 * Stab.ms (mv (gaussA W l) u) ∧
      Stab.ms v ≤ 2 * Stab.ms (mv (trans (gaussB W l)) v) ∧ |corr (gaussA W l) (gaussB W l) u v| ≤ r})
  apply hOp.inter
  simp only [Set.ofPred_forall]
  apply MeasurableSet.iInter
  intro l
  apply MeasurableSet.iInter
  intro hl
  exact (measurableSet_le measurable_const ((measurable_ms_field _ (hx l)).const_mul 2)).inter
    ((measurableSet_le measurable_const ((measurable_ms_field _ (hd l)).const_mul 2)).inter
      (measurableSet_le (hm l).abs measurable_const))

lemma probability_initialOpEvent_le :
    (matsLaw (2 * L) n).real {W | ¬ initialOpEvent 8 W} ≤
      4 * (L : ℝ) * Real.exp (-(8 - Real.log 81) * (n : ℝ)) := by
  have h := DepthRay.event_compl_le (2 * L) n
    (show (0 : ℝ) < 1 / 4 by norm_num) (show (2 : ℝ) * (1 / 4) < 1 by norm_num)
    (show (0 : ℝ) ≤ 4 by norm_num)
  norm_num only [show (4 : ℝ) / (1 - 2 * (1 / 4)) = 8 by norm_num,
    show ((1 : ℝ) + 2 / (1 / 4)) ^ 2 = 81 by norm_num,
    show -((4 : ℝ) ^ 2 / 2) = -8 by norm_num, Nat.cast_mul, Nat.cast_ofNat] at h
  have hr := ENNReal.toReal_mono (by finiteness) h
  rw [ENNReal.toReal_ofReal (by positivity)] at hr
  refine hr.trans ?_
  have he : (81 * Real.exp (-8)) ^ n = Real.exp (-(8 - Real.log 81) * (n : ℝ)) := by
    calc (81 * Real.exp (-8)) ^ n = (Real.exp (Real.log 81) * Real.exp (-8)) ^ n := by
          rw [Real.exp_log (by norm_num : (0 : ℝ) < 81)]
      _ = Real.exp (-(8 - Real.log 81) * (n : ℝ)) := by
        rw [← Real.exp_add, ← Real.exp_nat_mul]
        congr 1
        ring
  rw [he]
  have hpos := Real.exp_pos (-(8 - Real.log 81) * (n : ℝ))
  have hL0 : (0 : ℝ) ≤ L := Nat.cast_nonneg L
  nlinarith

/-- Every matrix sample contributes to this mean bound, including failures of the Gaussian operator event. -/
theorem gauss_sgd_corr_mean_witness_bound (hn : 0 < n) (hL : 0 < L)
    (u : Vec n) (hu : nrm u = 1) {l : ℕ} (hl : l < L) :
    (∫ W, learnedCorr ((1 / 68719476736) / L) ((L : ℝ) / (1 / 68719476736)) L id
      (gaussA W) (gaussB W) u u l ∂matsLaw (2 * L) n) ≤
      -1 / 64 + (1 / 64 + 6400) * (66 + 1024 ^ 2) * L / n +
        Real.sqrt (learnedCorrSecondMomentBound L n) *
          Real.sqrt (4 * (L : ℝ) * Real.exp (-(8 - Real.log 81) * (n : ℝ))) := by
  let c0 : ℝ := 1 / 68719476736
  let c := c0 / L
  let η := (L : ℝ) / c0
  let f := fun W : Idx (2 * L) n → ℝ => learnedCorr c η L id (gaussA W) (gaussB W) u u l
  let E := {W : Idx (2 * L) n → ℝ | boundaryEvent 8 (1 / 1024) u u W}
  let O := {W : Idx (2 * L) n → ℝ | initialOpEvent 8 W}
  have hLr : (0 : ℝ) < L := Nat.cast_pos.mpr hL
  have hLne : (L : ℝ) ≠ 0 := hLr.ne'
  have hc0 : 0 < c0 := by norm_num [c0]
  have hrate : η * c = 1 := by
    dsimp [η, c]
    field_simp
  have hcp : 0 < c := div_pos hc0 hLr
  have hc : |c| ≤ 1 := by
    rw [abs_of_pos hcp]
    apply (div_le_one hLr).mpr
    have hL1 : (1 : ℝ) ≤ L := by exact_mod_cast hL
    dsimp [c0]
    linarith
  have hscale : |c| * (40 : ℝ) ^ 2 * L = c0 * 40 ^ 2 := by
    rw [abs_of_pos hcp]
    dsimp [c]
    field_simp
  have hsmall : Real.exp (|c| * (40 : ℝ) ^ 2 * L) - 1 ≤ 1 / 1048576 := by
    rw [hscale]
    have hm : Real.exp (c0 * 40 ^ 2) ≤ Real.exp (c0 * 200 ^ 2) := Real.exp_le_exp.mpr (by norm_num [c0])
    exact (sub_le_sub_right hm 1).trans twoStep_witness_constants.1
  have hbudget : Real.exp (|c| * (5 * (8 : ℝ)) ^ 2 * L) ≤ 2 := by
    norm_num only [show (5 : ℝ) * 8 = 40 by norm_num]
    linarith
  have hms : Stab.ms u = 1 := by
    rw [← nrm_sq, hu]
    norm_num
  have hf : MemLp f 2 (matsLaw (2 * L) n) := by
    simpa only [one_mul, f, Function.id_def] using mom_memLp (mom_gauss_sgd_corr c η 1 u u hl)
  have hgood : ∀ W ∈ E, f W ≤ -(1 / 64 : ℝ) := by
    intro W hW
    have h := learnedCorr_initial_event_le (c := c) (η := η) (a := 1) hn (by norm_num) hrate
      (by norm_num : (0 : ℝ) ≤ 8) (by norm_num : (0 : ℝ) ≤ 1 / 1048576)
      (by norm_num : (1 / 1048576 : ℝ) ≤ 1 / 8) (by norm_num : (0 : ℝ) ≤ 1 / 1024)
      L (gaussA W) (gaussB W) u (fun k _ => hW.1 (2 * k))
      (fun k _ => hW.1 (2 * k + 1)) hu hl
      (by
        have he := (hW.2 l hl).1
        rw [hms] at he
        linarith)
      (by
        have he := (hW.2 l hl).2.1
        rw [hms] at he
        linarith)
      (hW.2 l hl).2.2
      (by
        convert hsmall using 1
        norm_num)
      twoStep_witness_constants.2.1 twoStep_witness_constants.2.2
    simpa only [f, neg_div] using h
  have hbound : ∀ W ∈ O, |f W| ≤ (6400 : ℝ) := by
    intro W hW
    have h := learned_corr_on_op_bound (c := c) (η := η) (χ := 1) hn (by norm_num : (0 : ℝ) ≤ 8)
      (by
        rw [mul_one, hrate]
        norm_num) L (gaussA W) (gaussB W) u u
      (fun k _ => hW (2 * k)) (fun k _ => hW (2 * k + 1)) hu.le hu.le hbudget hl
    simpa only [one_mul, f, Function.id_def, show (100 : ℝ) * 8 ^ 2 = 6400 by norm_num] using h
  have hi := integral_le_of_signed_event hf (measurableSet_boundaryEvent 8 (1 / 1024) u u)
    (measurableSet_initialOpEvent 8) (by norm_num : (0 : ℝ) ≤ 6400) hgood hbound
  have hE := probability_boundaryEvent_unit_le (L := L) hn u u hms hms (by norm_num : (0 : ℝ) < 1 / 1024)
  norm_num only [one_div_div, div_pow, one_pow, div_one] at hE
  have hO := probability_initialOpEvent_le (L := L) (n := n)
  have hmoment : (∫ W, f W ^ 2 ∂matsLaw (2 * L) n) ≤ learnedCorrSecondMomentBound L n := by
    simpa only [one_mul, f, Function.id_def] using gauss_sgd_corr_sq_le_explicit hn hc
      (by
        rw [mul_one, hrate]
        norm_num : |(η * c) * 1| ≤ 1) u u hu.le hu.le hl
  refine hi.trans ?_
  change -(1 / 64) + (1 / 64 + 6400) * (matsLaw (2 * L) n).real Eᶜ +
      Real.sqrt (∫ W, f W ^ 2 ∂matsLaw (2 * L) n) * Real.sqrt ((matsLaw (2 * L) n).real Oᶜ) ≤ _
  have hevent : (1 / 64 + 6400) * (matsLaw (2 * L) n).real Eᶜ ≤
      (1 / 64 + 6400) * (66 + 1024 ^ 2) * L / n := by
    simp only [E, Set.compl_ofPred]
    have h := mul_le_mul_of_nonneg_left hE (show (0 : ℝ) ≤ 1 / 64 + 6400 by norm_num)
    convert h using 1
    ring
  have htail := mul_le_mul (Real.sqrt_le_sqrt hmoment) (Real.sqrt_le_sqrt hO)
    (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
  simp only [E, O, Set.compl_ofPred] at hevent ⊢
  linarith

/-- At alpha one the actual recomputed learned mean stays bounded away from zero on a growing Gaussian ray. -/
theorem gauss_sgd_corr_mean_negative_quartic_ray
    (u : (L : ℕ) → Vec (L ^ 4)) (hu : ∀ L, 0 < L → nrm (u L) = 1) :
    ∀ᶠ L in atTop, ∀ l < L,
      (∫ W, learnedCorr ((1 / 68719476736) / L) ((L : ℝ) / (1 / 68719476736)) L id
        (gaussA W) (gaussB W) (u L) (u L) l ∂matsLaw (2 * L) (L ^ 4)) ≤ -1 / 128 := by
  let C : ℝ := (1 / 64 + 6400) * (66 + 1024 ^ 2)
  have hinv : Tendsto (fun L : ℕ => (1 : ℝ) / L) atTop (𝓝 0) :=
    tendsto_const_nhds.div_atTop (tendsto_natCast_atTop_atTop (R := ℝ))
  have heq : ∀ L : ℕ, C * (L : ℝ) / ((L ^ 4 : ℕ) : ℝ) = C * ((1 : ℝ) / L) ^ 3 := by
    intro L
    by_cases hL : L = 0
    · simp [hL]
    · have hLr : (L : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hL
      push_cast
      field_simp
  have hterm : Tendsto (fun L : ℕ => C * (L : ℝ) / ((L ^ 4 : ℕ) : ℝ)) atTop (𝓝 0) := by
    simp_rw [heq]
    simpa using (hinv.pow 3).const_mul C
  have htail : Tendsto (fun L : ℕ => Real.sqrt (learnedCorrSecondMomentBound L (L ^ 4)) *
      Real.sqrt (4 * (L : ℝ) * Real.exp (-(8 - Real.log 81) * ((L ^ 4 : ℕ) : ℝ)))) atTop (𝓝 0) := by
    simpa only [learnedCorrSecondMomentBound, Nat.cast_mul, Nat.cast_ofNat, Nat.cast_pow] using gaussian_polynomial_tail_ui
  have hsum := hterm.add htail
  have hsmall := (tendsto_order.mp hsum).2 (1 / 128) (by norm_num)
  filter_upwards [hsmall, eventually_gt_atTop 0] with L hs hL
  intro l hl
  have h := gauss_sgd_corr_mean_witness_bound (pow_pos hL 4) hL (u L) (hu L hL) hl
  dsimp [C] at hs
  linarith

/-- The same operator/tail decomposition controls the magnitude of the actual mean. -/
theorem gauss_sgd_corr_abs_mean_le (hn : 0 < n) {c η χ : ℝ}
    (hc : |c| ≤ 1) (ha : |(η * c) * χ| ≤ 1) (u v : Vec n)
    (hu : nrm u ≤ 1) (hv : nrm v ≤ 1)
    (hbudget : Real.exp (|c| * (40 : ℝ) ^ 2 * L) ≤ 2) {l : ℕ} (hl : l < L) :
    |∫ W, learnedCorr c η L (fun z => χ * z) (gaussA W) (gaussB W) u v l ∂matsLaw (2 * L) n| ≤
      6400 + Real.sqrt (learnedCorrSecondMomentBound L n) *
        Real.sqrt (4 * (L : ℝ) * Real.exp (-(8 - Real.log 81) * (n : ℝ))) := by
  let f := fun W : Idx (2 * L) n → ℝ => learnedCorr c η L (fun z => χ * z) (gaussA W) (gaussB W) u v l
  let O := {W : Idx (2 * L) n → ℝ | initialOpEvent 8 W}
  have hf : MemLp f 2 (matsLaw (2 * L) n) := mom_memLp (mom_gauss_sgd_corr c η χ u v hl)
  have hO : MeasurableSet O := measurableSet_initialOpEvent 8
  have hb : ∀ W ∈ O, |f W| ≤ (6400 : ℝ) := by
    intro W hW
    have h := learned_corr_on_op_bound (c := c) (η := η) (χ := χ) hn (by norm_num : (0 : ℝ) ≤ 8)
      ha L (gaussA W) (gaussB W) u v (fun k _ => hW (2 * k)) (fun k _ => hW (2 * k + 1)) hu hv
      (by
        convert hbudget using 1
        norm_num) hl
    simpa only [show (100 : ℝ) * 8 ^ 2 = 6400 by norm_num] using h
  have hi := integral_le_of_signed_event (f := fun W => |f W|) hf.abs hO hO
    (m := -6400) (C := 6400) (by norm_num)
    (fun W hW => by simpa only [neg_neg] using hb W hW)
    (fun W hW => by simpa only [abs_abs] using hb W hW)
  simp only [neg_neg, neg_add_cancel, zero_mul, add_zero, sq_abs] at hi
  have hm := gauss_sgd_corr_sq_le_explicit hn hc ha u v hu hv hl
  have ho := probability_initialOpEvent_le (L := L) (n := n)
  have ht := mul_le_mul (Real.sqrt_le_sqrt hm) (Real.sqrt_le_sqrt ho)
    (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
  have htri : |∫ W, f W ∂matsLaw (2 * L) n| ≤ ∫ W, |f W| ∂matsLaw (2 * L) n := abs_integral_le_integral_abs
  change |∫ W, f W ∂matsLaw (2 * L) n| ≤ _
  simp only [O, Set.compl_ofPred] at hi
  refine htri.trans (hi.trans ?_)
  simpa only [f, add_comm] using add_le_add_left ht 6400

/-- The actual mean is Θ(1), uniformly over block positions, on the nondegenerate alpha-one ray. -/
theorem gauss_sgd_corr_mean_theta_one_quartic_ray
    (u : (L : ℕ) → Vec (L ^ 4)) (hu : ∀ L, 0 < L → nrm (u L) = 1) :
    ∀ᶠ L in atTop, ∀ l < L,
      let m := ∫ W, learnedCorr ((1 / 68719476736) / L) ((L : ℝ) / (1 / 68719476736)) L id
        (gaussA W) (gaussB W) (u L) (u L) l ∂matsLaw (2 * L) (L ^ 4)
      1 / 128 ≤ |m| ∧ |m| ≤ 6401 := by
  have htail : Tendsto (fun L : ℕ => Real.sqrt (learnedCorrSecondMomentBound L (L ^ 4)) *
      Real.sqrt (4 * (L : ℝ) * Real.exp (-(8 - Real.log 81) * ((L ^ 4 : ℕ) : ℝ)))) atTop (𝓝 0) := by
    simpa only [learnedCorrSecondMomentBound, Nat.cast_mul, Nat.cast_ofNat, Nat.cast_pow] using gaussian_polynomial_tail_ui
  have he := (tendsto_order.mp htail).2 1 (by norm_num)
  filter_upwards [gauss_sgd_corr_mean_negative_quartic_ray u hu, he, eventually_gt_atTop 0] with L hneg ht hL
  intro l hl
  dsimp only
  have hLr : (0 : ℝ) < L := Nat.cast_pos.mpr hL
  have hLne : (L : ℝ) ≠ 0 := hLr.ne'
  let c0 : ℝ := 1 / 68719476736
  have hc0 : 0 < c0 := by norm_num [c0]
  have hrate : ((L : ℝ) / c0) * (c0 / L) = 1 := by field_simp
  have hc : |c0 / (L : ℝ)| ≤ 1 := by
    rw [abs_of_pos (div_pos hc0 hLr)]
    apply (div_le_one hLr).mpr
    have hL1 : (1 : ℝ) ≤ L := by exact_mod_cast hL
    dsimp [c0]
    linarith
  have hscale : |c0 / (L : ℝ)| * (40 : ℝ) ^ 2 * L = c0 * 40 ^ 2 := by
    rw [abs_of_pos (div_pos hc0 hLr)]
    field_simp
  have hbudget : Real.exp (|c0 / (L : ℝ)| * (40 : ℝ) ^ 2 * L) ≤ 2 := by
    rw [hscale]
    have hm : Real.exp (c0 * 40 ^ 2) ≤ Real.exp (c0 * 200 ^ 2) := Real.exp_le_exp.mpr (by norm_num [c0])
    have hw := twoStep_witness_constants.1
    change Real.exp (c0 * 200 ^ 2) - 1 ≤ 1 / 1048576 at hw
    exact hm.trans ((sub_le_iff_le_add.mp hw).trans (by norm_num))
  have hupper := gauss_sgd_corr_abs_mean_le (pow_pos hL 4) hc
    (by
      rw [mul_one, hrate]
      norm_num : |(((L : ℝ) / c0) * (c0 / L)) * 1| ≤ 1)
    (u L) (u L) (hu L hL).le (hu L hL).le hbudget hl
  simp only [one_mul, Function.id_def, c0] at hupper ⊢
  constructor
  · have h := hneg l hl
    have hab := neg_le_abs (∫ W, learnedCorr (c0 / L) ((L : ℝ) / c0) L id
      (gaussA W) (gaussB W) (u L) (u L) l ∂matsLaw (2 * L) (L ^ 4))
    simp only [Function.id_def, c0] at h hab
    linarith
  · linarith

end TensorEngine.BlockDepthTwo

#print axioms TensorEngine.BlockDepthTwo.probability_boundaryEvent_unit_le
#print axioms TensorEngine.BlockDepthTwo.probability_initialOpEvent_le

#print axioms TensorEngine.BlockDepthTwo.gauss_sgd_corr_mean_witness_bound
#print axioms TensorEngine.BlockDepthTwo.gauss_sgd_corr_mean_negative_quartic_ray

#print axioms TensorEngine.BlockDepthTwo.gauss_sgd_corr_abs_mean_le
#print axioms TensorEngine.BlockDepthTwo.gauss_sgd_corr_mean_theta_one_quartic_ray
