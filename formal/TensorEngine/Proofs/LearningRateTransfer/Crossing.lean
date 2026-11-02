/- Stability of a sign change of the limiting output: the executed output crosses the
   same level in the same open learning-rate interval with probability tending to one. -/
import TensorEngine.Proofs.LearningRateTransfer.TrainTransfer

open MeasureTheory Set Filter Topology

noncomputable section

namespace TensorEngine.LearningRateTransfer

open Programs Programs.GenX

section Continuity

variable {act dact dl : ℝ → ℝ} (ha : Continuous act) (hd : Continuous dact) (hl : Continuous dl)
include ha hd hl

/-- Every weight of the executed state is continuous in the learning rate. -/
theorem tState_continuous (T : ℕ) {n : ℕ} (Ws : Idx (tK T + 1) n → ℝ) (t : ℕ) :
    Continuous fun η => tState act dact dl η T Ws t := by
  induction t with
  | zero =>
    have h0 (η : ℝ) := tG_zero_eq_gaussianColumn act dact dl η T n Ws
    have h1 (η : ℝ) := tG_one_eq_gaussianColumn act dact dl η T n Ws
    simp only [funext_iff] at h0 h1
    simp only [tState, h0, h1]
    fun_prop
  | succ t ih =>
    simp only [tState]
    unfold netStepU netStepW netStepV netGradU netGradW netGradV netDx1 netDelta2 netOut netH2 netH1
    simp only [Ops.linear_apply, Ops.linearT_apply]
    fun_prop

/-- The executed output is continuous in the learning rate. -/
theorem executedOutput_continuous (T t n : ℕ) (Ws : Idx (tK T + 1) n → ℝ) :
    Continuous fun η => executedOutput act dact dl T t n Ws η := by
  have hs := tState_continuous ha hd hl T Ws t
  unfold executedOutput netOut netH2 netH1
  simp only [Ops.linear_apply]
  fun_prop

end Continuity

/-- A strict sign change of a limit at two points persists, with probability tending to
    one, as a zero of the continuous random approximants in the open interval between them. -/
theorem crossing_zero_stability_of_tendsto {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    (μ : ∀ n, Measure (Ω n)) (F : ∀ n, Ω n → ℝ → ℝ) (f : ℝ → ℝ) (y ξ h : ℝ) (hh : 0 < h)
    (hF : ∀ n ω, ContinuousOn (F n ω) (Icc (ξ - h) (ξ + h)))
    (hsign : (f (ξ - h) - y) * (f (ξ + h) - y) < 0)
    (hlo : ∀ ε > 0, Tendsto (fun n => μ n {ω | ε ≤ |F n ω (ξ - h) - f (ξ - h)|}) atTop (𝓝 0))
    (hhi : ∀ ε > 0, Tendsto (fun n => μ n {ω | ε ≤ |F n ω (ξ + h) - f (ξ + h)|}) atTop (𝓝 0)) :
    Tendsto (fun n => μ n {ω | ¬ ∃ ζ ∈ Ioo (ξ - h) (ξ + h), F n ω ζ = y}) atTop (𝓝 0) := by
  set a := f (ξ - h) - y
  set b := f (ξ + h) - y
  have ha : 0 < |a| := abs_pos.mpr fun h0 => by simp [h0] at hsign
  have hb : 0 < |b| := abs_pos.mpr fun h0 => by simp [h0] at hsign
  set γ := min |a| |b|
  have hγ : 0 < γ := lt_min ha hb
  -- an error below |c| keeps the sign of c
  have keep : ∀ c c' : ℝ, |c' - c| < |c| → 0 < c * c' := by
    intro c c' hc
    have h1 : c * c' = c ^ 2 + c * (c' - c) := by ring
    have h2 : -(|c| * |c' - c|) ≤ c * (c' - c) := by
      rw [← abs_mul]
      exact neg_abs_le _
    have h3 : |c| * |c' - c| < |c| * |c| :=
      mul_lt_mul_of_pos_left hc ((abs_nonneg _).trans_lt hc)
    nlinarith [sq_abs c]
  have hsub : ∀ n, {ω | ¬ ∃ ζ ∈ Ioo (ξ - h) (ξ + h), F n ω ζ = y} ⊆
      {ω | γ ≤ |F n ω (ξ - h) - f (ξ - h)|} ∪ {ω | γ ≤ |F n ω (ξ + h) - f (ξ + h)|} := by
    intro n ω hω
    by_contra hgood
    simp only [mem_union, mem_ofPred_eq, not_or, not_le] at hgood
    have hA := keep a (F n ω (ξ - h) - y) (by
      simpa [a] using hgood.1.trans_le (min_le_left _ _))
    have hB := keep b (F n ω (ξ + h) - y) (by
      simpa [b] using hgood.2.trans_le (min_le_right _ _))
    have hprod : (F n ω (ξ - h) - y) * (F n ω (ξ + h) - y) < 0 := by
      by_contra hnn
      push Not at hnn
      nlinarith [mul_pos hA hB]
    have hle : ξ - h ≤ ξ + h := by linarith
    apply hω
    rcases lt_or_gt_of_ne (show F n ω (ξ - h) - y ≠ 0 from fun h0 => by simp [h0] at hprod)
      with hneg | hpos
    · have hhi' : 0 < F n ω (ξ + h) - y := by nlinarith
      exact intermediate_value_Ioo hle (hF n ω)
        (show y ∈ Ioo (F n ω (ξ - h)) (F n ω (ξ + h)) from ⟨by linarith, by linarith⟩)
    · have hlo' : F n ω (ξ + h) - y < 0 := by nlinarith
      exact intermediate_value_Ioo' hle (hF n ω)
        (show y ∈ Ioo (F n ω (ξ + h)) (F n ω (ξ - h)) from ⟨by linarith, by linarith⟩)
  have hsum := (hlo γ hγ).add (hhi γ hγ)
  rw [add_zero] at hsum
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hsum (fun _ => zero_le)
    fun n => (measure_mono (hsub n)).trans (measure_union_le _ _)

private lemma continuous_tanh : Continuous Real.tanh :=
  continuous_iff_continuousAt.2 fun x => (hasDerivAt_tanh x).continuousAt

/-- Crossing stability for the executed Gaussian tanh network trained by squared-loss SGD:
    a strict sign change of the limiting output minus y across [ξ - h, ξ + h] yields, with
    probability tending to one, a learning rate in the open interval hitting y exactly. -/
theorem crossing_zero_stability (y ξ h : ℝ) (hh : 0 < h) {T t : ℕ} (ht : t ≤ T)
    (hsign : (limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T t (ξ - h) - y)
      * (limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T t (ξ + h) - y) < 0) :
    Tendsto (fun n => matsLaw (tK T + 1) n {Ws | ¬ ∃ ζ ∈ Ioo (ξ - h) (ξ + h),
      executedOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T t n Ws ζ = y})
      atTop (𝓝 0) := by
  have hdb : ∀ x, |1 - Real.tanh x ^ 2| ≤ 1 := fun x => by
    rw [abs_of_nonneg (sub_nonneg.mpr (tanh_sq_le_one x))]
    linarith [sq_nonneg (Real.tanh x)]
  have hlip : Lip fun f : ℝ => f - y := ⟨1, zero_le_one, fun x z => by simp⟩
  have hpt := fun η => tExec_out_limit_free (η := η) lip_tanh lip_dtanh hdb hlip ht
  exact crossing_zero_stability_of_tendsto _ _ _ y ξ h hh
    (fun n Ws => (executedOutput_continuous continuous_tanh (continuous_const.sub (continuous_tanh.pow 2))
      (by fun_prop) T t n Ws).continuousOn) hsign (hpt (ξ - h)) (hpt (ξ + h))

/-- Consequently the executed squared-loss argmin set on any [a, b] ⊇ [ξ - h, ξ + h]
    meets the open interval (ξ - h, ξ + h) with probability tending to one. -/
theorem crossing_argmin_stability (y ξ h a b : ℝ) (hh : 0 < h) (ha : a ≤ ξ - h)
    (hb : ξ + h ≤ b) {T t : ℕ} (ht : t ≤ T)
    (hsign : (limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T t (ξ - h) - y)
      * (limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T t (ξ + h) - y) < 0) :
    Tendsto (fun n => matsLaw (tK T + 1) n {Ws | Disjoint (Ioo (ξ - h) (ξ + h))
      (argminSet (executedSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2)
        (fun f => f - y) T t y n Ws) a b)}) atTop (𝓝 0) := by
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds
    (crossing_zero_stability y ξ h hh ht hsign) (fun _ => zero_le) fun n => measure_mono ?_
  rintro Ws hdis ⟨ζ, hζ, hζy⟩
  refine Set.disjoint_left.mp hdis hζ ⟨⟨ha.trans hζ.1.le, hζ.2.le.trans hb⟩, fun x _ => ?_⟩
  unfold executedSquaredLoss
  rw [hζy, sub_self, zero_pow two_ne_zero, zero_div]
  positivity

end TensorEngine.LearningRateTransfer

#print axioms TensorEngine.LearningRateTransfer.executedOutput_continuous
#print axioms TensorEngine.LearningRateTransfer.crossing_zero_stability_of_tendsto
#print axioms TensorEngine.LearningRateTransfer.crossing_zero_stability
#print axioms TensorEngine.LearningRateTransfer.crossing_argmin_stability
