import TensorEngine.Proofs.BorelFeedback.VarDim.ReturnPopulation
import TensorEngine.Proofs.BorelFeedback.VarDim.SpikeFinite

open Set Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward VardimRate

set_option maxHeartbeats 850000

namespace SpikeIntegrals

abbrev normal := gaussianReal 0 1

lemma normal_tail_pos (t : ℝ) : 0 < normal.real (Set.Ioi t) := by
  apply ENNReal.toReal_pos _ (measure_ne_top _ _)
  intro h
  have hh := gaussianReal_absolutelyContinuous' 0 one_ne_zero h
  simp at hh

def gateMass (ρ : ℝ) : ℝ :=
  normal.real {z | ρ ≠ 3/2 ∧ |ρ-3/2|⁻¹ < ρ + √ρ * z}

lemma gateMass_pos {ρ : ℝ} (hρ : 0 < ρ) (hr : ρ ≠ 3/2) : 0 < gateMass ρ := by
  refine (normal_tail_pos ((|ρ-3/2|⁻¹-ρ)/√ρ)).trans_le (measureReal_mono ?_)
  intro x hx
  exact ⟨hr,sub_lt_iff_lt_add'.1 ((div_lt_iff₀ (Real.sqrt_pos.2 hρ)).1 hx |>.trans_eq (mul_comm _ _))⟩

lemma gateMass_zero : gateMass (3/2) = 0 := by simp [gateMass]

lemma gateMass_tendsto :
    Tendsto (fun j => gateMass (((profile6B j).1 1 : ℝ) / (profile6B j).1 0)) atTop (𝓝[>] 0) := by
  let m (j : ℕ) := ((profile6B j).1 0 : ℝ)
  let r (j : ℕ) := ((profile6B j).1 1 : ℝ) / m j
  have hm : Tendsto m atTop atTop := tendsto_natCast_atTop_atTop.comp spike_width
  have hp (j) : 0 < m j := Nat.cast_pos.2 ((profile6B j).2 _)
  have he (j) : r j = 3/2 + 1/m j := spike_ratio j
  have hr (j) : 3/2 < r j := by
    rw [he]
    exact lt_add_of_pos_right _ (one_div_pos.2 (hp j))
  refine tendsto_nhdsWithin_iff.2 ⟨?_,Eventually.of_forall fun j =>
    gateMass_pos (by linarith [hr j] : 0 < r j) (hr j).ne'⟩
  let F (j : ℕ) := {z : ℝ | r j ≠ 3/2 ∧ |r j-3/2|⁻¹ < r j + √(r j)*z}
  have hf (j) : MeasurableSet (F j) :=
    (MeasurableSet.const _).inter (measurableSet_lt measurable_const
        (measurable_const.add (measurable_const.mul (measurable_id (α := ℝ)))))
  have hl (z : ℝ) : Tendsto (fun j => (F j).indicator (fun _ => (1:ℝ)) z) atTop (𝓝 0) := by
    refine tendsto_const_nhds.congr' ?_
    filter_upwards [tendsto_atTop.1 hm (4+2*|z|)] with j hj
    have hu : r j ≤ 3 := by
      have hh := div_le_one_of_le₀ (show 1 ≤ m j by linarith [abs_nonneg z]) (hp j).le
      linarith [he j]
    have hs : √(r j) ≤ 2 := (Real.sqrt_le_iff.2 ⟨by norm_num,by linarith⟩)
    have hz : √(r j)*z ≤ 2*|z| :=
      (mul_le_mul_of_nonneg_left (le_abs_self z) (Real.sqrt_nonneg _)).trans
        (mul_le_mul_of_nonneg_right hs (abs_nonneg _))
    apply Eq.symm
    apply Set.indicator_of_notMem
    intro h
    have hh := h.2
    rw [abs_of_pos (sub_pos.2 (hr j)),show r j-3/2 = 1/m j by linarith [he j],
      one_div,inv_inv] at hh
    linarith
  have h := tendsto_integral_filter_of_dominated_convergence (μ := normal) (f := fun _ => 0)
    (fun _ => 1) (Eventually.of_forall fun j => (measurable_const.indicator (hf j)).aestronglyMeasurable)
    (Eventually.of_forall fun j => ae_of_all _ fun z => by
      simp only [Set.indicator]
      split <;> simp)
    (integrable_const _) (ae_of_all _ hl)
  simp_rw [integral_indicator_const _ (hf _),smul_eq_mul,mul_one,integral_zero] at h
  exact h

def spikeMoment (α : ℝ) := ∫ z : ℝ, |z| ^ (1+α) ∂normal

lemma spikeMoment_pos {α : ℝ} (hα : 0 < α) (ha : α ≤ 1) : 0 < spikeMoment α := by
  have hi : Integrable (fun z : ℝ => |z| ^ (1+α)) normal := by
    apply Limits.integrable_of_growth (C := 1) (p := 2)
      (continuous_abs.rpow_const (fun _ => Or.inr (by positivity : 0 ≤ 1+α))).measurable
    intro x
    rw [one_mul,abs_of_nonneg (Real.rpow_nonneg (abs_nonneg _) _)]
    simpa using (rpow_le_one_add_rpow (abs_nonneg x) (by positivity : 0 ≤ 1+α)
      (show 1+α ≤ (2:ℕ) by
        norm_num
        linarith))
  unfold spikeMoment
  refine (integral_pos_iff_support_of_nonneg (fun _ => by positivity) hi).2 ?_
  refine lt_of_lt_of_le (ENNReal.ofReal_pos.2 (normal_tail_pos 1)) ?_
  rw [ofReal_measureReal]
  apply measure_mono
  intro x hx
  exact (Real.rpow_pos_of_pos (abs_pos.2 (zero_lt_one.trans hx).ne') _).ne'

lemma signed_cross {α v : ℝ} (hα : 0 < α) :
    (∫ z, (√v*z) * signedPower α (√v*z) ∂normal) =
      (√v) ^ (1+α) * spikeMoment α := by
  unfold spikeMoment
  rw [← integral_const_mul]
  apply integral_congr_ae
  refine ae_of_all _ fun z => ?_
  have he (x : ℝ) : x * Real.sign x = |x| := by
    rcases lt_trichotomy x 0 with h|rfl|h
    · simp [Real.sign_of_neg h,abs_of_neg h]
    · simp
    · simp [Real.sign_of_pos h,abs_of_pos h]
  dsimp only
  rw [signedPower,← mul_assoc,he,← Real.mul_rpow (Real.sqrt_nonneg v) (abs_nonneg z),
    abs_mul,abs_of_nonneg (Real.sqrt_nonneg v),Real.rpow_add_of_nonneg (by positivity)
      (by norm_num) (by positivity),Real.rpow_one]

end SpikeIntegrals

end TensorEngine.BorelFeedback.VarDim
