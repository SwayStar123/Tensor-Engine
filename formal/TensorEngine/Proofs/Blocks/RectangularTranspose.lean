/- A rectangular transpose-reuse witness with arbitrary dimension sequences, including irrational limiting ratios. -/
import TensorEngine.Proofs.Blocks.Witness
import TensorEngine.Proofs.Programs.Univ.Markov

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks.RectangularTranspose

/-- The executed two-use network Wᵀ(W1/√m)/√m, with W of shape n × m. -/
def output {n m : ℕ} (W : Fin n → Fin m → ℝ) : Fin m → ℝ :=
  Ops.linearT (1 / Real.sqrt m) W (Ops.linear (1 / Real.sqrt m) W (fun _ => 1))

def avg {n m : ℕ} (W : Fin n → Fin m → ℝ) : ℝ := (∑ j, output W j) / m

lemma avg_eq {n m : ℕ} (hn : 0 < n) (W : Fin n → Fin m → ℝ) :
    avg W = (n : ℝ) / m * Ops.meanSquare n (Ops.linear (1 / Real.sqrt m) W (fun _ => 1)) := by
  have hn0 : (n : ℝ) ≠ 0 := by positivity
  simp only [avg, output, Ops.linearT_apply, Ops.linear_apply, mul_one, Ops.meanSquare_eq]
  rw [← Finset.sum_mul, Finset.sum_comm]
  simp_rw [← Finset.mul_sum]
  have he : ∀ i : Fin n, (∑ j, W i j) * (1 / Real.sqrt m) * (∑ j, W i j) =
      (∑ j, W i j) ^ 2 * (1 / Real.sqrt m) := fun i => by ring
  simp_rw [he, mul_pow, ← Finset.sum_mul]
  field_simp

/-- Exact finite-shape mean-square error around the aspect ratio; both uses share W. -/
theorem mse {n m : ℕ} (hn : 0 < n) (hm : 0 < m) :
    ∫ W, (avg W - (n : ℝ) / m) ^ 2 ∂(Limits.weightLaw n m) = 2 * n / (m : ℝ) ^ 2 := by
  have hn0 : (n : ℝ) ≠ 0 := by positivity
  have hm0 : (m : ℝ) ≠ 0 := by positivity
  have h := (Limits.layer_concentration hn 1 (fun _ : Fin m => (1 : ℝ))).2
  rw [meanSquare_one m hm] at h
  norm_num only [one_pow, mul_one] at h
  simp_rw [avg_eq hn]
  have e : ∀ x : ℝ, ((n : ℝ) / m * x - (n : ℝ) / m) ^ 2 =
      ((n : ℝ) / m) ^ 2 * (x - 1) ^ 2 := fun x => by ring
  simp_rw [e]
  rw [integral_const_mul, h]
  field_simp

theorem deviation_le {n m : ℕ} (hn : 0 < n) (hm : 0 < m) {ε : ℝ} (hε : 0 < ε) :
    Limits.weightLaw n m {W | ε ≤ |avg W - (n : ℝ) / m|} ≤
      ENNReal.ofReal (2 * n / ((m : ℝ) ^ 2 * ε ^ 2)) := by
  have : IsProbabilityMeasure (Limits.weightLaw n m) := by unfold Limits.weightLaw; infer_instance
  have hf : Integrable (fun W : Fin n → Fin m → ℝ => (avg W - (n : ℝ) / m) ^ 2)
      (Limits.weightLaw n m) := Integrable.of_integral_ne_zero (by rw [mse hn hm]; positivity)
  have h := Programs.Univ.meas_ge_le_ofReal_integral hf (fun W => sq_nonneg _) (sq_pos_of_pos hε)
  rw [mse hn hm] at h
  refine (measure_mono (t := {W | ε ^ 2 ≤ (avg W - (n : ℝ) / m) ^ 2}) ?_).trans ?_
  · intro W hW
    exact (pow_le_pow_left₀ hε.le hW 2).trans_eq (sq_abs _)
  · convert h using 1
    congr 1
    ring

/-- Convergence of the executed transpose-reuse mean for any convergent aspect ratio and diverging fan-in.
    No exact rational ray or divergence of the output dimension is required. -/
theorem mean_tendsto (n m : ℕ → ℕ) (hn : ∀ k, 0 < n k) (hm : ∀ k, 0 < m k)
    (hm_top : Tendsto m atTop atTop) {ρ : ℝ}
    (hρ : Tendsto (fun k => (n k : ℝ) / m k) atTop (𝓝 ρ)) (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun k => Limits.weightLaw (n k) (m k) {W | ε ≤ |avg W - ρ|}) atTop (𝓝 0) := by
  have hsmall : ∀ᶠ k in atTop, |(n k : ℝ) / m k - ρ| < ε / 2 :=
    hρ.eventually (Metric.ball_mem_nhds ρ (by positivity))
  have hinv : Tendsto (fun k => 1 / (m k : ℝ)) atTop (𝓝 0) :=
    (tendsto_const_div_atTop_nhds_zero_nat (1 : ℝ)).comp hm_top
  have hbound : Tendsto (fun k => ENNReal.ofReal (2 * n k / ((m k : ℝ) ^ 2 * (ε / 2) ^ 2)))
      atTop (𝓝 0) := by
    have h := ((tendsto_const_nhds (x := (2 : ℝ))).mul hρ).mul hinv
    have h := h.div_const ((ε / 2) ^ 2)
    have he : ∀ k, 2 * ((n k : ℝ) / m k) * (1 / (m k : ℝ)) / (ε / 2) ^ 2 =
        2 * n k / ((m k : ℝ) ^ 2 * (ε / 2) ^ 2) := fun k => by ring
    simp only [mul_zero, zero_div] at h
    simpa only [he, ENNReal.ofReal_zero] using ENNReal.tendsto_ofReal h
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hbound
    (Eventually.of_forall fun k => bot_le) ?_
  filter_upwards [hsmall] with k hk
  refine (measure_mono (t := {W | ε / 2 ≤ |avg W - (n k : ℝ) / m k|}) ?_).trans
    (deviation_le (hn k) (hm k) (by positivity))
  intro W hW
  have htri := abs_add_le (avg W - (n k : ℝ) / m k) ((n k : ℝ) / m k - ρ)
  rw [sub_add_sub_cancel] at htri
  change ε ≤ |avg W - ρ| at hW
  change ε / 2 ≤ |avg W - (n k : ℝ) / m k|
  linarith

#print axioms mse
#print axioms mean_tendsto

end TensorEngine.Blocks.RectangularTranspose
