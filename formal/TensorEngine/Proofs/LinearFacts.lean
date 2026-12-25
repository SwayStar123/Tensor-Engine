/- The init laws' entry moments (`linear_init_coherent`'s facts, read by `init_law.entry_kurtosis`) and the coherent own
   part's second moment under them. -/
import TensorEngine.Proofs.GaussMoments
import TensorEngine.Proofs.Limits.Gaussian
import TensorEngine.Proofs.Linear
import TensorEngine.Proofs.Programs.Univ.Witnesses

open MeasureTheory ProbabilityTheory

namespace TensorEngine

/-- A row entry's kurtosis is at most itself times the fan-in: the row has an entry, so its fan-in is at least 1. -/
theorem le_mul_fan_in {n : ℕ} (j : Fin n) {κ : ℝ} (hκ : 0 ≤ κ) (s : ℝ) : κ * s ^ 4 ≤ κ * (n : ℝ) * s ^ 4 := by
  have hn : (1 : ℝ) ≤ n := by exact_mod_cast Fin.pos j
  nlinarith [mul_nonneg hκ (by positivity : 0 ≤ s ^ 4)]

theorem linear_init_coherent_gaussian_kurtosis_holds : linear_init_coherent_gaussian_kurtosis := by
  intro Ω _ _ m n s W i hW hlaw j
  have hmap : ∀ p : ℕ, ∫ ω, W i j ω ^ p = ∫ x, x ^ p ∂(gaussianReal 0 (s ^ 2).toNNReal) := fun p => by
    rw [← hlaw j, integral_map (hW j) (by fun_prop)]
  have h1 := hmap 1
  simp only [pow_one, integral_id_gaussianReal] at h1
  have hs : ((s ^ 2).toNNReal : ℝ) = s ^ 2 := Real.coe_toNNReal _ (sq_nonneg s)
  have h4 : ∫ ω, W i j ω ^ 4 = 3 * s ^ 4 := by
    rw [hmap, Limits.integral_pow_four_gaussianReal, hs]
    ring
  exact ⟨h1, by rw [hmap, integral_sq_gaussianReal_zero, hs], h4, h4.trans_le (le_mul_fan_in j (by norm_num) s)⟩

theorem linear_init_coherent_uniform_kurtosis_holds : linear_init_coherent_uniform_kurtosis := by
  intro Ω _ _ m n s W i hW hlaw j
  have hs : 0 < s := by
    by_contra hs
    have h0 : (volume : Measure ℝ) (Set.Icc (-(√3 * s)) (√3 * s)) = 0 := by
      rw [Real.volume_Icc, ENNReal.ofReal_eq_zero]
      nlinarith [Real.sqrt_nonneg 3]
    have h1 := measure_univ (μ := Measure.map (W i j) volume)
    rw [hlaw j, cond_eq_zero_of_meas_eq_zero h0] at h1
    simp at h1
  have ha : 0 < √3 * s := by positivity
  have hmap : ∀ p : ℕ, ∫ ω, W i j ω ^ p = (2 * (√3 * s))⁻¹ * ∫ x in (-(√3 * s))..(√3 * s), x ^ p := fun p => by
    rw [← Programs.Univ.integral_uniformLaw ha, Programs.Univ.uniformLaw, ← hlaw j, integral_map (hW j) (by fun_prop)]
  have h1 := hmap 1
  have h2 : (√3 * s) ^ 2 = 3 * s ^ 2 := by rw [mul_pow, Real.sq_sqrt (by norm_num)]
  simp only [pow_one, integral_id] at h1
  have h4 : ∫ ω, W i j ω ^ 4 = 9 / 5 * s ^ 4 := calc
    _ = ((√3 * s) ^ 2) ^ 2 / 5 := by
      rw [hmap, integral_pow]
      field_simp
      ring
    _ = 9 / 5 * s ^ 4 := by rw [h2]; ring
  refine ⟨by rw [h1]; ring, ?_, h4, h4.trans_le (le_mul_fan_in j (by norm_num) s)⟩
  calc _ = (√3 * s) ^ 2 / 3 := by
        rw [hmap, integral_pow]
        field_simp
        ring
    _ = s ^ 2 := by rw [h2]; ring

/-- (E w²)² ≤ E w⁴: the variance of w² is nonnegative. -/
theorem sq_integral_sq_le_integral_pow_four {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    {w : Ω → ℝ} (hw : MemLp w 4) : (∫ ω, w ω ^ 2) ^ 2 ≤ ∫ ω, w ω ^ 4 := by
  have h2 := memLp_two_sq_of_memLp_four hw
  have hv := variance_nonneg (fun ω => w ω ^ 2) (volume : Measure Ω)
  rw [variance_eq_sub h2] at hv
  have e : ∫ ω, ((fun ω => w ω ^ 2) ^ 2) ω = ∫ ω, w ω ^ 4 :=
    integral_congr_ae (Filter.Eventually.of_forall fun ω => by simp only [Pi.pow_apply]; ring)
  rw [e] at hv
  linarith

/-- The own part y = k ∑ⱼ Wⱼ (c Wⱼ) of i.i.d. entries of kurtosis at most C n: its mean square is within [1, 1 + C] of
    its squared mean (`linear_init_coherent_identity` at z = 0). -/
theorem linear_init_coherent_second_moment {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (m n : ℕ) (k c s m4 C : ℝ) (W : Fin m → Fin n → Ω → ℝ) (i : Fin m)
    (hW : ∀ j, MemLp (W i j) 4) (hiid : iIndepFun (W i) volume)
    (hdrawn : ∀ j, ∫ ω, W i j ω = 0 ∧ ∫ ω, (W i j ω) ^ 2 = s ^ 2 ∧ ∫ ω, (W i j ω) ^ 4 = m4)
    (hkurt : m4 ≤ C * (n : ℝ) * s ^ 4) :
    (k * (c * ((n : ℝ) * s ^ 2))) ^ 2 ≤ ∫ ω, (Ops.linear k (fun i' j => W i' j ω) (fun j => c * W i j ω) i) ^ 2 ∧
    ∫ ω, (Ops.linear k (fun i' j => W i' j ω) (fun j => c * W i j ω) i) ^ 2
      ≤ (1 + C) * (k * (c * ((n : ℝ) * s ^ 2))) ^ 2 := by
  have hW2 : ∀ j, MemLp (W i j) 2 := fun j => (hW j).mono_exponent (by norm_num)
  have hsq : ∀ j j', j ≠ j' → ∫ ω, (W i j ω) ^ 2 * (W i j' ω) ^ 2 = s ^ 4 := fun j j' h => by
    have hind : IndepFun (fun ω => W i j ω ^ 2) (fun ω => W i j' ω ^ 2) :=
      (hiid.indepFun h).comp (measurable_id.pow_const 2) (measurable_id.pow_const 2)
    rw [hind.integral_fun_mul_eq_mul_integral ((hW j).aestronglyMeasurable.pow 2)
      ((hW j').aestronglyMeasurable.pow 2), (hdrawn j).2.1, (hdrawn j').2.1]
    ring
  have hid := (linear_init_coherent_identity_holds m n k c s m4 W (fun _ _ => 0) i hW (fun _ => memLp_const 0)
    (uncorrelated_of_iIndepFun (W i) hW2 hiid fun j => (hdrawn j).1) (fun j => (hdrawn j).2.1) hsq
    (fun j => (hdrawn j).2.2) (fun _ => by simp) (indepFun_const_right _ fun _ => (0 : ℝ))).2
  simp only [add_zero, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, integral_zero,
    Finset.sum_const_zero, mul_zero] at hid
  rw [hid]
  have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg n
  rcases Nat.eq_zero_or_pos n with rfl | hpos
  · simp
  have hjensen : s ^ 4 ≤ m4 := by
    have h := sq_integral_sq_le_integral_pow_four (hW ⟨0, hpos⟩)
    rw [(hdrawn ⟨0, hpos⟩).2.1, (hdrawn ⟨0, hpos⟩).2.2] at h
    calc s ^ 4 = (s ^ 2) ^ 2 := by ring
      _ ≤ m4 := h
  have hs : 0 ≤ s ^ 4 := by positivity
  have hkc : 0 ≤ k ^ 2 * c ^ 2 := by positivity
  constructor
  · have : k ^ 2 * c ^ 2 * ((n : ℝ) ^ 2 * s ^ 4) ≤ k ^ 2 * c ^ 2 * ((n : ℝ) * m4 + (n : ℝ) * ((n : ℝ) - 1) * s ^ 4) :=
      mul_le_mul_of_nonneg_left (by nlinarith [mul_le_mul_of_nonneg_left hjensen hn]) hkc
    nlinarith [this]
  · have : k ^ 2 * c ^ 2 * ((n : ℝ) * m4 + (n : ℝ) * ((n : ℝ) - 1) * s ^ 4)
        ≤ k ^ 2 * c ^ 2 * ((1 + C) * ((n : ℝ) ^ 2 * s ^ 4)) :=
      mul_le_mul_of_nonneg_left
        (by nlinarith [mul_le_mul_of_nonneg_left hkurt hn, mul_nonneg hn hs]) hkc
    nlinarith [this]

/-- `linear_init_coherent_second_moment` under the Gaussian init law. -/
theorem linear_init_coherent_second_moment_gaussian {Ω : Type*} [MeasureSpace Ω]
    [IsProbabilityMeasure (volume : Measure Ω)] (m n : ℕ) (k c s : ℝ) (W : Fin m → Fin n → Ω → ℝ) (i : Fin m)
    (hW : ∀ j, MemLp (W i j) 4) (hiid : iIndepFun (W i) volume)
    (hlaw : ∀ j, Measure.map (W i j) volume = gaussianReal 0 (s ^ 2).toNNReal) :
    (k * (c * ((n : ℝ) * s ^ 2))) ^ 2 ≤ ∫ ω, (Ops.linear k (fun i' j => W i' j ω) (fun j => c * W i j ω) i) ^ 2 ∧
    ∫ ω, (Ops.linear k (fun i' j => W i' j ω) (fun j => c * W i j ω) i) ^ 2
      ≤ (1 + 3) * (k * (c * ((n : ℝ) * s ^ 2))) ^ 2 := by
  have h := linear_init_coherent_gaussian_kurtosis_holds m n s W i (fun j => (hW j).aestronglyMeasurable.aemeasurable) hlaw
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp [Ops.linear]
  exact linear_init_coherent_second_moment m n k c s _ _ W i hW hiid
    (fun j => ⟨(h j).1, (h j).2.1, (h j).2.2.1⟩) ((h ⟨0, hn⟩).2.2.1.symm.trans_le (h ⟨0, hn⟩).2.2.2)

/-- `linear_init_coherent_second_moment` under the uniform init law. -/
theorem linear_init_coherent_second_moment_uniform {Ω : Type*} [MeasureSpace Ω]
    [IsProbabilityMeasure (volume : Measure Ω)] (m n : ℕ) (k c s : ℝ) (W : Fin m → Fin n → Ω → ℝ) (i : Fin m)
    (hW : ∀ j, MemLp (W i j) 4) (hiid : iIndepFun (W i) volume)
    (hlaw : ∀ j, Measure.map (W i j) volume = ProbabilityTheory.cond volume (Set.Icc (-(√3 * s)) (√3 * s))) :
    (k * (c * ((n : ℝ) * s ^ 2))) ^ 2 ≤ ∫ ω, (Ops.linear k (fun i' j => W i' j ω) (fun j => c * W i j ω) i) ^ 2 ∧
    ∫ ω, (Ops.linear k (fun i' j => W i' j ω) (fun j => c * W i j ω) i) ^ 2
      ≤ (1 + 9 / 5) * (k * (c * ((n : ℝ) * s ^ 2))) ^ 2 := by
  have h := linear_init_coherent_uniform_kurtosis_holds m n s W i (fun j => (hW j).aestronglyMeasurable.aemeasurable) hlaw
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp [Ops.linear]
  exact linear_init_coherent_second_moment m n k c s _ _ W i hW hiid
    (fun j => ⟨(h j).1, (h j).2.1, (h j).2.2.1⟩) ((h ⟨0, hn⟩).2.2.1.symm.trans_le (h ⟨0, hn⟩).2.2.2)

end TensorEngine
