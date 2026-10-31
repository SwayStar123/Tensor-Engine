/- Moments of the G-vars of a row (task 41): a sub-Gaussian Z with proxy c has E|Z|^q ≤ 2 q! e^{1/2} (√c)^q (from
   |z|^q ≤ q! s^{-q} (e^{sz} + e^{-sz}) at s = c^{-1/2}), and for a row of iid sub-Gaussian entries
   E ‖Σ_j w_j X_j‖^q ≤ K_q (Σ_j ‖X_j‖²)^{q/2} for inputs X_j ∈ ℝ^B (sup norm). -/
import TensorEngine.Proofs.Programs.Univ.Layered.Rows

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Programs.Univ

open scoped NNReal

lemma abs_pow_le_exp (q : ℕ) {s : ℝ} (hs : 0 < s) (x : ℝ) :
    |x| ^ q ≤ q.factorial * (s⁻¹) ^ q * (Real.exp (s * x) + Real.exp (-s * x)) := by
  have h1 := Real.pow_div_factorial_le_exp (s * |x|) (by positivity) q
  have hf : (0 : ℝ) < q.factorial := by positivity
  rw [div_le_iff₀ hf, mul_pow] at h1
  have h2 : Real.exp (s * |x|) ≤ Real.exp (s * x) + Real.exp (-s * x) := by
    rcases abs_cases x with ⟨h, _⟩ | ⟨h, _⟩
    · rw [h]
      linarith [Real.exp_pos (-s * x)]
    · rw [h, mul_neg, ← neg_mul]
      linarith [Real.exp_pos (s * x)]
  calc |x| ^ q = (s⁻¹) ^ q * (s ^ q * |x| ^ q) := by
        rw [← mul_assoc, ← mul_pow, inv_mul_cancel₀ hs.ne', one_pow, one_mul]
    _ ≤ (s⁻¹) ^ q * (Real.exp (s * |x|) * q.factorial) := by gcongr
    _ ≤ (s⁻¹) ^ q * ((Real.exp (s * x) + Real.exp (-s * x)) * q.factorial) := by gcongr
    _ = _ := by ring

/-- Absolute moments of a sub-Gaussian variable with proxy c. -/
theorem integral_abs_pow_le {Ω : Type*} [MeasurableSpace Ω] {ν : Measure Ω} [IsProbabilityMeasure ν]
    {Z : Ω → ℝ} {c : ℝ≥0} (h : HasSubgaussianMGF Z c ν) (q : ℕ) :
    ∫ ω, |Z ω| ^ q ∂ν ≤ 2 * q.factorial * Real.exp (1 / 2) * Real.sqrt c ^ q := by
  have hK : 1 ≤ 2 * (q.factorial : ℝ) * Real.exp (1 / 2) := by
    have := Real.one_le_exp (show (0 : ℝ) ≤ 1 / 2 by norm_num)
    have : (1 : ℝ) ≤ q.factorial := by exact_mod_cast q.factorial_pos
    nlinarith
  rcases eq_or_ne c 0 with rfl | hc
  · have hZ := HasSubgaussianMGF.ae_eq_zero_of_hasSubgaussianMGF_zero h
    rw [integral_congr_ae (g := fun _ => (0 : ℝ) ^ q) (by filter_upwards [hZ] with ω hω using by simp [hω])]
    simp only [integral_const, probReal_univ, one_smul, NNReal.coe_zero, Real.sqrt_zero]
    exact le_mul_of_one_le_left (pow_nonneg le_rfl q) hK
  have hcpos : 0 < Real.sqrt c := Real.sqrt_pos.2 (by positivity)
  set s := (Real.sqrt c)⁻¹ with hs
  have hspos : 0 < s := inv_pos.2 hcpos
  have hint : Integrable (fun ω => q.factorial * (s⁻¹) ^ q *
      (Real.exp (s * Z ω) + Real.exp (-s * Z ω))) ν :=
    ((h.integrable_exp_mul s).add (h.integrable_exp_mul (-s))).const_mul _
  have hmono := integral_mono_of_nonneg (μ := ν) (f := fun ω => |Z ω| ^ q)
    (ae_of_all _ fun ω => by positivity) hint (ae_of_all _ fun ω => abs_pow_le_exp q hspos (Z ω))
  refine hmono.trans ?_
  rw [integral_const_mul, integral_add (h.integrable_exp_mul s) (h.integrable_exp_mul (-s))]
  have hs2 : (c : ℝ) * s ^ 2 / 2 = 1 / 2 := by
    rw [hs, inv_pow, Real.sq_sqrt c.coe_nonneg]
    field_simp [NNReal.coe_ne_zero.2 hc]
  have h1 := h.mgf_le s
  have h2 := h.mgf_le (-s)
  rw [neg_sq, hs2] at h2
  rw [hs2] at h1
  have hsum : ∫ ω, Real.exp (s * Z ω) ∂ν + ∫ ω, Real.exp (-s * Z ω) ∂ν ≤ 2 * Real.exp (1 / 2) := by
    unfold mgf at h1 h2
    linarith
  calc _ ≤ q.factorial * (s⁻¹) ^ q * (2 * Real.exp (1 / 2)) := by gcongr
    _ = _ := by
      rw [hs, inv_inv]
      ring

variable {n B : ℕ}

/-- The sup norm of a nonempty vector is attained at a coordinate. -/
lemma norm_pow_le_sum [NeZero B] (v : Fin B → ℝ) (q : ℕ) : ‖v‖ ^ q ≤ ∑ b, |v b| ^ q := by
  obtain ⟨b, hb⟩ := Finite.exists_max fun b => |v b|
  have h : ‖v‖ ≤ |v b| := (pi_norm_le_iff_of_nonneg (abs_nonneg _)).2 fun b' => by simpa using hb b'
  exact (pow_le_pow_left₀ (norm_nonneg _) h q).trans
    (Finset.single_le_sum (f := fun b => |v b| ^ q) (fun _ _ => by positivity) (Finset.mem_univ b))

section Row

variable {μ : Measure ℝ} [IsProbabilityMeasure μ] {c : ℝ≥0}

/-- Each coordinate b of the row G-vars is sub-Gaussian with proxy c Σ_j X_jb². -/
lemma hasSubgaussianMGF_rowS (hc : HasSubgaussianMGF id c μ) (X : Fin n → Fin B → ℝ) (b : Fin B) :
    HasSubgaussianMGF (fun w => rowS X w b) (c * ∑ j, ‖X j b‖₊ ^ 2) (rowLaw μ n) := by
  have hcoord : ∀ j : Fin n, HasSubgaussianMGF (fun w : Fin n → ℝ => w j) c (rowLaw μ n) := fun j =>
    HasSubgaussianMGF.of_map (c := c) (X := id) (Y := fun w : Fin n → ℝ => w j)
      (measurable_pi_apply j).aemeasurable
      (by rwa [rowLaw, (measurePreserving_eval (fun _ : Fin n => μ) j).map_eq])
  have hind : iIndepFun (fun (j : Fin n) (w : Fin n → ℝ) => X j b * w j) (rowLaw μ n) :=
    iIndepFun_pi (μ := fun _ : Fin n => μ) (X := fun j x => X j b * x) fun j =>
      (measurable_const.mul measurable_id).aemeasurable
  have := HasSubgaussianMGF.sum_of_iIndepFun hind (s := Finset.univ)
    (fun j _ => (hcoord j).const_mul (X j b))
  have hv : (c * ∑ j, ‖X j b‖₊ ^ 2 : ℝ≥0) = ∑ j, ⟨X j b ^ 2, sq_nonneg _⟩ * c := by
    refine NNReal.eq ?_
    simp only [NNReal.coe_mul, NNReal.coe_sum, NNReal.coe_pow, coe_nnnorm, Real.norm_eq_abs, sq_abs,
      Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => mul_comm _ _
  rw [hv]
  simpa only [rowS, mul_comm] using this

/-- **Moment bound.** For a row of iid sub-Gaussian entries (proxy c) and inputs X_j ∈ ℝ^B,
    E ‖Σ_j w_j X_j‖^q ≤ max(B, 1) · 2 q! e^{1/2} (√c)^q · (√Σ_j ‖X_j‖²)^q, with the sup norm on ℝ^B. -/
theorem integral_norm_rowS_pow_le (hc : HasSubgaussianMGF id c μ) (X : Fin n → Fin B → ℝ) (q : ℕ) :
    ∫ w, ‖rowS X w‖ ^ q ∂rowLaw μ n ≤ (max B 1 : ℕ) * (2 * q.factorial * Real.exp (1 / 2) * Real.sqrt c ^ q)
      * Real.sqrt (∑ j, ‖X j‖ ^ 2) ^ q := by
  rcases Nat.eq_zero_or_pos B with rfl | hB
  · have hS : ∀ w, rowS X w = 0 := fun w => Subsingleton.elim _ _
    have hX : ∀ j, ‖X j‖ = 0 := fun j => by simp [Subsingleton.elim (X j) 0]
    simp only [hS, norm_zero, hX, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, Finset.sum_const_zero,
      Real.sqrt_zero, integral_const, probReal_univ, one_smul]
    rcases Nat.eq_zero_or_pos q with rfl | hq
    · have := Real.one_le_exp (show (0 : ℝ) ≤ 1 / 2 by norm_num)
      simp only [pow_zero, max_eq_right (Nat.zero_le 1), Nat.cast_one, one_mul, mul_one, Nat.factorial_zero,
        Nat.cast_one]
      linarith
    · simp [hq.ne']
  · have : NeZero B := ⟨hB.ne'⟩
    have hb : ∀ b, ∫ w, |rowS X w b| ^ q ∂rowLaw μ n
        ≤ 2 * q.factorial * Real.exp (1 / 2) * (Real.sqrt c * Real.sqrt (∑ j, ‖X j‖ ^ 2)) ^ q := fun b => by
      refine (integral_abs_pow_le (hasSubgaussianMGF_rowS hc X b) q).trans ?_
      gcongr
      rw [← Real.sqrt_mul c.coe_nonneg]
      refine Real.sqrt_le_sqrt ?_
      simp only [NNReal.coe_mul, NNReal.coe_sum, NNReal.coe_pow, coe_nnnorm, Real.norm_eq_abs, sq_abs]
      refine mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun j _ => ?_) c.coe_nonneg
      exact sq_le_sq.2 (by simpa [abs_norm] using norm_le_pi_norm (X j) b)
    have hint : ∀ b, Integrable (fun w => |rowS X w b| ^ q) (rowLaw μ n) := fun b => by
      simpa only [Real.norm_eq_abs] using
        ((hasSubgaussianMGF_rowS hc X b).memLp (q : ℝ≥0)).integrable_norm_pow'
    calc ∫ w, ‖rowS X w‖ ^ q ∂rowLaw μ n ≤ ∫ w, ∑ b, |rowS X w b| ^ q ∂rowLaw μ n :=
          integral_mono_of_nonneg (ae_of_all _ fun w => by positivity) (integrable_finsetSum _ fun b _ => hint b)
            (ae_of_all _ fun w => norm_pow_le_sum _ q)
      _ = ∑ b, ∫ w, |rowS X w b| ^ q ∂rowLaw μ n := integral_finsetSum _ fun b _ => hint b
      _ ≤ ∑ _b : Fin B, 2 * q.factorial * Real.exp (1 / 2) * (Real.sqrt c * Real.sqrt (∑ j, ‖X j‖ ^ 2)) ^ q :=
          Finset.sum_le_sum fun b _ => hb b
      _ = _ := by
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, max_eq_left hB, mul_pow]
        ring

/-- The constant K_q of the moment bound depends only on q, B and the sub-Gaussian proxy of μ, not on n or X. -/
theorem exists_rowS_moment_bound (hμ : SubG μ) (B q : ℕ) :
    ∃ K : ℝ, ∀ (n : ℕ) (X : Fin n → Fin B → ℝ),
      ∫ w, ‖rowS X w‖ ^ q ∂rowLaw μ n ≤ K * Real.sqrt (∑ j, ‖X j‖ ^ 2) ^ q := by
  obtain ⟨c, hc⟩ := hμ
  exact ⟨_, fun n X => integral_norm_rowS_pow_le hc X q⟩

end Row

end TensorEngine.Programs.Univ
