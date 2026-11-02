/- The Gaussian Poincare inequality for Euclidean-Lipschitz functions, `Var F ≤ K²`: Gaussian moments of
   Lipschitz functions are finite, and the `C¹` inequality passes to the limit along mollifications. -/
import Mathlib.MeasureTheory.Function.LpSeminorm.CompareExp
import TensorEngine.Proofs.Poincare.Mollify
import TensorEngine.Proofs.Poincare.Smooth

open MeasureTheory ProbabilityTheory
open scoped ContDiff ENNReal

noncomputable section

namespace TensorEngine.Poincare

variable {n : ℕ} {F : (Fin n → ℝ) → ℝ} {K : ℝ}

private lemma memLp_coord (p : ℝ≥0∞) (hp : p ≠ ⊤) (i : Fin n) :
    MemLp (fun x : Fin n → ℝ => x i) p (gaussPi n) :=
  (memLp_id_gaussianReal' (μ := 0) (v := 1) p hp).comp_measurePreserving
    (measurePreserving_eval (fun _ => gaussianReal 0 1) i)

/-- A Euclidean-Lipschitz function has all finite Gaussian moments. -/
theorem EuclLip.memLp (hF : EuclLip K F) (p : ℝ≥0∞) (hp : p ≠ ⊤) : MemLp F p (gaussPi n) := by
  have hs : MemLp (fun x : Fin n → ℝ => ∑ i, ‖x i‖) p (gaussPi n) :=
    memLp_finsetSum (f := fun i (x : Fin n → ℝ) => ‖x i‖) Finset.univ fun i _ =>
      (memLp_coord p hp i).norm
  have hb : MemLp (fun x : Fin n → ℝ => |F 0| + |K| * ∑ i, ‖x i‖) p (gaussPi n) :=
    (memLp_const (μ := gaussPi n) |F 0|).add (hs.const_mul |K|)
  refine hb.mono' hF.continuous.aestronglyMeasurable (Filter.Eventually.of_forall fun x => ?_)
  have h1 := hF x 0
  have h2 : Real.sqrt (∑ i, (x i - (0 : Fin n → ℝ) i) ^ 2) ≤ ∑ i, ‖x i‖ := by
    rw [Real.sqrt_le_left (Finset.sum_nonneg fun i _ => norm_nonneg _)]
    simpa [Real.norm_eq_abs] using Finset.sum_sq_le_sq_sum_of_nonneg (s := Finset.univ)
      (f := fun i => ‖x i‖) fun i _ => norm_nonneg _
  have h3 : |K| * Real.sqrt (∑ i, (x i - (0 : Fin n → ℝ) i) ^ 2) ≤ |K| * ∑ i, ‖x i‖ :=
    mul_le_mul_of_nonneg_left h2 (abs_nonneg K)
  rw [Real.norm_eq_abs]
  calc |F x| = |F x - F 0 + F 0| := by ring_nf
    _ ≤ |F x - F 0| + |F 0| := abs_add_le _ _
    _ ≤ |K| * Real.sqrt (∑ i, (x i - (0 : Fin n → ℝ) i) ^ 2) + |F 0| := by
        gcongr
        exact h1.trans (mul_le_mul_of_nonneg_right (le_abs_self K) (Real.sqrt_nonneg _))
    _ ≤ _ := by linarith

/-- Absolute central moments of a Euclidean-Lipschitz function are integrable. -/
theorem EuclLip.integrable_abs_pow (hF : EuclLip K F) (c : ℝ) (k : ℕ) :
    Integrable (fun x => |F x - c| ^ k) (gaussPi n) := by
  rcases Nat.eq_zero_or_pos k with rfl | hk
  · simp
  have := ((hF.memLp k (ENNReal.natCast_ne_top k)).sub (memLp_const c)).integrable_norm_pow
    (Nat.cast_ne_zero.2 hk.ne')
  simpa using this

private lemma gvar_le_shift {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    {f : Ω → ℝ} (hf : MemLp f 2 μ) (m : ℝ) : gvar μ f ≤ ∫ x, (f x - m) ^ 2 ∂μ := by
  rw [integral_sub_sq hf (memLp_const m), gvar_eq hf, integral_mul_const]
  simp only [integral_const, probReal_univ, one_smul]
  nlinarith [sq_nonneg (∫ x, f x ∂μ - m)]

/-- Convexity of `t ↦ t^(m+1)`: `(x + d)^(m+1) ≤ (1+η)^m x^(m+1) + (1+1/η)^m d^(m+1)`. -/
lemma pow_add_le {x d η : ℝ} (hx : 0 ≤ x) (hd : 0 ≤ d) (hη : 0 < η) (m : ℕ) :
    (x + d) ^ (m + 1) ≤ (1 + η) ^ m * x ^ (m + 1) + (1 + 1 / η) ^ m * d ^ (m + 1) := by
  have hθ : 0 < 1 / (1 + η) := by positivity
  have hφ : 0 < η / (1 + η) := by positivity
  have hsum : 1 / (1 + η) + η / (1 + η) = 1 := by field_simp
  have h := (convexOn_pow (m + 1)).2 (x := x / (1 / (1 + η))) (y := d / (η / (1 + η)))
    (Set.mem_Ici.2 (by positivity)) (Set.mem_Ici.2 (by positivity)) hθ.le hφ.le hsum
  simp only [smul_eq_mul] at h
  have e1 : 1 / (1 + η) * (x / (1 / (1 + η))) + η / (1 + η) * (d / (η / (1 + η))) = x + d := by
    field_simp
  have e2 : 1 / (1 + η) * (x / (1 / (1 + η))) ^ (m + 1) = (1 + η) ^ m * x ^ (m + 1) := by
    have : x / (1 / (1 + η)) = (1 + η) * x := by field_simp
    rw [this, mul_pow, pow_succ]
    field_simp
  have e3 : η / (1 + η) * (d / (η / (1 + η))) ^ (m + 1) = (1 + 1 / η) ^ m * d ^ (m + 1) := by
    have ha : d / (η / (1 + η)) = (1 + η) / η * d := by field_simp
    have hb : 1 + 1 / η = (1 + η) / η := by
      field_simp
      ring
    rw [ha, hb, mul_pow, pow_succ]
    field_simp
  rwa [e1, e2, e3] at h

private lemma young {b d η : ℝ} (hη : 0 < η) :
    (b + d) ^ 2 ≤ (1 + η) * b ^ 2 + (1 + 1 / η) * d ^ 2 := by
  have h := pow_add_le (abs_nonneg b) (abs_nonneg d) hη 1
  have h2 : (b + d) ^ 2 ≤ (|b| + |d|) ^ 2 := by
    rw [← sq_abs (b + d)]
    exact pow_le_pow_left₀ (abs_nonneg _) (abs_add_le _ _) 2
  simpa [sq_abs] using h2.trans h

/-- The Poincare inequality for a smooth Euclidean-Lipschitz function. -/
private lemma gvar_le_smooth {G : (Fin n → ℝ) → ℝ} (hG : ContDiff ℝ ∞ G) (hL : EuclLip K G) :
    gvar (gaussPi n) G ≤ K ^ 2 := by
  have hG1 : ContDiff ℝ 1 G := hG.of_le (by exact_mod_cast le_top)
  have hbd : ∀ x, ∑ i, coordPartial G i x ^ 2 ≤ K ^ 2 := fun x =>
    euclLip_gradient_bound hL ((hG1.differentiable one_ne_zero) x)
  have hd : ∀ i, MemLp (coordPartial G i) 2 (gaussPi n) := fun i =>
    MemLp.of_bound (continuous_coordPartial hG1 i).aestronglyMeasurable |K|
      (Filter.Eventually.of_forall fun x => by
        rw [Real.norm_eq_abs]
        refine abs_le_of_sq_le_sq ?_ (abs_nonneg K)
        rw [sq_abs]
        exact coordPartial_sq_le hL ((hG1.differentiable one_ne_zero) x) i)
  refine (poincare_smooth hG1 (hL.memLp 2 (by simp)) hd).trans ?_
  rw [← integral_finsetSum _ fun i _ => (hd i).integrable_sq]
  calc _ ≤ ∫ _, K ^ 2 ∂gaussPi n :=
        integral_mono (integrable_finsetSum _ fun i _ => (hd i).integrable_sq) (integrable_const _) hbd
    _ = K ^ 2 := by simp

/-- **Gaussian Poincare inequality** for Euclidean-Lipschitz functions, with the sharp constant `K²`. -/
theorem gaussian_poincare_lipschitz (hF : EuclLip K F) : gvar (gaussPi n) F ≤ K ^ 2 := by
  have hF2 := hF.memLp 2 (by simp)
  refine le_of_forall_pos_le_add fun δ hδ => ?_
  have hK : 0 < K ^ 2 + 2 := by positivity
  set η := min 1 (δ / (K ^ 2 + 2)) with hη
  have hηpos : 0 < η := lt_min one_pos (div_pos hδ hK)
  have hη1 : η ≤ 1 := min_le_left _ _
  have hηδ : η * (K ^ 2 + 2) ≤ δ := (le_div_iff₀ hK).1 (min_le_right _ _)
  obtain ⟨G, hG, hL, hGF⟩ := exists_smooth_euclLip hF hηpos
  have hG2 : MemLp G 2 (gaussPi n) := hL.memLp 2 (by simp)
  set m := ∫ x, G x ∂gaussPi n
  have hint : Integrable (fun x => (1 + η) * (G x - m) ^ 2 + (1 + 1 / η) * η ^ 2) (gaussPi n) :=
    (((hG2.sub (memLp_const m)).integrable_sq).const_mul _).add (integrable_const _)
  calc gvar (gaussPi n) F ≤ ∫ x, (F x - m) ^ 2 ∂gaussPi n := gvar_le_shift hF2 m
    _ ≤ ∫ x, ((1 + η) * (G x - m) ^ 2 + (1 + 1 / η) * η ^ 2) ∂gaussPi n := by
        refine integral_mono ((hF2.sub (memLp_const m)).integrable_sq) hint fun x => ?_
        have hd := abs_le.1 ((abs_sub_comm _ _).trans_le (hGF x))
        have hd2 : (F x - G x) ^ 2 ≤ η ^ 2 := by nlinarith [hd.1, hd.2]
        calc (F x - m) ^ 2 = ((G x - m) + (F x - G x)) ^ 2 := by ring
          _ ≤ (1 + η) * (G x - m) ^ 2 + (1 + 1 / η) * (F x - G x) ^ 2 := young hηpos
          _ ≤ _ := by gcongr
    _ = (1 + η) * gvar (gaussPi n) G + (1 + 1 / η) * η ^ 2 := by
        rw [integral_add (f := fun x => (1 + η) * (G x - m) ^ 2)
          (((hG2.sub (memLp_const m)).integrable_sq).const_mul _) (integrable_const _),
          integral_const_mul]
        simp [gvar, m]
    _ ≤ (1 + η) * K ^ 2 + (1 + 1 / η) * η ^ 2 := by
        gcongr
        exact gvar_le_smooth hG hL
    _ ≤ K ^ 2 + δ := by
        have : (1 + 1 / η) * η ^ 2 = η ^ 2 + η := by
          field_simp
        nlinarith [mul_nonneg hηpos.le (sq_nonneg K)]

end TensorEngine.Poincare
