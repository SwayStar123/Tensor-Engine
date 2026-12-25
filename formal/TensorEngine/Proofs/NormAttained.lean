/- Attained sides of the norm rules (`tensor_engine/claims/norm.py`): the RMS backward bound on a Gaussian gradient
   draw, the fixed-eps unit-L2 norm's change under a step of its input, and the RMS norm's change through its gain's
   own change. Built on the identities of `Proofs/Norm.lean` and `Proofs/Positivity/Norm.lean`. -/
import Mathlib.Probability.Independence.Integration
import TensorEngine.Proofs.GaussMoments
import TensorEngine.Proofs.Positivity.Norm

open MeasureTheory ProbabilityTheory

namespace TensorEngine

open Ops

/-! ### The Gaussian gradient draw -/

/-- ℝⁿ as the sample space of n independent N(0, v) draws. -/
def GaussVec (n : ℕ) (_v : NNReal) : Type := Fin n → ℝ

noncomputable instance (n : ℕ) (v : NNReal) : MeasureSpace (GaussVec n v) :=
  { (inferInstance : MeasurableSpace (Fin n → ℝ)) with volume := Measure.pi fun _ : Fin n => gaussianReal 0 v }

instance (n : ℕ) (v : NNReal) : IsProbabilityMeasure (volume : Measure (GaussVec n v)) :=
  (inferInstance : IsProbabilityMeasure (Measure.pi fun _ : Fin n => gaussianReal 0 v))

lemma gaussVec_coord (n : ℕ) (v : NNReal) (j : Fin n) :
    MeasurePreserving (fun ω : GaussVec n v => (ω j : ℝ)) volume (gaussianReal 0 v) :=
  measurePreserving_eval (fun _ : Fin n => gaussianReal 0 v) j

lemma gaussVec_memLp (n : ℕ) (v : NNReal) (j : Fin n) : MemLp (fun ω : GaussVec n v => (ω j : ℝ)) 2 :=
  (memLp_id_gaussianReal 2).comp_measurePreserving (gaussVec_coord n v j)

lemma gaussVec_mean (n : ℕ) (v : NNReal) (j : Fin n) : ∫ ω : GaussVec n v, (ω j : ℝ) = 0 := by
  have h := gaussVec_coord n v j
  have hmap := integral_map (μ := volume) h.measurable.aemeasurable
    (aestronglyMeasurable_id (μ := Measure.map (fun ω : GaussVec n v => (ω j : ℝ)) volume))
  rw [h.map_eq] at hmap
  simp only [id] at hmap
  rw [← hmap, integral_id_gaussianReal]

lemma gaussVec_sq (n : ℕ) (v : NNReal) (j : Fin n) : ∫ ω : GaussVec n v, (ω j : ℝ) ^ 2 = v := by
  have h := gaussVec_coord n v j
  have hmap := integral_map (μ := volume) h.measurable.aemeasurable (f := fun z : ℝ => z ^ 2)
    (by fun_prop : Measurable fun z : ℝ => z ^ 2).aestronglyMeasurable
  rw [h.map_eq] at hmap
  rw [← hmap, integral_sq_gaussianReal_zero]

lemma gaussVec_orth (n : ℕ) (v : NNReal) (i j : Fin n) (hij : i ≠ j) :
    ∫ ω : GaussVec n v, (ω i : ℝ) * ω j = 0 := by
  have hind : iIndepFun (fun (k : Fin n) (ω : Fin n → ℝ) => (id (ω k) : ℝ))
      (Measure.pi fun _ : Fin n => gaussianReal 0 v) :=
    iIndepFun_pi (X := fun _ : Fin n => (id : ℝ → ℝ)) fun _ => aemeasurable_id
  have h := (hind.indepFun hij).integral_fun_mul_eq_mul_integral
    (measurable_pi_apply i).aestronglyMeasurable (measurable_pi_apply j).aestronglyMeasurable
  have hi : ∫ ω : Fin n → ℝ, ω i ∂(Measure.pi fun _ : Fin n => gaussianReal 0 v) = 0 := gaussVec_mean n v i
  simp only [id] at h
  rw [hi, zero_mul] at h
  exact h

theorem rms_norm_backward_attained_identity_holds : rms_norm_backward_attained_identity := by
  intro n eps v x hn heps hD
  have hsq : Real.sqrt v ^ 2 = (v : ℝ) := Real.sq_sqrt v.coe_nonneg
  have hvar : ∀ j : Fin n, ∫ ω : GaussVec n v, (ω j : ℝ) ^ 2 = Real.sqrt v ^ 2 := fun j => by
    rw [hsq, gaussVec_sq]
  obtain ⟨heq, -⟩ := Positivity.rms_backward_lower_init (Ω := GaussVec n v) n eps (Real.sqrt v) x
    (fun j ω => ω j) hn heps hD (gaussVec_memLp n v) (gaussVec_orth n v) hvar
  have hbound := Positivity.integral_vjp_form (Ω := GaussVec n v) n (meanSquare n x + eps) 0 0 (Real.sqrt v) 0 0
    (fun j ω => ω j) hn (gaussVec_memLp n v) (gaussVec_orth n v) hvar
    (fun ω => meanSquare n (fun j => ω j) / (meanSquare n x + eps)) fun ω => by ring
  rw [hsq] at heq hbound
  simp only [mul_zero, sub_zero] at hbound
  have h1 : ∫ u, meanSquare n (rmsnormVjp eps u x) ∂(Measure.pi fun _ : Fin n => gaussianReal 0 v)
      = (1 - meanSquare n x / (meanSquare n x + eps) * (2 - meanSquare n x / (meanSquare n x + eps)) / n)
        * ((v : ℝ) / (meanSquare n x + eps)) := heq
  have h2 : ∫ u, meanSquare n u / (meanSquare n x + eps) ∂(Measure.pi fun _ : Fin n => gaussianReal 0 v)
      = (v : ℝ) / (meanSquare n x + eps) := hbound
  refine ⟨h1, h2, fun hn2 => ?_⟩
  rw [h1, h2]
  have hq : 0 ≤ (v : ℝ) / (meanSquare n x + eps) := div_nonneg v.coe_nonneg hD.le
  refine mul_le_mul_of_nonneg_right ?_ hq
  have hn' : (2 : ℝ) ≤ n := by exact_mod_cast hn2
  have hr := Positivity.mul_two_sub_le_one (meanSquare n x / (meanSquare n x + eps))
  have h3 : meanSquare n x / (meanSquare n x + eps) * (2 - meanSquare n x / (meanSquare n x + eps)) / n
      ≤ 1 / n := div_le_div_of_nonneg_right hr (by linarith)
  have h4 : 1 / (n : ℝ) ≤ 1 / 2 := one_div_le_one_div_of_le two_pos hn'
  linarith

/-! ### The fixed-eps unit-L2 norm under a step of its input -/

/-- The step bounds in the radii A = sqrt(S + eps), B = sqrt(S' + eps), for Q = Σ (d_i / B - (1/A - 1/B) x_i)². -/
lemma l2_step_core (S D P eps A B Q : ℝ) (heps : 0 ≤ eps) (hA : 0 < A) (hB : 0 < B) (hA2 : A ^ 2 = S + eps)
    (hB2 : B ^ 2 = S + 2 * P + D + eps) (hS : 0 ≤ S) (hD : 0 ≤ D) (hCS : P ^ 2 ≤ D * S)
    (hQ : Q = (1 / B) ^ 2 * D - 2 * (1 / B) * (1 / A - 1 / B) * P + (1 / A - 1 / B) ^ 2 * S)
    (hQ2 : Q ≤ 2 * ((1 / B) ^ 2 * D) + 2 * ((1 / A - 1 / B) ^ 2 * S)) :
    Q ≤ 4 * D / B ^ 2 ∧ (D * S - P ^ 2) / B ^ 2 ≤ S * Q ∧ (P = 0 → D / B ^ 2 ≤ Q) := by
  have hcS : 0 ≤ (1 / A - 1 / B) ^ 2 * S := mul_nonneg (sq_nonneg _) hS
  have haD : (1 / B) ^ 2 * D = D / B ^ 2 := by field_simp
  refine ⟨?_, ?_, fun hP => ?_⟩
  · have hAB : S + P + eps ≤ A * B := by
      by_contra hlt
      rw [not_le] at hlt
      have hpos : 0 < A * B := mul_pos hA hB
      have h1 : (A * B) ^ 2 < (S + P + eps) ^ 2 := by nlinarith
      have h2 : (A * B) ^ 2 = (S + eps) * (S + 2 * P + D + eps) := by rw [mul_pow, hA2, hB2]
      nlinarith [mul_nonneg heps hD]
    have hBA : (B - A) ^ 2 ≤ D := by nlinarith
    have hc : (1 / A - 1 / B) ^ 2 * S = (B - A) ^ 2 / B ^ 2 * (S / A ^ 2) := by field_simp
    have hSA : S / A ^ 2 ≤ 1 := by
      rw [div_le_one (by positivity), hA2]
      linarith
    have hfrac : 0 ≤ (B - A) ^ 2 / B ^ 2 := by positivity
    have hc' : (1 / A - 1 / B) ^ 2 * S ≤ D / B ^ 2 := by
      rw [hc]
      calc (B - A) ^ 2 / B ^ 2 * (S / A ^ 2) ≤ (B - A) ^ 2 / B ^ 2 * 1 := mul_le_mul_of_nonneg_left hSA hfrac
        _ = (B - A) ^ 2 / B ^ 2 := mul_one _
        _ ≤ D / B ^ 2 := div_le_div_of_nonneg_right hBA (by positivity)
    have h4 : 4 * D / B ^ 2 = 2 * (D / B ^ 2) + 2 * (D / B ^ 2) := by ring
    rw [h4]
    linarith
  · have h : S * Q - (D * S - P ^ 2) / B ^ 2 = ((1 / B) * P - (1 / A - 1 / B) * S) ^ 2 := by
      rw [hQ]
      field_simp
      ring
    linarith [sq_nonneg ((1 / B) * P - (1 / A - 1 / B) * S)]
  · rw [hQ, hP, haD]
    linarith

theorem l2_norm_step_identity_holds : l2_norm_step_identity := by
  intro n eps x d heps hR hR'
  have hSx : (∑ j, (x j + d j) ^ 2 : ℝ) = ∑ j, x j ^ 2 + 2 * ∑ j, d j * x j + ∑ j, d j ^ 2 := by
    rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun j _ => by ring
  simp only [sumSq_eq] at hR hR' ⊢
  have hA := Real.sqrt_pos.mpr hR
  have hB := Real.sqrt_pos.mpr hR'
  have hA2 := Real.sq_sqrt hR.le
  have hB2 := Real.sq_sqrt hR'.le
  have hΔ : ∀ i, l2norm eps (fun j => x j + d j) i - l2norm eps x i
      = 1 / Real.sqrt (∑ j, (x j + d j) ^ 2 + eps) * d i
        - (1 / Real.sqrt (∑ j, x j ^ 2 + eps) - 1 / Real.sqrt (∑ j, (x j + d j) ^ 2 + eps)) * x i := by
    intro i
    rw [l2norm_apply, l2norm_apply]
    ring
  simp only [hΔ]
  have hexp : ∑ i, (1 / Real.sqrt (∑ j, (x j + d j) ^ 2 + eps) * d i
        - (1 / Real.sqrt (∑ j, x j ^ 2 + eps) - 1 / Real.sqrt (∑ j, (x j + d j) ^ 2 + eps)) * x i) ^ 2
      = (1 / Real.sqrt (∑ j, (x j + d j) ^ 2 + eps)) ^ 2 * ∑ j, d j ^ 2
        - 2 * (1 / Real.sqrt (∑ j, (x j + d j) ^ 2 + eps))
          * (1 / Real.sqrt (∑ j, x j ^ 2 + eps) - 1 / Real.sqrt (∑ j, (x j + d j) ^ 2 + eps)) * ∑ j, d j * x j
        + (1 / Real.sqrt (∑ j, x j ^ 2 + eps) - 1 / Real.sqrt (∑ j, (x j + d j) ^ 2 + eps)) ^ 2
          * ∑ j, x j ^ 2 := by
    rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun j _ => by ring
  have hle : ∑ i, (1 / Real.sqrt (∑ j, (x j + d j) ^ 2 + eps) * d i
        - (1 / Real.sqrt (∑ j, x j ^ 2 + eps) - 1 / Real.sqrt (∑ j, (x j + d j) ^ 2 + eps)) * x i) ^ 2
      ≤ 2 * ((1 / Real.sqrt (∑ j, (x j + d j) ^ 2 + eps)) ^ 2 * ∑ j, d j ^ 2)
        + 2 * ((1 / Real.sqrt (∑ j, x j ^ 2 + eps) - 1 / Real.sqrt (∑ j, (x j + d j) ^ 2 + eps)) ^ 2
          * ∑ j, x j ^ 2) := by
    rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun j _ => ?_
    nlinarith [sq_nonneg (1 / Real.sqrt (∑ j, (x j + d j) ^ 2 + eps) * d j
      + (1 / Real.sqrt (∑ j, x j ^ 2 + eps) - 1 / Real.sqrt (∑ j, (x j + d j) ^ 2 + eps)) * x j)]
  obtain ⟨up, low, tang⟩ := l2_step_core (∑ j, x j ^ 2) (∑ j, d j ^ 2) (∑ j, d j * x j) eps _ _ _ heps hA hB hA2
    (by rw [hB2, hSx]) (Finset.sum_nonneg fun j _ => sq_nonneg (x j)) (Finset.sum_nonneg fun j _ => sq_nonneg (d j))
    (Finset.sum_mul_sq_le_sq_mul_sq Finset.univ d x) hexp hle
  rw [hB2] at up low tang
  refine ⟨up, low, fun hP => ?_, fun u => ?_⟩
  · have e : ∑ j, (x j + d j) ^ 2 + eps = ∑ j, x j ^ 2 + ∑ j, d j ^ 2 + eps := by
      rw [hSx, hP]
      ring
    rw [← e]
    exact tang hP
  · simp only [l2normVjp_apply]
    have hA3 : Real.sqrt (∑ j, x j ^ 2 + eps) ^ 3
        = Real.sqrt (∑ j, x j ^ 2 + eps) * (∑ j, x j ^ 2 + eps) := by
      nth_rewrite 3 [← hA2]
      ring
    have hsum : ∑ j, (u j / Real.sqrt (∑ j, x j ^ 2 + eps)
          - x j * (∑ j, u j * x j) / Real.sqrt (∑ j, x j ^ 2 + eps) ^ 3) * x j
        = (∑ j, u j * x j) / Real.sqrt (∑ j, x j ^ 2 + eps)
          - (∑ j, x j ^ 2) * (∑ j, u j * x j) / Real.sqrt (∑ j, x j ^ 2 + eps) ^ 3 := by
      rw [Finset.sum_div, Finset.sum_mul, Finset.sum_div, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun j _ => by ring
    rw [hsum, hA3]
    field_simp
    ring

/-! ### The gain's own change -/

theorem rms_norm_gain_change_identity_holds : rms_norm_gain_change_identity := by
  intro n eps lo hi g dg x
  have hlin : ∀ i, rmsnormGain eps (fun j => g j + dg j) x i - rmsnormGain eps g x i = rmsnormGain eps dg x i := by
    intro i
    simp only [rmsnormGain_apply]
    ring
  refine ⟨hlin, fun heps hms => ?_⟩
  have hfun : (fun i => rmsnormGain eps (fun j => g j + dg j) x i - rmsnormGain eps g x i) = rmsnormGain eps dg x :=
    funext hlin
  rw [hfun]
  obtain ⟨-, -, hlo, hhi⟩ := rms_norm_output_nonuniform_identity_holds n eps lo hi dg x heps hms
  refine ⟨hlo, hhi, fun hlow hlo0 hle => ?_⟩
  have hhalf := Positivity.half_le_ratio hms heps hle
  calc lo / 2 = lo * (1 / 2) := by ring
    _ ≤ lo * (meanSquare n x / (meanSquare n x + eps)) := mul_le_mul_of_nonneg_left hhalf hlo0
    _ ≤ _ := hlo hlow

end TensorEngine
