import TensorEngine.Generated.Monomial
import TensorEngine.Proofs.Monomial.Holder

open MeasureTheory
open scoped ENNReal

namespace TensorEngine
open Monomial

variable {Ω : Type*} [MeasureSpace Ω] {n : ℕ} {X : Fin n → Ω → ℝ} {k : Fin n → ℝ}

theorem Monomial.scale_pos (k : Fin n → ℝ) (hs : ∀ i, 0 < lpNorm (X i) 2 volume) :
    0 < scale X k := Finset.prod_pos fun i _ => Real.rpow_pos_of_pos (hs i) _

private theorem rescale (k : Fin n → ℝ) (hs : ∀ i, 0 < lpNorm (X i) 2 volume) :
    raw X k = scale X k • mixed X k := by
  funext ω
  simp only [raw, Pi.smul_apply, smul_eq_mul, scale, mixed, factor, unit, ← Finset.prod_mul_distrib]
  refine Finset.prod_congr rfl fun i _ => ?_
  rw [Real.div_rpow (abs_nonneg _) (hs i).le, mul_div_cancel₀ _ (Real.rpow_pos_of_pos (hs i) _).ne']

theorem Monomial.homogeneity (k : Fin n → ℝ) (hs : ∀ i, 0 < lpNorm (X i) 2 volume) :
    lpNorm (raw X k) 2 volume = scale X k * lpNorm (mixed X k) 2 volume := by
  rw [rescale k hs, lpNorm_const_smul, coe_nnnorm, Real.norm_eq_abs, abs_of_pos (scale_pos k hs)]

theorem monomial_upper_identity_holds : monomial_upper_identity := by
  intro Ω _ _ n X k _ hs _ w hw hsum hF
  have h := holder Finset.univ (fun _ : Ω => (1 : ℝ)) (fun i => factor (X i) (k i))
    0 w le_rfl hw (memLp_const _) hF
  have hone : lpNorm (fun _ : Ω => (1 : ℝ)) (order 0) volume = 1 := by
    rw [lpNorm_const (by simp [order]) (IsProbabilityMeasure.ne_zero _)]
    simp
  simp only [zero_add, one_mul, hone] at h
  have hp : (2 : ℝ≥0∞) ≤ order (∑ i, w i) := by
    simpa [order] using ENNReal.div_le_div_left (ENNReal.ofReal_le_ofReal hsum) 2
  have hm : MemLp (mixed X k) 2 volume := h.1.mono_exponent hp
  refine ⟨hm, ?_, ?_⟩
  · rw [rescale k hs]
    exact hm.const_mul _
  rw [homogeneity k hs]
  apply mul_le_mul_of_nonneg_left _ (scale_pos k hs).le
  exact le_trans (ENNReal.toReal_mono h.1.ne (eLpNorm_le_eLpNorm_of_exponent_le hp)) h.2

private theorem unit_power {Y : Ω → ℝ} (hY : MemLp Y 2 volume) (hs : 0 < lpNorm Y 2 volume)
    {t : ℝ} (ht : 0 ≤ t) [IsProbabilityMeasure (volume : Measure Ω)] :
    MemLp (factor Y t) (order t) volume ∧ lpNorm (factor Y t) (order t) volume = 1 := by
  suffices h : eLpNorm (factor Y t) (order t) volume = 1 by
    simp [MemLp, lpNorm, h]
  rcases ht.eq_or_lt with rfl | ht
  · have hz : factor Y 0 = fun _ => 1 := by
      funext ω
      simp [factor]
    rw [hz, eLpNorm_const _ (by simp [order]) (IsProbabilityMeasure.ne_zero _)]
    simp
  let V := (lpNorm Y 2 volume)⁻¹ • Y
  have hV : MemLp V 2 volume := hY.const_mul _
  have hv : eLpNorm V 2 volume = 1 := by
    rw [← ofReal_lpNorm hV]
    unfold V
    rw [lpNorm_const_smul, coe_nnnorm,
      Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hs), inv_mul_cancel₀ hs.ne', ENNReal.ofReal_one]
  have heq : factor Y t = fun ω => ‖V ω‖ ^ t := by
    funext ω
    simp [factor, unit, V, Real.norm_eq_abs, abs_of_pos hs, div_eq_inv_mul]
  rw [heq, eLpNorm_norm_rpow V hV.aestronglyMeasurable ht, order,
    ENNReal.div_mul_cancel (ENNReal.ofReal_pos.mpr ht).ne' ENNReal.ofReal_ne_top, hv, ENNReal.one_rpow]

private theorem unit_nonneg (Y : Ω → ℝ) (ω : Ω) : 0 ≤ unit Y ω :=
  div_nonneg (abs_nonneg _) lpNorm_nonneg

/-- Cancel negative powers only off their null sets. -/
private theorem cancel (hs : ∀ i, 0 < lpNorm (X i) 2 volume)
    (hnz : ∀ᵐ ω, ∀ i, k i < 0 → X i ω ≠ 0) :
    (fun ω => mixed X k ω * ∏ i, factor (X i) (max (-k i) 0) ω) =ᵐ[volume]
      (fun ω => numerator k (fun i => unit (X i) ω)) := by
  filter_upwards [hnz] with ω hω
  rw [mixed, ← Finset.prod_mul_distrib, numerator]
  refine Finset.prod_congr rfl fun i _ => ?_
  unfold factor
  rcases lt_or_ge (k i) 0 with hi | hi
  · have hu : 0 < unit (X i) ω := div_pos (abs_pos.mpr (hω i hi)) (hs i)
    rw [max_eq_left (neg_nonneg.mpr hi.le), max_eq_right hi.le, ← Real.rpow_add hu, add_neg_cancel]
  rw [max_eq_right (neg_nonpos.mpr hi), max_eq_left hi, Real.rpow_zero, mul_one]

/-- Hölder in reverse: A = Z Π U_i^(-k_i)₊, with each extra factor of unit norm. -/
private theorem reverse_holder [IsProbabilityMeasure (volume : Measure Ω)]
    (hX : ∀ i, MemLp (X i) 2 volume) (hs : ∀ i, 0 < lpNorm (X i) 2 volume)
    (hnz : ∀ᵐ ω, ∀ i, k i < 0 → X i ω ≠ 0) (hZ : MemLp (mixed X k) 2 volume) :
    let A := fun ω => numerator k (fun i => unit (X i) ω)
    MemLp A (order (1 + degree k)) volume ∧
      lpNorm A (order (1 + degree k)) volume ≤ lpNorm (mixed X k) 2 volume := by
  let w := fun i => max (-k i) 0
  have hw (i) : 0 ≤ w i := le_max_right _ _
  have hu (i) := unit_power (hX i) (hs i) (hw i)
  have he : order 1 = 2 := by simp [order]
  have h := holder Finset.univ (mixed X k) (fun i => factor (X i) (w i)) 1 w
    zero_le_one hw (he.symm ▸ hZ) (fun i => (hu i).1)
  have hc := cancel hs hnz
  refine ⟨h.1.ae_eq hc, ?_⟩
  rw [← toReal_eLpNorm, ← eLpNorm_congr_ae hc, toReal_eLpNorm]
  exact h.2.trans_eq (by simp only [he, fun i => (hu i).2, Finset.prod_const_one, mul_one])

private theorem moment {A : Ω → ℝ} {d : ℝ} (hd : 0 < d) (hA : MemLp A (order d) volume)
    (ha : ∀ ω, 0 ≤ A ω) :
    Integrable (fun ω => A ω ^ (2 / d)) volume ∧
      lpNorm A (order d) volume = (∫ ω, A ω ^ (2 / d)) ^ (d / 2) := by
  have hp : order d ≠ 0 := by simp [order]
  have ht : order d ≠ ⊤ := ENNReal.div_ne_top (by norm_num) (ENNReal.ofReal_pos.mpr hd).ne'
  have he : (order d).toReal = 2 / d := by simp [order, ENNReal.toReal_ofReal hd.le]
  constructor
  · simpa only [Real.norm_eq_abs, abs_of_nonneg (ha _), he] using hA.integrable_norm_rpow hp ht
  rw [lpNorm_eq_integral_norm_rpow_toReal hp ht hA.aestronglyMeasurable]
  simp only [Real.norm_eq_abs, abs_of_nonneg (ha _), he, inv_div]

private theorem rms_sq {Z : Ω → ℝ} (hZ : MemLp Z 2 volume) :
    lpNorm Z 2 volume ^ 2 = ∫ ω, Z ω ^ 2 := by
  rw [lpNorm_eq_integral_norm_rpow_toReal (by norm_num) (by norm_num) hZ.aestronglyMeasurable]
  simp only [ENNReal.toReal_ofNat, Real.rpow_two, Real.norm_eq_abs, sq_abs]
  rw [← Real.rpow_two, Real.rpow_inv_rpow (integral_nonneg (fun _ => sq_nonneg _)) (by norm_num)]

theorem Monomial.numerator_pos {a : Fin n → ℝ} (ha : ∀ i, 0 < k i → 0 < a i) :
    0 < numerator k a := by
  refine Finset.prod_pos fun i _ => ?_
  rcases lt_or_ge 0 (k i) with hi | hi
  · exact Real.rpow_pos_of_pos (ha i hi) _
  simp [max_eq_right hi]

theorem monomial_lower_identity_holds : monomial_lower_identity := by
  intro Ω _ _ n X k hX hs hnz hZ d A
  have hd : 0 < d := add_pos_of_pos_of_nonneg zero_lt_one
    (Finset.sum_nonneg fun i _ => le_max_right (-k i) 0)
  have hA (ω) : 0 ≤ A ω := Finset.prod_nonneg fun i _ => Real.rpow_nonneg (unit_nonneg _ _) _
  obtain ⟨hm, hle⟩ := reverse_holder hX hs hnz hZ
  obtain ⟨hi, he⟩ := moment hd hm hA
  refine ⟨hi, ?_, ?_⟩
  · have hb := pow_le_pow_left₀ lpNorm_nonneg hle 2
    rw [rms_sq hZ, he, ← Real.rpow_two,
      ← Real.rpow_mul (integral_nonneg (fun ω => Real.rpow_nonneg (hA ω) _)), div_mul_cancel₀ _ two_ne_zero] at hb
    exact hb
  intro a π ha hπ hevent _
  have hc := numerator_pos ha
  have hr : 0 < 2 / d := by positivity
  have hn (ω) : 0 ≤ A ω ^ (2 / d) := Real.rpow_nonneg (hA ω) _
  have hb : numerator k a ^ (2 / d) * π ≤ ∫ ω, A ω ^ (2 / d) := by
    refine le_trans ?_ (mul_meas_ge_le_integral_of_nonneg (Filter.Eventually.of_forall hn) hi
      (numerator k a ^ (2 / d)))
    apply mul_le_mul_of_nonneg_left _ (Real.rpow_nonneg hc.le _)
    refine hevent.trans (measureReal_mono ?_)
    intro ω hω
    apply Real.rpow_le_rpow hc.le _ hr.le
    refine Finset.prod_le_prod₀ ?_ ?_
    · intro i _
      rcases lt_or_ge 0 (k i) with hi | hi
      · exact Real.rpow_nonneg (ha i hi).le _
      simp [max_eq_right hi]
    intro i _
    rcases lt_or_ge 0 (k i) with hi | hi
    · exact Real.rpow_le_rpow (ha i hi).le (hω i hi) (le_max_right _ _)
    simp [max_eq_right hi]
  rw [homogeneity k hs]
  apply mul_le_mul_of_nonneg_left _ (scale_pos k hs).le
  refine le_trans ?_ hle
  rw [he]
  have ht := Real.rpow_le_rpow (mul_nonneg (Real.rpow_nonneg hc.le _) hπ.le) hb (half_pos hd).le
  rw [Real.mul_rpow (Real.rpow_nonneg hc.le _) hπ.le, ← Real.rpow_mul hc.le,
    show 2 / d * (d / 2) = 1 by field_simp, Real.rpow_one, mul_comm] at ht
  exact ht

end TensorEngine
