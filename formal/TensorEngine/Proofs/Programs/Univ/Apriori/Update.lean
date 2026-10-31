/- A-priori bounds for the universality programme (task 41), G5: measure lemmas for resampling one entry of a product
   law (`measurePreserving_update`, `integral_update`, `lintegral_update`), the vanishing of `W κ * Y` when `Y` does
   not see entry κ, the push-forward of a product law under shrinking one entry, and the oblivious bound `momC` on
   the squared monomials `∏ W e ^ c e`. -/
import TensorEngine.Proofs.Programs.Univ.Laws

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.Univ

variable {M n : ℕ} (ν : Idx M n → Measure ℝ) (κ : Idx M n) (ρ : Measure ℝ)

instance [∀ e, IsProbabilityMeasure (ν e)] [IsProbabilityMeasure ρ] (e : Idx M n) :
    IsProbabilityMeasure (Function.update ν κ ρ e) := by
  by_cases h : e = κ
  · subst h
    simpa using ‹IsProbabilityMeasure ρ›
  · simpa [h] using (inferInstance : IsProbabilityMeasure (ν e))

instance [∀ e, IsProbabilityMeasure (ν e)] : IsProbabilityMeasure (prodLaw ν) := by
  unfold prodLaw
  infer_instance

/-- Redrawing entry κ from ρ, independently of the other entries, is the product law with ν κ replaced by ρ. -/
theorem measurePreserving_update [∀ e, IsProbabilityMeasure (ν e)] [IsProbabilityMeasure ρ] :
    MeasurePreserving (fun p : (Idx M n → ℝ) × ℝ => Function.update p.1 κ p.2)
      ((prodLaw ν).prod ρ) (prodLaw (Function.update ν κ ρ)) := by
  classical
  have hmeas : Measurable (fun p : (Idx M n → ℝ) × ℝ => Function.update p.1 κ p.2) :=
    measurable_update'
  refine ⟨hmeas, (Measure.pi_eq fun s hs => ?_).symm⟩
  rw [Measure.map_apply hmeas (MeasurableSet.univ_pi hs)]
  have hpre : (fun p : (Idx M n → ℝ) × ℝ => Function.update p.1 κ p.2) ⁻¹' Set.univ.pi s
      = Set.univ.pi (Function.update s κ Set.univ) ×ˢ s κ := by
    ext ⟨w, x⟩
    simp only [Set.mem_preimage, Set.mem_pi, Set.mem_univ, true_implies, Set.mem_prod]
    constructor
    · intro h
      refine ⟨fun i => ?_, by simpa using h κ⟩
      by_cases hij : i = κ
      · subst hij
        simp
      · simpa [hij] using h i
    · rintro ⟨h1, h2⟩ i
      by_cases hij : i = κ
      · subst hij
        simpa using h2
      · simpa [hij] using h1 i
  rw [hpre, Measure.prod_prod, prodLaw, Measure.pi_pi]
  rw [← Finset.mul_prod_erase Finset.univ (fun i => ν i (Function.update s κ Set.univ i))
      (Finset.mem_univ κ),
    ← Finset.mul_prod_erase Finset.univ (fun i => (Function.update ν κ ρ) i (s i)) (Finset.mem_univ κ)]
  simp only [Function.update_self, measure_univ, one_mul]
  rw [mul_comm]
  congr 1
  refine Finset.prod_congr rfl fun i hi => ?_
  simp [Finset.ne_of_mem_erase hi]

variable {ν κ ρ}

/-- Fubini over the other entries and a fresh draw of entry κ. -/
theorem integral_update [∀ e, IsProbabilityMeasure (ν e)] [IsProbabilityMeasure ρ] {F : (Idx M n → ℝ) → ℝ}
    (hF : Integrable F (prodLaw (Function.update ν κ ρ))) :
    ∫ W, F W ∂prodLaw (Function.update ν κ ρ) = ∫ W, ∫ x, F (Function.update W κ x) ∂ρ ∂prodLaw ν := by
  have hmp := measurePreserving_update ν κ ρ
  have hI : Integrable (fun p : (Idx M n → ℝ) × ℝ => F (Function.update p.1 κ p.2))
      ((prodLaw ν).prod ρ) :=
    hmp.integrable_comp_of_integrable hF
  rw [← hmp.map_eq, integral_map hmp.measurable.aemeasurable (hmp.map_eq ▸ hF.aestronglyMeasurable),
    integral_prod _ hI]

/-- The `ℝ≥0∞` version of `integral_update`. -/
theorem lintegral_update [∀ e, IsProbabilityMeasure (ν e)] [IsProbabilityMeasure ρ]
    {F : (Idx M n → ℝ) → ENNReal} (hF : Measurable F) :
    ∫⁻ W, F W ∂prodLaw (Function.update ν κ ρ) = ∫⁻ W, ∫⁻ x, F (Function.update W κ x) ∂ρ ∂prodLaw ν := by
  have hmp := measurePreserving_update ν κ ρ
  rw [← hmp.map_eq, lintegral_map hF hmp.measurable,
    lintegral_prod (fun p : (Idx M n → ℝ) × ℝ => F (Function.update p.1 κ p.2))
      (hF.comp hmp.measurable).aemeasurable]

/-- Independence: a mean-zero entry times a function of the other entries has mean zero. -/
theorem integral_coord_mul_eq_zero [∀ e, IsProbabilityMeasure (ν e)] (hmean : ∫ x, x ∂ν κ = 0)
    {Y : (Idx M n → ℝ) → ℝ} (hY : ∀ W x, Y (Function.update W κ x) = Y W)
    (hint : Integrable (fun W => W κ * Y W) (prodLaw ν)) : ∫ W, W κ * Y W ∂prodLaw ν = 0 := by
  have hν : Function.update ν κ (ν κ) = ν := Function.update_eq_self κ ν
  have hint' : Integrable (fun W => W κ * Y W) (prodLaw (Function.update ν κ (ν κ))) := by
    rw [hν]
    exact hint
  have := integral_update (ν := ν) (κ := κ) (ρ := ν κ) hint'
  rw [hν] at this
  rw [this]
  simp [hY, integral_mul_const, hmean]

/-- Shrinking entry γ by θ just shrinks its law. -/
theorem map_scaleAt [∀ e, IsProbabilityMeasure (ν e)] (γ : Idx M n) (θ : ℝ) :
    (prodLaw ν).map (fun W : Idx M n → ℝ => Function.update W γ (θ * W γ)) =
      prodLaw (Function.update ν γ ((ν γ).map (θ * ·))) := by
  classical
  have hf : (fun W : Idx M n → ℝ => Function.update W γ (θ * W γ)) =
      fun W e => (if e = γ then (θ * ·) else id) (W e) := by
    funext W e
    by_cases h : e = γ
    · subst h
      simp
    · simp [h]
  have hmeas : ∀ e, AEMeasurable (if e = γ then (θ * ·) else id) (ν e) := fun e => by
    by_cases h : e = γ <;> simp only [h, ite_true, ite_false] <;> fun_prop
  have hprob : ∀ e, IsProbabilityMeasure ((ν e).map (if e = γ then (θ * ·) else id)) := fun e =>
    (Measure.isProbabilityMeasure_map_iff (hmeas e)).2 inferInstance
  rw [hf, prodLaw, prodLaw, Measure.pi_map_pi hmeas]
  congr 1
  funext e
  by_cases h : e = γ
  · subst h
    simp
  · simp [h]

/-- Shrinking one entry by θ ∈ [0, 1] stays in the entry class. -/
theorem inClass_update_map {m : ℕ → ℝ} {γ : Idx M n} {θ : ℝ} (hν : ∀ e, InClass m (ν e))
    (hθ : θ ∈ Set.Icc (0 : ℝ) 1) : ∀ e, InClass m (Function.update ν γ ((ν γ).map (θ * ·)) e) := by
  intro e
  by_cases h : e = γ
  · subst h
    simpa using (hν e).map_mul hθ
  · simpa [h] using hν e

/-- The oblivious moment bound for squared monomials of total degree ≤ 2D. -/
def momC (m : ℕ → ℝ) (D : ℕ) : ℝ := (1 + ∑ j ∈ Finset.range (4 * D + 1), |m j|) ^ (2 * D)

/-- Squared monomials of total degree ≤ 2D are integrable with moment ≤ `momC m D`, uniformly in the class. -/
theorem integral_prod_pow_sq_le {m : ℕ → ℝ} {D : ℕ} (hν : ∀ e, InClass m (ν e)) (c : Idx M n → ℕ)
    (hc : ∑ e, c e ≤ 2 * D) :
    Integrable (fun W => (∏ e, W e ^ c e) ^ 2) (prodLaw ν) ∧
      ∫ W, (∏ e, W e ^ c e) ^ 2 ∂prodLaw ν ≤ momC m D := by
  have := fun e => (hν e).prob
  have hsq : ∀ W : Idx M n → ℝ, (∏ e, W e ^ c e) ^ 2 = ∏ e, |W e| ^ (2 * c e) := fun W => by
    rw [← Finset.prod_pow]
    refine Finset.prod_congr rfl fun e _ => ?_
    rw [← pow_mul, mul_comm, pow_mul, pow_mul, sq_abs]
  simp_rw [hsq]
  refine ⟨Integrable.fintype_prod (f := fun e x => |x| ^ (2 * c e)) fun e => (hν e).mom _ |>.1, ?_⟩
  rw [prodLaw, integral_fintype_prod_eq_prod (f := fun e x => |x| ^ (2 * c e))]
  set Mx : ℝ := 1 + ∑ j ∈ Finset.range (4 * D + 1), |m j| with hMx
  have hMx1 : 1 ≤ Mx := by
    have : 0 ≤ ∑ j ∈ Finset.range (4 * D + 1), |m j| := Finset.sum_nonneg fun _ _ => abs_nonneg _
    linarith
  have hfac : ∀ e, ∫ x, |x| ^ (2 * c e) ∂ν e ≤ Mx ^ c e := fun e => by
    rcases Nat.eq_zero_or_pos (c e) with h0 | hpos
    · simp [h0]
    · have hle : c e ≤ 2 * D := (Finset.single_le_sum (fun _ _ => Nat.zero_le _) (Finset.mem_univ e)).trans hc
      calc ∫ x, |x| ^ (2 * c e) ∂ν e ≤ m (2 * c e) := ((hν e).mom _).2
        _ ≤ |m (2 * c e)| := le_abs_self _
        _ ≤ ∑ j ∈ Finset.range (4 * D + 1), |m j| :=
          Finset.single_le_sum (f := fun j => |m j|) (fun _ _ => abs_nonneg _)
            (Finset.mem_range.2 (by omega))
        _ ≤ Mx := by linarith
        _ ≤ Mx ^ c e := le_self_pow₀ hMx1 hpos.ne'
  calc ∏ e, ∫ x, |x| ^ (2 * c e) ∂ν e ≤ ∏ e, Mx ^ c e :=
        Finset.prod_le_prod₀ (fun e _ => integral_nonneg fun x => pow_nonneg (abs_nonneg _) _) (fun e _ => hfac e)
    _ = Mx ^ ∑ e, c e := Finset.prod_pow_eq_pow_sum _ _ _
    _ ≤ momC m D := pow_le_pow_right₀ hMx1 hc

end TensorEngine.Programs.Univ
