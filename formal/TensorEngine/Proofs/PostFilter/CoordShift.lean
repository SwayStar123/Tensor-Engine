/- The Gaussian shift along one coordinate: for bounded measurable F under iid N(0, v) entries (a vector or a
   matrix), d/dτ E F(G + τ e_k) at 0 is E[F(G) G_k] / v (`AdamSde.hasDerivAt_shift` with d = e_k, rescaled from
   v = 1). -/
import Mathlib.Probability.ProductMeasure
import TensorEngine.Proofs.AdamSde.Shift

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.PostFilter

open AdamSde

section Vector

variable {ι : Type*} [Fintype ι] [DecidableEq ι] {F : (ι → ℝ) → ℝ}

/-- v = 1. -/
lemma hasDerivAt_coord_one (hF : Measurable F) {B : ℝ} (hB : ∀ x, |F x| ≤ B) (k : ι) :
    HasDerivAt (fun τ : ℝ => ∫ x, F (x + τ • Pi.single k 1) ∂(Measure.pi fun _ : ι => N1))
      (∫ x, F x * x k ∂(Measure.pi fun _ : ι => N1)) 0 := by
  have h := hasDerivAt_shift (Pi.single k (1 : ℝ)) hF (A := |B|) (fun x => (hB x).trans
    (le_trans (le_abs_self B) (le_mul_of_one_le_right (abs_nonneg B)
      (by linarith [Finset.sum_nonneg fun l (_ : l ∈ Finset.univ) => abs_nonneg (x l)])))) 0
  refine h.congr_deriv ?_
  simp [Pi.single_apply]

omit [DecidableEq ι] in
/-- iid N(0, v) = the image of iid N(0, 1) under x ↦ √v x. -/
lemma pi_gaussian_eq_map (v : NNReal) :
    Measure.pi (fun _ : ι => gaussianReal 0 v) =
      (Measure.pi fun _ : ι => N1).map (fun x k => Real.sqrt v * x k) := by
  rw [Measure.pi_map_pi (f := fun _ (y : ℝ) => Real.sqrt v * y)
    (fun _ => (measurable_const_mul _).aemeasurable)]
  congr 1
  funext k
  rw [gaussianReal_map_const_mul]
  congr 2
  · simp
  · exact NNReal.eq (by simp)

lemma hasDerivAt_coord (hF : Measurable F) {B : ℝ} (hB : ∀ x, |F x| ≤ B) {v : NNReal} (hv : v ≠ 0) (k : ι) :
    HasDerivAt (fun τ : ℝ => ∫ x, F (x + τ • Pi.single k 1) ∂(Measure.pi fun _ : ι => gaussianReal 0 v))
      ((∫ x, F x * x k ∂(Measure.pi fun _ : ι => gaussianReal 0 v)) / v) 0 := by
  have hmap := pi_gaussian_eq_map (ι := ι) v
  set s := Real.sqrt v
  have hs : 0 < s := Real.sqrt_pos.2 (NNReal.coe_pos.2 (pos_iff_ne_zero.2 hv))
  have hsm : Measurable fun x : ι → ℝ => fun k => s * x k := by fun_prop
  set G : (ι → ℝ) → ℝ := fun y => F fun k => s * y k
  have hG : Measurable G := hF.comp hsm
  have h1 := hasDerivAt_coord_one (F := G) hG (B := B) (fun x => hB _) k
  have h2 : HasDerivAt (fun τ : ℝ => τ / s) (1 / s) 0 := by simpa using (hasDerivAt_id (0 : ℝ)).div_const s
  have h3 := HasDerivAt.comp (0 : ℝ) (by simpa using h1) h2
  have hshift : ∀ τ : ℝ, ∫ x, F (x + τ • Pi.single k 1) ∂(Measure.pi fun _ : ι => gaussianReal 0 v) =
      ∫ y, G (y + (τ / s) • Pi.single k 1) ∂(Measure.pi fun _ : ι => N1) := fun τ => by
    rw [hmap]
    refine (integral_map hsm.aemeasurable (hF.comp (by fun_prop)).aestronglyMeasurable).trans ?_
    refine integral_congr_ae (ae_of_all _ fun y => ?_)
    simp only [G, Function.comp]
    congr 1
    funext l
    by_cases hl : l = k
    · subst hl
      simp
      field_simp
    · simp [hl]
  have hint : ∫ x, F x * x k ∂(Measure.pi fun _ : ι => gaussianReal 0 v) =
      s * ∫ y, G y * y k ∂(Measure.pi fun _ : ι => N1) := by
    rw [hmap]
    refine (integral_map hsm.aemeasurable (hF.mul (measurable_pi_apply k)).aestronglyMeasurable).trans ?_
    rw [← integral_const_mul]
    refine integral_congr_ae (ae_of_all _ fun y => ?_)
    simp only [G, Pi.mul_apply]
    ring
  rw [funext hshift]
  refine h3.congr_deriv ?_
  rw [hint, show (v : ℝ) = s ^ 2 from (Real.sq_sqrt v.2).symm]
  field_simp

end Vector

section Matrix

variable {m n : ℕ}

private lemma matrix_gaussian_eq_curry (v : NNReal) :
    (Measure.pi fun _ : Fin m => Measure.pi fun _ : Fin n => gaussianReal 0 v) =
      (Measure.pi fun _ : Fin m × Fin n => gaussianReal 0 v).map (MeasurableEquiv.curry (Fin m) (Fin n) ℝ) := by
  rw [← Measure.infinitePi_eq_pi, ← Measure.infinitePi_eq_pi (μ := fun _ : Fin m × Fin n => gaussianReal 0 v),
    Measure.infinitePi_map_curry (μ := fun _ _ => gaussianReal 0 v)]
  simp_rw [Measure.infinitePi_eq_pi]

lemma hasDerivAt_entry {F : (Fin m → Fin n → ℝ) → ℝ} (hF : Measurable F) {B : ℝ} (hB : ∀ g, |F g| ≤ B)
    {v : NNReal} (hv : v ≠ 0) (i : Fin m) (j : Fin n) :
    HasDerivAt
      (fun τ : ℝ => ∫ g, F (g + τ • (Pi.single i (Pi.single j 1) : Fin m → Fin n → ℝ))
        ∂(Measure.pi fun _ : Fin m => Measure.pi fun _ : Fin n => gaussianReal 0 v))
      ((∫ g, F g * g i j ∂(Measure.pi fun _ : Fin m => Measure.pi fun _ : Fin n => gaussianReal 0 v)) / v) 0 := by
  have hc : Measurable (MeasurableEquiv.curry (Fin m) (Fin n) ℝ) := MeasurableEquiv.measurable _
  have h := hasDerivAt_coord (F := fun x => F (MeasurableEquiv.curry (Fin m) (Fin n) ℝ x)) (hF.comp hc)
    (B := B) (fun x => hB _) hv (i, j)
  simp_rw [matrix_gaussian_eq_curry, integral_map_equiv]
  convert h using 3
  · funext x
    congr 1
    funext a b
    by_cases ha : a = i <;> by_cases hb : b = j <;> simp [ha, hb]
  · rfl

end Matrix

end TensorEngine.PostFilter
