import TensorEngine.Proofs.Blocks.PLx
import TensorEngine.Proofs.BorelFeedback.VarDim.GaussianFourth
import TensorEngine.Proofs.Programs.UsedOnce

open MeasureTheory ProbabilityTheory
open scoped Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim.PosPoly

open Programs Blocks

variable {ι : Type} [Fintype ι] {d e : ℕ} {f g : (ι → ℝ) → ℝ}

lemma diff (hf : PosPoly d f) : Differentiable ℝ f := by
  induction hf with
  | zero => exact differentiable_const _
  | one => exact differentiable_const _
  | step i _ ih => exact (differentiable_apply i).mul ih
  | scale _ _ ih => exact ih.const_mul _
  | add _ _ h₁ h₂ => exact h₁.add h₂

lemma lp (hf : PosPoly d f) : MemLp f 2 (stdG ι) :=
  (memLp_two_iff_integrable_sq hf.diff.continuous.aestronglyMeasurable).2 hf.sq.integrable

omit [Fintype ι] in
lemma power (hf : PosPoly d f) (p : ℕ) : PosPoly (d*p) (fun x => f x ^ p) := by
  induction p with
  | zero => simpa using (PosPoly.one (ι := ι))
  | succ p ih =>
    simp only [Nat.mul_succ, pow_succ]
    exact ih.mul hf

/-- Differentiate one entry, keeping coefficients nonnegative. -/
def entryD (i : ι) (f : (ι → ℝ) → ℝ) (x : ι → ℝ) := fderiv ℝ f x (Pi.single i 1)

lemma entryD_mul (hf : PosPoly d f) (hg : PosPoly e g) (i : ι) :
    entryD i (fun x => f x * g x) = fun x => entryD i f x * g x + f x * entryD i g x := by
  funext x
  simp only [entryD, fderiv_fun_mul (hf.diff x) (hg.diff x), add_apply,
    smul_apply, smul_eq_mul]
  ring

lemma deriv (hf : PosPoly d f) (i : ι) : PosPoly (d-1) (entryD i f) := by
  have hc (c : ℝ) : entryD i (fun _ => c) = fun _ => 0 := by
    funext x
    simp [entryD]
  have aux : PosPoly (d-1) (entryD i f) ∧ (d = 0 → entryD i f = fun _ => 0) := by
    induction hf with
    | zero => simp [hc, PosPoly.zero]
    | one => simp [hc, PosPoly.zero]
    | @step d f j h ih =>
      have hcoord : PosPoly 1 (fun x : ι → ℝ => x j) := by
        simpa using (PosPoly.step j .one)
      rw [hcoord.entryD_mul h]
      have he : entryD i (fun x : ι → ℝ => x j) = fun _ => if j = i then 1 else 0 := by
        funext x
        simp [entryD, (hasFDerivAt_apply (𝕜 := ℝ) j x).fderiv, Pi.single_apply]
      rw [he]
      refine ⟨.add (.scale (by split <;> norm_num) h) ?_, by simp⟩
      cases d with
      | zero =>
        simp only [ih.2 rfl,mul_zero]
        exact .zero _
      | succ d => exact .step j ih.1
    | @scale d f c hc h ih =>
      have he : entryD i (fun x => c * f x) = fun x => c * entryD i f x := by
        funext x
        simp [entryD, fderiv_fun_mul (differentiableAt_const c) (h.diff x)]
      rw [he]
      exact ⟨.scale hc ih.1, fun hd => by simp [ih.2 hd]⟩
    | @add d f g h k h₁ h₂ =>
      have he : entryD i (fun x => f x + g x) = fun x => entryD i f x + entryD i g x := by
        funext x
        simp only [entryD, fderiv_fun_add (h.diff _) (k.diff _), add_apply]
      rw [he]
      exact ⟨.add h₁.1 h₂.1, fun hd => by simp [h₁.2 hd,h₂.2 hd]⟩
  exact aux.1

lemma stein (hf : PosPoly d f) (i : ι) :
    (∫ x, x i * f x ∂stdG ι) = ∫ x, entryD i f x ∂stdG ι := by
  let m := Fintype.card ι
  let σ : ι ≃ Fin m := Fintype.equivFin _
  let L : (Fin m → ℝ) →L[ℝ] (ι → ℝ) := ContinuousLinearMap.pi fun j => ContinuousLinearMap.proj (σ j)
  have he : L (Pi.single (σ i) 1) = Pi.single i 1 := by
    ext j
    simp [L, Pi.single_apply]
  have hpl : PLx (f ∘ L) := by
    induction hf with
    | zero => exact .const _
    | one => exact .const _
    | step j _ ih => exact (PLx.coord (σ j)).mul ih
    | scale _ _ ih => exact ih.const_mul _
    | add _ _ h₁ h₂ => exact h₁.add h₂
  obtain ⟨_,_,hp⟩ := hpl
  have h := stein_stdPi_pl (σ i) hp (hf.diff.comp L.differentiable)
  have hL : (stdG (Fin m)).map L = stdG ι := stdG_map_comp σ.injective
  rw [← hL, integral_map L.continuous.measurable.aemeasurable
    (PosPoly.step i hf).diff.continuous.aestronglyMeasurable, integral_map L.continuous.measurable.aemeasurable
    (hf.deriv i).diff.continuous.aestronglyMeasurable]
  refine h.trans ?_
  apply integral_congr_ae
  filter_upwards with x
  rw [fderiv_comp _ (hf.diff _) L.differentiableAt, L.fderiv, ContinuousLinearMap.comp_apply, he]
  rfl

/-- Split the Wick partner of the exposed coordinate between the two factors. -/
lemma cov_step (hf : PosPoly d f) (hg : PosPoly e g) (i : ι) :
    cov[fun x => x i * f x, g; stdG ι] =
      cov[entryD i f, g; stdG ι] + ∫ x, f x * entryD i g x ∂stdG ι := by
  rw [covariance_eq_sub (PosPoly.step i hf).lp hg.lp, covariance_eq_sub (hf.deriv i).lp hg.lp]
  simp only [Pi.mul_apply, mul_assoc]
  rw [(hf.mul hg).stein, hf.stein, hf.entryD_mul hg,
    integral_add ((hf.deriv i).mul hg).integrable (hf.mul (hg.deriv i)).integrable]
  ring

end TensorEngine.BorelFeedback.VarDim.PosPoly
