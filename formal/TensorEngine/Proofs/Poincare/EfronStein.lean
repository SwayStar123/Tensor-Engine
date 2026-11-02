/- Efron-Stein inequality for product probability measures: `Var F ≤ Σ_i E[Var_i F]`.
   Proved by induction on the number of coordinates from the two-factor inequality
   `Var G ≤ E_y Var_x G + E_x Var_y G`, which follows from Bessel's inequality in `L²`. -/
import Mathlib.MeasureTheory.Function.L2Space
import Mathlib.MeasureTheory.Integral.Prod
import Mathlib.MeasureTheory.Constructions.Pi
import TensorEngine.Proofs.Poincare.Defs

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Poincare

section Moments

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {f g : Ω → ℝ}

lemma gvar_eq [IsProbabilityMeasure μ] (hf : MemLp f 2 μ) :
    gvar μ f = ∫ x, f x ^ 2 ∂μ - (∫ x, f x ∂μ) ^ 2 := by
  have h1 : Integrable f μ := hf.integrable one_le_two
  have h2 : Integrable (fun x => f x ^ 2) μ := hf.integrable_sq
  have h3 : ∀ x, (f x - ∫ y, f y ∂μ) ^ 2
      = f x ^ 2 - 2 * (∫ y, f y ∂μ) * f x + (∫ y, f y ∂μ) ^ 2 := fun x => by ring
  simp only [gvar, h3]
  have i3 : Integrable (fun x => f x ^ 2 - (2 * ∫ y, f y ∂μ) * f x) μ :=
    h2.sub (h1.const_mul _)
  rw [integral_add i3 (integrable_const _), integral_sub h2 (h1.const_mul _), integral_const_mul]
  simp
  ring

lemma sq_integral_le [IsProbabilityMeasure μ] (hf : MemLp f 2 μ) :
    (∫ x, f x ∂μ) ^ 2 ≤ ∫ x, f x ^ 2 ∂μ := by
  have : 0 ≤ gvar μ f := integral_nonneg fun x => sq_nonneg _
  linarith [gvar_eq hf]

lemma integral_add_sq (hf : MemLp f 2 μ) (hg : MemLp g 2 μ) :
    ∫ x, (f x + g x) ^ 2 ∂μ
      = ∫ x, f x ^ 2 ∂μ + 2 * ∫ x, f x * g x ∂μ + ∫ x, g x ^ 2 ∂μ := by
  have hfg : Integrable (fun x => f x * g x) μ := hf.integrable_mul hg
  have h : ∀ x, (f x + g x) ^ 2 = f x ^ 2 + 2 * (f x * g x) + g x ^ 2 := fun x => by ring
  simp only [h]
  have i3 : Integrable (fun x => f x ^ 2 + 2 * (f x * g x)) μ :=
    hf.integrable_sq.add (hfg.const_mul 2)
  rw [integral_add i3 hg.integrable_sq, integral_add hf.integrable_sq (hfg.const_mul 2),
    integral_const_mul]

lemma integral_sub_sq (hf : MemLp f 2 μ) (hg : MemLp g 2 μ) :
    ∫ x, (f x - g x) ^ 2 ∂μ
      = ∫ x, f x ^ 2 ∂μ - 2 * ∫ x, f x * g x ∂μ + ∫ x, g x ^ 2 ∂μ := by
  have := integral_add_sq hf hg.neg
  simpa [sub_eq_add_neg, integral_neg, mul_neg] using this

/-- Bessel's inequality for two `L²` functions `A`, `B` with `⟨U, A⟩ = ‖A‖²`, `⟨U, B⟩ = ‖B‖²`,
`⟨A, B⟩ = 0`. -/
lemma bessel {U A B : Ω → ℝ} (hU : MemLp U 2 μ) (hA : MemLp A 2 μ) (hB : MemLp B 2 μ)
    (hUA : ∫ x, U x * A x ∂μ = ∫ x, A x ^ 2 ∂μ) (hUB : ∫ x, U x * B x ∂μ = ∫ x, B x ^ 2 ∂μ)
    (hAB : ∫ x, A x * B x ∂μ = 0) :
    ∫ x, A x ^ 2 ∂μ + ∫ x, B x ^ 2 ∂μ ≤ ∫ x, U x ^ 2 ∂μ := by
  have h0 : 0 ≤ ∫ x, (U x - (A x + B x)) ^ 2 ∂μ := integral_nonneg fun x => sq_nonneg _
  have hAB' : MemLp (fun x => A x + B x) 2 μ := hA.add hB
  have e1 := integral_sub_sq hU hAB'
  beta_reduce at e1
  rw [e1, integral_add_sq hA hB] at h0
  have h1 : ∫ x, U x * (A x + B x) ∂μ = ∫ x, U x * A x ∂μ + ∫ x, U x * B x ∂μ := by
    simp only [mul_add]
    exact integral_add (hU.integrable_mul hA) (hU.integrable_mul hB)
  rw [h1, hUA, hUB, hAB] at h0
  linarith

end Moments

section Product

variable {α β : Type*} [MeasurableSpace α] [MeasurableSpace β] {μ : Measure α} {ν : Measure β}
  [IsProbabilityMeasure μ] [IsProbabilityMeasure ν] {G : α × β → ℝ}

lemma ae_slice_memLp (hG : MemLp G 2 (μ.prod ν)) : ∀ᵐ x ∂μ, MemLp (fun y => G (x, y)) 2 ν := by
  filter_upwards [hG.integrable_sq.prod_right_ae, hG.aestronglyMeasurable.prodMk_left]
    with x h1 h2
  exact (memLp_two_iff_integrable_sq h2).2 h1

lemma memLp_rowMean (hG : MemLp G 2 (μ.prod ν)) : MemLp (fun x => ∫ y, G (x, y) ∂ν) 2 μ := by
  have hm : AEStronglyMeasurable (fun x => ∫ y, G (x, y) ∂ν) μ :=
    hG.aestronglyMeasurable.integral_prod_right'
  refine (memLp_two_iff_integrable_sq hm).2 ?_
  refine hG.integrable_sq.integral_prod_left.mono' (hm.pow 2) ?_
  filter_upwards [ae_slice_memLp hG] with x hx
  rw [Real.norm_of_nonneg (sq_nonneg _)]
  exact sq_integral_le hx

/-- The mean over `x` of the variance in `y`, and its integrability. -/
lemma integral_slice_var (hG : MemLp G 2 (μ.prod ν)) :
    Integrable (fun x => gvar ν fun y => G (x, y)) μ ∧
      ∫ x, gvar ν (fun y => G (x, y)) ∂μ
        = ∫ p, G p ^ 2 ∂μ.prod ν - ∫ x, (∫ y, G (x, y) ∂ν) ^ 2 ∂μ := by
  have hS : Integrable (fun x => ∫ y, G (x, y) ^ 2 ∂ν) μ := hG.integrable_sq.integral_prod_left
  have hA : Integrable (fun x => (∫ y, G (x, y) ∂ν) ^ 2) μ := (memLp_rowMean hG).integrable_sq
  have hae : (fun x => gvar ν fun y => G (x, y))
      =ᵐ[μ] fun x => ∫ y, G (x, y) ^ 2 ∂ν - (∫ y, G (x, y) ∂ν) ^ 2 := by
    filter_upwards [ae_slice_memLp hG] with x hx
    exact gvar_eq hx
  refine ⟨(hS.sub hA).congr hae.symm, ?_⟩
  rw [integral_congr_ae hae, integral_sub hS hA, ← integral_prod (fun p => G p ^ 2)
    hG.integrable_sq]

end Product

end TensorEngine.Poincare
