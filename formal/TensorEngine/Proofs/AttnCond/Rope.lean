/- RoPE keeps the hypotheses of the conditional score claim exactly (claim `contract_init_forward`).

   RoPE (`Ops.ropeFreq`) rotates the pair (x_i, x_(h+i)) by an angle fixed by its position, frequencies, scale and
   direction (`ropeTurn`), so it is a fixed orthogonal map of the row. Hence

   * `rope_isotropy`: a row whose second-moment matrix is s² I (the query row's hypothesis) has second-moment matrix
     s² I after RoPE (R (s² I) Rᵀ = s² I);
   * `rope_trace`: the sum of the coordinates' second moments (the key row's hypothesis, Σ_c E b_c² = d sb²) is the
     same after RoPE (RoPE preserves the sum of squares pointwise: `rope_rotation`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.OpsReal.Rope

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine

open Ops

/-- E[(α a_e + β a_f)(γ a_g + δ a_k)] from the second moments of the coordinates (all in L²). -/
theorem integral_bilinear_coords {P : Type*} [MeasurableSpace P] (μ : Measure P) {n : ℕ} (a : P → Fin n → ℝ)
    (ha : ∀ c, MemLp (fun p => a p c) 2 μ) (e f g k : Fin n) (α β γ δ : ℝ) :
    ∫ p, (α * a p e + β * a p f) * (γ * a p g + δ * a p k) ∂μ
      = α * γ * ∫ p, a p e * a p g ∂μ + α * δ * ∫ p, a p e * a p k ∂μ
        + β * γ * ∫ p, a p f * a p g ∂μ + β * δ * ∫ p, a p f * a p k ∂μ := by
  have hi : ∀ x y, Integrable (fun p => a p x * a p y) μ := fun x y => (ha x).integrable_mul (ha y)
  have hexp : ∀ p, (α * a p e + β * a p f) * (γ * a p g + δ * a p k)
      = α * γ * (a p e * a p g) + α * δ * (a p e * a p k) + β * γ * (a p f * a p g) + β * δ * (a p f * a p k) := by
    intro p; ring
  simp_rw [hexp]
  have h1 : Integrable (fun p => α * γ * (a p e * a p g)) μ := (hi e g).const_mul _
  have h2 : Integrable (fun p => α * δ * (a p e * a p k)) μ := (hi e k).const_mul _
  have h3 : Integrable (fun p => β * γ * (a p f * a p g)) μ := (hi f g).const_mul _
  have h4 : Integrable (fun p => β * δ * (a p f * a p k)) μ := (hi f k).const_mul _
  have h12 : Integrable (fun p => α * γ * (a p e * a p g) + α * δ * (a p e * a p k)) μ := h1.add h2
  have h123 : Integrable (fun p => α * γ * (a p e * a p g) + α * δ * (a p e * a p k)
      + β * γ * (a p f * a p g)) μ := h12.add h3
  rw [integral_add h123 h4, integral_add h12 h3, integral_add h1 h2,
    integral_const_mul, integral_const_mul, integral_const_mul, integral_const_mul]

/-- Every RoPE output coordinate is a combination α x_e + β x_f of the pair it belongs to. -/
theorem rope_coord_form {h : ℕ} (freq : Fin h → ℝ) (scale : ℝ) (inverse : Bool) (t : ℕ) (c : Fin (h + h)) :
    ∃ (e f : Fin (h + h)) (α β : ℝ), ∀ x : Fin (h + h) → ℝ,
      Ops.ropeFreq freq scale inverse t x c = α * x e + β * x f := by
  refine Fin.addCases (fun i => ?_) (fun i => ?_) c
  · exact ⟨Fin.castAdd h i, Fin.natAdd h i, Real.cos (ropeTurn freq scale inverse t i),
      -Real.sin (ropeTurn freq scale inverse t i), fun x => by rw [ropeFreq_left]; ring⟩
  · exact ⟨Fin.castAdd h i, Fin.natAdd h i, Real.sin (ropeTurn freq scale inverse t i),
      Real.cos (ropeTurn freq scale inverse t i), fun x => by rw [ropeFreq_right]; ring⟩

/-- RoPE's coordinates of a row in L² are in L². -/
theorem rope_memLp {P : Type*} [MeasurableSpace P] (μ : Measure P) {h : ℕ} (freq : Fin h → ℝ) (scale : ℝ)
    (inverse : Bool) (t : ℕ) (a : P → Fin (h + h) → ℝ) (ha : ∀ c, MemLp (fun p => a p c) 2 μ) (c : Fin (h + h)) :
    MemLp (fun p => Ops.ropeFreq freq scale inverse t (a p) c) 2 μ := by
  obtain ⟨e, f, α, β, hc⟩ := rope_coord_form freq scale inverse t c
  simp_rw [hc]
  exact ((ha e).const_mul α).add ((ha f).const_mul β)

/-- **RoPE keeps a row's conditional second-moment matrix s² I.** -/
theorem rope_isotropy {P : Type*} [MeasurableSpace P] (μ : Measure P) {h : ℕ} (freq : Fin h → ℝ) (scale : ℝ)
    (inverse : Bool) (t : ℕ) (a : P → Fin (h + h) → ℝ) (s : ℝ) (ha : ∀ c, MemLp (fun p => a p c) 2 μ)
    (hiso : ∀ c c', ∫ p, a p c * a p c' ∂μ = if c = c' then s ^ 2 else 0) :
    ∀ c c', ∫ p, Ops.ropeFreq freq scale inverse t (a p) c * Ops.ropeFreq freq scale inverse t (a p) c' ∂μ =
      if c = c' then s ^ 2 else 0 := by
  have hcs : ∀ i, Real.cos (ropeTurn freq scale inverse t i) ^ 2 + Real.sin (ropeTurn freq scale inverse t i) ^ 2
      = 1 :=
    fun i => by rw [add_comm]; exact Real.sin_sq_add_cos_sq _
  have hLL : ∀ i j : Fin h, Fin.castAdd h i = Fin.castAdd h j ↔ i = j := fun i j => by
    simp [Fin.ext_iff]
  have hRR : ∀ i j : Fin h, Fin.natAdd h i = Fin.natAdd h j ↔ i = j := fun i j => by
    simp [Fin.ext_iff]
  have hLR : ∀ i j : Fin h, Fin.castAdd h i ≠ Fin.natAdd h j := fun i j hh => by
    have := congrArg Fin.val hh
    simp at this
    have := i.2
    omega
  have hRL : ∀ i j : Fin h, Fin.natAdd h i ≠ Fin.castAdd h j := fun i j hh => (hLR j i) hh.symm
  have step : ∀ (c c' e f g k : Fin (h + h)) (α β γ δ : ℝ),
      (∀ x : Fin (h + h) → ℝ, Ops.ropeFreq freq scale inverse t x c = α * x e + β * x f) →
      (∀ x : Fin (h + h) → ℝ, Ops.ropeFreq freq scale inverse t x c' = γ * x g + δ * x k) →
      ∫ p, Ops.ropeFreq freq scale inverse t (a p) c * Ops.ropeFreq freq scale inverse t (a p) c' ∂μ
        = α * γ * (if e = g then s ^ 2 else 0) + α * δ * (if e = k then s ^ 2 else 0)
          + β * γ * (if f = g then s ^ 2 else 0) + β * δ * (if f = k then s ^ 2 else 0) := by
    intro c c' e f g k α β γ δ h1 h2
    simp_rw [h1, h2]
    rw [integral_bilinear_coords μ a ha e f g k α β γ δ]
    simp only [hiso]
  have eL : ∀ (i : Fin h) (x : Fin (h + h) → ℝ), Ops.ropeFreq freq scale inverse t x (Fin.castAdd h i)
      = Real.cos (ropeTurn freq scale inverse t i) * x (Fin.castAdd h i)
        + (-Real.sin (ropeTurn freq scale inverse t i)) * x (Fin.natAdd h i) := fun i x => by rw [ropeFreq_left]; ring
  have eR : ∀ (i : Fin h) (x : Fin (h + h) → ℝ), Ops.ropeFreq freq scale inverse t x (Fin.natAdd h i)
      = Real.sin (ropeTurn freq scale inverse t i) * x (Fin.castAdd h i)
        + Real.cos (ropeTurn freq scale inverse t i) * x (Fin.natAdd h i) := fun i x => by rw [ropeFreq_right]; ring
  intro c c'
  refine Fin.addCases (fun i => ?_) (fun i => ?_) c <;> refine Fin.addCases (fun j => ?_) (fun j => ?_) c'
  · rw [step _ _ _ _ _ _ _ _ _ _ (eL i) (eL j)]
    by_cases hij : i = j
    · subst hij
      simp only [hLL, hRR, hLR, hRL, if_true, if_false, ite_true, ite_false, mul_zero, add_zero, zero_add]
      linear_combination s ^ 2 * hcs i
    · simp only [hLL, hRR, hLR, hRL, hij, if_true, if_false, ite_true, ite_false, mul_zero, add_zero, zero_add]
  · rw [step _ _ _ _ _ _ _ _ _ _ (eL i) (eR j)]
    by_cases hij : i = j
    · subst hij
      simp only [hLL, hRR, hLR, hRL, if_true, if_false, ite_true, ite_false, mul_zero, add_zero, zero_add]
      ring
    · simp only [hLL, hRR, hLR, hRL, hij, if_true, if_false, ite_true, ite_false, mul_zero, add_zero, zero_add]
  · rw [step _ _ _ _ _ _ _ _ _ _ (eR i) (eL j)]
    by_cases hij : i = j
    · subst hij
      simp only [hLL, hRR, hLR, hRL, if_true, if_false, ite_true, ite_false, mul_zero, add_zero, zero_add]
      ring
    · simp only [hLL, hRR, hLR, hRL, hij, if_true, if_false, ite_true, ite_false, mul_zero, add_zero, zero_add]
  · rw [step _ _ _ _ _ _ _ _ _ _ (eR i) (eR j)]
    by_cases hij : i = j
    · subst hij
      simp only [hLL, hRR, hLR, hRL, if_true, if_false, ite_true, ite_false, mul_zero, add_zero, zero_add]
      linear_combination s ^ 2 * hcs i
    · simp only [hLL, hRR, hLR, hRL, hij, if_true, if_false, ite_true, ite_false, mul_zero, add_zero, zero_add]


/-- **RoPE keeps the sum of a row's coordinates' second moments.** -/
theorem rope_trace {P : Type*} [MeasurableSpace P] (μ : Measure P) {h : ℕ} (freq : Fin h → ℝ) (scale : ℝ)
    (inverse : Bool) (t : ℕ) (a : P → Fin (h + h) → ℝ) (ha : ∀ c, MemLp (fun p => a p c) 2 μ) :
    ∑ c, ∫ p, (Ops.ropeFreq freq scale inverse t (a p) c) ^ 2 ∂μ = ∑ c, ∫ p, (a p c) ^ 2 ∂μ := by
  have hpt : ∀ x : Fin (h + h) → ℝ, ∑ c, (Ops.ropeFreq freq scale inverse t x c) ^ 2 = ∑ c, x c ^ 2 := by
    intro x
    rw [Fin.sum_univ_add, Fin.sum_univ_add, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [ropeFreq_left, ropeFreq_right]
    have hcs := Real.cos_sq_add_sin_sq (ropeTurn freq scale inverse t i)
    linear_combination (x (Fin.castAdd h i) ^ 2 + x (Fin.natAdd h i) ^ 2) * hcs
  rw [← integral_finset_sum _ fun c _ => (rope_memLp μ freq scale inverse t a ha c).integrable_sq,
    ← integral_finset_sum _ fun c _ => (ha c).integrable_sq]
  exact integral_congr_ae (ae_of_all _ fun p => hpt (a p))

end TensorEngine
