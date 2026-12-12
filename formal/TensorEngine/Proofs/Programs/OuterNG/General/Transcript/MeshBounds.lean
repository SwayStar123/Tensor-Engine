import Mathlib.MeasureTheory.Function.ConditionalExpectation.CondexpL2
import Mathlib.MeasureTheory.Function.LpSeminorm.CompareExp

/-! Orthogonality estimates and moment interpolation for mesh increments. -/

open MeasureTheory
open scoped ENNReal RealInnerProductSpace

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

/-- Pythagoras for the sum of the centred increments, applied in the Hilbert space of L² functions. -/
lemma squared_norm_sum_of_orthogonal {ι H : Type*} [Fintype ι] [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    (z : ι → H) (h : Pairwise fun i j => ⟪z i, z j⟫ = 0) :
    ‖∑ i, z i‖^2 = ∑ i, ‖z i‖^2 := by
  classical
  rw [← real_inner_self_eq_norm_sq, sum_inner]
  refine Finset.sum_congr rfl fun i hi => ?_
  rw [inner_sum, Finset.sum_eq_single i (fun j _ hj => h (Ne.symm hj)) (fun hn => (hn hi).elim),
    real_inner_self_eq_norm_sq]

/-- Earlier increments are measurable at the later conditioning stage, so centred increments are orthogonal. -/
lemma centred_increments_orthogonal {Ω H : Type*} {m : MeasurableSpace Ω} {μ : Measure Ω}
    [NormedAddCommGroup H] [InnerProductSpace ℝ H] [CompleteSpace H] {N : ℕ}
    (D : Fin N → Lp H 2 μ) (ℱ : Fin N → MeasurableSpace Ω)
    (hle : ∀ i, ℱ i ≤ m)
    (hmeas : ∀ i j, i < j → AEStronglyMeasurable[ℱ j] (D i) μ)
    (hmean : ∀ j, (condExpL2 H ℝ (hle j) (D j) : Lp H 2 μ) = 0) :
    Pairwise fun i j => ⟪D i, D j⟫ = 0 := by
  have hlt : ∀ i j, i < j → ⟪D i, D j⟫ = 0 := by
    intro i j hij
    have h := inner_condExpL2_eq_inner_fun (𝕜 := ℝ) (hle j) (D j) (D i) (hmeas i j hij)
    rw [hmean j, inner_zero_left] at h
    rw [real_inner_comm]
    exact h.symm
  intro i j hij
  rcases lt_or_gt_of_ne hij with h | h
  · exact hlt i j h
  · rw [real_inner_comm]
    exact hlt j i h

/-- A vanishing L² norm and a bounded L²ᵖ norm control the Lᵖ norm, on varying probability spaces as well. -/
lemma mesh_interpolation {Ω E : Type*} [MeasurableSpace Ω] [NormedAddCommGroup E]
    (μ : Measure Ω) [IsProbabilityMeasure μ] {f : Ω → E} (hf : AEStronglyMeasurable f μ)
    {p : ℝ} (hp : 2 ≤ p) :
    eLpNorm f (ENNReal.ofReal p) μ ^ p ≤ eLpNorm f 2 μ * eLpNorm f (ENNReal.ofReal (2 * p)) μ ^ (p - 1) := by
  have hp₀ : 0 < p := by linarith
  have hp₁ : 0 < p - 1 := by linarith
  have : ENNReal.HolderTriple 2 2 1 := ⟨by simp [ENNReal.inv_two_add_inv_two]⟩
  have hg : AEStronglyMeasurable (fun x => ‖f x‖ ^ (p - 1)) μ :=
    (continuous_id.rpow_const (fun _ => Or.inr hp₁.le)).comp_aestronglyMeasurable hf.norm
  have hh := eLpNorm_le_eLpNorm_mul_eLpNorm_of_norm (p := 2) (q := 2) (r := 1)
    (fun a b : ℝ => a * b) 1 continuous_mul hf.norm hg
    (ae_of_all _ fun x => by simp [norm_mul])
  have heq : (fun x => ‖f x‖ * ‖f x‖ ^ (p - 1)) = fun x => ‖f x‖ ^ p := by
    funext x
    rcases (norm_nonneg (f x)).eq_or_lt with hx | hx
    · simp [← hx, Real.zero_rpow hp₀.ne']
    · calc
        ‖f x‖ * ‖f x‖ ^ (p - 1) = ‖f x‖ ^ (1 : ℝ) * ‖f x‖ ^ (p - 1) :=
          congrArg (fun a : ℝ => a * ‖f x‖ ^ (p - 1)) (Real.rpow_one ‖f x‖).symm
        _ = _ := by rw [← Real.rpow_add hx, show 1 + (p - 1) = p by ring]
  rw [heq, eLpNorm_norm_rpow f hf hp₀, one_mul, ENNReal.coe_one, one_mul, eLpNorm_norm f hf,
    eLpNorm_norm_rpow f hf hp₁] at hh
  refine hh.trans ?_
  gcongr
  rw [← ENNReal.ofReal_ofNat (n := 2), ← ENNReal.ofReal_mul (by norm_num : (0 : ℝ) ≤ 2)]
  exact eLpNorm_le_eLpNorm_of_exponent_le (ENNReal.ofReal_le_ofReal (by linarith))

end TensorEngine.Programs.OuterNG.Transcript
