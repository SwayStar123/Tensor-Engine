/- Proofs of the generated claim statements of area DepthMix (`TensorEngine/Generated/DepthMix.lean`, generated
   from `tensor_engine/claims/depthmix.py`): a learned softmax mixture over depth sources (Block Attention
   Residuals). One `<claim>_identity_holds` and `<claim>_scaling_holds` per claim. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Generated.DepthMix
import TensorEngine.Proofs.Tactic.ScalingReading

namespace TensorEngine

/-! ### depthmix_uniform_weights -/

theorem depthmix_uniform_weights_identity_holds : depthmix_uniform_weights_identity := by
  intro n d w u v hn hw
  have hz : ∀ s, (∑ i, w i * u s i) = 0 := fun s => by simp [hw]
  have hZ : ∑ t, Real.exp (∑ i, w i * u t i) = (n : ℝ) := by simp [hz]
  have hα : ∀ s, Real.exp (∑ i, w i * u s i) / ∑ t, Real.exp (∑ i, w i * u t i) = 1 / (n : ℝ) := by
    intro s
    rw [hZ, hz s, Real.exp_zero]
  refine ⟨hα, fun j => ?_⟩
  simp only [hα]
  rw [← Finset.mul_sum]
  ring

theorem depthmix_uniform_weights_scaling_holds : depthmix_uniform_weights_scaling := by
  intro N k hN
  rw [one_div, ← Real.rpow_neg hN.le]
  congr 1
  ring

/-! ### depthmix_spread_weights -/

/-- e^{2M} - 1 ≤ 2 M e^{2M} and 1 - e^{-2M} ≤ e^{2M} - 1. -/
theorem depthmix_exp_bounds (M : ℝ) :
    Real.exp (2 * M) - 1 ≤ 2 * M * Real.exp (2 * M) ∧ 1 - Real.exp (-2 * M) ≤ Real.exp (2 * M) - 1 := by
  have h1 := Real.add_one_le_exp (-2 * M)
  have h2 := Real.add_one_le_exp (2 * M)
  have hprod : Real.exp (-2 * M) * Real.exp (2 * M) = 1 := by
    rw [← Real.exp_add]
    simp
  have hpos := Real.exp_pos (2 * M)
  constructor
  · nlinarith
  · linarith

theorem depthmix_spread_weights_identity_holds : depthmix_spread_weights_identity := by
  intro n a b M hn hM
  have hnpos : (0 : ℝ) < n := by exact_mod_cast hn
  have hne : (Finset.univ : Finset (Fin n)).Nonempty := Finset.univ_nonempty_iff.mpr ⟨⟨0, hn⟩⟩
  have Zpos : ∀ c : Fin n → ℝ, 0 < ∑ t, Real.exp (c t) :=
    fun c => Finset.sum_pos (fun t _ => Real.exp_pos _) hne
  have hexp2 : Real.exp (-2 * M) * Real.exp M = Real.exp (-M) := by
    rw [← Real.exp_add]
    ring_nf
  have hexp3 : Real.exp (2 * M) * Real.exp (-M) = Real.exp M := by
    rw [← Real.exp_add]
    ring_nf
  constructor
  · intro ha s
    have lo : ∀ t, Real.exp (-M) ≤ Real.exp (a t) := fun t => by
      have := abs_le.mp (ha t)
      exact Real.exp_le_exp.mpr (by linarith [this.1])
    have hi : ∀ t, Real.exp (a t) ≤ Real.exp M := fun t => by
      have := abs_le.mp (ha t)
      exact Real.exp_le_exp.mpr (by linarith [this.2])
    have Zlo : (n : ℝ) * Real.exp (-M) ≤ ∑ t, Real.exp (a t) := by
      have h := Finset.sum_le_sum (fun t (_ : t ∈ (Finset.univ : Finset (Fin n))) => lo t)
      simpa [Finset.sum_const, Finset.card_fin] using h
    have Zhi : ∑ t, Real.exp (a t) ≤ (n : ℝ) * Real.exp M := by
      have h := Finset.sum_le_sum (fun t (_ : t ∈ (Finset.univ : Finset (Fin n))) => hi t)
      simpa [Finset.sum_const, Finset.card_fin] using h
    constructor
    · rw [div_le_div_iff₀ hnpos (Zpos a)]
      calc Real.exp (-2 * M) * ∑ t, Real.exp (a t)
          ≤ Real.exp (-2 * M) * ((n : ℝ) * Real.exp M) :=
            mul_le_mul_of_nonneg_left Zhi (Real.exp_pos _).le
        _ = Real.exp (-M) * n := by rw [← hexp2]; ring
        _ ≤ Real.exp (a s) * n := mul_le_mul_of_nonneg_right (lo s) hnpos.le
    · rw [div_le_div_iff₀ (Zpos a) hnpos]
      calc Real.exp (a s) * n ≤ Real.exp M * n := mul_le_mul_of_nonneg_right (hi s) hnpos.le
        _ = Real.exp (2 * M) * ((n : ℝ) * Real.exp (-M)) := by rw [← hexp3]; ring
        _ ≤ Real.exp (2 * M) * ∑ t, Real.exp (a t) :=
            mul_le_mul_of_nonneg_left Zlo (Real.exp_pos _).le
  · intro hb s
    set Z := ∑ t, Real.exp (a t) with hZ
    set Z' := ∑ t, Real.exp (a t + b t) with hZ'
    have hZp : 0 < Z := Zpos a
    have hZ'p : 0 < Z' := Zpos (fun t => a t + b t)
    have blo : ∀ t, Real.exp (-M) ≤ Real.exp (b t) := fun t => by
      have := abs_le.mp (hb t)
      exact Real.exp_le_exp.mpr (by linarith [this.1])
    have bhi : ∀ t, Real.exp (b t) ≤ Real.exp M := fun t => by
      have := abs_le.mp (hb t)
      exact Real.exp_le_exp.mpr (by linarith [this.2])
    have Z'lo : Real.exp (-M) * Z ≤ Z' := by
      rw [hZ, Finset.mul_sum]
      refine Finset.sum_le_sum fun t _ => ?_
      rw [Real.exp_add, mul_comm (Real.exp (a t))]
      exact mul_le_mul_of_nonneg_right (blo t) (Real.exp_pos _).le
    have Z'hi : Z' ≤ Real.exp M * Z := by
      rw [hZ, Finset.mul_sum]
      refine Finset.sum_le_sum fun t _ => ?_
      rw [Real.exp_add, mul_comm (Real.exp (a t))]
      exact mul_le_mul_of_nonneg_right (bhi t) (Real.exp_pos _).le
    set r := Real.exp (b s) * Z / Z' with hr
    have key : Real.exp (a s + b s) / Z' - Real.exp (a s) / Z = Real.exp (a s) / Z * (r - 1) := by
      rw [hr, Real.exp_add]
      field_simp
    have rlo : Real.exp (-2 * M) ≤ r := by
      rw [hr, le_div_iff₀ hZ'p]
      calc Real.exp (-2 * M) * Z' ≤ Real.exp (-2 * M) * (Real.exp M * Z) :=
            mul_le_mul_of_nonneg_left Z'hi (Real.exp_pos _).le
        _ = Real.exp (-M) * Z := by rw [← hexp2]; ring
        _ ≤ Real.exp (b s) * Z := mul_le_mul_of_nonneg_right (blo s) hZp.le
    have rhi : r ≤ Real.exp (2 * M) := by
      rw [hr, div_le_iff₀ hZ'p]
      calc Real.exp (b s) * Z ≤ Real.exp M * Z := mul_le_mul_of_nonneg_right (bhi s) hZp.le
        _ = Real.exp (2 * M) * (Real.exp (-M) * Z) := by rw [← hexp3]; ring
        _ ≤ Real.exp (2 * M) * Z' := mul_le_mul_of_nonneg_left Z'lo (Real.exp_pos _).le
    obtain ⟨e1, e2⟩ := depthmix_exp_bounds M
    rw [key, abs_mul, abs_of_pos (div_pos (Real.exp_pos _) hZp)]
    refine mul_le_mul_of_nonneg_left ?_ (div_pos (Real.exp_pos _) hZp).le
    rw [abs_le]
    constructor <;> linarith

theorem depthmix_spread_weights_scaling_holds : depthmix_spread_weights_scaling := by
  scaling_reading

end TensorEngine
