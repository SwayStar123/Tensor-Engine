/- Proofs of the generated claim statements of area DepthMix (`TensorEngine/Generated/DepthMix.lean`, generated
   from `tensor_engine/claims/depthmix.py`): a learned softmax mixture over depth sources (Block Attention
   Residuals). One `<claim>_identity_holds` and `<claim>_scaling_holds` per claim. The mean of pairwise uncorrelated
   sources uses `integral_sq_sum` from `Proofs/Sums.lean`. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Generated.DepthMix
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.Sums

open MeasureTheory ProbabilityTheory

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

/-! ### depthmix_mean -/

theorem depthmix_mean_identity_holds : depthmix_mean_identity := by
  intro Ω _ _ m v hv horth
  have hint : ∀ i j, Integrable (fun ω => v i ω / (m : ℝ) * (v j ω / (m : ℝ))) := by
    intro i j
    have h := ((hv i).integrable_mul (hv j)).div_const ((m : ℝ) ^ 2)
    refine h.congr (Filter.Eventually.of_forall fun ω => ?_)
    simp only [Pi.mul_apply]
    ring
  rw [integral_sq_sum (fun s ω => v s ω / (m : ℝ)) hint]
  have hterm : ∀ i j, ∫ ω, v i ω / (m : ℝ) * (v j ω / (m : ℝ))
      = (if i = j then ∫ ω, (v i ω) ^ 2 else 0) / (m : ℝ) ^ 2 := by
    intro i j
    have h : (fun ω => v i ω / (m : ℝ) * (v j ω / (m : ℝ))) = fun ω => v i ω * v j ω / (m : ℝ) ^ 2 := by
      funext ω
      ring
    rw [h, integral_div]
    split_ifs with hij
    · subst hij
      congr 1
      congr 1
      funext ω
      ring
    · rw [horth i j hij]
  simp only [hterm]
  rw [Finset.sum_div]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← Finset.sum_div, Finset.sum_ite_eq]
  simp

theorem depthmix_mean_scaling_holds : depthmix_mean_scaling := by
  intro N k ξ ρ hN
  have hsq : ∀ a : ℝ, (N ^ a) ^ 2 = N ^ (2 * a) := fun a => by
    rw [← Real.rpow_natCast, ← Real.rpow_mul hN.le]
    norm_num
    ring_nf
  simp only [hsq]
  rw [← Real.rpow_add hN, ← Real.rpow_sub hN, ← Real.rpow_sub hN]
  congr 1 <;> congr 1 <;> ring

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
  intro N l k hN
  rw [← Real.rpow_sub hN]
  congr 1
  ring

/-! ### depthmix_convex_bound -/

theorem depthmix_convex_bound_identity_holds : depthmix_convex_bound_identity := by
  intro n d α x D hα hsum hx hD
  have hcs : ∀ j, (∑ s, α s * x s j) ^ 2 ≤ ∑ s, α s * (x s j) ^ 2 := by
    intro j
    have h := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun s => Real.sqrt (α s))
      (fun s => Real.sqrt (α s) * x s j)
    have e1 : ∀ s, Real.sqrt (α s) * (Real.sqrt (α s) * x s j) = α s * x s j := fun s => by
      rw [← mul_assoc, Real.mul_self_sqrt (hα s)]
    have e2 : ∀ s, Real.sqrt (α s) ^ 2 = α s := fun s => Real.sq_sqrt (hα s)
    have e3 : ∀ s, (Real.sqrt (α s) * x s j) ^ 2 = α s * (x s j) ^ 2 := fun s => by
      rw [mul_pow, e2]
    simp only [e1, e2, e3] at h
    have hnn : 0 ≤ ∑ s, α s * (x s j) ^ 2 :=
      Finset.sum_nonneg fun s _ => mul_nonneg (hα s) (sq_nonneg _)
    calc (∑ s, α s * x s j) ^ 2 ≤ (∑ s, α s) * ∑ s, α s * (x s j) ^ 2 := h
      _ ≤ 1 * ∑ s, α s * (x s j) ^ 2 := mul_le_mul_of_nonneg_right hsum hnn
      _ = ∑ s, α s * (x s j) ^ 2 := one_mul _
  have h1 : ∑ j, (∑ s, α s * x s j) ^ 2 ≤ ∑ s, α s * ∑ j, (x s j) ^ 2 := by
    calc ∑ j, (∑ s, α s * x s j) ^ 2 ≤ ∑ j, ∑ s, α s * (x s j) ^ 2 :=
          Finset.sum_le_sum fun j _ => hcs j
      _ = ∑ s, ∑ j, α s * (x s j) ^ 2 := Finset.sum_comm
      _ = ∑ s, α s * ∑ j, (x s j) ^ 2 := by simp [Finset.mul_sum]
  refine ⟨h1, h1.trans ?_⟩
  calc ∑ s, α s * ∑ j, (x s j) ^ 2 ≤ ∑ s, α s * D :=
        Finset.sum_le_sum fun s _ => mul_le_mul_of_nonneg_left (hx s) (hα s)
    _ = (∑ s, α s) * D := by rw [Finset.sum_mul]
    _ ≤ 1 * D := mul_le_mul_of_nonneg_right hsum hD
    _ = D := one_mul D

theorem depthmix_convex_bound_scaling_holds : depthmix_convex_bound_scaling := by
  intro N ξ hN
  rw [one_mul]

end TensorEngine
