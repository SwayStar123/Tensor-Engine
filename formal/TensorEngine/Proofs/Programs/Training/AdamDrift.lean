/- Bounded Adam drift of the scalar row (`B = d = 1`) for `adam_moving_event`: the bias-corrected step is at most `adamC`
   independently of the gradients, so the pre-activation and readout drift by at most `η Σ adamC`. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Training.Adam
import TensorEngine.Proofs.Programs.Training.AdamT

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.Training

/-- The gradient-free bound on the bias-corrected Adam step size at step `s`, read off the `rsA` moment bound `momK`
    (cruder than `UpdateActions.adamCS`, whose use would need the `rsA` state matched to an `adamDir` history). -/
def adamC (β₁ β₂ : ℝ) (s : ℕ) : ℝ := momK β₁ β₂ s * Real.sqrt (1 - β₂ ^ s) / (1 - β₁ ^ s)

/-- The bias-corrected Adam step is bounded by `adamC` whenever `|m| ≤ momK · N`. -/
theorem rsA_scalar_step_bound {β₁ β₂ ε : ℝ} (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1)
    (hε : 0 ≤ ε) {s : ℕ} {m N : ℝ} (hN : 0 ≤ N) (hm : |m| ≤ momK β₁ β₂ s * N) (hs : 1 ≤ s) :
    |(m / (1 - β₁ ^ s)) / (N / Real.sqrt (1 - β₂ ^ s) + ε)| ≤ adamC β₁ β₂ s := by
  have ha : 0 < 1 - β₁ ^ s := sub_pos.2 (pow_lt_one₀ hβ₁ hβ₁' (by omega))
  have hb : 0 < Real.sqrt (1 - β₂ ^ s) :=
    Real.sqrt_pos.2 (sub_pos.2 (pow_lt_one₀ hβ₂.le hβ₂' (by omega)))
  have hK := momK_nonneg (β₂ := β₂) hβ₁ hβ₁'.le s
  have hD : 0 ≤ N / Real.sqrt (1 - β₂ ^ s) + ε := by positivity
  have hC : 0 ≤ adamC β₁ β₂ s := by unfold adamC; positivity
  rw [abs_div, abs_div, abs_of_pos ha, abs_of_nonneg hD]
  rcases hD.eq_or_lt with h0 | hpos
  · rw [← h0, div_zero]
    exact hC
  · rw [div_div, div_le_iff₀ (mul_pos ha hpos)]
    have hND : N ≤ Real.sqrt (1 - β₂ ^ s) * (N / Real.sqrt (1 - β₂ ^ s) + ε) := by
      rw [mul_add, mul_div_cancel₀ _ hb.ne']
      nlinarith [mul_nonneg hb.le hε]
    unfold adamC
    calc |m| ≤ momK β₁ β₂ s * N := hm
      _ ≤ momK β₁ β₂ s * (Real.sqrt (1 - β₂ ^ s) * (N / Real.sqrt (1 - β₂ ^ s) + ε)) :=
          mul_le_mul_of_nonneg_left hND hK
      _ = _ := by field_simp

/-- The pre-activation and readout of the scalar row drift by at most `η Σ adamC` (times `|x|`). -/
theorem rsA_scalar_drift (φ φ' : ℝ → ℝ) {η ε β₁ β₂ : ℝ} (x : ℝ) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1)
    (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hε : 0 ≤ ε) (hη : 0 ≤ η) (t : ℕ) (θ : ℕ → ℝ) (r : Fin 2 → ℝ) :
    let ξ : ℕ → Fin 1 → ℝ := fun _ _ => x
    let S := fun q => rsA φ φ' η ε β₁ β₂ 1 ξ q θ r
    |hu (S t).u (ξ 0) - hu (S 0).u (ξ 0)| ≤ η * |x| * ∑ q ∈ range t, adamC β₁ β₂ (q + 1) ∧
      |(S t).v - (S 0).v| ≤ η * ∑ q ∈ range t, adamC β₁ β₂ (q + 1) := by
  dsimp only
  have hb := rsA_moment_bound φ φ' (d := 1) (η := η) (ε := ε) hβ₁ hβ₁'.le hβ₂ hβ₂' 1 (fun _ _ => x)
  have hη' : |-η| = η := by rw [abs_neg, abs_of_nonneg hη]
  constructor
  · rw [← Finset.sum_range_sub (fun q => hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ _ => x) q θ r).u (fun _ => x)), Finset.mul_sum]
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun q _ => ?_)
    rw [(rsA_scalar_step φ φ' η ε β₁ β₂ x q θ r).2.2, abs_mul, abs_mul, hη']
    have h1 := rsA_scalar_step_bound hβ₁ hβ₁' hβ₂ hβ₂' hε (s := q + 1) ((hb (q + 1) θ r).1 0).1
      ((hb (q + 1) θ r).1 0).2 (Nat.le_add_left 1 q)
    calc η * |_| * |x| = η * |x| * |_| := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left h1 (mul_nonneg hη (abs_nonneg _))
  · rw [← Finset.sum_range_sub (fun q => (rsA φ φ' η ε β₁ β₂ 1 (fun _ _ => x) q θ r).v), Finset.mul_sum]
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun q _ => ?_)
    rw [(rsA_scalar_readout_step φ φ' η ε β₁ β₂ x q θ r).2.2, abs_mul, hη']
    exact mul_le_mul_of_nonneg_left (rsA_scalar_step_bound hβ₁ hβ₁' hβ₂ hβ₂' hε (s := q + 1) (hb (q + 1) θ r).2.1
      (hb (q + 1) θ r).2.2 (Nat.le_add_left 1 q)) hη

/-- The readout moves by the telescoping sum of its bias-corrected Adam steps. -/
theorem rsA_scalar_readout_telescope (φ φ' : ℝ → ℝ) (η ε β₁ β₂ x : ℝ) (t : ℕ) (θ : ℕ → ℝ)
    (r : Fin 2 → ℝ) :
    let ξ : ℕ → Fin 1 → ℝ := fun _ _ => x
    let S := fun q => rsA φ φ' η ε β₁ β₂ 1 ξ q θ r
    (S t).v - (S 0).v = ∑ q ∈ range t, -η * (((S (q + 1)).mv / (1 - β₁ ^ (q + 1))) /
      ((S (q + 1)).Nv / Real.sqrt (1 - β₂ ^ (q + 1)) + ε)) := by
  dsimp only
  rw [← Finset.sum_range_sub (fun q => (rsA φ φ' η ε β₁ β₂ 1 (fun _ _ => x) q θ r).v)]
  exact Finset.sum_congr rfl fun q _ => (rsA_scalar_readout_step φ φ' η ε β₁ β₂ x q θ r).2.2


end TensorEngine.Programs.Training
