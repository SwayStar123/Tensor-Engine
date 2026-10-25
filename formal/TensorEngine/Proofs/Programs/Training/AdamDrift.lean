/- Bounded Adam drift of the scalar row (`B = d = 1`): the engine's Adam hidden-layer lr assumes hidden features keep
   moving at every step (feature learning). `rsA` is the width limit of the executed μP Adam run `trajA`; here the
   bias-corrected step size is bounded independently of the gradients (`rsA_moment_bound`), so the pre-activation and
   readout drift by at most η Σ C(q+1), and the readout moments and telescope are explicit histories. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Training.Adam
import TensorEngine.Proofs.Programs.Training.AdamT

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.Training

/-- The gradient-free bound on the bias-corrected Adam step size at step `s`. -/
def adamC (β₁ β₂ : ℝ) (s : ℕ) : ℝ := momK β₁ β₂ s * Real.sqrt (1 - β₂ ^ s) / (1 - β₁ ^ s)

/-- The bias-corrected Adam step is bounded by `adamC` whenever `|m| ≤ momK · N`. -/
theorem rsA_scalar_step_bound {β₁ β₂ ε : ℝ} (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1)
    (hε : 0 ≤ ε) {m N : ℝ} (hN : 0 ≤ N) (hm : |m| ≤ momK β₁ β₂ s * N) (hs : 1 ≤ s) :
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

/-- One scalar hidden step: the pre-activation moves by `−η · ratio · x`. -/
private theorem rsA_scalar_hidden_step (φ φ' : ℝ → ℝ) (η ε β₁ β₂ x : ℝ) (t : ℕ) (θ : ℕ → ℝ)
    (r : Fin 2 → ℝ) :
    let ξ : ℕ → Fin 1 → ℝ := fun _ _ => x
    let S := rsA φ φ' η ε β₁ β₂ 1 ξ t θ r
    let S' := rsA φ φ' η ε β₁ β₂ 1 ξ (t + 1) θ r
    hu S'.u (ξ 0) - hu S.u (ξ 0) =
      -η * (((S'.m 0) / (1 - β₁ ^ (t + 1))) /
        (S'.N 0 / Real.sqrt (1 - β₂ ^ (t + 1)) + ε)) * x := by
  dsimp only
  simp only [rsA, hu, Fin.sum_univ_one, Fin.isValue, Nat.cast_one, Real.sqrt_one, mul_one, div_one,
    sum_range_one, add_zero]
  ring

/-- One readout step. -/
private theorem rsA_scalar_readout_step (φ φ' : ℝ → ℝ) (η ε β₁ β₂ x : ℝ) (t : ℕ) (θ : ℕ → ℝ)
    (r : Fin 2 → ℝ) :
    let ξ : ℕ → Fin 1 → ℝ := fun _ _ => x
    let S := rsA φ φ' η ε β₁ β₂ 1 ξ t θ r
    let S' := rsA φ φ' η ε β₁ β₂ 1 ξ (t + 1) θ r
    S'.mv = β₁ * S.mv + (1 - β₁) * (θ t * φ (hu S.u (ξ 0))) ∧
      S'.Nv = Real.sqrt (β₂ * S.Nv ^ 2 + (1 - β₂) * (θ t * φ (hu S.u (ξ 0))) ^ 2) ∧
      S'.v - S.v = -η * ((S'.mv / (1 - β₁ ^ (t + 1))) /
        (S'.Nv / Real.sqrt (1 - β₂ ^ (t + 1)) + ε)) := by
  dsimp only
  simp only [rsA, Nat.cast_one, mul_one, div_one, sum_range_one, Nat.add_zero, true_and]
  ring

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
    rw [rsA_scalar_hidden_step φ φ' η ε β₁ β₂ x q θ r, abs_mul, abs_mul, hη']
    have h1 := rsA_scalar_step_bound hβ₁ hβ₁' hβ₂ hβ₂' hε (s := q + 1) ((hb (q + 1) θ r).1 0).1
      ((hb (q + 1) θ r).1 0).2 (Nat.le_add_left 1 q)
    calc η * |_| * |x| = η * |x| * |_| := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left h1 (mul_nonneg hη (abs_nonneg _))
  · rw [← Finset.sum_range_sub (fun q => (rsA φ φ' η ε β₁ β₂ 1 (fun _ _ => x) q θ r).v), Finset.mul_sum]
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun q _ => ?_)
    rw [(rsA_scalar_readout_step φ φ' η ε β₁ β₂ x q θ r).2.2, abs_mul, hη']
    exact mul_le_mul_of_nonneg_left (rsA_scalar_step_bound hβ₁ hβ₁' hβ₂ hβ₂' hε (s := q + 1) (hb (q + 1) θ r).2.1
      (hb (q + 1) θ r).2.2 (Nat.le_add_left 1 q)) hη

/-- The readout first moment is the EMA of the realised readout gradients. -/
theorem rsA_scalar_readout_first_moment (φ φ' : ℝ → ℝ) (η ε β₁ β₂ x : ℝ) (t : ℕ) (θ : ℕ → ℝ)
    (r : Fin 2 → ℝ) :
    let ξ : ℕ → Fin 1 → ℝ := fun _ _ => x
    (rsA φ φ' η ε β₁ β₂ 1 ξ t θ r).mv =
      ∑ s ∈ range t, (1 - β₁) * β₁ ^ (t - 1 - s) *
        (θ s * φ (hu (rsA φ φ' η ε β₁ β₂ 1 ξ s θ r).u (ξ 0))) := by
  dsimp only
  induction t with
  | zero => simp [rsA]
  | succ t ih =>
      rw [(rsA_scalar_readout_step φ φ' η ε β₁ β₂ x t θ r).1, ih, sum_range_succ]
      simp only [Nat.add_sub_cancel]
      rw [Finset.mul_sum]
      apply congrArg₂ (· + ·)
      · apply Finset.sum_congr rfl
        intro s hs
        have hst : s < t := Finset.mem_range.mp hs
        rw [show t - s = (t - 1 - s) + 1 by omega, pow_succ]
        ring
      · simp

/-- The readout second moment is the square root of the EMA of the squared readout gradients. -/
theorem rsA_scalar_readout_second_moment_sqrt (φ φ' : ℝ → ℝ) (η ε β₁ β₂ x : ℝ) (hβ₂ : 0 < β₂)
    (hβ₂' : β₂ < 1) (t : ℕ) (θ : ℕ → ℝ) (r : Fin 2 → ℝ) :
    let ξ : ℕ → Fin 1 → ℝ := fun _ _ => x
    (rsA φ φ' η ε β₁ β₂ 1 ξ t θ r).Nv =
      Real.sqrt (∑ s ∈ range t, (1 - β₂) * β₂ ^ (t - 1 - s) *
        (θ s * φ (hu (rsA φ φ' η ε β₁ β₂ 1 ξ s θ r).u (ξ 0))) ^ 2) := by
  dsimp only
  induction t with
  | zero => simp [rsA]
  | succ t ih =>
      rw [(rsA_scalar_readout_step φ φ' η ε β₁ β₂ x t θ r).2.1, ih,
        Real.sq_sqrt (sum_nonneg fun s _ => mul_nonneg (mul_nonneg (sub_nonneg.2 hβ₂'.le)
          (pow_nonneg hβ₂.le _)) (sq_nonneg _)), sum_range_succ]
      congr 1
      simp only [Nat.add_sub_cancel]
      rw [Finset.mul_sum]
      apply congrArg₂ (· + ·)
      · apply Finset.sum_congr rfl
        intro s hs
        have hst : s < t := Finset.mem_range.mp hs
        rw [show t - s = (t - 1 - s) + 1 by omega, pow_succ]
        ring
      · simp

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
