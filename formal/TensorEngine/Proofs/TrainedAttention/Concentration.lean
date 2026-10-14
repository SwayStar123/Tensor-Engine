/- A fourth-moment route to per-head concentration.  It applies equally to base projections and trained changes, but
   the fourth-moment hypothesis for a trained change is additional information: arbitrary Adam histories do not imply
   it (the counterexample in `Finding` remains). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Analysis.InnerProductSpace.Basic
import TensorEngine.Proofs.TrainedAttention.Det

open Finset MeasureTheory

namespace TensorEngine.Rules.TrainedAttn

/-- The probability that any head energy exceeds `β * B` is at most the number of heads divided by `β²`.
    No independence between heads is required. -/
theorem head_energy_concentration {Ω α : Type*} [MeasurableSpace Ω] [Fintype α] {μ : Measure Ω}
    (f : α → Ω → ℝ) (B β : ℝ) (hB : 0 < B) (hβ : 0 < β)
    (hfI : ∀ a, Integrable (fun ω => (f a ω) ^ 2) μ)
    (hf2 : ∀ a, ∫ ω, (f a ω) ^ 2 ∂μ ≤ B ^ 2) :
    μ.real {ω | ∃ a, β * B < f a ω} ≤ Fintype.card α / β ^ 2 := by
  have hsub : {ω | ∃ a, β * B < f a ω} ⊆ ⋃ a, {ω | (β * B) ^ 2 ≤ (f a ω) ^ 2} := by
    rintro ω ⟨a, ha⟩
    simp only [Set.mem_iUnion, Set.mem_ofPred_eq]
    refine ⟨a, ?_⟩
    nlinarith [mul_pos hβ hB]
  have hfinite : μ (⋃ a, {ω | (β * B) ^ 2 ≤ (f a ω) ^ 2}) ≠ ⊤ := by
    have hlt := measure_biUnion_lt_top (Set.finite_univ : Set.univ.Finite) fun a _ =>
      (hfI a).measure_ge_lt_top (sq_pos_of_pos (mul_pos hβ hB))
    simpa using hlt.ne
  refine (measureReal_mono hsub hfinite).trans ((measureReal_iUnion_fintype_le _).trans ?_)
  calc
    ∑ a, μ.real {ω | (β * B) ^ 2 ≤ (f a ω) ^ 2}
        ≤ ∑ _a : α, B ^ 2 / (β * B) ^ 2 := by
          apply Finset.sum_le_sum
          intro a _
          have hc : 0 < (β * B) ^ 2 := sq_pos_of_pos (mul_pos hβ hB)
          have hmarkov : μ.real {ω | (β * B) ^ 2 ≤ (f a ω) ^ 2} ≤
              (∫ ω, (f a ω) ^ 2 ∂μ) / (β * B) ^ 2 := by
            have h := mul_meas_ge_le_integral_of_nonneg
              (ae_of_all _ fun ω => sq_nonneg (f a ω)) (hfI a) ((β * B) ^ 2)
            rw [le_div_iff₀ hc, mul_comm]
            exact h
          exact hmarkov.trans (div_le_div_of_nonneg_right (hf2 a) (sq_nonneg _))
    _ = Fintype.card α / β ^ 2 := by
      simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
      field_simp

/-- For `H = k⁴`, the threshold `k³ * B` has exceptional measure at most `1 / k²`. -/
theorem head_energy_concentration_power_law {Ω α : Type*} [MeasurableSpace Ω] [Fintype α] {μ : Measure Ω}
    (f : α → Ω → ℝ) (B : ℝ) (k : ℕ) (hB : 0 < B) (hk : 0 < k)
    (hcard : Fintype.card α = k ^ 4)
    (hfI : ∀ a, Integrable (fun ω => (f a ω) ^ 2) μ)
    (hf2 : ∀ a, ∫ ω, (f a ω) ^ 2 ∂μ ≤ B ^ 2) :
    μ.real {ω | ∃ a, (k : ℝ) ^ 3 * B < f a ω} ≤ 1 / (k : ℝ) ^ 2 := by
  have hkR : (0 : ℝ) < k := by exact_mod_cast hk
  have h := head_energy_concentration f B ((k : ℝ) ^ 3) hB (pow_pos hkR 3) hfI hf2
  rw [hcard, Nat.cast_pow] at h
  calc
    μ.real {ω | ∃ a, (k : ℝ) ^ 3 * B < f a ω} ≤ (k : ℝ) ^ 4 / ((k : ℝ) ^ 3) ^ 2 := h
    _ = 1 / (k : ℝ) ^ 2 := by field_simp

/-- The engine-linked form: `headSq` is exactly the per-head energy used by `HeadSup`.  Thus a fourth-moment bound
    for any executed projection or channel change gives a simultaneous bound over its growing set of heads. -/
theorem headSq_concentration {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} (H D : ℕ)
    (x : Ω → Fin (H * D) → ℝ) (B β : ℝ) (hB : 0 < B) (hβ : 0 < β)
    (hI : ∀ hd, Integrable (fun ω => (headSq (x ω) hd) ^ 2) μ)
    (h2 : ∀ hd, ∫ ω, (headSq (x ω) hd) ^ 2 ∂μ ≤ B ^ 2) :
    μ.real {ω | ∃ hd, β * B < headSq (x ω) hd} ≤ H / β ^ 2 := by
  simpa using head_energy_concentration (μ := μ) (fun hd ω => headSq (x ω) hd) B β hB hβ
    hI h2

end TensorEngine.Rules.TrainedAttn
