/- A fourth-moment route to per-head concentration.  It applies equally to base projections and trained changes, but
   the fourth-moment hypothesis for a trained change is additional information: arbitrary Adam histories do not imply
   it (the counterexample in `Finding` remains). -/
import TensorEngine.Proofs.TrainedAttention.GaussRes

open Finset MeasureTheory

namespace TensorEngine.Rules.TrainedAttn

/-- The probability that any head energy exceeds `β * B` is at most the number of heads divided by `β²`.
    No independence between heads is required. -/
theorem head_energy_concentration {Ω α : Type*} [MeasurableSpace Ω] [Fintype α] {μ : Measure Ω}
    (f : α → Ω → ℝ) (B β : ℝ) (hB : 0 < B) (hβ : 0 < β)
    (hf0 : ∀ a ω, 0 ≤ f a ω) (hfI : ∀ a, Integrable (fun ω => (f a ω) ^ 2) μ)
    (hf2 : ∀ a, ∫ ω, (f a ω) ^ 2 ∂μ ≤ B ^ 2) :
    μ.real {ω | ∃ a, β * B < f a ω} ≤ Fintype.card α / β ^ 2 := by
  have hsub : {ω | ∃ a, β * B < f a ω} ⊆ ⋃ a, {ω | (β * B) ^ 2 ≤ (f a ω) ^ 2} := by
    rintro ω ⟨a, ha⟩
    simp only [Set.mem_iUnion, Set.mem_setOf_eq]
    refine ⟨a, ?_⟩
    nlinarith [hf0 a ω, mul_pos hβ hB]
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
          exact (Gw.markov_real (fun ω => sq_nonneg (f a ω)) (hfI a)
            (sq_pos_of_pos (mul_pos hβ hB))).trans (div_le_div_of_nonneg_right (hf2 a) (sq_nonneg _))
    _ = Fintype.card α / β ^ 2 := by
      simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
      field_simp

/-- Along the explicit family of `k⁴` heads, the maximum threshold `k³ * B` is sublinear in the head count
    and the exceptional probability is at most `1 / k²`. -/
theorem head_energy_concentration_sublinear {Ω α : Type*} [MeasurableSpace Ω] [Fintype α] {μ : Measure Ω}
    (f : α → Ω → ℝ) (B : ℝ) (k : ℕ) (hB : 0 < B) (hk : 0 < k)
    (hcard : Fintype.card α = k ^ 4) (hf0 : ∀ a ω, 0 ≤ f a ω)
    (hfI : ∀ a, Integrable (fun ω => (f a ω) ^ 2) μ)
    (hf2 : ∀ a, ∫ ω, (f a ω) ^ 2 ∂μ ≤ B ^ 2) :
    μ.real {ω | ∃ a, (k : ℝ) ^ 3 * B < f a ω} ≤ 1 / (k : ℝ) ^ 2 := by
  have hkR : (0 : ℝ) < k := by exact_mod_cast hk
  have h := head_energy_concentration f B ((k : ℝ) ^ 3) hB (pow_pos hkR 3) hf0 hfI hf2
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
    (fun _ _ => headSq_nonneg _ _) hI h2

end TensorEngine.Rules.TrainedAttn
