-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.Envelope
import TensorEngine.Proofs.VardimRate.BetaStar.UniformAverage
import TensorEngine.Proofs.VardimRate.BetaStar.Fluctuation

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal InnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : Program C)

omit [DecidableEq C] in
/-- A union of two exceptional events has the same stretched exponent. -/
theorem eventRate_union {R β : ℝ} {E F : (n : C → ℕ) → Set (P.Sample n)}
    (hE : P.EventRate R β E) (hF : P.EventRate R β F) :
    P.EventRate R β (fun n => E n ∪ F n) := by
  obtain ⟨B, hB, a, ha, N, h⟩ := hE
  obtain ⟨B', hB', a', ha', N', h'⟩ := hF
  refine ⟨B+B', by positivity, min a a', lt_min ha ha', max N N', ?_⟩
  intro n hn hN
  refine (measure_union_le _ _).trans ((add_le_add
    (h n hn ((le_max_left _ _).trans hN)) (h' n hn ((le_max_right _ _).trans hN))).trans ?_)
  rw [← ENNReal.ofReal_add (by positivity) (by positivity)]
  apply ENNReal.ofReal_le_ofReal
  have hp : 0 ≤ (minDim n : ℝ) ^ β := Real.rpow_nonneg (by positivity) _
  calc
    _ ≤ B * Real.exp (-(min a a' * (minDim n : ℝ) ^ β)) +
          B' * Real.exp (-(min a a' * (minDim n : ℝ) ^ β)) :=
      add_le_add
        (mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (neg_le_neg
          (mul_le_mul_of_nonneg_right (min_le_left _ _) hp))) hB.le)
        (mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (neg_le_neg
          (mul_le_mul_of_nonneg_right (min_le_right _ _) hp))) hB'.le)
    _ = _ := by ring

/-- The uniform estimates of Lemma 4; take the ball radius before tolerances and Y. -/
theorem good_probability (p q : ℕ) (hp : P.Valid p q) (hD : 1 ≤ P.depth)
    (R K : ℝ) (hR : 1 ≤ R) (hK : 0 < K) :
    ∃ M > (0 : ℝ), ∀ δ c₀ : ℝ, 0 < δ → δ ≤ 1 → 0 < c₀ → c₀ ≤ 1 →
    ∃ B > (0 : ℝ), ∃ a > (0 : ℝ), ∃ N : ℕ, ∀ n,
      Balanced n R (minDim n) → N ≤ minDim n →
      let scale := (minDim n : ℝ) ^ exponent P.depth p (P.outDegree p q)
      (P.sampleLaw n) {x | ¬P.Good n x p q K M δ (c₀ * scale)} ≤
        ENNReal.ofReal (B * Real.exp (-(a * scale))) := by
  obtain ⟨E, hE, he⟩ := P.envelope_probability p q hp hD R K hR hK
  obtain ⟨A, hA, ha⟩ := P.uniformAverage_probability p q hp hD R K hR hK
  obtain ⟨F, hF, hf⟩ := P.fluctuation_probability p q hp hD R K hR hK
  let M := max E (max A F)
  refine ⟨M, hE.trans_le (le_max_left _ _), ?_⟩
  intro δ c₀ hδ hδ1 hc hc1
  have h := P.eventRate_union (P.eventRate_union
    (he M (le_max_left _ _) δ c₀ hδ hδ1 hc hc1)
    (ha M ((le_max_left A F).trans (le_max_right _ _)) δ c₀ hδ hδ1 hc hc1))
    (hf M ((le_max_right A F).trans (le_max_right _ _)) δ c₀ hδ hδ1 hc hc1)
  obtain ⟨B, hB, a, ha', N, hN⟩ := h
  refine ⟨B, hB, a, ha', N, fun n hn hmin => ?_⟩
  apply le_trans (measure_mono ?_) (hN n hn hmin)
  intro x hx
  classical
  by_contra hc
  apply hx
  refine ⟨?_, ?_, ?_⟩
  · exact Classical.byContradiction (fun he' => hc (Or.inl (Or.inl he')))
  · exact Classical.byContradiction (fun ha' => hc (Or.inl (Or.inr ha')))
  · exact Classical.byContradiction (fun hf' => hc (Or.inr hf'))

end TensorEngine.VardimReal.BetaStar.Program
