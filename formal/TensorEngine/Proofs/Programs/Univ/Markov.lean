/- Markov bounds for nonnegative integrals and tightness of families with bounded expectations. -/
import TensorEngine.Proofs.Programs.Tight

open MeasureTheory Filter

noncomputable section

namespace TensorEngine.Programs.Univ

/-- Markov's inequality in `ℝ≥0∞`. -/
theorem meas_ge_le_ofReal_integral {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsFiniteMeasure P]
    {f : Ω → ℝ} (hf : Integrable f P) (h0 : ∀ x, 0 ≤ f x) {t : ℝ} (ht : 0 < t) :
    P {x | t ≤ f x} ≤ ENNReal.ofReal ((∫ x, f x ∂P) / t) := by
  rw [← ofReal_measureReal]
  refine ENNReal.ofReal_le_ofReal ?_
  rw [le_div_iff₀ ht, mul_comm]
  exact mul_meas_ge_le_integral_of_nonneg (Filter.Eventually.of_forall h0) hf t

end TensorEngine.Programs.Univ

namespace TensorEngine.VardimReal

/-- A nonnegative measurable function with `∫⁻ ≤ c`, `c ≥ 0`, is integrable with integral at most `c`. -/
theorem integrable_integral_le {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {f : Ω → ℝ}
    {c : ℝ} (hf : Measurable f) (hf0 : ∀ ω, 0 ≤ f ω) (hc : 0 ≤ c)
    (h : ∫⁻ ω, ENNReal.ofReal (f ω) ∂μ ≤ ENNReal.ofReal c) :
    Integrable f μ ∧ ∫ ω, f ω ∂μ ≤ c := by
  have hnn : 0 ≤ᵐ[μ] f := ae_of_all _ hf0
  refine ⟨⟨hf.aestronglyMeasurable,
    (hasFiniteIntegral_iff_ofReal hnn).2 (h.trans_lt ENNReal.ofReal_lt_top)⟩, ?_⟩
  rw [integral_eq_lintegral_of_nonneg_ae hnn hf.aestronglyMeasurable]
  exact ENNReal.toReal_le_of_le_ofReal hc h

end TensorEngine.VardimReal

namespace TensorEngine.Programs.NoRank

/-- Markov: uniformly bounded expectations of nonnegative variables give boundedness in probability. -/
lemma tight_of_integral_le {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    [∀ n, IsFiniteMeasure (μ n)] {Y : ∀ n, Ω n → ℝ} {B : ℝ} (h0 : ∀ n ω, 0 ≤ Y n ω)
    (hY : ∀ᶠ n in atTop, Integrable (Y n) (μ n) ∧ ∫ ω, Y n ω ∂μ n ≤ B) : Tight μ Y := by
  refine tight_of_tail fun ε hε => ⟨(|B| + 1) / ε, hY.mono fun n hn => ?_⟩
  have ht : 0 < (|B| + 1) / ε := by positivity
  refine (measure_mono fun ω (hω : (|B| + 1) / ε < Y n ω) => hω.le).trans
    ((Univ.meas_ge_le_ofReal_integral hn.1 (h0 n) ht).trans (ENNReal.ofReal_le_ofReal ?_))
  rw [div_le_iff₀ ht, mul_div_cancel₀ _ hε.ne']
  linarith [le_abs_self B, hn.2]

end TensorEngine.Programs.NoRank
