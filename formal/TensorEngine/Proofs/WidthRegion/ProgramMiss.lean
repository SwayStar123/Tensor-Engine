import TensorEngine.Proofs.WidthRegion.ProgramLimit

open MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.WidthRegion

open BorelFeedback.VarDim Programs VardimReal.Forward

/-- The two-class profile (a, b). -/
def widthProfile {a b : ℕ → ℕ} (ha : ∀ j, 0 < a j) (hb : ∀ j, 0 < b j) (j : ℕ) : PosProfile (Fin 2) :=
  ⟨![a j, b j], fun c => by fin_cases c <;> simp [ha, hb]⟩

/-- Probability that class c's terminal average of g on the two-use program misses its Convention II centre by ε. -/
def programMiss (h : ℝ → ℝ) (n : PosProfile (Fin 2)) (c : Fin 2) (g : ℝ → ℝ) (ε : ℝ) : ℝ≥0∞ :=
  matsLaw 1 (Width n) {W | ε ≤ |(twoUseProgram h).average .input n c (columnTest c g) W -
    (twoUseProgram h).realLimit (twoUseScales h n) c (columnTest c g)|}

lemma programMiss_zero (n : PosProfile (Fin 2)) {h f : ℝ → ℝ} (hh : Measurable h) (hf : Measurable f) (ε : ℝ) :
    programMiss h n 0 f ε = missA (n.1 0) (n.1 1) f ε := by
  have hS : MeasurableSet {x : ℝ × ℝ | ε ≤ |x.1 - ∫ t, f t ∂gaussianReal 0 1|} :=
    measurableSet_le measurable_const (continuous_abs.measurable.comp (by fun_prop))
  unfold programMiss
  rw [two_use_limit_a n hh hf]
  exact (two_use_average_law n hh hf (measurable_const (a := (0 : ℝ)))).measure_mem_eq hS

lemma programMiss_one (n : PosProfile (Fin 2)) {h v : ℝ → ℝ} (hh : Measurable h) (hv : Measurable v) (ε : ℝ) :
    programMiss h n 1 v ε = missB (n.1 0) (n.1 1) h v ε := by
  have hS : MeasurableSet {x : ℝ × ℝ | ε ≤ |x.2 - centre h v (√((n.1 0 : ℝ) / n.1 1))|} :=
    measurableSet_le measurable_const (continuous_abs.measurable.comp (by fun_prop))
  unfold programMiss
  rw [two_use_limit_b n hh hv]
  exact (two_use_average_law n hh (measurable_const (a := (0 : ℝ))) hv).measure_mem_eq hS

end TensorEngine.WidthRegion
