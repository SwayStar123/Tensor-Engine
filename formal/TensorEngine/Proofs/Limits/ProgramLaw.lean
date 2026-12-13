/- The nested product law, executed rows and variance recursion of fresh-matrix programs. -/
import TensorEngine.Proofs.Limits.GaussianRows

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Limits

/-- Measurability of an average of a pseudo-Lipschitz test function over the coordinates. -/
lemma measurable_avg {Ω : Type*} [MeasurableSpace Ω] {k n : ℕ} {G : Ω → Fin n → Fin k → ℝ}
    (hG : Measurable G) {f : (Fin k → ℝ) → ℝ} (hf : Continuous f) :
    Measurable fun ω => (∑ i, f (G ω i)) / n :=
  (Finset.measurable_sum _ fun i _ => hf.measurable.comp (measurable_pi_apply i |>.comp hG)).div_const _

theorem progLaw_isProbabilityMeasure (n : ℕ) : ∀ k, IsProbabilityMeasure (progLaw n k)
  | 0 => @Measure.dirac.isProbabilityMeasure (PSpace n 0) _ ()
  | k + 1 => by
      have := progLaw_isProbabilityMeasure n k
      constructor
      show (progLaw n k).prod (weightLaw n n) Set.univ = 1
      rw [← Set.univ_prod_univ, Measure.prod_prod, measure_univ, measure_univ, mul_one]

instance (n k : ℕ) : IsProbabilityMeasure (progLaw n k) := progLaw_isProbabilityMeasure n k

theorem measurable_gvars (σ : ℕ → ℝ) {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} (hφ : ∀ k, Continuous (φ k)) (n : ℕ) :
    ∀ k, Measurable (gvars σ φ n k)
  | 0 => measurable_const
  | k + 1 => by
      have ih := measurable_gvars σ hφ n k
      rw [measurable_pi_iff]
      intro i
      show Measurable fun z : PSpace n k × (Fin n → Fin n → ℝ) =>
        (Fin.snoc (α := fun _ => ℝ) (gvars σ φ n k z.1 i)
          (Ops.linear (σ k / Real.sqrt n) z.2 (fun j => φ k (gvars σ φ n k z.1 j)) i) : Fin (k + 1) → ℝ)
      have hφm : Measurable (φ k) := (hφ k).measurable
      have hlin : Measurable fun z : PSpace n k × (Fin n → Fin n → ℝ) =>
          Ops.linear (σ k / Real.sqrt n) z.2 (fun j => φ k (gvars σ φ n k z.1 j)) i := by
        simp only [Ops.linear_apply]
        refine Measurable.mul_const (Finset.measurable_sum _ fun j _ => ?_) _
        have h1 : Measurable fun z : PSpace n k × (Fin n → Fin n → ℝ) => z.2 i j := by fun_prop
        have h2 : Measurable fun z : PSpace n k × (Fin n → Fin n → ℝ) => φ k (gvars σ φ n k z.1 j) := by
          fun_prop
        exact h1.mul h2
      exact (Continuous.finSnoc (A := fun _ => ℝ) continuous_fst continuous_snd).measurable.comp
        (((measurable_pi_apply i).comp (ih.comp measurable_fst)).prodMk hlin)

theorem gaussIter_progVar_succ (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (k : ℕ)
    (ψ : (Fin (k + 1) → ℝ) → ℝ) :
    gaussIter (k + 1) (progVar σ φ (k + 1)) ψ
      = gaussIter k (progVar σ φ k)
          (condAvg ψ (σ k ^ 2 * gaussIter k (progVar σ φ k) (fun u => φ k u ^ 2)).toNNReal) := by
  show gaussIter k (Fin.init (progVar σ φ (k + 1))) _ = _
  simp only [progVar, Fin.init_snoc, Fin.snoc_last]
  rfl

end TensorEngine.Limits
