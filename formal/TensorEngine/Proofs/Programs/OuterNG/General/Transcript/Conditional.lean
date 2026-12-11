import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.Assembly

open MeasureTheory ProbabilityTheory Filter
open scoped ENNReal ProbabilityTheory

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

open OuterAS OuterRate

variable {M V d n K : ℕ}

def outputKernel (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ) (ν : Measure (Entries M n)) :
    Kernel (Inputs V n) (Rows n K) :=
  (Kernel.id ×ₖ Kernel.const _ ν).map (matMulOutputs P K c)

lemma outputKernel_apply (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ)
    (ν : Measure (Entries M n)) [IsProbabilityMeasure ν] (x₀ : Inputs V n) :
    outputKernel P K c ν x₀ = ν.map fun W => matMulOutputs P K c (x₀, W) := by
  rw [outputKernel, Kernel.map_apply _ (measurable_matMulOutputs P K c n), Kernel.prod_apply,
    Kernel.id_apply, Kernel.const_apply, Measure.dirac_prod,
    Measure.map_map (measurable_matMulOutputs P K c n) measurable_prodMk_left]
  rfl

/-- Kernel uniqueness identifies both marginal kernels off one measurable null set. -/
lemma marked_marginals_ae (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ) (E : EntryLaws M)
    (π : MarkedPlan (markedOutputs P K c (drawLaw E V n))
      (markedOutputs P K c (primitiveLaw M V n))) :
    ∃ N : Set (Inputs V n), MeasurableSet N ∧ (Measure.pi fun _ : Fin n => stdPi V) N = 0 ∧
      ∀ x₀ ∉ N, ((π.law.condKernel x₀).map Prod.fst = outputKernel P K c (Univ.prodLaw (E.law n)) x₀) ∧
        ((π.law.condKernel x₀).map Prod.snd = outputKernel P K c (matsLaw M n) x₀) := by
  sorry

/-- Conditional p-th cost is small outside a measurable Markov event, then decrease the order to q. -/
lemma conditional_cost_exception (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ) (E : EntryLaws M)
    (π : ∀ n, MarkedPlan (markedOutputs P K c (drawLaw E V n)) (markedOutputs P K c (primitiveLaw M V n)))
    {p q δ C : ℝ} (hq : 1 ≤ q) (hp : q ≤ p) (hδ : 0 < δ) (m : ℕ) (hm : 2 * (m : ℝ) ≤ p * δ)
    (hcost : ∀ᶠ n : ℕ in atTop, Cost (π n) p ≤ ENNReal.ofReal (C * (n : ℝ)^(-(1 / 2 : ℝ) + δ / 2))) :
    ∃ (B : ∀ n, Set (Inputs V n)) (C_B : ℝ),
      (∀ n, MeasurableSet (B n)) ∧
      (∀ᶠ n : ℕ in atTop, (Measure.pi fun _ : Fin n => stdPi V) (B n) ≤
        ENNReal.ofReal (C_B * (n : ℝ)^(-(m : ℝ)))) ∧
      ∀ᶠ n : ℕ in atTop, ∀ x₀ ∉ B n,
        eLpNorm (fun z : Rows n K × Rows n K => traceDistance z.1 z.2) (ENNReal.ofReal q)
          ((π n).law.condKernel x₀) ≤ ENNReal.ofReal ((n : ℝ)^(-(1 / 2 : ℝ) + δ)) := by
  sorry

end TensorEngine.Programs.OuterNG.Transcript
