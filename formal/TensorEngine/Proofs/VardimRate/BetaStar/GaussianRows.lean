-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.AdaptiveProgramResidual
import TensorEngine.Proofs.VardimRate.BetaStar.TranscriptInnovation
import TensorEngine.Proofs.VardimRate.BetaStar.Empirical

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal InnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : Program C)

/-- One innovation column, retaining only its actual output block. -/
def innovationColumn (n : C → ℕ) (x : P.Sample n) (t : Fin P.T) :
    Fin (n (P.spec.outputClass t)) → ℝ :=
  fun i => (P.G n x t).ofLp ⟨_, i⟩

/-- Independent innovations have a product law before rearranging coordinates. -/
theorem innovation_columns (n : C → ℕ) (p q : ℕ) (hp : P.Valid p q) (hn : ∀ c, 0 < n c) :
    (P.sampleLaw n).map (P.innovationColumn n) =
      Measure.pi (fun t : Fin P.T => Measure.pi fun _ : Fin (n (P.spec.outputClass t)) =>
        gaussianReal 0 1) := by
  have hobs := P.innovation_observed n p q hp
  have hind := P.innovation_law n p q hp hn (P.residual_law n p q hp hn)
  sorry

/-- Rearrange rectangular innovation columns into class rows. -/
def columnsToRows (n : C → ℕ) (c : C)
    (v : ∀ t : Fin P.T, Fin (n (P.spec.outputClass t)) → ℝ) (i : Fin (n c))
    (t : Fin P.T) : ℝ :=
  if h : c = P.spec.outputClass t then v t (h ▸ i) else 0

/-- Zero padding does not change the actual innovation coordinates. -/
theorem gaussian_rows_eq (n : C → ℕ) (c : C) (x : P.Sample n) :
    P.gaussianRow n x c = P.columnsToRows n c (P.innovationColumn n x) := by
  sorry

/-- The coordinate rearrangement preserves the standard Gaussian product law. -/
theorem column_row_map (n : C → ℕ) (c : C) :
    (Measure.pi (fun t : Fin P.T => Measure.pi fun _ : Fin (n (P.spec.outputClass t)) =>
      gaussianReal 0 1)).map (P.columnsToRows n c) =
        (Measure.pi fun _ : Fin (n c) => Programs.stdPi P.T).map
          (fun z i => P.mask c (z i)) := by
  sorry

/-- The innovation columns and the coordinate rearrangement are measurable. -/
theorem gaussian_coordinates_measurable (n : C → ℕ) (p q : ℕ) (hp : P.Valid p q)
    (hn : ∀ c, 0 < n c) (c : C) :
    Measurable (P.innovationColumn n) ∧ Measurable (P.columnsToRows n c) := by
  have h := P.innovation_law n p q hp hn (P.residual_law n p q hp hn)
  refine ⟨Measurable.of_eval (fun t => (h t).1), ?_⟩
  refine Measurable.of_eval fun i => Measurable.of_eval fun t => ?_
  by_cases ht : c = P.spec.outputClass t
  · have hcol : Measurable
        (fun v : ∀ s : Fin P.T, Fin (n (P.spec.outputClass s)) → ℝ => v t) :=
      measurable_pi_apply t
    simp only [columnsToRows, dif_pos ht]
    exact (measurable_pi_apply (ht ▸ i)).comp hcol
  · simp [columnsToRows, ht]

/-- Exact i.i.d. Gaussian law of the rows in each width class. -/
theorem gaussian_rows_law (n : C → ℕ) (p q : ℕ) (hp : P.Valid p q) (hn : ∀ c, 0 < n c)
 (c : C) :
    (P.sampleLaw n).map (fun x => P.gaussianRow n x c) =
      (Measure.pi fun _ : Fin (n c) => Programs.stdPi P.T).map
        (fun z i => P.mask c (z i)) := by
  have hm := P.gaussian_coordinates_measurable n p q hp hn c
  simp_rw [P.gaussian_rows_eq n c]
  change (P.sampleLaw n).map (P.columnsToRows n c ∘ P.innovationColumn n) = _
  rw [← Measure.map_map hm.2 hm.1, P.innovation_columns n p q hp hn]
  exact P.column_row_map n c

end TensorEngine.VardimReal.BetaStar.Program
