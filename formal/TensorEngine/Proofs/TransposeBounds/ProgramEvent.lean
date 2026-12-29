/- The Gaussian events of the transpose sandwich (`event_program`): a fresh column block of the iid table keeps its Gram
   form against an orthogonal projection read from the other columns, outside probability 2·9^r e^{-u} (`gram_tail`
   through `fresh_cols_bound`). -/
import TensorEngine.Proofs.TransposeBounds.GramNet
import TensorEngine.Proofs.TransposeBounds.Split

open Finset MeasureTheory

noncomputable section

namespace TensorEngine.TransposeBounds

variable {N K r : ℕ}

/-- The Gram event of a table Ξ against P fails at level β: |‖P Ξ c‖² − tr P ‖c‖²| > β ‖c‖² for some c. -/
def GramBad (β : ℝ) (P : Fin N → Fin N → ℝ) (Ξ : Fin N → Fin r → ℝ) : Prop :=
  ∃ c : Fin r → ℝ, β * ∑ l, c l ^ 2 < |∑ i, (∑ j, P i j * ∑ l, Ξ j l * c l) ^ 2 - (∑ i, P i i) * ∑ l, c l ^ 2|

/-- P is an orthogonal projection of rank at most D. -/
def IsProjLe (D : ℕ) (P : Fin N → Fin N → ℝ) : Prop :=
  (∀ i j, P i j = P j i) ∧ (∀ i j, ∑ k, P i k * P k j = P i j) ∧ ∃ D' : ℕ, D' ≤ D ∧ ∑ i, P i i = D'

lemma measurableSet_isProjLe (D : ℕ) : MeasurableSet {P : Fin N → Fin N → ℝ | IsProjLe D P} := by
  simp only [IsProjLe, Set.ofPred_and, Set.ofPred_forall, Set.ofPred_exists]
  refine (MeasurableSet.iInter fun i => MeasurableSet.iInter fun j =>
    measurableSet_eq_fun (by fun_prop) (by fun_prop)).inter ((MeasurableSet.iInter fun i =>
      MeasurableSet.iInter fun j => measurableSet_eq_fun (by fun_prop) (by fun_prop)).inter
    (MeasurableSet.iUnion fun D' => (MeasurableSet.const _).inter (measurableSet_eq_fun (by fun_prop) (by fun_prop))))

/-- **Gram concentration on a fresh block.** For P = f(E) a projection of rank ≤ D read from the columns in A, and a
    block σ of columns outside A, the Gram event fails at level 4√(Du) + 4u with probability at most 2·9^r e^{-u}. -/
theorem table_tail (f : (Fin N → Fin K → ℝ) → Fin N → Fin N → ℝ) (hf : Measurable f) (A : Finset (Fin K))
    (hfA : ∀ E E', (∀ i, ∀ k ∈ A, E i k = E' i k) → f E = f E')
    (σ : Fin r → Fin K) (hσ : Function.Injective σ) (hσA : ∀ l, σ l ∉ A) {D : ℕ} (hP : ∀ E, IsProjLe D (f E))
    {u : ℝ} (hu : 0 ≤ u) :
    Limits.weightLaw N K {E | GramBad (4 * √(D * u) + 4 * u) (f E) (fun i l => E i (σ l))}
      ≤ ENNReal.ofReal (2 * 9 ^ r * Real.exp (-u)) := by
  set β := 4 * √(D * u) + 4 * u
  set bad := {p : (Fin N → Fin N → ℝ) × (Fin N → Fin r → ℝ) | IsProjLe D p.1 ∧ GramBad β p.1 p.2}
  have hbad : MeasurableSet bad :=
    ((measurableSet_isProjLe D).preimage measurable_fst).inter (isOpen_gram_bad β).measurableSet
  refine (measure_mono (t := {E | (f E, fun i l => E i (σ l)) ∈ bad}) fun E hE => ⟨hP E, hE⟩).trans
    (fresh_cols_bound f hf A hfA σ hσ hσA bad hbad fun P => ?_)
  by_cases hPP : IsProjLe D P
  · obtain ⟨hPt, hPi, D', hD', htr⟩ := hPP
    refine (measure_mono fun Ξ hΞ => ?_).trans (gram_tail (r := r) P hPt hPi htr hu)
    obtain ⟨c, hc⟩ := hΞ.2
    have hβ : 4 * √(D' * u) + 4 * u ≤ β := by
      simp only [β]
      gcongr
    refine ⟨c, lt_of_le_of_lt (mul_le_mul_of_nonneg_right hβ (sum_nonneg fun l _ => sq_nonneg (c l))) ?_⟩
    rwa [htr] at hc
  · have : {ξ | (P, ξ) ∈ bad} = ∅ := Set.eq_empty_of_forall_notMem fun ξ hξ => hPP hξ.1
    rw [this, measure_empty]
    exact zero_le

end TensorEngine.TransposeBounds
