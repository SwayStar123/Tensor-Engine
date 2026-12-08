/- Theorem S's block layer (task 136, G10 S7 §2.4): a Setup 2.6.4 draw with independent Gaussian auxiliaries, its
   matrices read as rows in each label's orientation, is a product of independent Theorem AB inputs
   (`measurePreserving_blocks`). -/
import Mathlib.Probability.ProductMeasure
import TensorEngine.Proofs.Programs.OuterNG.Setup
import TensorEngine.Proofs.Programs.OuterNG.Swap.Chain

open MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterNG

open OuterAS Swap

variable {M V K n : ℕ}

/-- The auxiliary Gaussians, per label and row: z ∈ ℝ^K and g ∈ ℝ^n. -/
abbrev Aux (M K n : ℕ) := Fin M × Fin n → (Fin K → ℝ) × (Fin n → ℝ)

abbrev auxLaw (M K n : ℕ) : Measure (Aux M K n) := Measure.pi fun _ => (stdPi K).prod (stdPi n)

/-- 𝒫_n: a Setup 2.6.4 draw with independent auxiliary Gaussians. -/
abbrev coupleLaw (E : EntryLaws M) (V K n : ℕ) : Measure (PrimitiveDraw M V n × Aux M K n) :=
  (drawLaw E V n).prod (auxLaw M K n)

/-- Row α of label w in orientation t: entry β sits at (w, α, β), or at (w, β, α) when t w. -/
def orient (t : Fin M → Bool) (n : ℕ) : (Fin M × Fin n) × Fin n ≃ Idx M n where
  toFun p := if t p.1.1 then (p.1.1, p.2, p.1.2) else (p.1.1, p.1.2, p.2)
  invFun e := if t e.1 then ((e.1, e.2.2), e.2.1) else ((e.1, e.2.1), e.2.2)
  left_inv p := by
    by_cases h : t p.1.1 <;> simp [h]
  right_inv e := by
    by_cases h : t e.1 <;> simp [h]

lemma orient_symm_label (t : Fin M → Bool) (e : Idx M n) : ((orient t n).symm e).1.1 = e.1 := by
  by_cases h : t e.1 <;> simp [orient, h]

/-- A matrix draw read as its rows in orientation t. -/
def rowsEquiv (t : Fin M → Bool) (n : ℕ) : (Idx M n → ℝ) ≃ᵐ (Fin M × Fin n → Fin n → ℝ) :=
  (MeasurableEquiv.arrowCongr' (orient t n).symm (MeasurableEquiv.refl ℝ)).trans (MeasurableEquiv.curry _ _ ℝ)

@[simp] lemma rowsEquiv_apply (t : Fin M → Bool) (Ws : Idx M n → ℝ) (i : Fin M × Fin n) (β : Fin n) :
    rowsEquiv t n Ws i β = Ws (orient t n (i, β)) := rfl

@[simp] lemma rowsEquiv_symm_apply (t : Fin M → Bool) (G : Fin M × Fin n → Fin n → ℝ) (e : Idx M n) :
    (rowsEquiv t n).symm G e = G ((orient t n).symm e).1 ((orient t n).symm e).2 := rfl

/-- The rows of independent entries are independent rows of independent entries. -/
theorem measurePreserving_rowsEquiv (t : Fin M → Bool) (ρ : Idx M n → Measure ℝ) [∀ e, IsProbabilityMeasure (ρ e)] :
    MeasurePreserving (rowsEquiv t n) (Measure.pi ρ)
      (Measure.pi fun i => Measure.pi fun β => ρ (orient t n (i, β))) := by
  have hcurry : MeasurePreserving (MeasurableEquiv.curry (Fin M × Fin n) (Fin n) ℝ)
      (Measure.pi fun p : (Fin M × Fin n) × Fin n => ρ (orient t n (p.1, p.2)))
      (Measure.pi fun i => Measure.pi fun β => ρ (orient t n (i, β))) :=
    ⟨(MeasurableEquiv.curry _ _ ℝ).measurable, by
      simpa only [Measure.infinitePi_eq_pi] using Measure.infinitePi_map_curry fun i β => ρ (orient t n (i, β))⟩
  exact hcurry.comp (measurePreserving_arrowCongr' ρ _ (orient t n).symm (MeasurableEquiv.refl ℝ) fun e => by
    simp only [Prod.mk.eta, Equiv.apply_symm_apply]
    exact MeasurePreserving.id (ρ e))

/-- The entry laws along row i in orientation t. -/
abbrev rowLaw (E : EntryLaws M) (t : Fin M → Bool) (n : ℕ) (i : Fin M × Fin n) : Fin n → Measure ℝ :=
  fun β => E.law n (orient t n (i, β))

/-- Theorem AB's inputs, per label and row: the matrix row in orientation t and its auxiliaries. -/
abbrev Blocks (M K n : ℕ) := Fin M × Fin n → (Fin n → ℝ) × (Fin K → ℝ) × (Fin n → ℝ)

def blocks (t : Fin M → Bool) (z : PrimitiveDraw M V n × Aux M K n) : (Fin n → Fin V → ℝ) × Blocks M K n :=
  (z.1.1, fun i => (rowsEquiv t n z.1.2 i, z.2 i))

/-- The draw read back from the blocks. -/
def unblock (t : Fin M → Bool) (y : (Fin n → Fin V → ℝ) × Blocks M K n) : PrimitiveDraw M V n :=
  (y.1, (rowsEquiv t n).symm fun i => (y.2 i).1)

lemma unblock_blocks (t : Fin M → Bool) (z : PrimitiveDraw M V n × Aux M K n) : unblock t (blocks t z) = z.1 :=
  Prod.ext rfl ((rowsEquiv t n).symm_apply_apply z.1.2)

lemma measurable_unblock (t : Fin M → Bool) : Measurable (unblock (V := V) (K := K) (n := n) t) :=
  measurable_fst.prodMk ((rowsEquiv t n).symm.measurable.comp
    (measurable_pi_iff.2 fun i => measurable_fst.comp ((measurable_pi_apply i).comp measurable_snd)))

/-- The blocks of 𝒫_n are independent Theorem AB inputs. -/
theorem measurePreserving_blocks (E : EntryLaws M) (t : Fin M → Bool) :
    MeasurePreserving (blocks (V := V) (K := K) (n := n) t) (coupleLaw E V K n)
      ((Measure.pi fun _ : Fin n => stdPi V).prod (Measure.pi fun i => swapLaw (rowLaw E t n i) K)) := by
  have hrows := (measurePreserving_rowsEquiv t (E.law n)).prod (MeasurePreserving.id (auxLaw M K n))
  have hzip := (measurePreserving_arrowProdEquivProdArrow (Fin n → ℝ) ((Fin K → ℝ) × (Fin n → ℝ)) (Fin M × Fin n)
    (fun i => Measure.pi (rowLaw E t n i)) fun _ => (stdPi K).prod (stdPi n)).symm
  exact (MeasurePreserving.id _).prod (hzip.comp hrows) |>.comp
    (measurePreserving_prodAssoc (Measure.pi fun _ : Fin n => stdPi V) (Univ.prodLaw (E.law n)) (auxLaw M K n))

end TensorEngine.Programs.OuterNG
