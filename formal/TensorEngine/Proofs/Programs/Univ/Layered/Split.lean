/- Splitting the matrix family of a layered program (task 41): `iidLaw μ M n` is the product of the law of the n × n
   iid array of block m (`blockLaw`, written as n iid rows) and the law of the other entries (`restLaw`), by the
   measurable equivalence `splitEquiv` with inverse `join`. The same holds with the other entries iid ρ
   (`measurePreserving_split_mix`); the integral, lintegral and measure forms are for `iidLaw`. -/
import Mathlib.Probability.ProductMeasure
import TensorEngine.Proofs.Programs.Univ.Defs

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Programs.Univ

variable {M n : ℕ}

/-- The entries outside block m. -/
abbrev Rest (M n : ℕ) (m : Fin M) : Type := {e : Idx M n // ¬e.1 = m}

/-- One row of n iid μ entries. -/
def rowLaw (μ : Measure ℝ) (n : ℕ) : Measure (Fin n → ℝ) := Measure.pi fun _ => μ

/-- An n × n array with iid μ entries, as n iid rows. -/
def blockLaw (μ : Measure ℝ) (n : ℕ) : Measure (Fin n → Fin n → ℝ) := Measure.pi fun _ => rowLaw μ n

/-- The entries outside block m, iid μ. -/
def restLaw (μ : Measure ℝ) (M n : ℕ) (m : Fin M) : Measure (Rest M n m → ℝ) :=
  Measure.pi fun _ => μ

/-- The matrices of the family from block m (an array a) and the other entries b. -/
def join (m : Fin M) (a : Fin n → Fin n → ℝ) (b : Rest M n m → ℝ) : Idx M n → ℝ :=
  fun e => if h : e.1 = m then a e.2.1 e.2.2 else b ⟨e, h⟩

/-- The entries of block m, indexed by (row, column). -/
def blockIdx (m : Fin M) : Fin n × Fin n ≃ {e : Idx M n // e.1 = m} where
  toFun p := ⟨(m, p.1, p.2), rfl⟩
  invFun e := (e.1.2.1, e.1.2.2)
  left_inv _ := rfl
  right_inv := fun ⟨⟨_, _, _⟩, h⟩ => by
    subst h
    rfl

/-- The family as (block m, the other entries). -/
def splitEquiv (m : Fin M) : (Idx M n → ℝ) ≃ᵐ (Fin n → Fin n → ℝ) × (Rest M n m → ℝ) :=
  (MeasurableEquiv.piEquivPiSubtypeProd (fun _ : Idx M n => ℝ) (fun e => e.1 = m)).trans
    (MeasurableEquiv.prodCongr
      ((MeasurableEquiv.piCongrLeft (fun _ => ℝ) (blockIdx m)).symm.trans
        (MeasurableEquiv.curry _ _ _))
      (MeasurableEquiv.refl _))

lemma splitEquiv_symm_apply (m : Fin M) (a : Fin n → Fin n → ℝ) (b : Rest M n m → ℝ) :
    (splitEquiv m).symm (a, b) = join m a b := by
  funext ⟨c, i, j⟩
  by_cases h : c = m
  · subst h
    simp only [splitEquiv, join, dite_true]
    show (Equiv.piEquivPiSubtypeProd (fun e : Idx M n => e.1 = c) (fun _ => ℝ)).symm _ _ = _
    rw [Equiv.piEquivPiSubtypeProd_symm_apply]
    simp only [dite_true]
    exact Equiv.piCongrLeft_apply_apply (fun _ => ℝ) (blockIdx c) (fun p : Fin n × Fin n => a p.1 p.2) (i, j)
  · simp only [splitEquiv, join, h, dite_false]
    show (Equiv.piEquivPiSubtypeProd (fun e : Idx M n => e.1 = m) (fun _ => ℝ)).symm _ _ = _
    rw [Equiv.piEquivPiSubtypeProd_symm_apply]
    simp only [h, dite_false]
    rfl

section Law

variable (μ : Measure ℝ) [IsProbabilityMeasure μ]

instance : IsProbabilityMeasure (rowLaw μ n) := by
  unfold rowLaw
  infer_instance

instance : IsProbabilityMeasure (blockLaw μ n) := by
  unfold blockLaw
  infer_instance

instance (m : Fin M) : IsProbabilityMeasure (restLaw μ M n m) := by
  unfold restLaw
  infer_instance

lemma measurePreserving_curry :
    MeasurePreserving (MeasurableEquiv.curry (Fin n) (Fin n) ℝ) (Measure.pi fun _ => μ) (blockLaw μ n) where
  measurable := (MeasurableEquiv.curry (Fin n) (Fin n) ℝ).measurable
  map_eq := by
    rw [← Measure.infinitePi_eq_pi, blockLaw, rowLaw]
    simpa only [Measure.infinitePi_eq_pi] using Measure.infinitePi_map_curry (fun (_ : Fin n) (_ : Fin n) => μ)

/-- Block m iid μ and the other entries iid ρ: the product of the law of block m and the law of the other entries. -/
theorem measurePreserving_split_mix (ρ : Measure ℝ) [IsProbabilityMeasure ρ] (m : Fin M) :
    MeasurePreserving (splitEquiv m) (prodLaw fun e : Idx M n => if e.1 = m then μ else ρ)
      ((blockLaw μ n).prod (restLaw ρ M n m)) := by
  have hcongr := (measurePreserving_piCongrLeft (fun _ : {e : Idx M n // e.1 = m} => μ)
    (blockIdx m)).symm (MeasurableEquiv.piCongrLeft (fun _ => ℝ) (blockIdx m))
  have hblock := (measurePreserving_curry μ).comp hcongr
  have hsplit := measurePreserving_piEquivPiSubtypeProd (fun e : Idx M n => if e.1 = m then μ else ρ)
    (fun e => e.1 = m)
  have h1 : (fun i : {e : Idx M n // e.1 = m} => if i.1.1 = m then μ else ρ) = fun _ => μ :=
    funext fun i => by simp [i.2]
  have h2 : (fun i : {e : Idx M n // ¬e.1 = m} => if i.1.1 = m then μ else ρ) = fun _ => ρ :=
    funext fun i => by simp [i.2]
  rw [h1, h2] at hsplit
  exact (hblock.prod (MeasurePreserving.id _)).comp hsplit

/-- `iidLaw` is the product of the law of block m and the law of the other entries. -/
theorem measurePreserving_split (m : Fin M) :
    MeasurePreserving (splitEquiv m) (iidLaw μ M n) ((blockLaw μ n).prod (restLaw μ M n m)) := by
  simpa [prodLaw, iidLaw] using measurePreserving_split_mix μ μ m

variable {μ}

/-- Integral form: integrate the block m first (given the other matrices), then the rest. -/
theorem integral_split (m : Fin M) {F : (Idx M n → ℝ) → ℝ} (hF : Integrable F (iidLaw μ M n)) :
    ∫ W, F W ∂iidLaw μ M n = ∫ b, ∫ a, F (join m a b) ∂blockLaw μ n ∂restLaw μ M n m := by
  have h := (measurePreserving_split (n := n) μ m).symm (splitEquiv m)
  have hint : Integrable (fun p => F ((splitEquiv m).symm p)) ((blockLaw μ n).prod (restLaw μ M n m)) :=
    (h.integrable_comp hF.aestronglyMeasurable).2 hF
  rw [← h.integral_comp' (g := F), integral_prod_symm _ hint]
  simp_rw [splitEquiv_symm_apply]

/-- Lower integral form for a measurable `F ≥ 0`. -/
theorem lintegral_split (m : Fin M) {F : (Idx M n → ℝ) → ENNReal} (hF : Measurable F) :
    ∫⁻ W, F W ∂iidLaw μ M n = ∫⁻ b, ∫⁻ a, F (join m a b) ∂blockLaw μ n ∂restLaw μ M n m := by
  have h := (measurePreserving_split (n := n) μ m).symm (splitEquiv m)
  rw [← h.lintegral_comp_emb (splitEquiv m).symm.measurableEmbedding F, lintegral_prod_symm]
  · simp_rw [splitEquiv_symm_apply]
  · exact (hF.comp (splitEquiv m).symm.measurable).aemeasurable

/-- A measurable event has probability E over the other matrices of its conditional probability over block m. -/
theorem measure_split (m : Fin M) {S : Set (Idx M n → ℝ)} (hS : MeasurableSet S) :
    iidLaw μ M n S = ∫⁻ b, blockLaw μ n {a | join m a b ∈ S} ∂restLaw μ M n m := by
  have h := (measurePreserving_split (n := n) μ m).symm (splitEquiv m)
  rw [← h.measure_preimage_equiv S, Measure.prod_apply_symm (hS.preimage (splitEquiv m).symm.measurable)]
  simp_rw [Set.preimage, Set.mem_ofPred_eq, splitEquiv_symm_apply]

end Law

end TensorEngine.Programs.Univ
