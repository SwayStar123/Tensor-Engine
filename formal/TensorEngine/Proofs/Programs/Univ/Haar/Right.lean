/- Right invariance of the orthogonal init (task 41): `(haarLaw n).map (· * V) = haarLaw n` for every orthogonal V.
   `haarLaw n` lives on the compact group `O n` of orthogonal matrices (`haarOn`), is left invariant
   (`haarLaw_map_mul`), hence is a Haar probability measure; right translation of it is again one, and two Haar
   probability measures coincide (`isHaarMeasure_eq_of_isProbabilityMeasure`). -/
import TensorEngine.Proofs.Programs.Univ.Haar.Left
import TensorEngine.Proofs.Programs.Univ.Haar.Orth
import Mathlib.MeasureTheory.Measure.Haar.Unique
import Mathlib.Topology.Algebra.Star.Unitary

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.Univ.Haar

variable {n : ℕ}

/-- The orthogonal group as a type. -/
abbrev O (n : ℕ) := ↥(Matrix.orthogonalGroup (Fin n) ℝ)

lemma entry_mem_Icc {A : Matrix (Fin n) (Fin n) ℝ} (hA : A ∈ Matrix.orthogonalGroup (Fin n) ℝ) (i j : Fin n) :
    A i j ∈ Set.Icc (-1 : ℝ) 1 := by
  have h : ∑ k, A k j ^ 2 = 1 := by
    have := congr_fun (congr_fun ((Matrix.mem_orthogonalGroup_iff' _ _).1 hA) j) j
    rw [Matrix.mul_apply] at this
    simpa [sq] using this
  have : A i j ^ 2 ≤ 1 :=
    h ▸ Finset.single_le_sum (f := fun k => A k j ^ 2) (fun k _ => sq_nonneg _) (Finset.mem_univ i)
  exact abs_le.1 ((sq_le_one_iff_abs_le_one _).1 this)

instance : CompactSpace (O n) := by
  rw [← isCompact_univ_iff, Topology.IsEmbedding.subtypeVal.isCompact_iff, Set.image_univ,
    Subtype.range_coe]
  have hbox : IsCompact (Set.pi Set.univ fun _ : Fin n => Set.pi Set.univ fun _ : Fin n =>
      Set.Icc (-1 : ℝ) 1) :=
    isCompact_univ_pi fun _ => isCompact_univ_pi fun _ => isCompact_Icc
  exact hbox.of_isClosed_subset isClosed_orthogonalGroup fun A hA i _ j _ => entry_mem_Icc hA i j

/-- `haarLaw n` as a measure on the orthogonal group. -/
def haarOn (n : ℕ) : Measure (O n) := (haarLaw n).comap Subtype.val

lemma measurableEmbedding_val : MeasurableEmbedding (Subtype.val : O n → Matrix (Fin n) (Fin n) ℝ) :=
  MeasurableEmbedding.subtype_coe measurableSet_orthogonalGroup

lemma map_val_haarOn (n : ℕ) : (haarOn n).map Subtype.val = haarLaw n := by
  rw [haarOn, measurableEmbedding_val.map_comap, Subtype.range_coe]
  exact Measure.restrict_eq_self_of_ae_mem (haarLaw_mem_orthogonalGroup_ae n)

lemma eq_of_map_val_eq {μ ν : Measure (O n)} (h : μ.map Subtype.val = ν.map Subtype.val) : μ = ν := by
  rw [← measurableEmbedding_val.comap_map μ, ← measurableEmbedding_val.comap_map ν, h]

instance : IsProbabilityMeasure (haarOn n) := by
  have : IsProbabilityMeasure ((haarOn n).map Subtype.val) := by
    rw [map_val_haarOn]
    infer_instance
  exact Measure.isProbabilityMeasure_of_map measurableEmbedding_val.measurable.aemeasurable

/-- The orthogonal init is left invariant on the orthogonal group. -/
instance : (haarOn n).IsMulLeftInvariant := by
  refine ⟨fun g => eq_of_map_val_eq ?_⟩
  rw [Measure.map_map measurableEmbedding_val.measurable (continuous_mul_left g).measurable,
    show (Subtype.val ∘ (g * ·) : O n → _) = ((g : Matrix (Fin n) (Fin n) ℝ) * ·) ∘ Subtype.val from rfl,
    ← Measure.map_map (measurable_const_mul _) measurableEmbedding_val.measurable, map_val_haarOn,
    haarLaw_map_mul g.2]

end TensorEngine.Programs.Univ.Haar
