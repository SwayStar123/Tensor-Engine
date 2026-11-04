/- Right invariance of the orthogonal init (task 41): `(haarLaw n).map (· * V) = haarLaw n` for every orthogonal V.
   `haarLaw n` lives on the compact group `O n` of orthogonal matrices (`haarOn`), is left invariant
   (`haarLaw_map_mul`), hence is a Haar probability measure; right translation of it is again one, and two Haar
   probability measures coincide (`isHaarMeasure_eq_of_isProbabilityMeasure`). The same argument characterises the
   law: any almost surely orthogonal, left-invariant probability law on matrices is `haarLaw n` (`eq_haarLaw`). -/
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

lemma eq_of_map_val_eq {μ ν : Measure (O n)} (h : μ.map Subtype.val = ν.map Subtype.val) : μ = ν := by
  rw [← measurableEmbedding_val.comap_map μ, ← measurableEmbedding_val.comap_map ν, h]

section Restrict

variable {ν : Measure (Matrix (Fin n) (Fin n) ℝ)} (hν : ∀ᵐ A ∂ν, A ∈ Matrix.orthogonalGroup (Fin n) ℝ)
include hν

/-- A measure concentrated on the orthogonal group is the image of its restriction to it. -/
lemma map_val_comap : (ν.comap Subtype.val : Measure (O n)).map Subtype.val = ν := by
  rw [measurableEmbedding_val.map_comap, Subtype.range_coe]
  exact Measure.restrict_eq_self_of_ae_mem hν

lemma isProbabilityMeasure_comap [IsProbabilityMeasure ν] :
    IsProbabilityMeasure (ν.comap Subtype.val : Measure (O n)) := by
  have : IsProbabilityMeasure ((ν.comap Subtype.val : Measure (O n)).map Subtype.val) := by
    rw [map_val_comap hν]
    infer_instance
  exact Measure.isProbabilityMeasure_of_map measurableEmbedding_val.measurable.aemeasurable

/-- Left invariance under orthogonal matrices passes to the restriction to the orthogonal group. -/
lemma isMulLeftInvariant_comap (hinv : ∀ U ∈ Matrix.orthogonalGroup (Fin n) ℝ, ν.map (U * ·) = ν) :
    (ν.comap Subtype.val : Measure (O n)).IsMulLeftInvariant := by
  refine ⟨fun g => eq_of_map_val_eq ?_⟩
  have hg : Measurable fun x : O n => g * x := by fun_prop
  rw [Measure.map_map measurableEmbedding_val.measurable hg,
    show (Subtype.val ∘ (g * ·) : O n → _) = ((g : Matrix (Fin n) (Fin n) ℝ) * ·) ∘ Subtype.val from rfl,
    ← Measure.map_map (measurable_const_mul _) measurableEmbedding_val.measurable, map_val_comap hν,
    hinv g g.2]

end Restrict

lemma map_val_haarOn (n : ℕ) : (haarOn n).map Subtype.val = haarLaw n :=
  map_val_comap (haarLaw_mem_orthogonalGroup_ae n)

instance : IsProbabilityMeasure (haarOn n) := isProbabilityMeasure_comap (haarLaw_mem_orthogonalGroup_ae n)

/-- The orthogonal init is left invariant on the orthogonal group. -/
instance : (haarOn n).IsMulLeftInvariant :=
  isMulLeftInvariant_comap (haarLaw_mem_orthogonalGroup_ae n) fun _ hU => haarLaw_map_mul hU

/-- A left-invariant probability measure on the compact group `O n` is a Haar measure. -/
lemma isHaarMeasure_of_prob (μ : Measure (O n)) [IsProbabilityMeasure μ] [μ.IsMulLeftInvariant] :
    μ.IsHaarMeasure :=
  Measure.isHaarMeasure_of_isCompact_nonempty_interior μ Set.univ isCompact_univ (by simp) (by simp)
    (by simp)

/-- Right invariance of the orthogonal init on the orthogonal group. -/
theorem haarOn_map_mul_right (h : O n) : (haarOn n).map (· * h) = haarOn n := by
  have hh : Measurable fun x : O n => x * h := by fun_prop
  have : IsProbabilityMeasure ((haarOn n).map (· * h)) := inferInstance
  have : ((haarOn n).map (· * h)).IsMulLeftInvariant := by
    refine ⟨fun g => ?_⟩
    have hg : Measurable fun x : O n => g * x := by fun_prop
    rw [Measure.map_map hg hh,
      show ((g * ·) ∘ (· * h) : O n → O n) = ((· * h) ∘ (g * ·)) from funext fun x => (mul_assoc g x h).symm,
      ← Measure.map_map hh hg, map_mul_left_eq_self]
  have := isHaarMeasure_of_prob (haarOn n)
  have := isHaarMeasure_of_prob ((haarOn n).map (· * h))
  exact Measure.isHaarMeasure_eq_of_isProbabilityMeasure _ _

/-- **Right invariance** of the law of the orthogonal init: `(haarLaw n).map (· * V) = haarLaw n`. -/
theorem haarLaw_map_mul_right {V : Matrix (Fin n) (Fin n) ℝ} (hV : V ∈ Matrix.orthogonalGroup (Fin n) ℝ) :
    (haarLaw n).map (· * V) = haarLaw n := by
  have hr : Measurable fun x : O n => x * ⟨V, hV⟩ := by fun_prop
  have hV' : Measurable fun A : Matrix (Fin n) (Fin n) ℝ => A * V := measurable_mul_const V
  calc (haarLaw n).map (· * V) = ((haarOn n).map Subtype.val).map (· * V) := by rw [map_val_haarOn]
    _ = ((haarOn n).map (· * ⟨V, hV⟩)).map Subtype.val := by
        rw [Measure.map_map hV' measurableEmbedding_val.measurable,
          Measure.map_map measurableEmbedding_val.measurable hr]
        rfl
    _ = haarLaw n := by rw [haarOn_map_mul_right, map_val_haarOn]

/-- **Uniqueness.** A probability law on matrices that is almost surely orthogonal and left invariant under orthogonal
    matrices is the law of the orthogonal init. -/
theorem eq_haarLaw {ν : Measure (Matrix (Fin n) (Fin n) ℝ)} [IsProbabilityMeasure ν]
    (hν : ∀ᵐ A ∂ν, A ∈ Matrix.orthogonalGroup (Fin n) ℝ)
    (hinv : ∀ U ∈ Matrix.orthogonalGroup (Fin n) ℝ, ν.map (U * ·) = ν) : ν = haarLaw n := by
  have := isProbabilityMeasure_comap hν
  have := isMulLeftInvariant_comap hν hinv
  have := isHaarMeasure_of_prob (ν.comap Subtype.val : Measure (O n))
  have := isHaarMeasure_of_prob (haarOn n)
  rw [← map_val_comap hν, Measure.isHaarMeasure_eq_of_isProbabilityMeasure (ν.comap Subtype.val) (haarOn n),
    map_val_haarOn]

end TensorEngine.Programs.Univ.Haar
