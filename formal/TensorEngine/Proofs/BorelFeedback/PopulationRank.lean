-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.PopulationInputRelations
import TensorEngine.Proofs.BorelFeedback.RetainedRankAlgebra

open Finset MeasureTheory
open scoped Matrix

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable

variable {M L K k : ℕ} {P : Program M L}

/-- The finite class labels retained in the population Gram. -/
def Program.retainedClass (P : Program M L) (k : ℕ) (w : Fin (2*M)) : Finset ℕ :=
  (Finset.range k).filter fun a => cls P.mat P.tr a = w ∧ 0 < P.pivot a

lemma mem_retainedClass (w : Fin (2*M)) (a : ℕ) :
    a ∈ P.retainedClass k w ↔ a < k ∧ cls P.mat P.tr a = w ∧ 0 < P.pivot a := by
  simp [Program.retainedClass]

/-- The population input rank is the number of retained inputs in that class. -/
lemma popInputRank_eq_retained_card (h : Standing P K) (hk : k ≤ K) (w : Fin (2*M)) :
    popInputRank P k w = (P.retainedClass k w).card := by
  classical
  let S := P.retainedClass k w
  let μ := (P.pop k).law
  let F (a : ℕ) := inp 1 P.freeze k a
  let Z (a : ℕ) (u : Row k) := if cls P.mat P.tr a = w then F a u else 0
  let A : Matrix (Fin k) (Fin k) ℝ := Matrix.of fun a b => ∫ u, Z a.val u*Z b.val u ∂μ
  let ι (a : S) : Fin k := ⟨a.val,((mem_retainedClass w a.val).1 a.property).1⟩
  have hA : popInputRank P k w = A.rank := by
    unfold popInputRank
    congr 1
    ext a b
    by_cases ha : cls P.mat P.tr a.val = w <;> by_cases hb : cls P.mat P.tr b.val = w <;>
      simp [A,Z,F,ha,hb,inputAt_population P a.isLt.le,inputAt_population P b.isLt.le,μ]
  have hClipped : retained P.mat P.tr 1 (clipFrozen P K) μ w = S := by
    ext a
    exact (mem_clipped_retained_terminal h hk).trans (mem_retainedClass w a).symm
  have hLp (a : ℕ) : MemLp (inp 1 (clipFrozen P K) k a) 2 μ := by
    have hm := Programs.Measurable.measurable_inp (σ := 1) (measurable_clipFrozen h) k a
    have hg := polyBounded_inp (σ := 1) (k := k) (polyBounded_clipFrozen h) a
    exact (memLp_two_iff_integrable_sq hm.aestronglyMeasurable).2
      ((probability_moments_pop h k hk).2.integrable (hm.pow_const 2).aestronglyMeasurable
        (by simpa only [sq] using hg.mul hg))
  have hUnit : IsUnit (gramMat (popGram 1 (clipFrozen P K) μ) S).det :=
    isUnit_det_gramMat_retained hLp (by rw [hClipped])
  have hMinor : (A.submatrix ι ι).det ≠ 0 := by
    have he : A.submatrix ι ι = gramMat (popGram 1 (clipFrozen P K) μ) S := by
      ext a b
      obtain ⟨ha,hca,_⟩ := (mem_retainedClass w a.val).1 a.property
      obtain ⟨hb,hcb,_⟩ := (mem_retainedClass w b.val).1 b.property
      simp [A,ι,gramMat,popGram,Z,F,hca,hcb,inp_clipFrozen_eq_for_input (ha.trans_le hk),
        inp_clipFrozen_eq_for_input (hb.trans_le hk)]
    exact he.symm ▸ hUnit.ne_zero
  have hSpan (b : Fin k) : A.col b ∈ Submodule.span ℝ (Set.range fun a : S => A.col (ι a)) := by
    by_cases hb : cls P.mat P.tr b.val = w
    · by_cases hp : 0 < P.pivot b.val
      · apply Submodule.subset_span
        refine ⟨⟨b.val,(mem_retainedClass w b.val).2 ⟨b.isLt,hb,hp⟩⟩,?_⟩
        rfl
      · have hz : P.pivot b.val = 0 := le_antisymm (le_of_not_gt hp) (integral_nonneg fun _ => sq_nonneg _)
        let C := P.same b.val
        let col (a : ℕ) : Row k := if ha : a < k then A.col ⟨a,ha⟩ else 0
        have hC (a : ℕ) (ha : a ∈ C) : a ∈ S := by
          obtain ⟨ha,hc,hpa⟩ := (mem_retained_population h (b.isLt.trans_le hk)).1 ha
          exact (mem_retainedClass w a).2 ⟨ha.trans b.isLt,hc.trans hb,hpa⟩
        have he : A.col b = ∑ a ∈ C, P.coef b.val a • col a := by
          funext i
          have hZ (j : ℕ) (hj : j < k) : MemLp (Z j) 2 μ := by
            unfold Z F
            split_ifs with hw
            · rw [← inp_clipFrozen_eq_for_input (hj.trans_le hk)]
              exact hLp j
            · exact MemLp.zero
          let z (a : ℕ) (u : Row k) := P.coef b.val a * (Z i.val u * Z a u)
          have hzI (a : ℕ) (ha : a ∈ C) : Integrable (z a) μ :=
            ((hZ i.val i.isLt).integrable_mul (hZ a ((mem_retainedClass w a).1 (hC a ha)).1)).const_mul _
          have he' : (∑ a ∈ C, P.coef b.val a • col a) i = ∑ a ∈ C, ∫ u, z a u ∂μ := by
            simp only [Finset.sum_apply,Pi.smul_apply,smul_eq_mul]
            apply Finset.sum_congr rfl
            intro a ha
            have h := ((mem_retainedClass w a).1 (hC a ha)).1
            simp [col,h,A,Matrix.col,z,integral_const_mul]
          rw [he',← integral_finset_sum _ hzI]
          change (∫ u, Z i.val u * Z b.val u ∂μ) = _
          apply integral_congr_ae
          filter_upwards [population_zero_input_relation h hk b.isLt hz] with u hu
          have hz' : Z b.val u = ∑ a ∈ C, P.coef b.val a * Z a u := by
            simp only [Z,hb,if_true,F]
            rw [hu]
            apply sum_congr rfl
            intro a ha
            simp [Z,F,((mem_retainedClass w a).1 (hC a ha)).2.1]
          rw [hz',mul_sum]
          exact sum_congr rfl fun a _ => by dsimp [z]; ring
        rw [he]
        apply Submodule.sum_mem
        intro a ha
        apply Submodule.smul_mem
        apply Submodule.subset_span
        refine ⟨⟨a,hC a ha⟩,?_⟩
        simp [ι,col,((mem_retainedClass w a).1 (hC a ha)).1]
    · have hzero : A.col b = 0 := by
        funext i
        simp [A,Matrix.col, Z,hb]
      rw [hzero]
      exact Submodule.zero_mem _
  rw [hA, rank_eq_of_retained_minor A ι hMinor hSpan]
  exact Fintype.card_coe S

/-- Embed a retained natural label in the finite row prefix. -/
def Program.retainedClassIndex (P : Program M L) (k : ℕ) (w : Fin (2*M))
    (a : ↑(P.retainedClass k w)) : Fin k :=
  ⟨a.val,((mem_retainedClass w a.val).1 a.property).1⟩

/-- The retained population feature minor is invertible, including at the terminal prefix. -/
lemma population_retained_minor_unit (h : Standing P K) (hk : k ≤ K) (w : Fin (2*M)) :
    IsUnit (((populationGram P (P.classInputFeatures w : Row k × Row L → Row k)).submatrix
      (P.retainedClassIndex k w) (P.retainedClassIndex k w)).det) := by
  classical
  let S := P.retainedClass k w
  let μ := (P.pop k).law
  have hClipped : retained P.mat P.tr 1 (clipFrozen P K) μ w = S := by
    ext a
    exact (mem_clipped_retained_terminal h hk).trans (mem_retainedClass w a).symm
  have hLp (a : ℕ) : MemLp (inp 1 (clipFrozen P K) k a) 2 μ := by
    have hm := Programs.Measurable.measurable_inp (σ := 1) (measurable_clipFrozen h) k a
    have hg := polyBounded_inp (σ := 1) (k := k) (polyBounded_clipFrozen h) a
    exact (memLp_two_iff_integrable_sq hm.aestronglyMeasurable).2
      ((probability_moments_pop h k hk).2.integrable (hm.pow_const 2).aestronglyMeasurable
        (by simpa only [sq] using hg.mul hg))
  have he : (populationGram P (P.classInputFeatures w : Row k × Row L → Row k)).submatrix
      (P.retainedClassIndex k w) (P.retainedClassIndex k w) = gramMat (popGram 1 (clipFrozen P K) μ) S := by
    ext a b
    obtain ⟨ha,hca,_⟩ := (mem_retainedClass w a.val).1 a.property
    obtain ⟨hb,hcb,_⟩ := (mem_retainedClass w b.val).1 b.property
    simp [populationGram,Program.center,Program.retainedClassIndex,gramMat,popGram,μ,Program.classInputFeatures,
      hca,hcb,inputAt_population P ha.le,inputAt_population P hb.le,
      inp_clipFrozen_eq_for_input (ha.trans_le hk),inp_clipFrozen_eq_for_input (hb.trans_le hk)]
  rw [he]
  exact isUnit_det_gramMat_retained hLp (by rw [hClipped])

end TensorEngine.BorelFeedback
