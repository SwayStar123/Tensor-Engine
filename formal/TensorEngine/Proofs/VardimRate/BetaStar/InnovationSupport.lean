-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.ProgramSupport
import TensorEngine.Proofs.VardimRate.BetaStar.QueryOrthogonality

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal InnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : Program C)

/-- A completed innovation has no coordinates outside the actual output class. -/
theorem innovation_supported (n : C → ℕ) (x : P.Sample n) (t : ℕ) (i : Coord n)
    (hi : i.1 ≠ P.spec.outputClass t) : (P.G n x t).ofLp i = 0 := by
  have hnoise : (P.noise n x t).ofLp i = 0 := by
    unfold noise
    split
    · simp [embed,hi]
    · rfl
  unfold G Queries.innovation
  split
  · exact hnoise
  · let u := (P.queries n).unit (P.inputs n x.1)
    have hproj (v : Vec (Coord n)) : (Queries.project ((P.queries n).prev t true) u v).ofLp i = 0 := by
      simp only [Queries.project,WithLp.ofLp_sum,Finset.sum_apply,WithLp.ofLp_smul,Pi.smul_apply]
      apply sum_eq_zero
      intro s hs
      have hh := (mem_filter.mp hs).2
      have hmat : P.spec.mat s = P.spec.mat t := hh.1
      have hor := (((P.queries n).mem_prev_reverse).mp hs).2.2
      change P.spec.tr s ≠ P.spec.tr t at hor
      have he : P.spec.inputClass s = P.spec.outputClass t := by
        have hh : P.spec.tr s = !(P.spec.tr t) :=
          Queries.bool_same_of_ne _ _ _ hor (by cases ht : P.spec.tr t <;> simp [ht])
        simp only [Spec.inputClass,Spec.outputClass,hmat,hh]
        cases P.spec.tr t <;> rfl
      rw [P.unit_supported n x.1 s i (fun h => hi (h.trans he)),smul_zero]
    have hmatrix (v : Vec (Coord n)) :
        (Queries.mv ((P.queries n).orient (P.weights n x.1) t) v).ofLp i = 0 := by
      have hzero (j : Coord n) : (P.queries n).orient (P.weights n x.1) t i j = 0 := by
        by_cases ht : P.spec.tr t = true
        · have hs : i.1 ≠ P.spec.source (P.spec.mat t) := by simpa [Spec.outputClass,ht] using hi
          simp [Queries.orient,queries,weights,ht,hs]
        · have hs : i.1 ≠ P.spec.target (P.spec.mat t) := by simpa [Spec.outputClass,ht] using hi
          simp [Queries.orient,queries,weights,ht,hs]
      simp [Queries.mv, Matrix.mulVec_apply_eq_sum,hzero]
    change ∀ v : Vec (Coord n), (Queries.project ((P.queries n).prev t true)
      ((P.queries n).unit (P.inputs n x.1)) v).ofLp i = 0 at hproj
    simp only [WithLp.ofLp_add,WithLp.ofLp_sub,Pi.add_apply,Pi.sub_apply,hproj,
      WithLp.ofLp_smul,Pi.smul_apply,hmatrix,smul_zero,sub_zero,add_zero]

end TensorEngine.VardimReal.BetaStar.Program
