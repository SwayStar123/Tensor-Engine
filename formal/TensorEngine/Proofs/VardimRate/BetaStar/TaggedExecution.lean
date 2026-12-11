-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.TranscriptInput
import TensorEngine.Proofs.Programs.Gauss

open MeasureTheory ProbabilityTheory Finset
open scoped Matrix

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [DecidableEq C] (P : Program C) (n : C → ℕ)

/-- Disjoint coordinates for putting each matrix on its own diagonal block. -/
abbrev TagCoord := Fin P.spec.M × Coord n

/-- Read precisely the active rectangular coordinates of each diagonal block. -/
def taggedEntry (i : WIdx P.spec n) : P.TagCoord n × P.TagCoord n :=
  ((i.1,⟨P.spec.target i.1,i.2.1⟩),(i.1,⟨P.spec.source i.1,i.2.2⟩))

theorem taggedEntry_injective : Function.Injective (P.taggedEntry n) := by
  rintro ⟨m,i,j⟩ ⟨m',i',j'⟩ h
  have hm := congrArg (fun x : P.TagCoord n × P.TagCoord n => x.1.1) h
  change m = m' at hm
  subst m'
  have hi := congrArg (fun x : P.TagCoord n × P.TagCoord n => x.1.2) h
  have hj := congrArg (fun x : P.TagCoord n × P.TagCoord n => x.2.2) h
  have hi' : i=i' := eq_of_heq (Sigma.mk.inj hi).2
  have hj' : j=j' := eq_of_heq (Sigma.mk.inj hj).2
  subst i'
  subst j'
  rfl

/-- The extra off-block entries are independent and may be discarded without changing the shipped law. -/
theorem taggedWeightLaw :
    MeasurePreserving (fun (Z : P.TagCoord n × P.TagCoord n → ℝ) i => Z (P.taggedEntry n i))
      (Programs.stdG (P.TagCoord n × P.TagCoord n)) (law P.spec n) :=
  ⟨Measurable.of_eval fun i => measurable_pi_apply _,Programs.stdG_map_comp (P.taggedEntry_injective n)⟩

/-- Extend an ambient input by zero to all but the selected matrix tag. -/
def tagVector (m : Fin P.spec.M) (v : Coord n → ℝ) : P.TagCoord n → ℝ :=
  fun i => if i.1=m then v i.2 else 0

theorem tagVector_measurable (m : Fin P.spec.M) : Measurable (P.tagVector n m) := by
  refine Measurable.of_eval fun i => ?_
  by_cases hi : i.1=m
  · simp only [tagVector,if_pos hi]
    exact measurable_pi_apply _
  · simp only [tagVector,if_neg hi]
    exact measurable_const

private theorem coord_transport {a b : C} (h : a = b) (i : Fin (n a)) :
    (⟨b,h ▸ i⟩ : Coord n) = ⟨a,i⟩ := by
  cases h
  rfl

/-- The shipped output is read from its diagonal block of an unscaled tagged matrix. -/
theorem taggedOutput_eq (A : Matrix (P.TagCoord n) (P.TagCoord n) ℝ) (t : ℕ) :
    let W (i : WIdx P.spec n) := A (P.taggedEntry n i).1 (P.taggedEntry n i).2
    let m := P.spec.mat t
    let u := P.tagVector n m (P.inputs n W t).ofLp
    let y := if P.spec.tr t then A.transpose.mulVec u else A.mulVec u
    P.outputs n W t = embed n (P.spec.outputClass t)
      (fun i => factor P.spec n m*y ⟨m,⟨P.spec.outputClass t,i⟩⟩) := by
  let W (i : WIdx P.spec n) := A (P.taggedEntry n i).1 (P.taggedEntry n i).2
  let m := P.spec.mat t
  let u := P.tagVector n m (P.inputs n W t).ofLp
  have htag {Z : Matrix (P.TagCoord n) (P.TagCoord n) ℝ} (i : Coord n) :
      (Z.mulVec u) ⟨m,i⟩ = ∑ j : Coord n, Z (m,i) (m,j)*(P.inputs n W t).ofLp j := by
    rw [Matrix.mulVec_apply_eq_sum,Fintype.sum_prod_type,sum_eq_single m]
    · simp only [u,tagVector,if_true,if_pos rfl]
    · intro m' _ hm'
      simp [u,tagVector,hm']
    · simp
  apply WithLp.ofLp_injective 2
  funext i
  by_cases hi : i.1 = P.spec.outputClass t
  · rcases i with ⟨c,i⟩
    change c = P.spec.outputClass t at hi
    subst c
    cases ht : P.spec.tr t
    · simp only [outputs,Queries.orient,Queries.mv,queries,WithLp.ofLp_toLp,ht,if_false,
        Bool.false_eq_true,embed,dif_pos rfl,dite_true]
      change ((P.weights n W m).mulVec (P.inputs n W t).ofLp) ⟨P.spec.outputClass t,i⟩ =
        factor P.spec n m * A.mulVec u (m,⟨P.spec.outputClass t,i⟩)
      erw [htag,Matrix.mulVec_apply_eq_sum,mul_sum]
      refine sum_congr rfl fun j _ => ?_
      have ho : P.spec.outputClass t = P.spec.target m := by simp [Spec.outputClass,ht,m]
      have hin : P.spec.inputClass t = P.spec.source m := by simp [Spec.inputClass,ht,m]
      by_cases hj : j.1 = P.spec.source m
      · rcases j with ⟨c,j⟩
        change c = P.spec.source m at hj
        subst c
        have hcast := coord_transport n ho i
        simp only [weights,ho,dif_pos rfl,dite_true,W,taggedEntry,Matrix.of_apply]
        rw [hcast]
        ring
      · have hz : (P.inputs n W t).ofLp j = 0 := by simp [inputs,embed,hin,hj]
        simp only [hz,mul_zero]
    · simp only [outputs,Queries.orient,Queries.mv,queries,WithLp.ofLp_toLp,ht,if_true,
        embed,dif_pos rfl,dite_true]
      change ((P.weights n W m).transpose.mulVec (P.inputs n W t).ofLp) ⟨P.spec.outputClass t,i⟩ =
        factor P.spec n m * A.transpose.mulVec u (m,⟨P.spec.outputClass t,i⟩)
      erw [htag,Matrix.mulVec_apply_eq_sum,mul_sum]
      simp only [Matrix.transpose_apply]
      refine sum_congr rfl fun j _ => ?_
      have ho : P.spec.outputClass t = P.spec.source m := by simp [Spec.outputClass,ht,m]
      have hin : P.spec.inputClass t = P.spec.target m := by simp [Spec.inputClass,ht,m]
      by_cases hj : j.1 = P.spec.target m
      · rcases j with ⟨c,j⟩
        change c = P.spec.target m at hj
        subst c
        have hcast := coord_transport n ho i
        simp only [weights,ho,dif_pos rfl,dite_true,W,taggedEntry,Matrix.of_apply]
        rw [hcast]
        ring
      · have hz : (P.inputs n W t).ofLp j = 0 := by simp [inputs,embed,hin,hj]
        simp only [hz,mul_zero]
  · rw [P.output_execute]
    simp only [embed,WithLp.ofLp_toLp,dif_neg hi]

end TensorEngine.VardimReal.BetaStar.Program
