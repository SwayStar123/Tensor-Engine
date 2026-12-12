import TensorEngine.Proofs.VardimRate.BetaStar.InnovationColumnLaw
import TensorEngine.Proofs.VardimRate.BetaStar.InnovationFromResidual
import TensorEngine.Proofs.VardimRate.BetaStar.InnovationInputs

open MeasureTheory ProbabilityTheory Finset
open scoped Matrix InnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [DecidableEq C] (P : Program C) (n : C → ℕ)

/-- Restrict a Euclidean vector to the coordinates of one class. -/
def classRestrict (_ : Program C) (c : C) (v : Vec (Coord n)) (i : Fin (n c)) : ℝ := v.ofLp ⟨c,i⟩

/-- Orthogonal projection on the earlier inputs in the opposite orientation, at fixed observed data. -/
def oppositeProjector (t : Fin P.T) (o : Fin t.val → Vec (Coord n) × Vec (Coord n)) :
    Matrix (Coord n) (Coord n) ℝ :=
  (P.queries n).orientedProjector (P.prefixInputs n t o) (P.spec.mat t) (!(P.spec.tr t)) t

/-- The opposite projector does not mix the output class with its padding. -/
theorem oppositeProjector_support (t : Fin P.T) (o : Fin t.val → Vec (Coord n) × Vec (Coord n))
    (i j : Coord n) (hij : i.1 ≠ P.spec.outputClass t ∨ j.1 ≠ P.spec.outputClass t) :
    P.oppositeProjector n t o i j = 0 := by
  unfold oppositeProjector Queries.orientedProjector
  simp only [Matrix.sum_apply]
  refine sum_eq_zero fun r hr => ?_
  obtain ⟨hm,htr⟩ := (mem_filter.mp hr).2
  have hc : P.spec.inputClass r = P.spec.outputClass t := by
    change P.spec.mat r = P.spec.mat t at hm
    change P.spec.tr r = !(P.spec.tr t) at htr
    unfold Spec.inputClass Spec.outputClass
    rw [hm,htr]
    cases P.spec.tr t <;> simp
  simp only [Matrix.of_apply]
  rcases hij with hi|hj
  · rw [P.prefixUnit_support n t o r i (by rwa [hc]),zero_mul]
  · rw [P.prefixUnit_support n t o r j (by rwa [hc]),mul_zero]

/-- The unembedded innovation at fixed preceding data; the fresh row is supplied independently. -/
def fixedInnovation (t : Fin P.T) (o : Fin t.val → Vec (Coord n) × Vec (Coord n))
    (W : WIdx P.spec n → ℝ) (ξ : AuxRow n) : Vec (Coord n) :=
  (P.queries n).innovation (P.weights n W) (P.prefixInputs n t o)
    (fun _ => embed n (P.spec.outputClass t) (fun i => ξ ⟨P.spec.outputClass t,i⟩)) t

/-- Without any nondegeneracy condition on the prefix, the fixed-prefix innovation is standard. -/
theorem fixedInnovation_law (t : Fin P.T) (hn : ∀ c, 0 < n c)
    (o : Fin t.val → Vec (Coord n) × Vec (Coord n)) :
    let c := P.spec.outputClass t
    let μξ : Measure (AuxRow n) := Measure.pi fun _ => gaussianReal 0 1
    MeasurePreserving (fun z : (WIdx P.spec n → ℝ) × AuxRow n =>
        P.classRestrict n c (P.fixedInnovation n t o z.1 z.2))
      ((law P.spec n).prod μξ) (Programs.stdPi (n c)) := by
  let c := P.spec.outputClass t
  let h := P.prefixInputs n t o
  let Q := P.queries n
  let u := Q.unit h t
  let S := Q.prev t true
  let V := P.oppositeProjector n t o
  let A : Matrix (Fin (n c)) (Fin (n c)) ℝ := Matrix.of fun i j => V ⟨c,i⟩ ⟨c,j⟩
  let μξ : Measure (AuxRow n) := Measure.pi fun _ => gaussianReal 0 1
  let ξ (z : AuxRow n) (i : Fin (n c)) := z ⟨c,i⟩
  let f (W : WIdx P.spec n → ℝ) := Real.sqrt (Q.width (Q.key t)) •
    Queries.mv (Q.orient (P.weights n W) t) u
  have hξ := auxiliary_class_law n c
  change MeasurePreserving (fun z : (WIdx P.spec n → ℝ) × AuxRow n =>
    P.classRestrict n c (P.fixedInnovation n t o z.1 z.2)) ((law P.spec n).prod μξ) (Programs.stdPi (n c))
  by_cases hu : u=0
  · have he : (fun z : (WIdx P.spec n → ℝ) × AuxRow n =>
          P.classRestrict n c (P.fixedInnovation n t o z.1 z.2)) = ξ ∘ Prod.snd := by
      funext z i
      simp [fixedInnovation,Queries.innovation,u,h,Q,S,classRestrict,embed,hu,c,ξ]
    rw [he]
    exact hξ.comp measurePreserving_snd
  have hSym : V.transpose=V := ((Q.orientedProjector_spec h (P.spec.mat t) (!(P.spec.tr t)) t).1)
  have hId : V*V=V := ((Q.orientedProjector_spec h (P.spec.mat t) (!(P.spec.tr t)) t).2.1)
  have hAS : A.transpose=A := by
    ext i j
    exact congrFun (congrFun hSym ⟨c,i⟩) ⟨c,j⟩
  have hAI : A*A=A := by
    ext i j
    have h := congrFun (congrFun hId ⟨c,i⟩) ⟨c,j⟩
    rw [Matrix.mul_apply,Fintype.sum_sigma,sum_eq_single c] at h
    · exact h
    · intro b _ hb
      refine sum_eq_zero fun l _ => ?_
      have hz : V ⟨c,i⟩ ⟨b,l⟩ = 0 := P.oppositeProjector_support n t o _ _ (Or.inr hb)
      rw [hz,zero_mul]
    · simp
  have hRestrict (v : Vec (Coord n)) :
      P.classRestrict n c (Queries.project S (Q.unit h) v) = A.mulVec (P.classRestrict n c v) := by
    have hS : S = Q.orientedHistory (P.spec.mat t) (!(P.spec.tr t)) t := by
      have ht : Q.prev t true = Q.orientedHistory (Q.key t) (!(Q.tr t)) t := by
        simpa only [if_true] using Q.prev_eq_orientedHistory t true
      exact ht
    rw [hS,← Q.orientedProjector_mulVec]
    funext i
    simp only [classRestrict,Queries.mv,WithLp.ofLp_toLp,Matrix.mulVec_apply_eq_sum,Fintype.sum_sigma]
    rw [sum_eq_single c]
    · rfl
    · intro b _ hb
      exact sum_eq_zero fun j _ => by
        rw [show Q.orientedProjector h (P.spec.mat t) (!(P.spec.tr t)) t ⟨c,i⟩ ⟨b,j⟩ =
          0 from P.oppositeProjector_support n t o _ _ (Or.inr hb),zero_mul]
    · simp
  have hProd : MeasurePreserving (fun z : (WIdx P.spec n → ℝ) × AuxRow n =>
      (P.classRestrict n c (f z.1),ξ z.2)) ((law P.spec n).prod μξ)
      ((Programs.stdPi (n c)).prod (Programs.stdPi (n c))) :=
    (P.raw_query_unit_law n t hn u (Q.norm_unit_of_ne_zero h t hu)
      (fun i hi => P.prefixUnit_support n t o t i hi)).prod hξ
  have hFinal := (gaussian_projection_completion (n c) A hAS hAI).comp hProd
  have heq (W : (WIdx P.spec n → ℝ) × AuxRow n) :
      (1-A).mulVec (P.classRestrict n c (f W.1))+A.mulVec (ξ W.2) =
        P.classRestrict n c (P.fixedInnovation n t o W.1 W.2) := by
    change (1-A).mulVec (P.classRestrict n c (f W.1))+A.mulVec (ξ W.2) =
      P.classRestrict n c (P.fixedInnovation n t o W.1 W.2)
    have he : P.classRestrict n c (embed n c (ξ W.2)) = ξ W.2 := by
      funext i
      simp [classRestrict,embed]
    have hLin (x y z : Vec (Coord n)) : P.classRestrict n c (x-y+z) =
        P.classRestrict n c x-P.classRestrict n c y+P.classRestrict n c z := by
      rfl
    unfold fixedInnovation Queries.innovation
    have hu' : (P.queries n).unit (P.prefixInputs n t o) t ≠ 0 := hu
    simp only [if_neg hu']
    change _ = P.classRestrict n c (f W.1-Queries.project S (Q.unit h) (f W.1)+
      Queries.project S (Q.unit h) (embed n c (ξ W.2)))
    rw [hLin,hRestrict,hRestrict,he,Matrix.sub_mulVec,Matrix.one_mulVec]
  rw [← funext heq]
  exact hFinal

end TensorEngine.VardimReal.BetaStar.Program
