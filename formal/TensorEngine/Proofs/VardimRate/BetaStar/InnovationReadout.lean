-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.InnovationConditional

open MeasureTheory ProbabilityTheory Finset
open scoped Matrix InnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [DecidableEq C] (P : Program C) (n : C → ℕ)

/-- Evaluation of a projected innovation only needs the transcript, the residual blocks and the new auxiliary row. -/
def residualInnovationReadout (t : Fin P.T) (o : Fin t.val → Vec (Coord n) × Vec (Coord n))
    (A : Fin P.spec.M → Matrix (Coord n) (Coord n) ℝ) (ξ : AuxRow n) :
    Fin (n (P.spec.outputClass t)) → ℝ :=
  let h := P.prefixInputs n t o
  let Q := P.queries n
  let u := Q.unit h t
  let z := embed n (P.spec.outputClass t) (fun i => ξ ⟨P.spec.outputClass t,i⟩)
  P.classRestrict n (P.spec.outputClass t)
    (if u = 0 then z else
      Real.sqrt (Q.width (Q.key t)) • Queries.mv (Q.orient A t) u +
        Queries.project (Q.prev t true) (Q.unit h) z)

set_option maxHeartbeats 800000 in
theorem residualInnovationReadout_measurable (p q : ℕ) (hp : P.Valid p q) (t : Fin P.T) :
    Measurable (fun x : ((Fin t.val → Vec (Coord n) × Vec (Coord n)) ×
        (Fin P.spec.M → Matrix (Coord n) (Coord n) ℝ)) × AuxRow n =>
      P.residualInnovationReadout n t x.1.1 x.1.2 x.2) := by
  let Ω := ((Fin t.val → Vec (Coord n) × Vec (Coord n)) ×
        (Fin P.spec.M → Matrix (Coord n) (Coord n) ℝ)) × AuxRow n
  let Q := P.queries n
  let h (x : Ω) := P.prefixInputs n t x.1.1
  let u (x : Ω) := Q.unit (h x) t
  let c := P.spec.outputClass t
  let z (x : Ω) := embed n c (fun i => x.2 ⟨c,i⟩)
  let A (x : Ω) := Q.orient x.1.2 t
  have hHm (j : ℕ) : Measurable fun x : Ω => h x j :=
    (P.prefixInputs_measurable n p q hp t j).comp (measurable_fst.comp measurable_fst)
  have hu : Measurable u := Q.measurable_unit h hHm t
  have hA : Measurable A := by
    unfold A Queries.orient
    split
    · have hTrans : Measurable (Matrix.transpose : Matrix (Coord n) (Coord n) ℝ → _) := by
        refine Measurable.of_eval fun i => Measurable.of_eval fun j => ?_
        change Measurable (fun A : Matrix (Coord n) (Coord n) ℝ => A j i)
        exact (measurable_pi_apply i).comp
          (measurable_pi_apply j : Measurable (fun A : Matrix (Coord n) (Coord n) ℝ => A j))
      exact hTrans.comp ((measurable_pi_apply (Q.key t)).comp (measurable_snd.comp measurable_fst))
    · exact (measurable_pi_apply (Q.key t)).comp (measurable_snd.comp measurable_fst)
  have hz : Measurable z := by
    unfold z embed
    refine (WithLp.measurable_toLp 2 _).comp (Measurable.of_eval fun i => ?_)
    split
    · exact (measurable_pi_apply _).comp measurable_snd
    · exact measurable_const
  have hmv : Measurable fun x : Ω => Queries.mv (A x) (u x) := by
    unfold Queries.mv
    refine (WithLp.measurable_toLp 2 _).comp (Measurable.of_eval fun i => ?_)
    rw [show (fun x : Ω => ((A x) *ᵥ (u x).ofLp) i) =
      fun x => ∑ j, (A x) i j*(u x).ofLp j from funext fun x => Matrix.mulVec_apply_eq_sum _ _ _]
    refine measurable_sum _ fun j _ => ?_
    have he : Measurable (fun A : Matrix (Coord n) (Coord n) ℝ => A i j) :=
      (measurable_pi_apply j).comp
        (measurable_pi_apply i : Measurable (fun A : Matrix (Coord n) (Coord n) ℝ => A i))
    exact (he.comp hA).mul (((measurable_pi_apply j).comp (WithLp.measurable_ofLp 2 _)).comp hu)
  have hproj := Queries.measurable_project (S := Q.prev t true)
    (u := fun (x : Ω) j => Q.unit (h x) j) (fun j _ => Q.measurable_unit h hHm j) hz
  have hcase : Measurable fun x : Ω => if u x=0 then z x else
      Real.sqrt (Q.width (Q.key t)) • Queries.mv (A x) (u x) +
        Queries.project (Q.prev t true) (Q.unit (h x)) (z x) :=
    Measurable.ite (measurableSet_eq_fun hu measurable_const) hz
      ((hmv.const_smul (Real.sqrt (Q.width (Q.key t)))).add hproj)
  exact (Measurable.of_eval fun i => (measurable_pi_apply ⟨c,i⟩).comp
    (WithLp.measurable_ofLp 2 _)).comp hcase

theorem residualInnovationReadout_fixed (t : Fin P.T) (o : Fin t.val → Vec (Coord n) × Vec (Coord n))
    (W : WIdx P.spec n → ℝ) (ξ : AuxRow n) :
    P.residualInnovationReadout n t o
      (fun m => (P.queries n).residual (P.prefixInputs n t o) t m (P.weights n W m)) ξ =
      P.classRestrict n (P.spec.outputClass t) (P.fixedInnovation n t o W ξ) := by
  unfold fixedInnovation
  rw [(P.queries n).innovation_residual_eq]
  rfl

/-- The actual residual readout and fixed-input innovation give the same produced column. -/
theorem fixedInnovation_actual (t : Fin P.T) (x : P.Sample n) :
    P.fixedInnovation n t (P.observations n x.1 (P.noise n x) t) x.1 (x.2 t) = P.G n x t := by
  let o := P.observations n x.1 (P.noise n x) t
  let h := P.prefixInputs n t o
  let h' := P.inputs n x.1
  let Q := P.queries n
  have hEq (r : ℕ) (hr : r ≤ t.val) : h r = h' r := P.prefixInputs_observations n t x r hr
  have hU (r : ℕ) (hr : r ≤ t.val) : Q.unit h r = Q.unit h' r :=
    Q.unit_congr _ _ (fun j hj => hEq j (hj.trans hr))
  have hPr (v : Vec (Coord n)) :
      Queries.project (Q.prev t true) (Q.unit h) v = Queries.project (Q.prev t true) (Q.unit h') v := by
    unfold Queries.project
    refine sum_congr rfl fun j hj => ?_
    rw [hU j (mem_range.mp (mem_filter.mp hj).1).le]
  have hNoise : P.noise n x t = embed n (P.spec.outputClass t)
      (fun i => x.2 t ⟨P.spec.outputClass t,i⟩) := by simp only [noise,dif_pos t.isLt,Fin.eta]
  unfold Q at hU hPr
  unfold fixedInnovation G Queries.innovation
  simp only [show P.prefixInputs n t (P.observations n x.1 (P.noise n x) t) = h from rfl,
    show P.inputs n x.1 = h' from rfl,hU t le_rfl,hPr,hNoise]

end TensorEngine.VardimReal.BetaStar.Program
