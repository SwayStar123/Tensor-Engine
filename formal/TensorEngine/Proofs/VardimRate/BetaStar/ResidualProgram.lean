import TensorEngine.Proofs.VardimRate.BetaStar.AdaptiveProgramResidual
import TensorEngine.Proofs.VardimRate.BetaStar.InnovationPairLaw
import TensorEngine.Proofs.VardimRate.BetaStar.TranscriptInnovation

open MeasureTheory ProbabilityTheory
open scoped Matrix InnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [DecidableEq C] (P : Program C) (n : C → ℕ)

/-- The exact Gaussian innovations are independent of the entire observed prefix. -/
theorem innovation_law (p q : ℕ) (hp : P.Valid p q) (hn : ∀ c, 0 < n c)
    (t : Fin P.T) :
    let c := P.spec.outputClass t
    let g := fun x : P.Sample n => fun i : Fin (n c) => (P.G n x t).ofLp ⟨c, i⟩
    Measurable g ∧ (P.sampleLaw n).map g = (Measure.pi fun _ : Fin (n c) => gaussianReal 0 1) ∧
      IndepFun g (fun x => P.observations n x.1 (P.noise n x) t) (P.sampleLaw n) := by
  let c := P.spec.outputClass t
  let μ := P.sampleLaw n
  let g (x : P.Sample n) := P.classRestrict n c (P.G n x t)
  let o (x : P.Sample n) := P.observations n x.1 (P.noise n x) t
  have ho : Measurable o := P.observations_measurable n p q hp t.isLt.le
  obtain ⟨f,hf,he⟩ := P.innovation_observed n p q hp t
  have hG : Measurable (fun x => P.G n x t) := by
    rw [funext he]
    exact hf.comp (P.observations_measurable n p q hp t.isLt)
  have hg : Measurable g := by
    refine Measurable.of_eval fun i => ?_
    let j : Coord n := ⟨c,i⟩
    change Measurable (fun x : P.Sample n => (P.G n x t).ofLp j)
    exact ((measurable_pi_apply j).comp (WithLp.measurable_ofLp 2 _)).comp hG
  have hJoint : μ.map (fun x => (o x,g x)) = (μ.map o).prod (Programs.stdPi (n c)) :=
    P.innovation_observation_joint_law n p q hp hn t (P.residual_law n p q hp hn t t.isLt.le)
  haveI : IsProbabilityMeasure μ := by unfold μ Program.sampleLaw; infer_instance
  haveI : IsProbabilityMeasure (μ.map o) := (Measure.isProbabilityMeasure_map_iff ho.aemeasurable).2 inferInstance
  have hMarg := congrArg (Measure.map Prod.snd) hJoint
  rw [Measure.map_map measurable_snd (ho.prodMk hg),measurePreserving_snd.map_eq] at hMarg
  change μ.map g = Programs.stdPi (n c) at hMarg
  change Measurable g ∧ μ.map g = Programs.stdPi (n c) ∧ IndepFun g o μ
  refine ⟨hg,hMarg,?_⟩
  apply IndepFun.symm
  apply (indepFun_iff_map_prod_eq_prod_map_map ho.aemeasurable hg.aemeasurable).2
  rw [hMarg]
  exact hJoint

end TensorEngine.VardimReal.BetaStar.Program
