-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.FreshAuxiliary
import TensorEngine.Proofs.VardimRate.BetaStar.ProgramSupport
import TensorEngine.Proofs.VardimRate.BetaStar.QueryProjector
import TensorEngine.Proofs.VardimRate.BetaStar.GaussianProjectionCompletion

open MeasureTheory ProbabilityTheory Finset
open scoped Matrix InnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [DecidableEq C] (P : Program C) (n : C → ℕ)

/-- Causal input history reconstructed from observations, with an exact zero suffix. -/
def prefixInputs (t : Fin P.T) (o : Fin t.val → Vec (Coord n) × Vec (Coord n)) (j : ℕ) : Vec (Coord n) :=
  if hj : j ≤ t.val then P.transcriptInput n (fun i : Fin j => o (Fin.castLE hj i)) else 0

theorem prefixInputs_measurable (p q : ℕ) (hp : P.Valid p q) (t : Fin P.T) (j : ℕ) :
    Measurable (fun o => P.prefixInputs n t o j) := by
  unfold prefixInputs
  split
  · rename_i h
    exact (P.transcriptInput_measurable n p q hp (h.trans_lt t.isLt)).comp
      (Measurable.of_eval fun i => measurable_pi_apply _)
  · exact measurable_const

theorem prefixInputs_observations (t : Fin P.T) (x : P.Sample n) (j : ℕ) (hj : j ≤ t.val) :
    P.prefixInputs n t (P.observations n x.1 (P.noise n x) t) j = P.inputs n x.1 j := by
  simp only [prefixInputs,dif_pos hj]
  exact P.transcriptInput_observations n x.1 (P.noise n x) j

theorem prefixInputs_support (t : Fin P.T) (o : Fin t.val → Vec (Coord n) × Vec (Coord n))
    (j : ℕ) (i : Coord n) (hi : i.1 ≠ P.spec.inputClass j) :
    (P.prefixInputs n t o j).ofLp i = 0 := by
  unfold prefixInputs
  split
  · simp [transcriptInput,embed,hi]
  · rfl

/-- Gram–Schmidt stays in the actual input class even on hypothetical observation prefixes. -/
theorem prefixUnit_support (t : Fin P.T) (o : Fin t.val → Vec (Coord n) × Vec (Coord n))
    (j : ℕ) (i : Coord n) (hi : i.1 ≠ P.spec.inputClass j) :
    ((P.queries n).unit (P.prefixInputs n t o) j).ofLp i = 0 := by
  induction j using Nat.strong_induction_on with
  | _ j ih =>
    rw [(P.queries n).unit_eq_normalize]
    simp only [WithLp.ofLp_smul,Pi.smul_apply,WithLp.ofLp_sub,Pi.sub_apply,Queries.project,
      WithLp.ofLp_sum,Finset.sum_apply]
    have hz := P.prefixInputs_support n t o j i hi
    have hs : (∑ s ∈ (P.queries n).prev j false,
        ⟪(P.queries n).unit (P.prefixInputs n t o) s,P.prefixInputs n t o j⟫_ℝ •
          ((P.queries n).unit (P.prefixInputs n t o) s).ofLp i) = 0 := by
      refine sum_eq_zero fun s hs => ?_
      obtain ⟨hlt,hm,ht⟩ := (P.queries n).mem_prev_same.mp hs
      have hc : P.spec.inputClass s = P.spec.inputClass j := by
        change P.spec.mat s = P.spec.mat j at hm
        change P.spec.tr s = P.spec.tr j at ht
        simp only [Spec.inputClass,hm,ht]
      rw [ih s hlt (fun h => hi (h.trans hc)),smul_zero]
    rw [hz,hs,sub_self,smul_zero]

/-- The padded auxiliary/product arrays can be reorganized with the current raw row last. -/
theorem split_sample_fresh (t : Fin P.T) :
    let μ := law P.spec n
    let ν : Measure (AuxRow n) := Measure.pi fun _ => gaussianReal 0 1
    let η := Measure.pi fun _ : {j : Fin P.T // j ≠ t} => ν
    let f := fun x : P.Sample n × (WIdx P.spec n → ℝ) =>
      (((x.1.1,x.2),fun j : {j : Fin P.T // j ≠ t} => x.1.2 j),x.1.2 t)
    MeasurePreserving f ((P.sampleLaw n).prod μ) (((μ.prod μ).prod η).prod ν) := by
  let μ := law P.spec n
  let ν : Measure (AuxRow n) := Measure.pi fun _ => gaussianReal 0 1
  let η := Measure.pi fun _ : Fin P.T => ν
  have h : MeasurePreserving (fun x : P.Sample n × (WIdx P.spec n → ℝ) =>
      ((x.1.1,x.2),x.1.2)) ((μ.prod η).prod μ) ((μ.prod μ).prod η) :=
    (measurePreserving_prodAssoc μ μ η).symm.comp (((MeasurePreserving.id μ).prod
      (Measure.measurePreserving_swap (μ := η) (ν := μ))).comp (measurePreserving_prodAssoc μ η μ))
  exact (split_auxiliary_coord (μ := μ.prod μ) ν t).comp h

end TensorEngine.VardimReal.BetaStar.Program
