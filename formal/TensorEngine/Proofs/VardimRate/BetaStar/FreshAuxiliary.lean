-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.TranscriptInput
import Mathlib.Probability.ProductMeasure

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

/-- An auxiliary coordinate can be separated as a fresh independent factor while retaining every other entry. -/
theorem split_auxiliary_coord {Ω A I : Type*} [MeasurableSpace Ω] [MeasurableSpace A]
    [Fintype I] [DecidableEq I] (μ : Measure Ω) [IsProbabilityMeasure μ] (ν : Measure A) [IsProbabilityMeasure ν] (i : I) :
    MeasurePreserving
      (fun x : Ω × (I → A) => ((x.1,fun j : {j : I // j ≠ i} => x.2 j),x.2 i))
      (μ.prod (Measure.pi fun _ : I => ν))
      ((μ.prod (Measure.pi fun _ : {j : I // j ≠ i} => ν)).prod ν) := by
  let E := {j : I // j = i}
  let F := {j : I // j ≠ i}
  let πE := Measure.pi fun _ : E => ν
  let πF := Measure.pi fun _ : F => ν
  have h : MeasurePreserving
      (fun f : I → A => ((fun j : E => f j),fun j : F => f j))
      (Measure.pi fun _ : I => ν) (πE.prod πF) := by
    convert measurePreserving_piEquivPiSubtypeProd (fun _ : I => ν) (fun j => j = i) using 1
    all_goals first
      | rfl
      | dsimp [πE,πF,E,F]
        congr 1 <;> congr 1 <;> exact Subsingleton.elim _ _
  have hEval := measurePreserving_eval (fun _ : E => ν) ⟨i,rfl⟩
  have hRe : MeasurePreserving
      (fun f : I → A => ((fun j : F => f j),f i)) (Measure.pi fun _ : I => ν) (πF.prod ν) :=
    (Measure.measurePreserving_swap (μ := ν) (ν := πF)).comp
      ((hEval.prod (MeasurePreserving.id πF)).comp h)
  exact (measurePreserving_prodAssoc μ πF ν).symm.comp ((MeasurePreserving.id μ).prod hRe)

namespace Program

variable {C : Type} [Fintype C] [DecidableEq C] (P : Program C) (n : C → ℕ)

/-- The raw auxiliary row at a slot before output-class masking. -/
abbrev AuxRow := Coord n → ℝ

/-- Gaussian row subset selection onto the current output class. -/
theorem auxiliary_class_law (c : C) :
    MeasurePreserving (fun ξ : AuxRow n => fun i : Fin (n c) => ξ ⟨c,i⟩)
      (Measure.pi fun _ : Coord n => gaussianReal 0 1)
      (Measure.pi fun _ : Fin (n c) => gaussianReal 0 1) := by
  let idx (i : Fin (n c)) : Coord n := ⟨c,i⟩
  have hi : Function.Injective idx := fun _ _ h => eq_of_heq (Sigma.mk.inj h).2
  exact ⟨Measurable.of_eval fun i => measurable_pi_apply _, Programs.stdG_map_comp hi⟩

/-- Insert a dummy row at the omitted slot; earlier observations are unchanged. -/
def deleteAux (t : Fin P.T) (x : {j : Fin P.T // j ≠ t} → AuxRow n) (j : Fin P.T) :
    AuxRow n :=
  if hj : j ≠ t then x ⟨j,hj⟩ else 0

theorem deleteAux_measurable (t : Fin P.T) : Measurable (P.deleteAux n t) := by
  refine Measurable.of_eval fun j => ?_
  by_cases hj : j ≠ t
  · simpa only [deleteAux,dif_pos hj] using measurable_pi_apply (⟨j,hj⟩ : {i : Fin P.T // i ≠ t})
  · simpa only [deleteAux,dif_neg hj] using (measurable_const : Measurable fun _ =>
      (0 : AuxRow n))

theorem observations_deleteAux (t : Fin P.T) (x : P.Sample n) :
    P.observations n x.1 (P.noise n (x.1,P.deleteAux n t (fun j => x.2 j))) t =
      P.observations n x.1 (P.noise n x) t := by
  funext i
  have hi : (⟨i.val,i.isLt.trans t.isLt⟩ : Fin P.T) ≠ t :=
    fun h => (Nat.ne_of_lt i.isLt) (congrArg Fin.val h)
  simp only [observations,noise,dif_pos (i.isLt.trans t.isLt),deleteAux,dif_pos hi]

end Program
end TensorEngine.VardimReal.BetaStar
