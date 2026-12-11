-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.ObservedAction
import TensorEngine.Proofs.VardimRate.BetaStar.TranscriptInput

open MeasureTheory

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [DecidableEq C] (P : Program C) (n : C → ℕ)

/-- Innovations are Borel functions of the enlarged transcript, so the innovation filtration is smaller. -/
theorem innovation_observed (p q : ℕ) (hp : P.Valid p q) (t : Fin P.T) :
    ∃ f : (Fin (t.val+1) → Vec (Coord n) × Vec (Coord n)) → Vec (Coord n),
      Measurable f ∧ ∀ x, P.G n x t = f (P.observations n x.1 (P.noise n x) (t.val+1)) := by
  let O := Fin (t.val+1) → Vec (Coord n) × Vec (Coord n)
  let h (o : O) (s : ℕ) := if hs : s ≤ t.val then
    P.transcriptInput n (fun i : Fin s => o (Fin.castLE (hs.trans (Nat.le_succ _)) i))
    else 0
  let y (o : O) (s : ℕ) := if hs : s ≤ t.val then (o ⟨s,Nat.lt_succ_of_le hs⟩).1 else 0
  let ξ (o : O) (s : ℕ) := if hs : s ≤ t.val then (o ⟨s,Nat.lt_succ_of_le hs⟩).2 else 0
  have hh (s : ℕ) : Measurable fun o => h o s := by
    unfold h
    split
    · rename_i hs
      exact (P.transcriptInput_measurable n p q hp (hs.trans_lt t.isLt)).comp
        (Measurable.of_eval fun j => measurable_pi_apply _)
    · exact measurable_const
  have hy (s : ℕ) : Measurable fun o => y o s := by
    unfold y
    split
    · exact measurable_fst.comp (measurable_pi_apply _)
    · exact measurable_const
  have hξ (s : ℕ) : Measurable fun o => ξ o s := by
    unfold ξ
    split
    · exact measurable_snd.comp (measurable_pi_apply _)
    · exact measurable_const
  refine ⟨fun o => (P.queries n).observedInnovation (h o) (y o) (ξ o) t,
    (P.queries n).measurable_observedInnovation h y ξ hh hy hξ t, ?_⟩
  intro x
  let o := P.observations n x.1 (P.noise n x) (t.val+1)
  have he (s : ℕ) (hs : s ≤ t.val) : h o s = P.inputs n x.1 s := by
    simp only [h,dif_pos hs]
    change P.transcriptInput n (P.observations n x.1 (P.noise n x) s) = _
    exact P.transcriptInput_observations n x.1 (P.noise n x) s
  have ho (s : ℕ) (hs : s ≤ t.val) : y o s = P.outputs n x.1 s := by
    simp only [y,dif_pos hs,o,observations]
  have haux : ξ o t = P.noise n x t := by simp only [ξ,dif_pos le_rfl,o,observations]
  change P.G n x t = (P.queries n).observedInnovation (h o) (y o) (ξ o) t
  rw [(P.queries n).observedInnovation_congr _ (P.inputs n x.1) _ (P.outputs n x.1)
    _ (P.noise n x) t he ho haux]
  exact ((P.queries n).observedInnovation_correct (P.weights n x.1)
    (P.inputs n x.1) (P.noise n x) t).symm

end TensorEngine.VardimReal.BetaStar.Program
