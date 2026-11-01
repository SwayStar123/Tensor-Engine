/- The a.s. corollaries of the free MLP claims, with no nondegeneracy hypothesis: one SGD step
   (`netsor_mlp_sgd_step_free_as`), T steps (`netsor_mlp_t_steps_free_as`), the executed network from iid weights
   (`netsor_mlp_t_steps_executed_free_as`) and the executed one-step network (`netsor_mlp_step_executed_free_as`). The
   inputs and moments of the MLP programs are `StableLipAt` at every moment
   vector (`StableMlp`), so `netsorGenM_master_stable_I` gives bad events O(n⁻²) at the limit moments `momStar`, which
   are the limits written in the claims; rank stability, which fails in the degenerate cases, is never used. -/
import TensorEngine.Proofs.ProgramsAS.Exec
import TensorEngine.Proofs.ProgramsAS.Stable

open MeasureTheory

noncomputable section

namespace TensorEngine.ProgramsAS

open Programs.GenX (mlpMat mlpTr mlpPhi mlpPsi tMat tTr tPhi tPsi tK outIdx bsz idx_lt_tK)

/-- **One μP SGD step of an MLP with no nondegeneracy hypothesis, rate n⁻² and almost surely (degree-1 tests).** -/
theorem netsor_mlp_sgd_step_free_as : TensorEngine.netsor_mlp_sgd_step_free_as_identity := by
  intro act dact dl ρ s η ha hd hl ⟨B, hB⟩
  obtain ⟨h1, h2⟩ := netsorGenM_master_stable_I mlpMat mlpTr (fun _ => 1) rateIdeal_invSqRate
    (φ := mlpPhi act dact dl ρ s η) (ψ := mlpPsi act dact dl ρ s η) (K := 7)
    (fun k _ => stableLipAt_mlpPhi ha hd hB hl ρ s η k _) (fun b _ => stableLipAt_mlpPsi ha hd hB hl ρ s η b _)
  exact ⟨fun f L hf ε hε => h1 f L hf ε hε, fun b hb ε hε => h2 b hb ε hε, fun P W hW hlaw =>
    ⟨fun f L hf => ae_tendsto_of_invSq (μ := fun n => Programs.matsLaw 5 n) (h1 f L hf) P W hW hlaw,
      ae_all_tendsto_of_invSq (K := 7) (μ := fun n => Programs.matsLaw 5 n) h2 P W hW hlaw⟩⟩

/-- **T μP SGD steps of an MLP with no nondegeneracy hypothesis, rate n⁻² and almost surely (degree-1 tests).** -/
theorem netsor_mlp_t_steps_free_as : TensorEngine.netsor_mlp_t_steps_free_as_identity := by
  intro act dact dl η T ha hd hl ⟨B, hB⟩
  obtain ⟨h1, h2⟩ := netsorGenM_master_stable_I (tMat T) (tTr T) (fun _ => 1) rateIdeal_invSqRate
    (φ := tPhi act dact dl η T) (ψ := tPsi act dact dl η T) (K := tK T)
    (fun k _ => stableLipAt_tPhi ha hd hB hl η T k _) (fun b _ => stableLipAt_tPsi ha hd hB hl η T b _)
  exact ⟨fun f L hf ε hε => h1 f L hf ε hε, fun b hb ε hε => h2 b hb ε hε, fun P W hW hlaw =>
    ⟨fun f L hf => ae_tendsto_of_invSq (μ := fun n => Programs.matsLaw (tK T + 1) n) (h1 f L hf) P W hW hlaw,
      ae_all_tendsto_of_invSq (K := tK T) (μ := fun n => Programs.matsLaw (tK T + 1) n) h2 P W hW hlaw⟩⟩

/-- **The executed network from iid weights along T μP SGD steps with no nondegeneracy hypothesis: rate n⁻², and almost
    surely under every coupling of the networks.** -/
theorem netsor_mlp_t_steps_executed_free_as : TensorEngine.netsor_mlp_t_steps_executed_free_as_identity := by
  intro act dact dl η T ha hd hl ⟨B, hB⟩
  have hrate := (netsor_mlp_t_steps_free_as.{0} act dact dl η T ha hd hl ⟨B, hB⟩).2.1
  exact executed_as ha hd hl (T := T) (η := η)
    fun t ht => hrate (outIdx T t) (idx_lt_tK T (by unfold bsz; omega) ht).le

/-- **The executed one-step network from iid weights, for any act, act', ℓ' with the free hypotheses: rate n⁻², and
    almost surely under every coupling of the networks.** -/
theorem netsor_mlp_step_executed_free_as : TensorEngine.netsor_mlp_step_executed_free_as_identity := by
  intro act dact dl ρ s η ha hd hl ⟨B, hB⟩
  exact step_as ha hd hl ρ s η
    ((netsor_mlp_sgd_step_free_as.{0} act dact dl ρ s η ha hd hl ⟨B, hB⟩).2.1 7 le_rfl)

end TensorEngine.ProgramsAS
