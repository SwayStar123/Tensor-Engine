/- NETSOR⊤+ with Lipschitz-stable nonlinearities, no rank hypothesis, a.s. at rate n⁻² (`netsor_moment_master_stable_as`,
   from `netsorGenM_master_stable_I`), and its corollaries for the free MLP claims, with no nondegeneracy hypothesis: one SGD step
   (`netsor_mlp_sgd_step_free_as`), T steps (`netsor_mlp_t_steps_free_as`), the executed network from iid weights
   (`netsor_mlp_t_steps_executed_free_as`), the executed one-step network (`netsor_mlp_step_executed_free_as`) and its
   tanh / logistic-loss instance (`netsor_mlp_tanh_logistic_as`). The inputs and moments of the MLP programs are
   `StableLipAt` at every moment vector (`StableMlp`), so `netsor_moment_master_stable_as` applies and gives bad events
   O(n⁻²) at the limit moments `momStar`, which are the limits written in the claims; rank stability, which fails in
   the degenerate cases, is never used. -/
import TensorEngine.Proofs.ProgramsAS.Exec
import TensorEngine.Proofs.ProgramsAS.Stable
import TensorEngine.Proofs.ProgramsAS.StableMlp

open MeasureTheory

noncomputable section

namespace TensorEngine.ProgramsAS

open Programs.GenX (mlpMat mlpTr mlpPhi mlpPsi tMat tTr tPhi tPsi tK outIdx bsz idx_lt_tK dlogistic lip_tanh lip_dtanh
  lip_dlogistic tanh_sq_le_one)

open Rate in
open Programs (matsLaw) in
/-- **NETSOR⊤+ with Lipschitz-stable nonlinearities, no rank hypothesis, almost surely at rate n⁻².** -/
theorem netsor_moment_master_stable_as : TensorEngine.netsor_moment_master_stable_as_identity := by
  intro M mat tr σ φ ψ K hφ hψ
  obtain ⟨h1, h2⟩ := netsorGenM_master_stable_I mat tr σ rateIdeal_invSqRate hφ hψ
  exact ⟨⟨fun f L hf ε hε => h1 f L hf ε hε, fun b hb ε hε => h2 b hb ε hε⟩, fun P W hW hlaw =>
    ⟨fun f L hf => ae_tendsto_of_invSq (μ := fun n => matsLaw M n) (h1 f L hf) P W hW hlaw,
      ae_all_tendsto_of_invSq (K := K) (μ := fun n => matsLaw M n) h2 P W hW hlaw⟩⟩

/-- **One μP SGD step of an MLP with no nondegeneracy hypothesis, rate n⁻² and almost surely (degree-1 tests).** -/
theorem netsor_mlp_sgd_step_free_as : TensorEngine.netsor_mlp_sgd_step_free_as_identity := by
  intro act dact dl ρ s η ha hd hl ⟨B, hB⟩
  have h := netsor_moment_master_stable_as mlpMat mlpTr (fun _ => 1)
    (mlpPhi act dact dl ρ s η) (mlpPsi act dact dl ρ s η) 7
    (fun k _ => stableLipAt_mlpPhi ha hd hB hl ρ s η k _) (fun b _ => stableLipAt_mlpPsi ha hd hB hl ρ s η b _)
  exact ⟨h.1.1, h.1.2, h.2⟩

/-- **T μP SGD steps of an MLP with no nondegeneracy hypothesis, rate n⁻² and almost surely (degree-1 tests).** -/
theorem netsor_mlp_t_steps_free_as : TensorEngine.netsor_mlp_t_steps_free_as_identity := by
  intro act dact dl η T ha hd hl ⟨B, hB⟩
  have h := netsor_moment_master_stable_as (tMat T) (tTr T) (fun _ => 1)
    (tPhi act dact dl η T) (tPsi act dact dl η T) (tK T)
    (fun k _ => stableLipAt_tPhi ha hd hB hl η T k _) (fun b _ => stableLipAt_tPsi ha hd hB hl η T b _)
  exact ⟨h.1.1, h.1.2, h.2⟩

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

/-- **The executed tanh / logistic-loss network from iid weights after one μP SGD step: rate n⁻², and almost surely
    under every coupling of the widths.** An instance of `netsor_mlp_step_executed_free_as`: tanh' = 1 − tanh² is
    bounded (by 1) and Lipschitz. -/
theorem netsor_mlp_tanh_logistic_as : TensorEngine.netsor_mlp_tanh_logistic_as_identity := by
  intro ρ s η
  exact netsor_mlp_step_executed_free_as Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic ρ s η lip_tanh lip_dtanh
    lip_dlogistic ⟨1, fun x => abs_le.2 ⟨by nlinarith [tanh_sq_le_one x], by nlinarith [sq_nonneg (Real.tanh x)]⟩⟩

end TensorEngine.ProgramsAS
