/- Proofs of the generated RatesGeneral claims (`Generated/RatesGeneral.lean`, from `claims/rates_general.py`): one
   `<claim>_identity_holds` each, built from the lemmas under `Proofs/RatesGeneral/` (the `RatesGen` constants, the
   tail and regularity calculi, `netsor_master_rate`, the T-step SGD program, witnesses, `rate_to_width`). -/
import TensorEngine.Generated.RatesGeneral
import TensorEngine.Proofs.RatesGeneral.Train
import TensorEngine.Proofs.RatesGeneral.TrainWitness
import TensorEngine.Proofs.RatesGeneral.Width
import TensorEngine.Proofs.RatesGeneral.Witness

open MeasureTheory ProbabilityTheory

namespace TensorEngine

theorem netsor_master_rate_identity_holds : netsor_master_rate_identity :=
  fun mat tr σ φ ψ K cφ cψ lam Θ => RatesGen.netsor_master_rate mat tr σ φ ψ K cφ cψ lam Θ

theorem netsor_limit_param_bound_identity_holds : netsor_limit_param_bound_identity :=
  fun mat tr σ φ ψ K cφ cψ lam hφ hψ hlam hpiv =>
    RatesGen.netsor_limit_param_bound mat tr σ φ ψ K cφ cψ lam hφ hψ hlam hpiv

theorem netsor_mlp_t_steps_rate_identity_holds : netsor_mlp_t_steps_rate_identity :=
  fun _ _ _ _ _ _ _ ha hd hl ha0 hdb hl0 => RatesGen.netsor_mlp_t_steps_rate ha hd hl ha0 hdb hl0

theorem netsor_mlp_t_steps_rate_witness_identity_holds : netsor_mlp_t_steps_rate_witness_identity :=
  RatesGen.netsor_mlp_t_steps_rate_witness_hyps

theorem netsor_master_rate_witness_identity_holds : netsor_master_rate_witness_identity :=
  let h := fun Θ => RatesGen.netsor_master_rate_witness_hyps Θ 3
  ⟨(h 0).1, fun Θ => ⟨(h Θ).2.1, (h Θ).2.2.1⟩, (h 0).2.2.2⟩

theorem rate_to_width_identity_holds : rate_to_width_identity :=
  fun μ X xs r F δ => RatesGen.rate_to_width μ X xs r F δ

theorem mse_window_identity_holds : mse_window_identity :=
  ⟨fun μ X hX xs F M n hxs hF h => RatesGen.mse_to_width μ X hX xs F M n hxs hF h,
    fun μ s X hX x M w n hw h => RatesGen.mse_minkowski μ s X hX x M w n hw h⟩

end TensorEngine
