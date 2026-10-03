/- Proofs of the generated claim statements of area TrainedStack (`TensorEngine/Generated/TrainedStack.lean`, generated
   from `tensor_engine/claims/trained_stack.py`). One `<claim>_identity_holds` per claim. Lemmas under `Proofs/TrainedStack/`. -/
import TensorEngine.Generated.TrainedStack
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.TrainedStack.Witness

open MeasureTheory ProbabilityTheory

namespace TensorEngine

theorem muon_step_opbound_identity_holds : muon_step_opbound_identity :=
  fun _ _ _ _ _ _ _ _ _ _ h hε ht ηm hη N ω => Rules.TrainedDeep.muonStep_opBound h hε ht ηm hη N ω

theorem prenorm_muon_trained_alpha_one_identity_holds : prenorm_muon_trained_alpha_one_identity :=
  fun _ _ hr _ _ _ _ _ _ _ M Lb H0 hM Ze Za Zb Zo hg hinde hlawe hinda hlawa hindb hlawb hindo hlawo =>
    Rules.TrainedDeep.prenorm_trained_one_muon_natural hr H0 hM hg hinde hlawe hinda hlawa hindb hlawb hindo hlawo

theorem prenorm_muon_trained_alpha_half_sym_identity_holds : prenorm_muon_trained_alpha_half_sym_identity :=
  fun _ _ hr _ _ _ _ _ _ _ M Lb H0 hM Ze Za Zb Zo hg hmeas hsym hme hma hmb hmo hinde hlawe hinda hlawa hindb hlawb
      hindo hlawo =>
    Rules.TrainedDeep.prenorm_trained_half_muon_sym_natural hr H0 hM hg hme hma hmb hmo hinde hlawe hinda hlawa hindb
      hlawb hindo hlawo hmeas hsym

theorem prenorm_muon_trained_nonvacuous_identity_holds : prenorm_muon_trained_nonvacuous_identity :=
  ⟨Rules.TrainedDeep.Witness.witness_one_muon.1, Rules.TrainedDeep.Witness.witness_half_muon.1⟩

end TensorEngine
