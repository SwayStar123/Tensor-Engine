/- Proofs of the generated claim statements of area Blocks (`TensorEngine/Generated/Blocks.lean`, generated from
   `tensor_engine/claims/blocks.py`). One `<claim>_identity_holds` per claim;
   `TensorEngine/Axioms/Blocks.lean` checks they use no `sorry`.

   The lemmas (`Proofs/Blocks/`): `Defs` (block programs: dimension classes, fixed-size coordinate blocks, the
   dense executed program), `Embed` (the exact embedding into the square NETSOR⊤+ program of `Programs.GenX`: D²
   square instructions per block instruction, assembled by summing over the input channels), `PL`
   (pseudo-Lipschitz transport), `Meas` (measurability), `Law` (the dense weights are a marginal of the embedded
   iid family), `Block` (the resampling law, the master theorem and the moments). -/
import TensorEngine.Generated.Blocks
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.Blocks.Block

open MeasureTheory ProbabilityTheory

namespace TensorEngine

theorem block_embedding_exact_identity_holds : block_embedding_exact_identity := by
  intro D S m Ws k
  exact Blocks.emb_eq_dense S m Ws k

theorem block_resample_law_identity_holds : block_resample_law_identity := by
  intro D S h m K
  exact Blocks.block_resample_law S h m K

theorem block_master_theorem_identity_holds : block_master_theorem_identity := by
  intro D S hPL K hRS f hf ε hε
  exact Blocks.block_master S hPL K hRS f hf ε hε

theorem block_moments_identity_holds : block_moments_identity := by
  intro D S hPL K hRS b hb ε hε
  exact Blocks.block_moments S hPL K hRS hb ε hε

theorem block_master_free_identity_holds : block_master_free_identity := by
  intro D S hPL hMF K f hf ε hε
  exact Blocks.block_master_free S hPL hMF K f hf ε hε

end TensorEngine
