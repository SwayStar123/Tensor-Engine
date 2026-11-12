/- Proofs of the generated claim statements of area ProgramsModes (`TensorEngine/Generated/ProgramsModes.lean`,
   generated from `tensor_engine/claims/programs_modes.py`). Lemmas under `ProgramsModes/`: `Bridge` (the program as
   the one-class VarDim program, row exchangeability), `Mean` (L^r, one row's mean), `Cond` (conditional means),
   `Dist` (convergence in distribution, one and r rows). -/
import TensorEngine.Generated.ProgramsModes
import TensorEngine.Proofs.ProgramsModes.Cond
import TensorEngine.Proofs.ProgramsModes.Dist

namespace TensorEngine

open ProgramsModes

theorem netsor_general_modes_identity_holds : netsor_general_modes_identity := by
  intro M mat tr σ φ hφ K
  refine ⟨fun n π => rows_exchangeable mat tr σ φ (measurable_phi hφ) π K, fun ψ L p hψ => ⟨fun r hr =>
    (master_lr (mat := mat) (tr := tr) (σ := σ) hφ hψ).2 r hr, fun ε hε => row_mean hφ hψ hε,
    @fun _ mΩ _ _ hW hlaw _ hB => ⟨cond_l1 (mΩ := mΩ) hφ hψ hW hlaw hB,
      fun ⟨_, hC⟩ => cond_ae (mΩ := mΩ) hφ hψ hC hW hlaw hB⟩⟩,
    fun f ε hε => row_dist hφ f hε, fun r f hf hb ε hε => rows_prod hφ hf hb hε⟩

end TensorEngine
