/- Proof of `moe_frozen_gaussian_clt_identity` (`tensor_engine/claims/topk_limit.py`). -/
import TensorEngine.Proofs.TopKLimit.MoeFrozenGaussianClt.Encode
import TensorEngine.Proofs.TopKLimit.MoeFrozenGaussianClt.Restore
import TensorEngine.Proofs.TopKLimit.MoeFrozenGaussianClt.Early

namespace TensorEngine
open TopKLimit TopKLimit.FrozenClt

/-- Joint frozen-logit CLT with the first centers and contrasts identified. -/
theorem moe_frozen_gaussian_clt_identity_holds : moe_frozen_gaussian_clt_identity := by
  classical
  intro T B N act dact ddact φ dφ ddφ hs η dl ddl hl xs
  obtain ⟨x, hx, hout⟩ := logit_columns (T := T) (N := N) hs hl η xs
  obtain ⟨p, read, pack, hm, hp, he⟩ := compile_columns x hx
  obtain ⟨R, hR⟩ := live_clt p
  obtain ⟨S, hS⟩ := project_field p read pack hm hp
    (fun _ w i => frozenLogit act dact φ dφ η dl xs w i)
    (measurable_field hs hl η xs) (fun n w i => (he n w i).trans (hout i n _)) hR
  let a := fun A t b e => p.star (read (A, t, b, e))
  have hc : MoeGaussianCLT act dact φ dφ η dl xs a S := hS
  exact ⟨a, S, hc, early_identification hs hl hc⟩
end TensorEngine
