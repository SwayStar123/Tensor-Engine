/- Proof of the joint frozen-logit CLT for regular update maps. -/
import TensorEngine.Generated.TopKLimit
import TensorEngine.Proofs.TopKLimit.MoeFrozenGaussianClt.Encode
import TensorEngine.Proofs.TopKLimit.MoeFrozenGaussianClt.Restore

namespace TensorEngine
open TopKLimit TopKLimit.FrozenClt

/-- Joint frozen-logit CLT under an abstract regular update map. -/
theorem moe_frozen_gaussian_clt_identity_holds : moe_frozen_gaussian_clt_identity := by
  classical
  intro T B N o ho act dact ddact φ dφ ddφ hs dl ddl hl xs
  obtain ⟨x, hx, hout⟩ := logit_columns (T := T) (N := N) hs hl ho xs
  obtain ⟨p, read, pack, hm, hp, he⟩ := compile_columns x hx
  obtain ⟨R, hR⟩ := live_clt p
  obtain ⟨S, hS⟩ := project_field p read pack hm hp
    (fun _ w i => frozenLogit act dact φ dφ o dl xs w i)
    (measurable_field hs hl ho xs) (fun n w i => (he n w i).trans (hout i n _)) hR
  let a := fun A t b e => p.star (read (A, t, b, e))
  have hc : MoeGaussianCLT act dact φ dφ o dl xs a S := hS
  exact ⟨a, S, hc⟩
end TensorEngine
