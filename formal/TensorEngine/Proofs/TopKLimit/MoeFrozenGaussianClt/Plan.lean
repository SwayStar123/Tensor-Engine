import TensorEngine.Proofs.TopKLimit.MoeFrozenGaussianClt.Encode
import TensorEngine.Proofs.TopKLimit.MoeFrozenGaussianClt.Restore
import TensorEngine.Proofs.TopKLimit.MoeFrozenGaussianClt.Early

/-! B6 planning branch only. Construct ONE vector of moments from ONE draw, not independent
limits for individual branches. Frozen selection sets are arbitrary, not necessarily reachable.
No strict-cutoff theorem, Adam hypothesis, or interchange of width and time limits. -/

namespace TensorEngine
open TopKLimit TopKLimit.B6
/-- P420 Astra §2 (SGD) [S, assembly]; P422 exact zero pivots and P423 probe derivatives
are handled upstream. Project one joint live CLT, then identify its first centers and contrasts. -/
theorem moe_frozen_gaussian_clt_identity_holds : moe_frozen_gaussian_clt_identity := by
  classical
  intro T B N act dact ddact φ dφ ddφ hs η dl ddl hl xs
  obtain ⟨x, hx, hout⟩ := logit_columns (T := T) (N := N) hs hl η xs
  obtain ⟨p, read, pack, hm, hp, he⟩ := compile_columns x hx
  obtain ⟨R, hR⟩ := live_clt p
  obtain ⟨S, hS⟩ := project_field p read pack hm hp
    (fun _ w i => frozenLogit act dact φ dφ η dl xs w i)
    (measurable_field hs hl η xs) (fun n w i => (he n w i).trans (hout i n _)) hR
  let a := fun A t b e => p.star (read (A,t,b,e))
  have hc : MoeGaussianCLT act dact φ dφ η dl xs a S := hS
  exact ⟨a, S, hc, early_identification hs hl hc⟩
end TensorEngine
