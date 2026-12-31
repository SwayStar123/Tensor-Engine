/- The parameters the core reads as value-mapped (`CertData.mappedParams`, each use's `GOp.mapped`): exactly those an
   `op` line declares read through a value-changing map at some use (`vmap=1`, traced graph data on a viewed use). A
   parameter no use maps is read at its stored law by every use (`GOp.paramZero`, Spectral, the column carry).
   `parse` passes `mappedParams text` to every op's `gop`, which sets `GOp.mapped` to its parameter's membership (a
   definition, not proved here); `gop` refuses a parameter use without `vmap` and `pview`. -/
import TensorEngine.Core.CertData

namespace TensorEngine.Core.Cert

open TensorEngine.Rules

theorem mappedParams_spec {text p : String} :
    p ∈ mappedParams text ↔ ∃ l ∈ text.splitOn "\n", ∃ f, opFields l = some f ∧
      Protocol.str f "vmap" "0" = "1" ∧ Protocol.str f "pname" "_" = p := by
  unfold mappedParams
  simp only [List.mem_filterMap, Option.bind_eq_some_iff]
  constructor
  · rintro ⟨l, hl, f, hf, h⟩
    by_cases hv : Protocol.str f "vmap" "0" = "1"
    · simp only [hv, beq_self_eq_true, ite_true, Option.some.injEq] at h
      exact ⟨l, hl, f, hf, hv, h⟩
    · simp [hv] at h
  · rintro ⟨l, hl, f, hf, hv, hp⟩
    exact ⟨l, hl, f, hf, by simp [hv, hp]⟩

end TensorEngine.Core.Cert
