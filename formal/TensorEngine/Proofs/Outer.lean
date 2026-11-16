/- Proofs of the generated claim statements of area Outer (`TensorEngine/Generated/Outer.lean`, generated from
   `tensor_engine/claims/outer.py`). One `<claim>_identity_holds` per claim. Lemmas under `Proofs/Programs/Outer/`. -/
import TensorEngine.Generated.Outer

namespace TensorEngine

theorem nexort_language_identity_holds : nexort_language_identity :=
  fun mat tr => ⟨fun σ _r _ψ hψ _n k => Programs.GenX.resampleGen_law mat tr _ (Programs.Outer.meas_xO σ hψ) k,
    fun σ φ ψ _n Ws => ⟨fun c _ _ h' h'' γ => Programs.Outer.gvarsT_embed mat tr σ φ ψ Ws c h' h'' γ,
      fun _c _ h γ => Programs.Outer.gvarsT_embed_even mat tr σ φ ψ Ws h γ,
      fun _ _ hb γ => Programs.Outer.reg_embed_mom mat tr σ φ ψ Ws hb γ⟩⟩

theorem nexort_master_identity_holds : nexort_master_identity :=
  fun _mat _tr _σ _r _ψ _K hψ => ⟨fun hB => Programs.Outer.master_of_momBdd hψ hB,
    fun hone => ⟨Programs.Outer.momBdd_oneOrientation hψ hone, Programs.Outer.master_oneOrientation hψ hone⟩⟩

theorem nexort_tanh_witness_identity_holds : nexort_tanh_witness_identity :=
  ⟨Programs.Outer.kernW_pl, fun _ _ G ha α => Programs.Outer.reg_kernW_one G ha α,
    Programs.Outer.master_oneOrientation Programs.Outer.kernW_pl fun _ _ _ _ _ => rfl⟩

end TensorEngine
