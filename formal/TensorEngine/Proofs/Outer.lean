/- Proofs of the generated claim statements of area Outer (`TensorEngine/Generated/Outer.lean`, generated from
   `tensor_engine/claims/outer.py`). One `<claim>_identity_holds` per claim. Lemmas under `Proofs/Programs/Outer/`. -/
import TensorEngine.Generated.Outer
import TensorEngine.Proofs.Programs.Outer.MomBdd
import TensorEngine.Proofs.Programs.Outer.Witness

namespace TensorEngine

theorem nexort_language_identity_holds : nexort_language_identity :=
  fun mat tr => ⟨fun σ _r _ψ hψ _n k => Programs.GenX.resampleGen_law mat tr _ (Programs.Outer.meas_xO σ hψ) k,
    fun σ φ ψ _n Ws => ⟨fun c _ _ h' h'' γ => Programs.Outer.gvarsT_embed mat tr σ φ ψ Ws c h' h'' γ,
      fun _c _ h γ => Programs.Outer.gvarsT_embed_even mat tr σ φ ψ Ws h γ,
      fun _ _ hb γ => Programs.Outer.reg_embed_mom mat tr σ φ ψ Ws hb γ⟩⟩

theorem nexort_master_identity_holds : nexort_master_identity :=
  fun _mat _tr _σ _r _ψ K hψ => ⟨Programs.Outer.momBdd_xO hψ K, Programs.Outer.master_xO hψ K⟩

theorem nexort_witness_identity_holds : nexort_witness_identity :=
  ⟨Programs.Outer.kernW_pl, fun _ _ G ha α => Programs.Outer.reg_kernW_one G ha α,
    fun _ _ G ha α => Programs.Outer.reg_kernW_two G ha α, fun K b u => Programs.Outer.frz_kernW_pos K b u,
    (Programs.Outer.master_xO Programs.Outer.kernW_pl 3).2.2⟩

end TensorEngine
