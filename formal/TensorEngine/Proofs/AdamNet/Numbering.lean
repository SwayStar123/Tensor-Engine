/- The numbering of a net's finite label type by a rank, ties broken by `Fintype.equivFin`. -/
import TensorEngine.Proofs.AdamNet.Defs
import TensorEngine.Proofs.AttentionLimit.Classes

noncomputable section

namespace TensorEngine.Programs.AdamNet

/-- Instructions numbered by rank first. -/
def numbering {Tag : Type} [Fintype Tag] (rk : Tag → ℕ) : AttnNet.Numbering Tag :=
  AttnNet.Numbering.ofKey rk (enc := fun a => (Fintype.equivFin Tag a : ℕ))
    (Fin.val_injective.comp (Fintype.equivFin Tag).injective)

@[simp] lemma numbering_rk {Tag : Type} [Fintype Tag] (rk : Tag → ℕ) : (numbering rk).rk = rk := rfl

end TensorEngine.Programs.AdamNet

end
