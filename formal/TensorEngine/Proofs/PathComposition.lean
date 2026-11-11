/- Proofs of the generated claim statements of area PathComposition (`TensorEngine/Generated/PathComposition.lean`,
   generated from `tensor_engine/claims/path_composition.py`): when two reaches compose and which monomials a row's RMS²
   holds; the definitions and proofs are in `Proofs/PathComposition/*.lean`. -/
import TensorEngine.Generated.PathComposition
import TensorEngine.Proofs.PathComposition.Family
import TensorEngine.Proofs.PathComposition.Steps

namespace TensorEngine

open PathComposition

theorem affine_join_second_difference_identity_holds : affine_join_second_difference_identity :=
  fun Ψ G H a₀ b₀ a b => affine_join Ψ G H a₀ b₀ a b

theorem affine_compose_second_difference_identity_holds : affine_compose_second_difference_identity :=
  fun Φ F a₀ b₀ a b h => affine_comp Φ F a₀ b₀ a b h

theorem join_guard_tight_identity_holds : join_guard_tight_identity :=
  ⟨mul_join, square_after_sum, fun a b ha hb hab => normalise_after_sum a b ha hb hab⟩

theorem product_steps_second_difference_identity_holds : product_steps_second_difference_identity :=
  fun Ψ P Q x₀ y₀ f g T a₀ b₀ a b => product_steps Ψ P Q x₀ y₀ f g T a₀ b₀ a b

theorem coupled_steps_second_difference_identity_holds : coupled_steps_second_difference_identity :=
  fun a b => ⟨coupled_one_step a b, coupled_two_steps a b⟩

theorem family_containment_identity_holds : family_containment_identity :=
  fun _ _ A G C hG hA => containment A G C hG hA

theorem atom_family_enumeration_identity_holds : atom_family_enumeration_identity :=
  fun _ => mem_atomFamily

end TensorEngine
