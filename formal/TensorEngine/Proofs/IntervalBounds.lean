/- Proofs of area IntervalBounds (`Generated/IntervalBounds.lean`): the core lemmas are in `IntervalBounds/`. -/
import TensorEngine.Generated.IntervalBounds
import TensorEngine.Proofs.IntervalBounds.Box
import TensorEngine.Proofs.IntervalBounds.Dag

namespace TensorEngine

theorem maxplus_box_bound_identity_holds : maxplus_box_bound_identity := by
  unfold maxplus_box_bound_identity
  intro ι κ _ J hJ c a u l
  exact ⟨fun _ hl hu => IntervalBounds.maxPlus_le_box J hJ c a hl hu,
    fun hlu => IntervalBounds.exists_maxPlus_eq_box J hJ c a hlu⟩

theorem maxplus_node_sound_identity_holds : maxplus_node_sound_identity := by
  unfold maxplus_node_sound_identity
  intro ι κ _ J hJ C c a u l r rv hv hr hrule hpos hneg
  exact IntervalBounds.isBigO_box J hJ C c a u l r rv hv hr hrule hpos hneg

theorem maxplus_dag_sound_identity_holds : maxplus_dag_sound_identity := by
  unfold maxplus_dag_sound_identity
  intro N κ src J hJ C c a u l r hdag hr hsrc hrule hpost hlow
  exact IntervalBounds.isBigO_of_postFixed src J hJ C c a u l r hdag hr hsrc hrule hpost hlow

end TensorEngine
