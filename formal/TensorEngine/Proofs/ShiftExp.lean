import TensorEngine.Generated.ShiftExp

namespace TensorEngine

theorem shift_activation_lipschitz_identity_holds : shift_activation_lipschitz_identity := by
  rcases activation_derivative_sups_identity_holds with ⟨ht, hs, hi, hg⟩
  exact ⟨⟨ht.1, ht.2.2⟩, ⟨hs.1, hs.2.2⟩, ⟨hi.1, hi.2.2⟩, ⟨hg.1, hg.2.2⟩⟩

end TensorEngine
