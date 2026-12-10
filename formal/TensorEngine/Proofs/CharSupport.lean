/- Proof of the CharSupport claim (`tensor_engine/claims/char_support.py`): `Proofs/Core/Support.lean`'s
   `check_sound` and `check_average`, and CX0 as the witness. -/
import TensorEngine.Generated.CharSupport

namespace TensorEngine

open TensorEngine.Core.Support

theorem c2_character_support_identity_holds : c2_character_support_identity := by
  refine ⟨fun prog a b I h hI pair => ⟨check_sound h I hI pair, fun N hN => check_average h I hI pair hN⟩,
    _, rfl, ?_, ⟨fun _ => 1, fun _ => 1, fun _ => AddMonoidHom.mul, fun _ _ => 0⟩, fun k hk => ?_, ?_⟩
  · have certified : (match check [.gen 0, .gen 1, .num 1, .lin [(1, 2), (1, 0)], .lin [(1, 2), (1, 1)], .mul 3 4,
        .lin [(1, 5), (-1, 2)], .const] 6 7 with | .ok b => b | .error _ => false) = true := by decide +kernel
    revert certified
    generalize check _ 6 7 = r
    rcases r with _ | _ | _ <;> simp
  · simp only [List.length_cons, List.length_nil] at hk
    interval_cases k <;> trivial
  · simp [values, value]
    norm_num

end TensorEngine
