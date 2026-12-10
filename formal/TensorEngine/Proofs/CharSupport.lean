/- Proof of the CharSupport claim (`tensor_engine/claims/char_support.py`): `Proofs/Core/Support.lean`'s
   `check_sound`, `check_average` and `check_expectation`, and CX0 and D2 as witnesses. -/
import TensorEngine.Generated.CharSupport

namespace TensorEngine

open TensorEngine.Core.Support

theorem c2_character_support_identity_holds : c2_character_support_identity := by
  refine ⟨fun prog a b I h hI pair => ⟨check_sound h I hI pair, fun N hN => check_average h I hI pair hN⟩,
    fun prog a b N pair Ω _ μ I φ h hN hI hφ hflip hint => check_expectation h pair hN μ I hI φ hφ hflip hint,
    ⟨_, rfl, ?_, ⟨fun _ => 1, fun _ => 1, fun _ => AddMonoidHom.mul, fun _ _ => 0⟩, fun k hk => ?_, ?_⟩,
    _, rfl, ?_, ⟨fun _ => 2, fun _ => 1, fun _ => AddMonoidHom.mul,
      fun k xs => if k = 5 then xs.sum ^ 3 else xs.sum ^ 2⟩, fun k hk => ?_, ?_⟩
  · have certified : (match check [.gen 0, .gen 1, .num 1, .lin [(1, 2), (1, 0)], .lin [(1, 2), (1, 1)], .mul 3 4,
        .lin [(1, 5), (-1, 2)], .const] 6 7 with | .ok b => b | .error _ => false) = true := by decide +kernel
    revert certified
    generalize check _ 6 7 = r
    rcases r with _ | _ | _ <;> simp
  · simp only [List.length_cons, List.length_nil] at hk
    interval_cases k <;> trivial
  · simp [values, value]
    norm_num
  · have certified : (match check [.gen 0, .gen 1, .const, .bil 1 2, .even 2 [3], .odd 2 [3], .bil 0 3, .bil 0 4,
        .mul 6 5, .lin [(1, 7), (-1, 8)]] 6 9 with | .ok b => b | .error _ => false) = true := by decide +kernel
    revert certified
    generalize check _ 6 9 = r
    rcases r with _ | _ | _ <;> simp
  · simp only [List.length_cons, List.length_nil] at hk
    have neg : ∀ xs : List ℚ, (xs.map Neg.neg).sum = -xs.sum := fun xs => by
      induction xs <;> simp_all [add_comm]
    interval_cases k <;> simp [Interp.Parity, neg, Even.neg_pow]
    intro xs
    ring
  · simp [values, value]
    norm_num

end TensorEngine
