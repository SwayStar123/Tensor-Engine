/- Soundness of the lookup-input fact checker (`Core/Lookup.lean`): `selects` holds exactly where the op's input 0 is a
   graph input (no op of the bound graph produces it) of a lookup encoding, the hypothesis of claim `linear_lookup`
   (a one-hot input, which the declared encoding states); and every rule call the certificate checker replays
   (`Core/CertData.lean`'s `fieldsOf`) reads that decision, whatever the op line, the assumptions or the call set.
   A sign update acts on a one-hot input by one term (`sign_update_onehot`), the fact `Core/Attained.lean`'s
   `oneHotUpdate` reads. -/
import TensorEngine.Core.CertData
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Basic.Real.Sign

namespace TensorEngine.Core.Lookup

theorem selects_iff (produced : String → Bool) (ins encs : List String) :
    selects produced ins encs = true ↔
      ∃ t e, ins.head? = some t ∧ encs.head? = some e ∧ produced t = false ∧ e ∈ encodings := by
  cases ins <;> cases encs <;> simp [selects]

/-- A sign update `dW = rho * sign G` acting on the one-hot input `e_J` is output `i`'s update `rho * sign (G i J)`:
    one term, nothing to cancel. -/
theorem sign_update_onehot {m n : Nat} (G : Fin m → Fin n → ℝ) (rho : ℝ) (J : Fin n) (i : Fin m) :
    ∑ j, rho * Real.sign (G i j) * (if j = J then 1 else 0) = rho * Real.sign (G i J) := by
  simp

/-- Its magnitude is exactly `|rho|` wherever the gradient entry is nonzero. -/
theorem sign_update_onehot_abs {m n : Nat} (G : Fin m → Fin n → ℝ) (rho : ℝ) (J : Fin n) (i : Fin m)
    (h : G i J ≠ 0) :
    |∑ j, rho * Real.sign (G i j) * (if j = J then 1 else 0)| = |rho| := by
  rw [sign_update_onehot]
  rcases lt_or_gt_of_ne h with h | h
  · simp [Real.sign_of_neg h]
  · simp [Real.sign_of_pos h]

end TensorEngine.Core.Lookup

namespace TensorEngine.Core.Cert

open TensorEngine.Rules

theorem callFields_selects (c : Cert) (g : GOp) (call : Call) (factor aa : String) :
    Protocol.bool (callFields c g call factor aa) "selects" = Lookup.selects (produced c) g.ins g.encs := by
  by_cases h : Lookup.selects (produced c) g.ins g.encs <;>
    simp [callFields, h, Protocol.bool, Protocol.str, Protocol.lookupField]

/-- A replayed call's fields read `selects` as `Lookup.selects` decides it on the bound graph. -/
theorem fieldsOf_selects (c : Cert) (k : Nat) (call : Call) (g : GOp) (f : Protocol.Fields) (own : Own)
    (h : fieldsOf c k call = .ok (g, f, own)) :
    Protocol.bool f "selects" = Lookup.selects (produced c) g.ins g.encs := by
  unfold fieldsOf at h
  simp only [bind, Except.bind, pure, Except.pure] at h
  repeat' split at h
  all_goals first
    | (simp only [reduceCtorEq] at h)
    | (cases h; exact callFields_selects ..)

end TensorEngine.Core.Cert
