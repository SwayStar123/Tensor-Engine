theorem TensorEngine.bind_ok {ε α β : Type} {a : Except ε α} {f : α → Except ε β} {b : β}
    (h : a >>= f = .ok b) : ∃ x, a = .ok x ∧ f x = .ok b := by
  cases a with
  | error => contradiction
  | ok x => exact ⟨x, rfl, h⟩
