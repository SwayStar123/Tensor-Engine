/- The markers of a claim's sides statement (`Generated/Sides/`), each the identity: the quantity read, and a binder a
   stated premise pins. `#check_credits` derives the claim's credited side from the relations a marked quantity
   concludes (`Proofs/Core/CreditCheck.lean`). -/
namespace TensorEngine.Pinned

/-- The quantity the engine's reading of a claim is about. -/
abbrev read {α : Sort u} (q : α) : α := q

/-- The type of a variable `premise`, a premise the engine states wherever it reads the claim, fixes along the scaling
    axes. -/
abbrev setting (premise : String) (α : Sort u) : Sort u := α

end TensorEngine.Pinned
