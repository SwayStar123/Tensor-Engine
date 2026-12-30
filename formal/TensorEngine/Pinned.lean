/- The read-quantity marker of a claim's sides statement (`Generated/Sides/`): the identity. `#check_credits` derives
   the claim's credited side from the relations a marked quantity concludes (`Proofs/Core/CreditCheck.lean`). -/
namespace TensorEngine.Pinned

/-- The quantity the engine's reading of a claim is about. -/
abbrev read {α : Sort u} (q : α) : α := q

end TensorEngine.Pinned
