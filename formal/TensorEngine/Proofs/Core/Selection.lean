/- Soundness of the core's `injective selection` decision (`Core/Selection.lean`): a term whose every move is of an
   injective kind composes to an injective position map. -/
import TensorEngine.Core.Selection

namespace TensorEngine.Core.Selection

/-- Applying the position maps ``f kind`` of a term's moves one after another is injective where every move's is:
    what `once` decides, for any denotation of the kinds that sends an injective kind to an injective map. -/
theorem once_injective {α : Type} (f : String → α → α) (kinds : List String)
    (hf : ∀ k, injectiveMove k = true → Function.Injective (f k)) (h : once (some kinds) = true) :
    Function.Injective (kinds.foldr (fun k g => f k ∘ g) id) := by
  induction kinds with
  | nil => exact Function.injective_id
  | cons k ks ih =>
    simp only [once, List.all_cons, Bool.and_eq_true] at h
    exact (hf k h.1).comp (ih (by simpa [once] using h.2))

end TensorEngine.Core.Selection
