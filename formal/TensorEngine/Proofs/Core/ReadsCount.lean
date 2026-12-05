/- The count arithmetic the read analysis's certainty rests on (`Proofs/Core/Reads.lean` gives the model). -/
import TensorEngine.Proofs.Core.Reads

namespace TensorEngine.Core.Reads

/-! ### The count arithmetic -/

theorem eval_of_inClass {e : CExpr} (h : e.inClass = true) (ρ : String → Int) : e.eval ρ = some (e.valueWith ρ) := by
  sorry

/-- An expression of the class is nondecreasing in every free count. -/
theorem valueWith_mono {e : CExpr} (h : e.inClass = true) {ρ ρ' : String → Int} (hle : ∀ i, ρ i ≤ ρ' i) :
    e.valueWith ρ ≤ e.valueWith ρ' := by
  sorry

/-- `lower` of any expression is nondecreasing in every free count. -/
theorem lower_mono (e : CExpr) {ρ ρ' : String → Int} (hle : ∀ i, ρ i ≤ ρ' i) :
    (lower e).valueWith ρ ≤ (lower e).valueWith ρ' := by
  sorry

/-- `lower` of a span is at most the extent it stands for. -/
theorem lower_le_extent {sh : Shape} {e : CExpr} (he : (Span.expr e).Plain) {n : Nat} (h : sh.Has (.expr e) n) :
    (lower e).valueWith sh.ρ ≤ n := by
  sorry

/-- An expression of the class never exceeds its limit. -/
theorem valueWith_le_limit {e : CExpr} (h : e.inClass = true) {L : Int} (hL : e.limit = .fin L)
    (ρ : String → Int) : e.valueWith ρ ≤ L := by
  sorry

/-- `atLeast` at floors `fl` holds at every shape whose free counts are at least their floors. -/
theorem floorCmp_atLeast {ev : Bool} {fl : Floors} {e : CExpr} {c : Int} (h : (floorCmp ev fl).atLeast e c = true)
    {ρ : String → Int} (hF : AtLeast fl ρ) : c ≤ (lower e).valueWith ρ := by
  sorry

/-- `values` at floors `fl` lists every value at most `b` the expression takes there. -/
theorem floorCmp_values {ev : Bool} {fl : Floors} {e : CExpr} {b : Int} {vs : List Int}
    (h : (floorCmp ev fl).values e b = some vs) {ρ : String → Int} (hF : AtLeast fl ρ) (hb : e.valueWith ρ ≤ b) :
    e.valueWith ρ ∈ vs := by
  sorry

theorem atLeastAt_sound {F : Nat} {e : CExpr} {c : Int} (h : atLeastAt F e c = true) {sh : Shape}
    (hF : AtLeast (fun _ => F) sh.ρ) (he : (Span.expr e).Plain) {n : Nat} (hn : sh.Has (.expr e) n) : c ≤ n := by
  sorry

end TensorEngine.Core.Reads
