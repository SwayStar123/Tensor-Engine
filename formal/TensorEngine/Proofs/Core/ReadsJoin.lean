/- Two readers' reads joined, the two runs' records combined, a loss input's seed (`Proofs/Core/Reads.lean`). -/
import TensorEngine.Proofs.Core.ReadsCount

namespace TensorEngine.Core.Reads

/-! ### Joins and seeds -/

/-- Two readers' reads of one tensor: the join describes their union. -/
theorem join_sound {a b : Reads} {dims : List String} {n : Nat} {Ea Eb : Set Entry} (ha : a.Covers dims n Ea)
    (hb : b.Covers dims n Eb) : (join a b).Covers dims n (Ea ∪ Eb) := by
  sorry

/-- `index_maps.reads`'s record: the run at every length and the eventual run, both describing the read at a shape
    both hold at, combine into a record describing it. -/
theorem combine_sound {p c : Reads} {dims : List String} {n : Nat} {E : Set Entry} (hp : p.Covers dims n E)
    (hc : c.Covers dims n E) : (combine p c).Covers dims n E := by
  sorry

/-- A loss input, every entry of which the loss reads. -/
theorem seedAt_sound {fl : Floors} {least : Option CExpr} {sh : Shape} (hF : AtLeast fl sh.ρ) {dims : List String}
    {n : Nat} (hl : match least with | some l => (lower l).valueWith sh.ρ ≤ n | none => n = 1) :
    (Reads.ofFlat (seedAt fl least)).Covers dims n {e | e.1 < n ∧ ∀ d ∈ dims, 0 ≤ e.2 d ∧ e.2 d < 1} := by
  sorry

end TensorEngine.Core.Reads
