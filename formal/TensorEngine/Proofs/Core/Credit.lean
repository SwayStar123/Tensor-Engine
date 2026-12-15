/- Soundness of the credit decision (`Core/Credit.lean`): in the strict check, every claim a row of a certified
   coefficient's LP reads is credited by the table for the row's side, each of its own conditions a premise of the row stated for
   the row's ops and undecided. Relative to the table's declared sides and conditions, `rowSide`, and the row's claims list
   (`checkRow`'s `read.1`) holding every claim its check relies on (for a replay, its `used`: the claims
   `usedExpr` counts, a superset of those the engine logs; that it holds every claim a row rests on is not mechanised); a row reading no claim is vacuously credited. -/
import TensorEngine.Proofs.Core.Cert

namespace TensorEngine.Core.Cert

open TensorEngine.Generated

/-- Row `r`, justified by `w`, checks and every claim it reads (a reading no claim carries aside) has a credit table
    entry, exact or of the row's side, whose own conditions are stated, undecided premises of the row. -/
def Credited (c : Cert) (rs : List Replay) (r : Solver.Row) (w : Why) : Prop :=
  ∃ read, checkRow c rs r w = .ok read ∧ ∀ name ∈ read.1, readingsAt.any (·.1 == name) = false →
    ∃ cr ∈ credits, cr.claim = name ∧ (cr.side = .exact ∨ cr.side = rowSide c w) ∧
      ∀ cond ∈ cr.conditions, cond ∈ read.2.1 ∧ conditionStated c (rowOps c w) cond = true

theorem uncredited_sound {c : Cert} (h : c.whatIf = []) {w : Why} {read : Read} (hu : uncredited c w read = none)
    {name : String} (hn : name ∈ read.1) (hr : readingsAt.any (·.1 == name) = false) :
    ∃ cr ∈ credits, cr.claim = name ∧ (cr.side = .exact ∨ cr.side = rowSide c w) ∧
      ∀ cond ∈ cr.conditions, cond ∈ read.2.1 ∧ conditionStated c (rowOps c w) cond = true := by
  have hf := List.findSome?_eq_none_iff.mp hu name hn
  have ha : c.accepts s!"credit {name}" = false := (accepts_strict h _).1
  simp only [hr, ha, Bool.or_false, Bool.false_eq_true, ite_false, Option.map_eq_none_iff] at hf
  unfold creditFault at hf
  dsimp only at hf
  split at hf
  · rename_i cr hcr
    have hp := List.find?_some hcr
    simp only [Bool.and_eq_true, Generated.Credit.fits, Bool.or_eq_true, beq_iff_eq, Option.isNone_iff_eq_none,
      conditionFault, Option.map_eq_none_iff, List.find?_eq_none] at hp
    obtain ⟨⟨hname, hside⟩, hcond⟩ := hp
    refine ⟨cr, List.mem_of_find?_eq_some hcr, hname, hside, fun cond hc => ?_⟩
    simpa using hcond cond hc
  · rename_i hnone
    exfalso
    split at hf
    · rename_i cr hcr
      have hfit := List.find?_some hcr
      have hmem := List.mem_of_find?_eq_some hcr
      rw [List.mem_filter] at hmem
      have := List.find?_eq_none.mp hnone cr hmem.1
      simp only [Bool.and_eq_true, hmem.2, hfit, Option.isNone_iff_eq_none, true_and, not_true_eq_false] at this
      simp [this] at hf
    · simp at hf

/-- In the strict check a row `rowError` passes is `Credited`. -/
theorem rowError_credited {c : Cert} (h : c.whatIf = []) {rs : List Replay} {r : Solver.Row} {w : Why}
    (he : rowError c rs r w = none) : Credited c rs r w := by
  unfold rowError at he
  split at he
  · rename_i read hread
    exact ⟨read, hread, fun name hn hr => uncredited_sound h he hn hr⟩
  · simp [(accepts_strict h _).1] at he

/-- The credit half of the headline (`certified`): in the strict check, every row of the LP a certified coefficient's
    bound rests on is `0 ≤ 0` or a listed row that is `Credited`. -/
theorem certified_credited (c : Cert) (h : c.whatIf = []) (k : Nat) {why : Nat → Option Rejection}
    (hv : verdict c (splitsOf c (replays c)) (errors c) (unmet c) why k = none) (i : Nat) (r : Solver.Row)
    (hr : (sub c (splitsOf c (replays c)) (masked c.lp.rows (errors c)) k).rows[i]? = some r) :
    r = ⟨[], 0⟩ ∨ ∃ w, c.whys[i]? = some w ∧ Credited c (replays c) r w := by
  obtain ⟨_, _, _, _, _, _, _, _, hrows⟩ := (certified c k hv).2
  rcases hrows i r hr with h0 | ⟨_, w, hw, he⟩
  · exact .inl h0
  · exact .inr ⟨w, hw, rowError_credited h he⟩

end TensorEngine.Core.Cert
