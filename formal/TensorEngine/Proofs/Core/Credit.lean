/- Soundness of the credit decision (`Core/Credit.lean`): in the strict check, every claim a row of a certified
   coefficient's LP reads is credited by the table for the side it is pinned to (`reread`: a moment alternative's claims)
   or else the row's, each of its own conditions a premise of the row stated for the row's ops and undecided. Relative to the table's declared sides and conditions, `rowSide`, and the row's claims list
   (`checkRow`'s `read.1`) holding every claim its check relies on (for a replay, its `used`: the claims
   `usedExpr` counts, a superset of those the engine logs; that it holds every claim a row rests on is not mechanised); a row reading no claim is vacuously credited. -/
import TensorEngine.Proofs.Core.Cert

namespace TensorEngine.Core.Cert

open TensorEngine.Generated

/-- Row `r`, justified by `w`, checks and every claim it reads (a reading no claim carries aside: `readingsAt`,
    `claimlessReadings`) has a credit table
    entry, exact or of the side the claim is pinned to, else the row's, whose own conditions are stated, undecided
    premises of the row. -/
def Credited (c : Cert) (rs : List Replay) (r : Solver.Row) (w : Why) : Prop :=
  ∃ read, checkRow c rs r w = .ok read ∧ ∀ name pin, (name, pin) ∈ read.1 → readingsAt.any (·.1 == name) = false →
    claimlessReadings.contains name = false →
    ∃ cr ∈ credits, cr.claim = name ∧ (cr.side = .exact ∨ cr.side = pin.getD (rowSide c w)) ∧
      ∀ cond ∈ cr.conditions, cond ∈ read.2.1.map (·.premise) ∧ conditionStated c (rowOps c w) cond = true

theorem uncredited_sound {c : Cert} (h : c.whatIf = []) {w : Why} {read : Read} (hu : uncredited c w read = none)
    {name : String} {pin : Option Side} (hn : (name, pin) ∈ read.1) (hr : readingsAt.any (·.1 == name) = false)
    (hl : claimlessReadings.contains name = false) :
    ∃ cr ∈ credits, cr.claim = name ∧ (cr.side = .exact ∨ cr.side = pin.getD (rowSide c w)) ∧
      ∀ cond ∈ cr.conditions, cond ∈ read.2.1.map (·.premise) ∧ conditionStated c (rowOps c w) cond = true := by
  have hf := List.findSome?_eq_none_iff.mp hu (name, pin) hn
  have ha : c.accepts s!"credit {name}" = false := (accepts_strict h _).1
  simp only [hr, hl, ha, Bool.or_false, Bool.false_eq_true, ite_false, Option.map_eq_none_iff] at hf
  unfold creditFault at hf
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
    exact ⟨read, hread, fun _ _ hn hr hl => uncredited_sound h he hn hr hl⟩
  · simp [(accepts_strict h _).1] at he

/-- In the strict check every masked row is `0 ≤ 0` or a listed row that is `Credited`: the credit half of the headlines
    (`certified`, `certified_ub`), whatever LP is read over the masked rows. -/
theorem masked_credited (c : Cert) (h : c.whatIf = []) (i : Nat) (r : Solver.Row)
    (hr : (masked c.lp.rows (errors c))[i]? = some r) :
    r = ⟨[], 0⟩ ∨ ∃ w, c.whys[i]? = some w ∧ Credited c (replays c) r w := by
  rcases masked_row c.lp.rows (errors c) i r hr with h0 | ⟨hr', he⟩
  · exact .inl h0
  · obtain ⟨r', w, hr'', hw, hok⟩ := errors_none c i he
    rw [hr''] at hr'
    cases hr'
    exact .inr ⟨w, hw, rowError_credited h hok⟩

end TensorEngine.Core.Cert
