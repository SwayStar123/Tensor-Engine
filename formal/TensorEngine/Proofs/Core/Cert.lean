/- Soundness of the derivation certificate checker (`Core/Cert.lean`), its LP layer: a coefficient the strict report
   (`whatIf = false`) certifies is lexicographically maximal, in its closure's bound order and without pins, over the
   certificate's listed rows (masked ones included: `x*` satisfies them all), and its bound rests on its masked LP,
   every row of which is `0 ≤ 0` or a listed row whose justification checked (`rowError` none). Not proved: that the
   listed rows are all the derivation's (completeness), and that a checked replay is the rule model's term at every
   point (`Proofs/Core/Replay.lean` proves replay commutes with substitution on `Expr.substFrag`; the link from
   `rowError` none to it is open). -/
import TensorEngine.Core.Cert
import TensorEngine.Proofs.Solver

namespace TensorEngine.Core.Cert

open TensorEngine.Solver

/-- Each row of a masked LP is `0 ≤ 0` or the row at its index, whose rejection is `none`. -/
theorem masked_row (rows : List Row) (errs : List (Option String)) (i : Nat) (r : Row)
    (h : (masked rows errs)[i]? = some r) : r = ⟨[], 0⟩ ∨ (rows[i]? = some r ∧ errs[i]? = some none) := by
  simp only [masked, List.getElem?_map, List.getElem?_zip_eq_some, Option.map_eq_some_iff] at h
  obtain ⟨⟨r', e⟩, ⟨hr, he⟩, rfl⟩ := h
  cases e with
  | none => exact Or.inr ⟨hr, he⟩
  | some _ => exact Or.inl rfl

/-- A row's rejection is `none` exactly where its justification checks. -/
theorem errors_none (c : Cert) (i : Nat) (h : (errors c)[i]? = some none) :
    ∃ r w, c.lp.rows[i]? = some r ∧ c.whys[i]? = some w ∧ rowError c (replays c) r w = none := by
  simp only [errors, List.getElem?_map, List.getElem?_zip_eq_some, Option.map_eq_some_iff] at h
  obtain ⟨⟨r, w⟩, ⟨hr, hw⟩, he⟩ := h
  exact ⟨r, w, hr, hw, he⟩

/-- A point satisfying every row satisfies the masked rows. -/
theorem feasible_masked (rows : List Row) (errs : List (Option String)) (x : Nat → ℝ) (hx : Feasible rows x) :
    Feasible (masked rows errs) x := by
  intro r hr
  obtain ⟨i, hi⟩ := List.mem_iff_getElem?.mp hr
  rcases masked_row rows errs i r hi with rfl | ⟨hr', _⟩
  · simp [evalR]
  · exact hx r (List.mem_of_getElem? hr')

/-- No row `violated` finds: `x*` satisfies every row. -/
theorem violated_none (lp : Certificate) (h : violated lp = none) :
    Feasible lp.rows (fun i => ((lp.at i : ℚ) : ℝ)) := by
  intro r hr
  have hle : Solver.eval r.form lp.at ≤ r.bound := by simpa using List.findIdx?_eq_none_iff.mp h r hr
  rw [evalR_cast]
  exact_mod_cast hle

/-- A certified coefficient: `x*` is lexicographically maximal, in its closure's order and without pins, over the whole
    certificate LP and over its masked LP. -/
theorem verdict_none_lexMax (c : Cert) (errs : List (Option String)) (k : Nat) (h : verdict c errs k = none) :
    let lp := sub c (masked c.lp.rows errs) k
    LexMax c.lp.rows [] lp.order (fun i => ((c.lp.at i : ℚ) : ℝ)) ∧
      LexMax lp.rows [] lp.order (fun i => ((c.lp.at i : ℚ) : ℝ)) := by
  intro lp
  unfold verdict at h
  split at h
  · simp at h
  · rename_i hv
    have hchk : check lp = true := by
      dsimp only at h
      split at h
      · assumption
      · split at h
        · simp at h
        · split at h <;> simp at h
    have hmask : LexMax lp.rows lp.pins lp.order (fun i => ((lp.at i : ℚ) : ℝ)) :=
      lp_certificate_identity_holds lp hchk
    refine ⟨⟨violated_none c.lp hv, fun j hj y hy hfix => ?_⟩, hmask⟩
    exact hmask.2 j hj y (feasible_masked c.lp.rows errs y hy) hfix

/-- The headline: a coefficient the strict report certifies (`verdict` none over `errors`, `whatIf` false) is
    lexicographically maximal over the listed rows in its closure's order, without pins, and the LP its bound rests on
    has only `0 ≤ 0` rows and listed rows whose justification checked. -/
theorem certified (c : Cert) (_strict : c.whatIf = false) (k : Nat) (h : verdict c (errors c) k = none) :
    let lp := sub c (masked c.lp.rows (errors c)) k
    LexMax c.lp.rows [] lp.order (fun i => ((c.lp.at i : ℚ) : ℝ)) ∧
      LexMax lp.rows [] lp.order (fun i => ((c.lp.at i : ℚ) : ℝ)) ∧
      ∀ (i : Nat) (r : Row), lp.rows[i]? = some r → r = ⟨[], 0⟩ ∨
        (c.lp.rows[i]? = some r ∧ ∃ w, c.whys[i]? = some w ∧ rowError c (replays c) r w = none) := by
  intro lp
  obtain ⟨hall, hmask⟩ := verdict_none_lexMax c (errors c) k h
  refine ⟨hall, hmask, fun i r hr => ?_⟩
  rcases masked_row c.lp.rows (errors c) i r hr with h0 | ⟨hr', he⟩
  · exact Or.inl h0
  · obtain ⟨r', w, hr'', hw, hok⟩ := errors_none c i he
    rw [hr''] at hr'
    cases hr'
    exact Or.inr ⟨hr'', w, hw, hok⟩

end TensorEngine.Core.Cert

namespace TensorEngine.Rules

/-- Planted case of `Expr.specialize`'s `orElse` guard (no generated rule's first operand compares, so no certificate
    plant reaches it): a first operand comparing an unknown is refused, an untainted one specialises. -/
private def orElseRefused (a : Expr) : Bool :=
  let env : Env := { op := { kind := "" }, xs := [], p := Option.none, ctx := {} }
  match ((Expr.orElse a .unit |>.specialize env false []).run ([], [])).run {} with
  | .error m => m == "an orElse's first operand compares an unknown"
  | .ok _ => false

#guard orElseRefused (.maxOf (.var .sigma))
#guard !orElseRefused (.var .sigma)

end TensorEngine.Rules
