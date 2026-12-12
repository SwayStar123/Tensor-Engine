/- Soundness of a coefficient's verdict (`Core/Verdict.lean`): a coefficient it certifies is lexicographically maximal,
   in its closure's bound order and without pins, over the certificate's rows and over its masked LP, every row of
   which is `0 ≤ 0` or a listed row whose rejection is none (`Proofs/Core/Cert.lean` adds the recipe's rows). -/
import TensorEngine.Core.Verdict
import TensorEngine.Proofs.Solver

namespace TensorEngine.Core.Cert

open TensorEngine.Solver

/-- A call keeps every claim premise except the two forward premises at a use shown independent. -/
theorem restsOn_iff (c : Cert) (op : Nat) (claims : List String) (claim premise : String) :
    (claim, premise) ∈ restsOn c op claims ↔ (claim, premise) ∈ claimRests c op claims ∧
      ¬(c.indep.getD op false = true ∧ (premise = "random forward independence" ∨ premise = "vanishing Z-dot")) := by
  simp only [restsOn, List.mem_filter, Bool.not_eq_true', ← Bool.not_eq_true, Bool.and_eq_true,
    List.contains_iff_mem, independentPremises, List.mem_cons, List.not_mem_nil, or_false]

/-- Each row of a masked LP is `0 ≤ 0` or the row at its index, whose rejection is `none`. -/
theorem masked_row (rows : List Row) (errs : List (Option String)) (i : Nat) (r : Row)
    (h : (masked rows errs)[i]? = some r) : r = ⟨[], 0⟩ ∨ (rows[i]? = some r ∧ errs[i]? = some none) := by
  simp only [masked, List.getElem?_map, List.getElem?_zip_eq_some, Option.map_eq_some_iff] at h
  obtain ⟨⟨r', e⟩, ⟨hr, he⟩, rfl⟩ := h
  cases e with
  | none => exact Or.inr ⟨hr, he⟩
  | some _ => exact Or.inl rfl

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
    certificate LP and over its masked LP, and `recipe` is none. -/
theorem verdict_none_lexMax (c : Cert) (errs : List (Option String)) (recipe : Option String) (k : Nat)
    (h : verdict c errs recipe k = none) :
    let lp := sub c (masked c.lp.rows errs) k
    LexMax c.lp.rows [] lp.order (fun i => ((c.lp.at i : ℚ) : ℝ)) ∧
      LexMax lp.rows [] lp.order (fun i => ((c.lp.at i : ℚ) : ℝ)) ∧ recipe = none := by
  intro lp
  unfold verdict at h
  split at h
  · simp at h
  · rename_i hv
    have hchk : check lp = true ∧ recipe = none := by
      dsimp only at h
      split at h
      · exact ⟨by assumption, h⟩
      · split at h
        · simp at h
        · split at h <;> simp at h
    have hmask : LexMax lp.rows lp.pins lp.order (fun i => ((lp.at i : ℚ) : ℝ)) :=
      lp_certificate_identity_holds lp hchk.1
    refine ⟨⟨violated_none c.lp hv, fun j hj y hy hfix => ?_⟩, hmask, hchk.2⟩
    exact hmask.2 j hj y (feasible_masked c.lp.rows errs y hy) hfix

/-- More rows `x*` satisfies keep it lexicographically maximal. -/
theorem lexMax_append (rows more : List Row) (order : List Nat) (x : Nat → ℝ) (h : LexMax rows [] order x)
    (hm : Feasible more x) : LexMax (rows ++ more) [] order x := by
  refine ⟨fun r hr => ?_, fun k hk y hy hfix => h.2 k hk y (fun r hr => hy r (List.mem_append_left _ hr)) hfix⟩
  rcases List.mem_append.mp hr with hr | hr
  · exact h.1 r hr
  · exact hm r hr

end TensorEngine.Core.Cert
