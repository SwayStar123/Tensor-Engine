/- Soundness of the derivation certificate checker (`Core/Cert.lean`), its LP layer: a coefficient the report certifies
   is lexicographically maximal over its LP, every row of which is `0 ≤ 0` or a certificate row whose justification
   checked (`rowError` none). What a checked justification means (a replayed term equals the rule model's term at
   every point: the linearity guard's commuting lemma) is the open obligation of
   `docs/research/derivation_certificates.md`. -/
import TensorEngine.Core.Cert
import TensorEngine.Proofs.Solver

namespace TensorEngine.Core.Cert

open TensorEngine.Solver

/-- A certified coefficient's LP is lexicographically maximal at the certificate's point. -/
theorem verdict_none_lexMax (c : Cert) (errs : List (Option String)) (k : Nat) (h : verdict c errs k = none) :
    let lp := sub c (masked c.lp.rows errs) k
    LexMax lp.rows lp.pins lp.order (fun i => ((lp.at i : ℚ) : ℝ)) := by
  intro lp
  apply lp_certificate_identity_holds
  unfold verdict at h
  dsimp only at h
  split at h
  · assumption
  · split at h <;> simp at h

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
    ∃ r w, c.lp.rows[i]? = some r ∧ c.whys[i]? = some w ∧ rowError c (c.calls.map replay) r w = none := by
  simp only [errors, List.getElem?_map, List.getElem?_zip_eq_some, Option.map_eq_some_iff] at h
  obtain ⟨⟨r, w⟩, ⟨hr, hw⟩, he⟩ := h
  exact ⟨r, w, hr, hw, he⟩

end TensorEngine.Core.Cert
