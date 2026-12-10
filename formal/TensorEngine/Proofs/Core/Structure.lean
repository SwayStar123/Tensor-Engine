/- Soundness of the update-structure decision (`Core/Structure.lean`): `Desc.decide` answers exactly the structure
   `Spec` relates a descriptor to, whose readings off the defaults rest on the facts proving them (SOAP's unit rank-one
   step, `rotated_rank_one`; the balanced sign outer product, `balanced_rank_one_sign`; the balanced step's rank bound,
   `balanced_diagonal`); and a certificate's replay reads that structure for a parameter with an `xf` line whatever its
   `st` entry, and does not count it decided by the engine. -/
import TensorEngine.Core.Cert
import TensorEngine.Proofs.Calculus
import TensorEngine.Proofs.UpdateNorms

namespace TensorEngine.Core.Structure

open TensorEngine.Rules

/-- The structure of each transform (`calculus.Transform.structure`): an orthogonalised step of rank one aligned, of
    more directions flat; SOAP flat two-sided off rank one, aligned in the gradient's own eigenbases unblocked (its step
    on a rank-one gradient the unit u vᵀ), else sign-like; the balanced step on a rank-one gradient aligned from
    2k + 3 normalisations (the sign outer product), else of rank one (flat), on more terms sign-like. -/
inductive Spec : Desc → Kind → Prop
  | plain : Spec .plain .aligned
  | elementwise : Spec .elementwise .sign
  | spectralOne : Spec (.spectral Cap.one) .aligned
  | spectralFlat (cap : Cap) : cap ≠ Cap.one → Spec (.spectral cap) .flat
  | rotatedFlat (sl sr : Rat) (b : Bool) (cap : Cap) : cap ≠ Cap.one → Spec (.rotated true true sl sr b cap) .flat
  | rotatedUnit : rotated_rank_one_own_eigenbasis_sign_step_is_unit_rank_one →
      Spec (.rotated true true 0 0 false Cap.one) .aligned
  | rotatedSign (l r : Bool) (sl sr : Rat) (b : Bool) (cap : Cap) : ¬(l = true ∧ r = true ∧ cap ≠ Cap.one) →
      ¬(l = true ∧ r = true ∧ sl = 0 ∧ sr = 0 ∧ b = false) → Spec (.rotated l r sl sr b cap) .sign
  | balancedSign (n : Nat) : Spec (.balanced false n) .sign
  | balancedOuter (k : Nat) : balanced_rank_one_sign_rank_one_step_is_sign_outer_product →
      Spec (.balanced true (2 * k + 3)) .aligned
  | balancedRank (n : Nat) : (∀ k, n ≠ 2 * k + 3) → balanced_diagonal_step_rank_at_most_gradient_rank →
      Spec (.balanced true n) .flat

theorem signOuter_iff (n : Nat) : signOuter n = true ↔ ∃ k, n = 2 * k + 3 := by
  simp only [signOuter, signIterations, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq]
  constructor
  · intro ⟨h1, h2⟩
    exact ⟨(n - 3) / 2, by omega⟩
  · rintro ⟨k, rfl⟩
    omega

theorem Desc.decide_sound : ∀ d : Desc, Spec d d.decide
  | .plain => .plain
  | .elementwise => .elementwise
  | .spectral cap => by
    by_cases h : cap = Cap.one
    · subst h
      simpa [Desc.decide] using Spec.spectralOne
    · simpa [Desc.decide, h] using Spec.spectralFlat cap h
  | .rotated l r sl sr b cap => by
    by_cases hf : l = true ∧ r = true ∧ cap ≠ Cap.one
    · obtain ⟨rfl, rfl, hc⟩ := hf
      simpa [Desc.decide, rotatedFlat, hc] using Spec.rotatedFlat sl sr b cap hc
    · by_cases ho : l = true ∧ r = true ∧ sl = 0 ∧ sr = 0 ∧ b = false
      · obtain ⟨rfl, rfl, rfl, rfl, rfl⟩ := ho
        obtain rfl : cap = Cap.one := Classical.byContradiction fun hc => hf ⟨rfl, rfl, hc⟩
        simpa [Desc.decide, rotatedFlat, ownEigenbases] using
          Spec.rotatedUnit rotated_rank_one_own_eigenbasis_sign_step_is_unit_rank_one_holds
      · have h1 : rotatedFlat l r cap = false := by
          cases l <;> cases r <;> simp_all [rotatedFlat]
        have h2 : ownEigenbases l r sl sr b = false := by
          cases l <;> cases r <;> cases b <;> simp_all [ownEigenbases]
        simpa [Desc.decide, h1, h2] using Spec.rotatedSign l r sl sr b cap hf ho
  | .balanced false n => .balancedSign n
  | .balanced true n => by
    by_cases ho : ∃ k, n = 2 * k + 3
    · obtain ⟨k, rfl⟩ := ho
      simpa [Desc.decide, (signOuter_iff _).2 ⟨k, rfl⟩] using
        Spec.balancedOuter k balanced_rank_one_sign_rank_one_step_is_sign_outer_product_holds
    · have h : signOuter n = false := by
        cases hs : signOuter n
        · rfl
        · exact absurd ((signOuter_iff n).1 hs) ho
      simpa [Desc.decide, h] using
        Spec.balancedRank n (fun k hk => ho ⟨k, hk⟩) balanced_diagonal_step_rank_at_most_gradient_rank_holds

theorem Desc.decide_complete {d : Desc} {k : Kind} (h : Spec d k) : d.decide = k := by
  cases h with
  | plain | elementwise | spectralOne | balancedSign => rfl
  | spectralFlat cap hc => simp [Desc.decide, hc]
  | rotatedFlat sl sr b cap hc => simp [Desc.decide, rotatedFlat, hc]
  | rotatedUnit => simp [Desc.decide, rotatedFlat, ownEigenbases]
  | rotatedSign l r sl sr b cap hf ho =>
    cases l <;> cases r <;> cases b <;> simp_all [Desc.decide, rotatedFlat, ownEigenbases]
  | balancedOuter k => simp [Desc.decide, (signOuter_iff _).2 ⟨k, rfl⟩]
  | balancedRank n hn =>
    have h : signOuter n = false := by
      cases hs : signOuter n
      · rfl
      · obtain ⟨k, hk⟩ := (signOuter_iff n).1 hs
        exact absurd hk (hn k)
    simp [Desc.decide, h]

end TensorEngine.Core.Structure

namespace TensorEngine.Core.Cert

open TensorEngine.Rules

/-- Under `withStructures` (the assumptions `replay` reads), a parameter whose last `xf` line is `d` reads the core's
    structure `d.decide`, whatever the `st` entries say. -/
theorem structureOf_withStructures (c : Cert) (op : OpInfo) (a : Assumptions) (n : String) (d : Structure.Desc)
    (hp : op.paramName = some n) (hx : (c.xfs.reverse.find? (·.1 == n)).map (·.2) = some d) :
    structureOf op (c.withStructures a) = pure d.decide.str := by
  obtain ⟨x, hfx, rfl⟩ := Option.map_eq_some_iff.1 hx
  have hfind : ((c.xfs.map fun (m, e) => (m, e.decide.str)).reverse.find? (·.1 == n)) =
      some (x.1, x.2.decide.str) := by
    rw [← List.map_reverse, List.find?_map]
    simp [Function.comp_def, hfx]
  simp [structureOf, Cert.withStructures, hp, need, List.reverse_append, List.find?_append, hfind]

/-- A replayed call's own entries mark its parameter's structure the core's exactly where it has an `xf` line. -/
theorem fieldsOf_xf (c : Cert) (k : Nat) (call : Call) (g : GOp) (f : Protocol.Fields) (own : Own)
    (h : fieldsOf c k call = .ok (g, f, own)) : own.xf = c.xfs.any (·.1 == Protocol.str f "pname" "_") := by
  unfold fieldsOf at h
  simp only [bind, Except.bind, pure, Except.pure] at h
  repeat' split at h
  all_goals first
    | (simp only [reduceCtorEq] at h)
    | (cases h; rfl)

/-- An update structure the core decides is no decided read. -/
theorem decided_structure_xf (env : Env) (own : Own) (h : own.xf = true) : StrVar.decided env own .structure = none := by
  simp only [StrVar.decided, h]
  split <;> simp

end TensorEngine.Core.Cert
