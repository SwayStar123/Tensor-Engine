/- The update-structure decision (`Core/Structure.lean`). Proved: `Desc.decide` agrees with the table `Spec` and is
   its only reading (`decide_sound`, `Spec.deterministic`); three readings take a fact as premise (`rotatedUnit`,
   `balancedOuter`, `balancedRank`). The other flat and sign readings carry none: they rest on the stated premises the
   transforms' `assumes` lists (e.g. `FLAT_SPECTRUM`, `BALANCED_POSITION_SUM`; an entrywise normalised step's
   `ENTRY_REWEIGHT_ALIGNED` or, over an uncapped flat step only, `ENTRY_MOMENTS_SPREAD`). `decide_sound` holds for the
   descriptors the parser accepts (`Desc.wf`, `parse_wf`). A certificate's replay reads the
   decided structure for a parameter with an `xf` line whatever its `st` entry, not as decided by the engine. -/
import TensorEngine.Core.CertData
import TensorEngine.Proofs.Calculus
import TensorEngine.Proofs.UpdateNorms

namespace TensorEngine.Core.Structure

open TensorEngine.Rules

/-- The structure table (`calculus.Transform.structure`): an orthogonalised step of rank one aligned, of more
    directions flat; SOAP flat two-sided off rank one, aligned unblocked in the gradient's own eigenbases, else
    sign-like; the balanced step aligned at rank one from 2k + 3 normalisations, else flat at rank one, sign-like on
    more terms; normalised entrywise, a plain gradient sum sign-like and any other step its own structure, a flat one
    only without a cap. -/
inductive Spec : Desc → Kind → Prop
  | plain : Spec .plain .aligned
  | elementwise : Spec .elementwise .sign
  | spectralOne : Spec (.spectral Cap.one) .aligned
  | spectralFlat (cap : Cap) : cap ≠ Cap.one → Spec (.spectral cap) .flat
  | rotatedFlat (sl sr : Rat) (b : Bool) (cap : Cap) : cap ≠ Cap.one → Spec (.rotated true true sl sr b cap) .flat
  /-- Under the stated rank-one premise: the step on a rank-one gradient is the unit u vᵀ. -/
  | rotatedUnit : rotated_rank_one_own_eigenbasis_sign_step_is_unit_rank_one →
      Spec (.rotated true true 0 0 false Cap.one) .aligned
  | rotatedSign (l r : Bool) (sl sr : Rat) (b : Bool) (cap : Cap) : ¬(l = true ∧ r = true ∧ cap ≠ Cap.one) →
      ¬(l = true ∧ r = true ∧ sl = 0 ∧ sr = 0 ∧ b = false) → Spec (.rotated l r sl sr b cap) .sign
  | balancedSign (n : Nat) : Spec (.balanced false n) .sign
  /-- Under the stated rank-one premise: the step is the sign outer product. -/
  | balancedOuter (k : Nat) : balanced_rank_one_sign_rank_one_step_is_sign_outer_product →
      Spec (.balanced true (2 * k + 3)) .aligned
  /-- Under the stated rank-one premise: the step has rank one. -/
  | balancedRank (n : Nat) : (∀ k, n ≠ 2 * k + 3) → balanced_diagonal_step_rank_at_most_gradient_rank →
      Spec (.balanced true n) .flat
  /-- The entrywise normalised gradient sum: Adam's step at β₁ = 0, sign-like. -/
  | entrywisePlain : Spec (.entrywise .plain) .sign
  /-- Under the stated premises (`ENTRY_REWEIGHT_ALIGNED`; `ENTRY_MOMENTS_SPREAD`, of a flat step without a cap only):
      any other step keeps its structure. -/
  | entrywise (d : Desc) (k : Kind) : d ≠ .plain → (k = .flat → d.cap = .none) → Spec d k → Spec (.entrywise d) k

theorem signOuter_iff (n : Nat) : signOuter n = true ↔ ∃ k, n = 2 * k + 3 := by
  unfold signOuter signIterations
  simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq]
  constructor
  · intro ⟨h1, h2⟩
    exact ⟨(n - 3) / 2, by omega⟩
  · rintro ⟨k, rfl⟩
    omega

/-- Every descriptor the parser accepts is well formed. -/
theorem Desc.parse_wf {ts : List String} {d : Desc} (h : Desc.parse ts = .ok d) : d.wf = true := by
  fun_induction Desc.parse ts generalizing d with
  | case7 ts ih =>
    cases hp : Desc.parse ts with
    | error e => simp [hp, bind, Except.bind] at h
    | ok e =>
      cases hc : cappedFlat e <;> simp_all [bind, Except.bind, pure, Except.pure]
      cases h
      simp [Desc.wf, ih, hc]
  | _ =>
    cases d <;> try rfl
    revert h
    simp only [bind, Except.bind, pure, Except.pure, Functor.map, Except.map, throw, throwThe, MonadExceptOf.throw]
    repeat' split
    all_goals simp

theorem Desc.decide_sound : ∀ d : Desc, d.wf = true → Spec d d.decide
  | .plain, _ => .plain
  | .elementwise, _ => .elementwise
  | .spectral cap, _ => by
    by_cases h : cap = Cap.one
    · subst h
      simpa [Desc.decide] using Spec.spectralOne
    · simpa [Desc.decide, h] using Spec.spectralFlat cap h
  | .rotated l r sl sr b cap, _ => by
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
  | .balanced false n, _ => .balancedSign n
  | .balanced true n, _ => by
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
  | .entrywise d, hw => by
    simp only [Desc.wf, Bool.and_eq_true, Bool.not_eq_true'] at hw
    by_cases h : d = .plain
    · subst h
      simpa [Desc.decide] using Spec.entrywisePlain
    · have hcap (hf : d.decide = .flat) : d.cap = .none := by simpa [cappedFlat, hf] using hw.2
      simpa [Desc.decide, h] using Spec.entrywise d d.decide h hcap (Desc.decide_sound d hw.1)

/-- `Spec` relates a descriptor to one structure only, `decide`'s. -/
theorem Spec.deterministic {d : Desc} {k : Kind} (h : Spec d k) : d.decide = k := by
  induction h with
  | plain | elementwise | spectralOne | balancedSign => rfl
  | spectralFlat cap hc => simp [Desc.decide, hc]
  | rotatedFlat sl sr b cap hc => simp [Desc.decide, Structure.rotatedFlat, hc]
  | rotatedUnit => simp [Desc.decide, Structure.rotatedFlat, ownEigenbases]
  | rotatedSign l r sl sr b cap hf ho =>
    cases l <;> cases r <;> cases b <;> simp_all [Desc.decide, Structure.rotatedFlat, ownEigenbases]
  | balancedOuter k => simp [Desc.decide, (signOuter_iff _).2 ⟨k, rfl⟩]
  | balancedRank n hn =>
    have h : signOuter n = false := by
      cases hs : signOuter n
      · rfl
      · obtain ⟨k, hk⟩ := (signOuter_iff n).1 hs
        exact absurd hk (hn k)
    simp [Desc.decide, h]
  | entrywisePlain => simp [Desc.decide]
  | entrywise d k hd _ _ ih => simp [Desc.decide, hd, ih]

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
    simp [hfx]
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
