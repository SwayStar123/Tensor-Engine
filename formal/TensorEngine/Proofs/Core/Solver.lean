/- Soundness of the core's `solver` request (`Core/SolverData.lean`): an accepted derivation's data means, over the
   reals, what each checker's own theorem says. Every solve's certificate is a lexicographic maximum, its uniqueness data
   is sound over its base rows, its pruning preserves the feasible union; every retained search, envelope rule and
   the fixed point is sound, every objective's verdict holds (`kindOf_sound`), and the reply is the bundle's counts and
   verdicts. The statement is about the bundle `parse` returns for
   the text (what the parser reads is not itself proved); each envelope sample is tied to the solve at its own index. -/
import TensorEngine.Core.SolverData
import TensorEngine.Proofs.Solver.Verdicts

namespace TensorEngine.Core.SolverData

open TensorEngine.Solver

/-- What an accepted solve certifies: its certificate is a lexicographic maximum, its uniqueness data is sound (about the
union's base rows), its pruning keeps the feasible union under the LP's base rows, and every objective's verdict
holds. -/
def Solve.Sound (s : Solve) : Prop :=
  LexMax s.lp.rows s.lp.pins s.lp.order (fun i => ((s.lp.at i : ℚ) : ℝ)) ∧ s.unique.Sound ∧
    PruningEquivalent s.base s.before s.after ∧
    ∀ t ∈ s.unique.lp.order, (kindOf s.unique s.verdicts t).Holds s.unique s.verdicts t

/-- What an accepted bundle certifies: each solve, each retained search, each envelope rule's samples (against the
uniqueness data of the solve at the sample's index) and the fixed point. -/
def Bundle.Sound (b : Bundle) : Prop :=
  (∀ s ∈ b.solves, s.Sound) ∧ (∀ s ∈ b.searches, SearchSound s) ∧
  (∀ e ∈ b.envelopes, ∀ x ∈ e.samples, ∃ s, b.solves[x.1]? = some s ∧
    LexMaxS s.unique s.unique.lp.pins s.unique.lp.order (fun i => ((s.unique.lp.at i : ℚ) : ℝ)) ∧
      x.2.1 ∈ s.unique.lp.order ∧ envValue e x.2.2 = s.unique.lp.at x.2.1) ∧
  ∀ f, b.fixed = some f → f.Sound

theorem accepts_sound (b : Bundle) (h : b.accepts = true) : b.Sound := by
  simp only [Bundle.accepts, Bool.and_eq_true, List.all_eq_true] at h
  obtain ⟨⟨⟨hsolves, hsearches⟩, henvelopes⟩, hfixed⟩ := h
  have hparts : ∀ s ∈ b.solves, check s.lp = true ∧ uniqueOk s.unique = true ∧
      pruningCheck s.base s.lp s.trace = true ∧ verdictsOk s.unique s.verdicts = true := by
    intro s hs
    have h := hsolves s hs
    simp only [Solve.accepts, Bool.and_eq_true, decide_eq_true_eq] at h
    exact ⟨h.1.1.1.2, h.1.1.2, h.1.2, h.2⟩
  refine ⟨fun s hs => ?_, fun s hs => searchCheck_sound s (hsearches s hs), fun e he x hx => ?_, fun f hf => ?_⟩
  · obtain ⟨h1, h2, h3, h4⟩ := hparts s hs
    exact ⟨lp_certificate_identity_holds s.lp h1, uniqueness_certificate_identity_holds s.unique h2,
      pruningCheck_sound _ _ _ h3, fun t ht => kindOf_sound s.unique h2 h4 ht⟩
  · have hen := henvelopes e he
    simp only [envelopeOk, List.all_eq_true] at hen
    have h := hen x hx
    cases hs : b.solves[x.1]? with
    | none => simp [List.getElem?_map, hs] at h
    | some s =>
      simp only [List.getElem?_map, hs, Option.map_some, Bool.and_eq_true, List.contains_iff_mem, beq_iff_eq] at h
      exact ⟨s, rfl, (uniqueness_certificate_identity_holds s.unique (hparts s (List.mem_of_getElem? hs)).2.1).1,
        h.1, h.2⟩
  · rw [hf] at hfixed
    exact fixedPointCheck_sound f (by simpa using hfixed)

theorem answer_sound (text reply : String) (h : answer text = .ok reply) :
    ∃ b, parse text = .ok b ∧ b.Sound ∧ reply = b.counts := by
  simp only [answer] at h
  cases hp : parse text with
  | error e => simp [hp, bind, Except.bind] at h
  | ok b =>
    have hb : b.accepts = true := by
      by_contra hb
      simp [hp, bind, Except.bind, hb] at h
    refine ⟨b, rfl, accepts_sound b hb, ?_⟩
    simp [hp, bind, Except.bind, hb] at h
    exact (Except.ok.inj h).symm

end TensorEngine.Core.SolverData
