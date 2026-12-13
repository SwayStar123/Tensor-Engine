/- Soundness of the core's `solver` request (`Core/SolverData.lean`): an accepted derivation's data means, over the
   reals, what each checker's own theorem says. Every solve's certificate is a lexicographic maximum, its uniqueness data
   is sound over its base rows, its pruning preserves the feasible union; every retained search, envelope rule and
   the fixed point is sound. The `answer` text and the parser are not part of the statement: only a bundle it returns. -/
import TensorEngine.Core.SolverData
import TensorEngine.Proofs.Solver

namespace TensorEngine.Core.SolverData

open TensorEngine.Solver

/-- What an accepted solve certifies: its certificate is a lexicographic maximum, its uniqueness data is sound (about the
certificate's base rows), and its pruning keeps the feasible union under them. -/
def Solve.Sound (s : Solve) : Prop :=
  LexMax s.lp.rows s.lp.pins s.lp.order (fun i => ((s.lp.at i : ℚ) : ℝ)) ∧ s.unique.Sound ∧
    PruningEquivalent s.unique.lp.rows s.before s.after

/-- What an accepted bundle certifies: each solve, each retained search, each envelope rule's samples (against the
solves' uniqueness data) and the fixed point. -/
def Bundle.Sound (b : Bundle) : Prop :=
  (∀ s ∈ b.solves, s.Sound) ∧ (∀ s ∈ b.searches, SearchSound s) ∧
  (∀ e ∈ b.envelopes, ∀ x ∈ e.samples, ∃ s ∈ b.solves,
    LexMaxS s.unique s.unique.lp.pins s.unique.lp.order (fun i => ((s.unique.lp.at i : ℚ) : ℝ)) ∧
      x.2.1 ∈ s.unique.lp.order ∧ envValue e x.2.2 = s.unique.lp.at x.2.1) ∧
  ∀ f, b.fixed = some f → f.Sound

theorem accepts_sound (b : Bundle) (h : b.accepts = true) : b.Sound := by
  simp only [Bundle.accepts, Bool.and_eq_true, List.all_eq_true] at h
  obtain ⟨⟨⟨hsolves, hsearches⟩, henvelopes⟩, hfixed⟩ := h
  have hparts : ∀ s ∈ b.solves, check s.lp = true ∧ uniqueOk s.unique = true ∧
      pruningCheck s.unique.lp.rows s.lp s.trace = true := by
    intro s hs
    simpa [Solve.accepts, Bool.and_eq_true] using hsolves s hs
  refine ⟨fun s hs => ?_, fun s hs => searchCheck_sound s (hsearches s hs), fun e he x hx => ?_, fun f hf => ?_⟩
  · obtain ⟨h1, h2, h3⟩ := hparts s hs
    exact ⟨lp_certificate_identity_holds s.lp h1, uniqueness_certificate_identity_holds s.unique h2,
      pruningCheck_sound _ _ _ h3⟩
  · have hus : (b.solves.map (·.unique)).all uniqueOk = true := by
      simp only [List.all_eq_true, List.mem_map]
      rintro _ ⟨s, hs, rfl⟩
      exact (hparts s hs).2.1
    have hen : envelopeOk ((b.solves.map (·.unique)).map (·.lp)) e = true := by
      simpa [List.map_map, Function.comp_def] using henvelopes e he
    obtain ⟨u, hu, hmax, hmem, hval⟩ := envelope_certificate_identity_holds _ e hus hen x hx
    obtain ⟨s, hs, rfl⟩ := List.mem_map.mp hu
    exact ⟨s, hs, hmax, hmem, hval⟩
  · rw [hf] at hfixed
    exact fixedPointCheck_sound f (by simpa using hfixed)

theorem answer_sound (text reply : String) (h : answer text = .ok reply) :
    ∃ b, parse text = .ok b ∧ b.Sound := by
  simp only [answer] at h
  cases hp : parse text with
  | error e => simp [hp, bind, Except.bind] at h
  | ok b =>
    refine ⟨b, rfl, accepts_sound b ?_⟩
    by_contra hb
    simp [hp, bind, Except.bind, hb] at h

end TensorEngine.Core.SolverData
