/- Proofs of the generated claim statements of area Solver (`TensorEngine/Generated/Solver.lean`, generated
   from `tensor_engine/claims/solver.py`). One `<claim>_identity_holds` (and `<claim>_scaling_holds`
   when the claim has an exponent reading) per claim; `TensorEngine/Axioms/Solver.lean` checks they use no
   `sorry`.

   `lp_certificate_identity_holds`: soundness of the exact LP certificate checker `Solver.check`
   (Proofs/Solver/Check.lean), by weak duality. Then, per certified derivation (data GENERATED into
   Proofs/Solver/<Name>.lean by `python -m tensor_engine.claims.solver_certificates --write`, checked there
   by kernel evaluation), `Solver.<Name>.lex_max`: each of its lexicographic solves is a lexicographic
   maximum over the reals. -/
import TensorEngine.Generated.Solver
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.Solver.MlpSgd
import TensorEngine.Proofs.Solver.MlpAdam
import TensorEngine.Proofs.Solver.MlpMuon
import TensorEngine.Proofs.Solver.MlpPositionsAdam
import TensorEngine.Proofs.Solver.DeepTransformerAdam

open MeasureTheory ProbabilityTheory

namespace TensorEngine

namespace Solver

/-! ### Linear forms -/

lemma evalR_nil (x : ℕ → ℝ) : evalR [] x = 0 := rfl

lemma evalR_cons (e : ℕ × ℚ) (f : Form) (x : ℕ → ℝ) :
    evalR (e :: f) x = (e.2 : ℝ) * x e.1 + evalR f x := by
  simp [evalR]

lemma evalR_append (f g : Form) (x : ℕ → ℝ) : evalR (f ++ g) x = evalR f x + evalR g x := by
  simp [evalR]

lemma evalR_cast (f : Form) (q : ℕ → ℚ) : evalR f (fun i => (q i : ℝ)) = ((eval f q : ℚ) : ℝ) := by
  induction f with
  | nil => simp [evalR, eval]
  | cons e f ih =>
    rw [evalR_cons, ih]
    simp [eval]

lemma evalR_addTerm (e : ℕ × ℚ) (f : Form) (x : ℕ → ℝ) :
    evalR (addTerm e f) x = (e.2 : ℝ) * x e.1 + evalR f x := by
  induction f with
  | nil => simp [addTerm, evalR]
  | cons d f ih =>
    rw [addTerm]
    split_ifs with h
    · rw [evalR_cons, evalR_cons, h]
      push_cast
      ring
    · rw [evalR_cons, evalR_cons, ih]
      ring

lemma evalR_normalize (f : Form) (x : ℕ → ℝ) : evalR (normalize f) x = evalR f x := by
  induction f with
  | nil => rfl
  | cons e f ih =>
    rw [normalize, List.foldr_cons, evalR_addTerm, ← normalize, ih, evalR_cons]

lemma evalR_scale (y : ℚ) (f : Form) (x : ℕ → ℝ) :
    evalR (f.map fun e => (e.1, y * e.2)) x = (y : ℝ) * evalR f x := by
  induction f with
  | nil => simp [evalR]
  | cons e f ih =>
    rw [List.map_cons, evalR_cons, ih, evalR_cons]
    push_cast
    ring

/-- A form whose coefficients vanish off `fixed` takes the same value at points that agree on `fixed`. -/
lemma evalR_fixed (f : Form) (fixed : List ℕ) (x : ℕ → ℝ) (q : ℕ → ℚ)
    (hf : ∀ e ∈ f, e.1 ∈ fixed ∨ e.2 = 0) (hx : ∀ j ∈ fixed, x j = q j) :
    evalR f x = ((eval f q : ℚ) : ℝ) := by
  induction f with
  | nil => simp [evalR, eval]
  | cons e f ih =>
    rw [evalR_cons, ih (fun d hd => hf d (List.mem_cons_of_mem e hd))]
    simp only [eval, List.map_cons, List.sum_cons]
    push_cast
    rcases hf e List.mem_cons_self with h | h
    · rw [hx _ h]
    · simp [h]

/-! ### Weak duality -/

lemma row_valid (rows : List Row) (x : ℕ → ℝ) (hx : Feasible rows x) (r : ℕ) :
    evalR (row rows r).form x ≤ ((row rows r).bound : ℝ) := by
  unfold row
  rw [List.getD_eq_getElem?_getD]
  cases h : rows[r]? with
  | none => simp [evalR]
  | some a => exact hx a (List.mem_of_getElem? h)

lemma combine_le (rows : List Row) (x : ℕ → ℝ) (hx : Feasible rows x) (dual : List (ℕ × ℚ))
    (hy : ∀ d ∈ dual, 0 ≤ d.2) : evalR (combine rows dual) x ≤ ((dualBound rows dual : ℚ) : ℝ) := by
  induction dual with
  | nil => simp [combine, dualBound, evalR]
  | cons d dual ih =>
    have hd : (0 : ℝ) ≤ (d.2 : ℝ) := by exact_mod_cast hy d List.mem_cons_self
    have hrest := ih (fun d' hd' => hy d' (List.mem_cons_of_mem d hd'))
    have hrow := mul_le_mul_of_nonneg_left (row_valid rows x hx d.1) hd
    simp only [combine, List.flatMap_cons] at hrest ⊢
    rw [evalR_append, evalR_scale]
    simp only [dualBound, List.map_cons, List.sum_cons] at hrest ⊢
    push_cast at hrest ⊢
    linarith

lemma stepOk_sound (rows : List Row) (fixed : List ℕ) (q : ℕ → ℚ) (s : Step)
    (h : stepOk rows fixed q s = true) (x : ℕ → ℝ) (hx : Feasible rows x)
    (hfix : ∀ j ∈ fixed, x j = q j) : x s.target ≤ q s.target := by
  simp only [stepOk, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq, Bool.or_eq_true,
    List.contains_iff_mem, beq_iff_eq] at h
  obtain ⟨⟨hy, hf⟩, hb⟩ := h
  set f := normalize (combine rows s.dual ++ [(s.target, -1)]) with hfdef
  have h1 : evalR f x = evalR (combine rows s.dual) x - x s.target := by
    rw [hfdef, evalR_normalize, evalR_append, evalR_cons, evalR_nil]
    push_cast
    ring
  have h2 := evalR_fixed f fixed x q hf hfix
  have h3 := combine_le rows x hx s.dual hy
  have h4 : ((dualBound rows s.dual - eval f q : ℚ) : ℝ) ≤ (q s.target : ℝ) := by exact_mod_cast hb
  push_cast at h4
  linarith

lemma stepsOk_sound (rows : List Row) (q : ℕ → ℚ) :
    ∀ (fixed : List ℕ) (steps : List Step), stepsOk rows q fixed steps = true →
      ∀ (k : ℕ) (hk : k < steps.length) (x : ℕ → ℝ), Feasible rows x →
        (∀ j ∈ fixed ++ (steps.map (·.target)).take k, x j = q j) →
          x steps[k].target ≤ q steps[k].target := by
  intro fixed steps
  induction steps generalizing fixed with
  | nil => intro _ k hk; simp at hk
  | cons s rest ih =>
    intro h k hk x hx hfix
    simp only [stepsOk, Bool.and_eq_true] at h
    cases k with
    | zero =>
      exact stepOk_sound rows fixed q s h.1 x hx (fun j hj => hfix j (by simp [hj]))
    | succ k =>
      have hk' : k < rest.length := by simpa using hk
      refine ih (fixed ++ [s.target]) h.2 k hk' x hx (fun j hj => hfix j ?_)
      simp only [List.mem_append, List.mem_singleton] at hj
      simp only [List.map_cons, List.take_succ_cons, List.mem_append, List.mem_cons]
      tauto

end Solver

theorem lp_certificate_identity_holds : lp_certificate_identity := by
  intro c hc
  simp only [Solver.check, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at hc
  obtain ⟨hrows, hsteps⟩ := hc
  refine ⟨fun r hr => ?_, fun k hk x hx hfix => ?_⟩
  · rw [Solver.evalR_cast]
    exact_mod_cast hrows r hr
  · have hk' : k < c.steps.length := by simpa [Solver.Certificate.order] using hk
    have := Solver.stepsOk_sound c.rows c.at c.pins c.steps hsteps k hk' x hx hfix
    simpa [Solver.Certificate.order] using this

theorem envelope_certificate_identity_holds : envelope_certificate_identity := by
  intro cs e hcs he s hs
  simp only [Solver.envelopeOk, List.all_eq_true] at he
  have h := he s hs
  cases hc : cs[s.1]? with
  | none => rw [hc] at h; simp at h
  | some c =>
    rw [hc] at h
    simp only [Bool.and_eq_true, List.contains_iff_mem, beq_iff_eq] at h
    have hmem := List.mem_of_getElem? hc
    exact ⟨c, hmem, lp_certificate_identity_holds c (List.all_eq_true.mp hcs c hmem), h.1, h.2⟩

/-! ### The certified derivations (`claims.solver_certificates.CERTIFIED`) -/

theorem Solver.MlpSgd.lex_max : ∀ c ∈ Solver.MlpSgd.certificates,
    Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) :=
  fun c hc => lp_certificate_identity_holds c (List.all_eq_true.mp Solver.MlpSgd.checks c hc)

theorem Solver.MlpSgd.envelopes_exact : ∀ e ∈ Solver.MlpSgd.envelopes, ∀ s ∈ e.samples,
    ∃ c ∈ Solver.MlpSgd.certificates, Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) ∧
      s.2.1 ∈ c.order ∧ Solver.envValue e s.2.2 = c.at s.2.1 :=
  fun e he => envelope_certificate_identity_holds _ e Solver.MlpSgd.checks
    (List.all_eq_true.mp Solver.MlpSgd.envelopes_check e he)

theorem Solver.MlpAdam.lex_max : ∀ c ∈ Solver.MlpAdam.certificates,
    Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) :=
  fun c hc => lp_certificate_identity_holds c (List.all_eq_true.mp Solver.MlpAdam.checks c hc)

theorem Solver.MlpAdam.envelopes_exact : ∀ e ∈ Solver.MlpAdam.envelopes, ∀ s ∈ e.samples,
    ∃ c ∈ Solver.MlpAdam.certificates, Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) ∧
      s.2.1 ∈ c.order ∧ Solver.envValue e s.2.2 = c.at s.2.1 :=
  fun e he => envelope_certificate_identity_holds _ e Solver.MlpAdam.checks
    (List.all_eq_true.mp Solver.MlpAdam.envelopes_check e he)

theorem Solver.MlpMuon.lex_max : ∀ c ∈ Solver.MlpMuon.certificates,
    Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) :=
  fun c hc => lp_certificate_identity_holds c (List.all_eq_true.mp Solver.MlpMuon.checks c hc)

theorem Solver.MlpMuon.envelopes_exact : ∀ e ∈ Solver.MlpMuon.envelopes, ∀ s ∈ e.samples,
    ∃ c ∈ Solver.MlpMuon.certificates, Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) ∧
      s.2.1 ∈ c.order ∧ Solver.envValue e s.2.2 = c.at s.2.1 :=
  fun e he => envelope_certificate_identity_holds _ e Solver.MlpMuon.checks
    (List.all_eq_true.mp Solver.MlpMuon.envelopes_check e he)

theorem Solver.MlpPositionsAdam.lex_max : ∀ c ∈ Solver.MlpPositionsAdam.certificates,
    Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) :=
  fun c hc => lp_certificate_identity_holds c (List.all_eq_true.mp Solver.MlpPositionsAdam.checks c hc)

theorem Solver.MlpPositionsAdam.envelopes_exact : ∀ e ∈ Solver.MlpPositionsAdam.envelopes, ∀ s ∈ e.samples,
    ∃ c ∈ Solver.MlpPositionsAdam.certificates, Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) ∧
      s.2.1 ∈ c.order ∧ Solver.envValue e s.2.2 = c.at s.2.1 :=
  fun e he => envelope_certificate_identity_holds _ e Solver.MlpPositionsAdam.checks
    (List.all_eq_true.mp Solver.MlpPositionsAdam.envelopes_check e he)

theorem Solver.DeepTransformerAdam.lex_max : ∀ c ∈ Solver.DeepTransformerAdam.certificates,
    Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) :=
  fun c hc => lp_certificate_identity_holds c (List.all_eq_true.mp Solver.DeepTransformerAdam.checks c hc)

theorem Solver.DeepTransformerAdam.envelopes_exact : ∀ e ∈ Solver.DeepTransformerAdam.envelopes, ∀ s ∈ e.samples,
    ∃ c ∈ Solver.DeepTransformerAdam.certificates, Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) ∧
      s.2.1 ∈ c.order ∧ Solver.envValue e s.2.2 = c.at s.2.1 :=
  fun e he => envelope_certificate_identity_holds _ e Solver.DeepTransformerAdam.checks
    (List.all_eq_true.mp Solver.DeepTransformerAdam.envelopes_check e he)

end TensorEngine
