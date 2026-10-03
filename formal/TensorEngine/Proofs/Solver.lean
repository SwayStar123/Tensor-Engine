/- Proofs of the generated claim statements of area Solver (`TensorEngine/Generated/Solver.lean`, generated
   from `tensor_engine/claims/solver.py`). One `<claim>_identity_holds` (and `<claim>_scaling_holds`
   when the claim has an exponent reading) per claim; `TensorEngine/Axioms/Solver.lean` checks they use no
   `sorry`.

   `lp_certificate_identity_holds`: soundness of the exact LP certificate checker `Solver.check`
   (Proofs/Solver/Check.lean), by weak duality. Then, per certified derivation (data GENERATED into
   Proofs/Solver/<Name>.lean by `python -m tensor_engine.claims.solver_certificates --write`, checked there
   by kernel evaluation), `Solver.<Name>.lex_max`: each of its lexicographic solves is a lexicographic
   maximum over the reals; `Solver.<Name>.unique`: per solve, which objectives are at their maximum alone
   (order independent), which compete (a certified witness; some unbounded alone, a certified ray), and the
   reported quantities' bounds on the lexicographic optimal face (`uniqueness_certificate_identity_holds`). -/
import TensorEngine.Generated.Solver
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.Solver.MlpSgd
import TensorEngine.Proofs.Solver.MlpAdam
import TensorEngine.Proofs.Solver.MlpMuon
import TensorEngine.Proofs.Solver.MlpPositionsAdam
import TensorEngine.Proofs.Solver.DeepTransformerAdam
import TensorEngine.Proofs.Solver.TransformerAdam
import TensorEngine.Proofs.Solver.AttentionScaledAdam
import TensorEngine.Proofs.Solver.DeepTiedAdam
import TensorEngine.Proofs.Solver.NgptAdam
import TensorEngine.Proofs.Solver.DeepGqaAdam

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

namespace Solver

/-! ### Uniqueness certificates (`uniqueness_certificate_identity_holds`)

Soundness of `Solver.uniqueOk`. The independent steps and the face bounds are weak duality
(`stepOk_sound`, `boundOk_sound`); witnesses and rays exhibit explicit real points; the order-free part
combines the independent bounds with the lexicographic structure. -/

lemma evalR_neg (f : Form) (x : ℕ → ℝ) : evalR (f.map fun e => (e.1, -e.2)) x = -evalR f x := by
  induction f with
  | nil => simp [evalR]
  | cons e f ih =>
    rw [List.map_cons, evalR_cons, ih, evalR_cons]
    push_cast
    ring

lemma evalR_lin (f : Form) (a b : ℕ → ℝ) (c : ℝ) :
    evalR f (fun i => a i + c * b i) = evalR f a + c * evalR f b := by
  induction f with
  | nil => simp [evalR]
  | cons e f ih =>
    rw [evalR_cons, evalR_cons, evalR_cons, ih]
    ring

/-- An upper bound on a linear form (`boundOk`): weak duality, as `stepOk_sound` for a general form. -/
lemma boundOk_sound (rows : List Row) (fixed : List ℕ) (q : ℕ → ℚ) (b : Bound)
    (h : boundOk rows fixed q b = true) (x : ℕ → ℝ) (hx : Feasible rows x)
    (hfix : ∀ j ∈ fixed, x j = q j) : evalR b.form x ≤ ((eval b.form q : ℚ) : ℝ) := by
  simp only [boundOk, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq, Bool.or_eq_true,
    List.contains_iff_mem, beq_iff_eq] at h
  obtain ⟨⟨hy, hf⟩, hb⟩ := h
  set f := normalize (combine rows b.dual ++ b.form.map fun e => (e.1, -e.2)) with hfdef
  have h1 : evalR f x = evalR (combine rows b.dual) x - evalR b.form x := by
    rw [hfdef, evalR_normalize, evalR_append, evalR_neg]
    ring
  have h2 := evalR_fixed f fixed x q hf hfix
  have h3 := combine_le rows x hx b.dual hy
  have h4 : ((dualBound rows b.dual - eval f q : ℚ) : ℝ) ≤ ((eval b.form q : ℚ) : ℝ) := by
    exact_mod_cast hb
  push_cast at h4
  linarith

/-- A witness point beats `x*` on its target, so any lexicographic maximum starting with it does too. -/
lemma witnessOk_sound (c : Certificate) (w : Witness) (hw : witnessOk c w = true) (rest : List ℕ)
    (y : ℕ → ℝ) (hy : LexMax c.rows c.pins (w.target :: rest) y)
    (hpin : ∀ j ∈ c.pins, y j = (c.at j : ℝ)) : (c.at w.target : ℝ) < y w.target := by
  simp only [witnessOk, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq, beq_iff_eq] at hw
  obtain ⟨⟨hrows, hpins⟩, hlt⟩ := hw
  have hfeas : Feasible c.rows (fun i => ((pointAt w.point i : ℚ) : ℝ)) := by
    intro r hr
    rw [evalR_cast]
    exact_mod_cast hrows r hr
  have hle := hy.2 0 (by simp) _ hfeas (fun j hj => by
    have hj' : j ∈ c.pins := by simpa using hj
    simp only [hpins j hj', hpin j hj'])
  have hlt' : (c.at w.target : ℝ) < ((pointAt w.point w.target : ℚ) : ℝ) := by exact_mod_cast hlt
  exact lt_of_lt_of_le hlt' hle

/-- A ray moves no pin and keeps every row, so adding it repeatedly stays feasible and raises its target. -/
lemma rayOk_sound (c : Certificate) (hc : check c = true) (r : Ray) (hr : rayOk c r = true) (M : ℝ) :
    ∃ x : ℕ → ℝ, Feasible c.rows x ∧ (∀ j ∈ c.pins, x j = (c.at j : ℝ)) ∧ M < x r.target := by
  simp only [rayOk, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq, beq_iff_eq] at hr
  obtain ⟨⟨hrows, hpins⟩, hpos⟩ := hr
  have hxs := (lp_certificate_identity_holds c hc).1
  set d : ℕ → ℝ := fun i => ((pointAt r.dir i : ℚ) : ℝ) with hd
  have hdt : (0 : ℝ) < d r.target := by
    show (0 : ℝ) < ((pointAt r.dir r.target : ℚ) : ℝ)
    exact_mod_cast hpos
  set t : ℝ := (|M - (c.at r.target : ℝ)| + 1) / d r.target with ht
  have ht0 : 0 ≤ t := by positivity
  refine ⟨fun i => (c.at i : ℝ) + t * d i, fun row hrow => ?_, fun j hj => ?_, ?_⟩
  · rw [evalR_lin]
    have h1 : evalR row.form d ≤ 0 := by
      rw [hd, evalR_cast]
      exact_mod_cast hrows row hrow
    have h2 := hxs row hrow
    nlinarith
  · have : pointAt r.dir j = 0 := hpins j hj
    simp [hd, this]
  · have h1 : t * d r.target = |M - (c.at r.target : ℝ)| + 1 := by
      rw [ht]
      field_simp
    have h2 := le_abs_self (M - (c.at r.target : ℝ))
    show M < (c.at r.target : ℝ) + t * d r.target
    linarith

/-- With every objective independent, every priority order has `x*` as its lexicographic maximum, and
every lexicographic maximum agreeing with `x*` on the pins equals `x*` on the order. -/
lemma lexMax_order_free (rows : List Row) (pins : List ℕ) (xs : ℕ → ℝ) (hfeas : Feasible rows xs)
    (order : List ℕ)
    (hbd : ∀ t ∈ order, ∀ x : ℕ → ℝ, Feasible rows x → (∀ j ∈ pins, x j = xs j) → x t ≤ xs t) :
    LexMax rows pins order xs ∧
      ∀ y : ℕ → ℝ, LexMax rows pins order y → (∀ j ∈ pins, y j = xs j) → ∀ t ∈ order, y t = xs t := by
  refine ⟨⟨hfeas, fun k hk x hx hag => hbd _ (List.getElem_mem hk) x hx fun j hj => ?_⟩, ?_⟩
  · exact hag j (List.mem_append_left _ hj)
  intro y hy hpin
  have key : ∀ (k : ℕ) (hk : k < order.length), y order[k] = xs order[k] := by
    intro k
    induction k using Nat.strong_induction_on with
    | _ k ih =>
      intro hk
      refine le_antisymm (hbd _ (List.getElem_mem hk) y hy.1 hpin) (hy.2 k hk xs hfeas ?_)
      intro j hj
      rcases List.mem_append.mp hj with hj | hj
      · exact (hpin j hj).symm
      · obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hj
        have hik : i < k := (by simpa using hi : i < k ∧ _).1
        have hio : i < order.length := lt_trans hik hk
        have := ih i hik hio
        simpa using this.symm
  intro t ht
  obtain ⟨k, hk, rfl⟩ := List.mem_iff_getElem.mp ht
  exact key k hk

/-- `uniqueOk` is sound. -/
lemma uniqueOk_sound (u : Uniqueness) (hu : uniqueOk u = true) : u.Sound := by
  simp only [uniqueOk, Bool.and_eq_true, List.all_eq_true] at hu
  obtain ⟨⟨⟨⟨⟨hlp, hind⟩, hwit⟩, hray⟩, hface⟩, hcls⟩ := hu
  have hlex := lp_certificate_identity_holds u.lp hlp
  have hindep : ∀ s ∈ u.independent, ∀ x : ℕ → ℝ, Feasible u.lp.rows x →
      (∀ j ∈ u.lp.pins, x j = (u.lp.at j : ℝ)) → x s.target ≤ (u.lp.at s.target : ℝ) :=
    fun s hs x hx hfix => stepOk_sound _ _ _ s (hind s hs) x hx hfix
  have hclass : ∀ t ∈ u.lp.order, (∃ s ∈ u.independent, s.target = t) ∨
      (∃ w ∈ u.witnesses, w.target = t) := by
    intro t ht
    have h := hcls t ht
    simp only [Bool.or_eq_true, List.any_eq_true, beq_iff_eq] at h
    rcases h with ⟨s, hs, hst⟩ | ⟨w, hw, hwt⟩
    · exact Or.inl ⟨s, hs, hst⟩
    · exact Or.inr ⟨w, hw, hwt⟩
  refine ⟨hlex, hindep, ?_, ?_, ?_, hclass, ?_⟩
  · intro w hw rest y hy hpin
    exact witnessOk_sound u.lp w (hwit w hw) rest y hy hpin
  · intro r hr M
    exact rayOk_sound u.lp hlp r (hray r hr) M
  · intro b hb x hx hfix
    have := boundOk_sound _ _ _ b (hface b hb) x hx hfix
    rwa [← evalR_cast b.form u.lp.at] at this
  · intro hnil order hsub
    refine lexMax_order_free u.lp.rows u.lp.pins _ hlex.1 order fun t ht x hx hfix => ?_
    rcases hclass t (hsub t ht) with ⟨s, hs, hst⟩ | ⟨w, hw, _⟩
    · subst hst
      exact hindep s hs x hx hfix
    · simp [hnil] at hw

end Solver

theorem uniqueness_certificate_identity_holds : uniqueness_certificate_identity :=
  fun u hu => Solver.uniqueOk_sound u hu

/-! ### The certified derivations (`claims.solver_certificates.CERTIFIED`) -/

theorem Solver.MlpSgd.lex_max : ∀ c ∈ Solver.MlpSgd.certificates,
    Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) :=
  fun c hc => lp_certificate_identity_holds c (List.all_eq_true.mp Solver.MlpSgd.checks c hc)

theorem Solver.MlpSgd.envelopes_exact : ∀ e ∈ Solver.MlpSgd.envelopes, ∀ s ∈ e.samples,
    ∃ c ∈ Solver.MlpSgd.certificates, Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) ∧
      s.2.1 ∈ c.order ∧ Solver.envValue e s.2.2 = c.at s.2.1 :=
  fun e he => envelope_certificate_identity_holds _ e Solver.MlpSgd.checks
    (List.all_eq_true.mp Solver.MlpSgd.envelopes_check e he)

theorem Solver.MlpSgd.unique : ∀ u ∈ Solver.MlpSgd.uniqueness, u.Sound :=
  fun u hu => uniqueness_certificate_identity_holds u (List.all_eq_true.mp Solver.MlpSgd.unique_checks u hu)

theorem Solver.MlpAdam.lex_max : ∀ c ∈ Solver.MlpAdam.certificates,
    Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) :=
  fun c hc => lp_certificate_identity_holds c (List.all_eq_true.mp Solver.MlpAdam.checks c hc)

theorem Solver.MlpAdam.envelopes_exact : ∀ e ∈ Solver.MlpAdam.envelopes, ∀ s ∈ e.samples,
    ∃ c ∈ Solver.MlpAdam.certificates, Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) ∧
      s.2.1 ∈ c.order ∧ Solver.envValue e s.2.2 = c.at s.2.1 :=
  fun e he => envelope_certificate_identity_holds _ e Solver.MlpAdam.checks
    (List.all_eq_true.mp Solver.MlpAdam.envelopes_check e he)

theorem Solver.MlpAdam.unique : ∀ u ∈ Solver.MlpAdam.uniqueness, u.Sound :=
  fun u hu => uniqueness_certificate_identity_holds u (List.all_eq_true.mp Solver.MlpAdam.unique_checks u hu)

theorem Solver.MlpMuon.lex_max : ∀ c ∈ Solver.MlpMuon.certificates,
    Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) :=
  fun c hc => lp_certificate_identity_holds c (List.all_eq_true.mp Solver.MlpMuon.checks c hc)

theorem Solver.MlpMuon.envelopes_exact : ∀ e ∈ Solver.MlpMuon.envelopes, ∀ s ∈ e.samples,
    ∃ c ∈ Solver.MlpMuon.certificates, Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) ∧
      s.2.1 ∈ c.order ∧ Solver.envValue e s.2.2 = c.at s.2.1 :=
  fun e he => envelope_certificate_identity_holds _ e Solver.MlpMuon.checks
    (List.all_eq_true.mp Solver.MlpMuon.envelopes_check e he)

theorem Solver.MlpMuon.unique : ∀ u ∈ Solver.MlpMuon.uniqueness, u.Sound :=
  fun u hu => uniqueness_certificate_identity_holds u (List.all_eq_true.mp Solver.MlpMuon.unique_checks u hu)

theorem Solver.MlpPositionsAdam.lex_max : ∀ c ∈ Solver.MlpPositionsAdam.certificates,
    Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) :=
  fun c hc => lp_certificate_identity_holds c (List.all_eq_true.mp Solver.MlpPositionsAdam.checks c hc)

theorem Solver.MlpPositionsAdam.envelopes_exact : ∀ e ∈ Solver.MlpPositionsAdam.envelopes, ∀ s ∈ e.samples,
    ∃ c ∈ Solver.MlpPositionsAdam.certificates, Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) ∧
      s.2.1 ∈ c.order ∧ Solver.envValue e s.2.2 = c.at s.2.1 :=
  fun e he => envelope_certificate_identity_holds _ e Solver.MlpPositionsAdam.checks
    (List.all_eq_true.mp Solver.MlpPositionsAdam.envelopes_check e he)

theorem Solver.MlpPositionsAdam.unique : ∀ u ∈ Solver.MlpPositionsAdam.uniqueness, u.Sound :=
  fun u hu => uniqueness_certificate_identity_holds u (List.all_eq_true.mp Solver.MlpPositionsAdam.unique_checks u hu)

theorem Solver.DeepTransformerAdam.lex_max : ∀ c ∈ Solver.DeepTransformerAdam.certificates,
    Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) :=
  fun c hc => lp_certificate_identity_holds c (List.all_eq_true.mp Solver.DeepTransformerAdam.checks c hc)

theorem Solver.DeepTransformerAdam.envelopes_exact : ∀ e ∈ Solver.DeepTransformerAdam.envelopes, ∀ s ∈ e.samples,
    ∃ c ∈ Solver.DeepTransformerAdam.certificates, Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) ∧
      s.2.1 ∈ c.order ∧ Solver.envValue e s.2.2 = c.at s.2.1 :=
  fun e he => envelope_certificate_identity_holds _ e Solver.DeepTransformerAdam.checks
    (List.all_eq_true.mp Solver.DeepTransformerAdam.envelopes_check e he)

theorem Solver.DeepTransformerAdam.unique : ∀ u ∈ Solver.DeepTransformerAdam.uniqueness, u.Sound :=
  fun u hu => uniqueness_certificate_identity_holds u (List.all_eq_true.mp Solver.DeepTransformerAdam.unique_checks u hu)

theorem Solver.TransformerAdam.lex_max : ∀ c ∈ Solver.TransformerAdam.certificates,
    Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) :=
  fun c hc => lp_certificate_identity_holds c (List.all_eq_true.mp Solver.TransformerAdam.checks c hc)

theorem Solver.TransformerAdam.envelopes_exact : ∀ e ∈ Solver.TransformerAdam.envelopes, ∀ s ∈ e.samples,
    ∃ c ∈ Solver.TransformerAdam.certificates, Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) ∧
      s.2.1 ∈ c.order ∧ Solver.envValue e s.2.2 = c.at s.2.1 :=
  fun e he => envelope_certificate_identity_holds _ e Solver.TransformerAdam.checks
    (List.all_eq_true.mp Solver.TransformerAdam.envelopes_check e he)

theorem Solver.TransformerAdam.unique : ∀ u ∈ Solver.TransformerAdam.uniqueness, u.Sound :=
  fun u hu => uniqueness_certificate_identity_holds u (List.all_eq_true.mp Solver.TransformerAdam.unique_checks u hu)

theorem Solver.AttentionScaledAdam.lex_max : ∀ c ∈ Solver.AttentionScaledAdam.certificates,
    Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) :=
  fun c hc => lp_certificate_identity_holds c (List.all_eq_true.mp Solver.AttentionScaledAdam.checks c hc)

theorem Solver.AttentionScaledAdam.envelopes_exact : ∀ e ∈ Solver.AttentionScaledAdam.envelopes, ∀ s ∈ e.samples,
    ∃ c ∈ Solver.AttentionScaledAdam.certificates, Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) ∧
      s.2.1 ∈ c.order ∧ Solver.envValue e s.2.2 = c.at s.2.1 :=
  fun e he => envelope_certificate_identity_holds _ e Solver.AttentionScaledAdam.checks
    (List.all_eq_true.mp Solver.AttentionScaledAdam.envelopes_check e he)

theorem Solver.AttentionScaledAdam.unique : ∀ u ∈ Solver.AttentionScaledAdam.uniqueness, u.Sound :=
  fun u hu => uniqueness_certificate_identity_holds u (List.all_eq_true.mp Solver.AttentionScaledAdam.unique_checks u hu)

theorem Solver.DeepTiedAdam.lex_max : ∀ c ∈ Solver.DeepTiedAdam.certificates,
    Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) :=
  fun c hc => lp_certificate_identity_holds c (List.all_eq_true.mp Solver.DeepTiedAdam.checks c hc)

theorem Solver.DeepTiedAdam.envelopes_exact : ∀ e ∈ Solver.DeepTiedAdam.envelopes, ∀ s ∈ e.samples,
    ∃ c ∈ Solver.DeepTiedAdam.certificates, Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) ∧
      s.2.1 ∈ c.order ∧ Solver.envValue e s.2.2 = c.at s.2.1 :=
  fun e he => envelope_certificate_identity_holds _ e Solver.DeepTiedAdam.checks
    (List.all_eq_true.mp Solver.DeepTiedAdam.envelopes_check e he)

theorem Solver.DeepTiedAdam.unique : ∀ u ∈ Solver.DeepTiedAdam.uniqueness, u.Sound :=
  fun u hu => uniqueness_certificate_identity_holds u (List.all_eq_true.mp Solver.DeepTiedAdam.unique_checks u hu)

theorem Solver.NgptAdam.lex_max : ∀ c ∈ Solver.NgptAdam.certificates,
    Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) :=
  fun c hc => lp_certificate_identity_holds c (List.all_eq_true.mp Solver.NgptAdam.checks c hc)

theorem Solver.NgptAdam.envelopes_exact : ∀ e ∈ Solver.NgptAdam.envelopes, ∀ s ∈ e.samples,
    ∃ c ∈ Solver.NgptAdam.certificates, Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) ∧
      s.2.1 ∈ c.order ∧ Solver.envValue e s.2.2 = c.at s.2.1 :=
  fun e he => envelope_certificate_identity_holds _ e Solver.NgptAdam.checks
    (List.all_eq_true.mp Solver.NgptAdam.envelopes_check e he)

theorem Solver.NgptAdam.unique : ∀ u ∈ Solver.NgptAdam.uniqueness, u.Sound :=
  fun u hu => uniqueness_certificate_identity_holds u (List.all_eq_true.mp Solver.NgptAdam.unique_checks u hu)

theorem Solver.DeepGqaAdam.lex_max : ∀ c ∈ Solver.DeepGqaAdam.certificates,
    Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) :=
  fun c hc => lp_certificate_identity_holds c (List.all_eq_true.mp Solver.DeepGqaAdam.checks c hc)

theorem Solver.DeepGqaAdam.envelopes_exact : ∀ e ∈ Solver.DeepGqaAdam.envelopes, ∀ s ∈ e.samples,
    ∃ c ∈ Solver.DeepGqaAdam.certificates, Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) ∧
      s.2.1 ∈ c.order ∧ Solver.envValue e s.2.2 = c.at s.2.1 :=
  fun e he => envelope_certificate_identity_holds _ e Solver.DeepGqaAdam.checks
    (List.all_eq_true.mp Solver.DeepGqaAdam.envelopes_check e he)

theorem Solver.DeepGqaAdam.unique : ∀ u ∈ Solver.DeepGqaAdam.uniqueness, u.Sound :=
  fun u hu => uniqueness_certificate_identity_holds u (List.all_eq_true.mp Solver.DeepGqaAdam.unique_checks u hu)

end TensorEngine
