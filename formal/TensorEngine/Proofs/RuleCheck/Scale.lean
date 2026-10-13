/- Soundness of the claims' exponent readings, generically: if a quantity is bounded by a constant times the sum over
   a claim's terms of products of its inputs' quantities raised to the term's coefficients, then it has the scale the
   model computes (`Claim.exponent`, `Claim.present`).

   Semantics (`Exp.val`): along a ray, axis a grows as N^(r a). A quantity q(N) ≥ 0 is a second moment (or the
   square of a size or multiplier: every input of a claim is read in this convention, so a size n enters as n^2 and
   a coefficient 1/2 on it gives n). `Upper A r q e`: q N ≤ C (N^(val e))^2 for N ≥ 1; `Lower`: q N ≥ c (N^val e)^2
   with c > 0. An input with a positive coefficient needs an upper bound, one with a negative coefficient a lower
   bound (e.g. the input RMS a norm divides by). -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring
import TensorEngine.Proofs.RuleCheck.Exp

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

namespace TensorEngine.Rules

open Exp

variable (A : Finset String) (r : String → ℝ)

/-- q is at most of scale e: q N ≤ C N^(2 val e) for every N ≥ 1. -/
def Upper (q : ℝ → ℝ) (e : Exp) : Prop := ∃ C, ∀ N : ℝ, 1 ≤ N → q N ≤ C * N ^ (2 * val A r e)

/-- q is at least of scale e. -/
def Lower (q : ℝ → ℝ) (e : Exp) : Prop := ∃ c, 0 < c ∧ ∀ N : ℝ, 1 ≤ N → c * N ^ (2 * val A r e) ≤ q N

/-- q is at most of the scale of the largest of the terms `ts` (any of them may dominate: q N ≤ C Σ_t N^(2 val t)).
    For an empty list: q ≤ 0 (no term, e.g. no change in this channel). -/
def UpperSum (q : ℝ → ℝ) (ts : List Exp) : Prop :=
  ∃ C, ∀ N : ℝ, 1 ≤ N → q N ≤ C * (ts.map fun t => N ^ (2 * val A r t)).sum

/-- The value of input `n` in an environment (the first binding, as `Claim.termValue` reads it). -/
def lookupE (env : List (String × Exp)) (n : String) : Option Exp := (env.find? (·.1 == n)).map (·.2)

/-- One term's product of input quantities: Π_(n, a) Q_n^a. -/
noncomputable def termProd (Q : String → ℝ → ℝ) (N : ℝ) (term : List (String × Rat)) : ℝ :=
  (term.map fun p => Q p.1 N ^ ((p.2 : ℚ) : ℝ)).prod

/-- A claim's reading as a bound: Σ over its terms of the products. -/
noncomputable def claimSum (c : Claim) (Q : String → ℝ → ℝ) (N : ℝ) : ℝ := (c.terms.map (termProd Q N)).sum

/-- The real exponent of a term, read with the environment (an absent input with a nonzero coefficient cannot
    occur in a successful evaluation; it is read as 0). -/
noncomputable def termExp (env : List (String × Exp)) (term : List (String × Rat)) : ℝ :=
  (term.map fun p => if p.2 = 0 then 0 else ((p.2 : ℚ) : ℝ) * ((lookupE env p.1).map (val A r)).getD 0).sum

/-- The inputs of a term have the scales of the environment, on the side each coefficient needs. -/
def Scaled (Q : String → ℝ → ℝ) (env : List (String × Exp)) (term : List (String × Rat)) : Prop :=
  ∀ p ∈ term, ∀ v, lookupE env p.1 = some v → (0 < p.2 → Upper A r (Q p.1) v) ∧ (p.2 < 0 → Lower A r (Q p.1) v)

section termValue

variable {A r}

theorem foldl_step_ok (c : Claim) (env : List (String × Exp)) (acc : Exp) (p : String × Rat) (m : Exp)
    (h : (if p.2 == 0 then (pure acc : Except String Exp) else match env.find? (fun q => q.1 == p.1) with
      | some (_, v) => pure (acc.add (if p.2 == 1 then v else v.smul p.2))
      | none => throw s!"claim {c.name}: no value for input {p.1}") = .ok m) :
    val A r m = val A r acc + (if p.2 = 0 then 0 else ((p.2 : ℚ) : ℝ) * ((lookupE env p.1).map (val A r)).getD 0)
      ∧ (p.2 ≠ 0 → ∃ v, lookupE env p.1 = some v) := by
  by_cases h0 : p.2 = 0
  · simp only [h0, beq_self_eq_true, ite_true] at h
    cases h
    simp [h0]
  · have hb : (p.2 == 0) = false := by simpa using h0
    simp only [hb, Bool.false_eq_true, ite_false] at h
    unfold lookupE
    cases hf : env.find? (fun q => q.1 == p.1) with
    | none => rw [hf] at h; cases h
    | some w =>
      rw [hf] at h
      obtain ⟨n, v⟩ := w
      simp only at h
      cases h
      refine ⟨?_, fun _ => ⟨v, rfl⟩⟩
      simp only [h0, ite_false, Option.map_some, Option.getD_some, val_add]
      by_cases h1 : p.2 = 1
      · simp [h1]
      · have hb1 : (p.2 == 1) = false := by simpa using h1
        simp [hb1]

theorem foldlM_val (c : Claim) (env : List (String × Exp)) :
    ∀ (term : List (String × Rat)) (acc m : Exp),
      term.foldlM (init := acc) (fun m (p : String × Rat) =>
        if p.2 == 0 then (pure m : Except String Exp) else match env.find? (fun q => q.1 == p.1) with
          | some (_, v) => pure (m.add (if p.2 == 1 then v else v.smul p.2))
          | none => throw s!"claim {c.name}: no value for input {p.1}") = .ok m →
      val A r m = val A r acc + termExp A r env term ∧ ∀ p ∈ term, p.2 ≠ 0 → ∃ v, lookupE env p.1 = some v := by
  intro term
  induction term with
  | nil =>
    intro acc m h
    simp only [List.foldlM_nil] at h
    cases h
    simp [termExp]
  | cons p rest ih =>
    intro acc m h
    rw [List.foldlM_cons] at h
    cases hstep : (if p.2 == 0 then (pure acc : Except String Exp) else match env.find? (fun q => q.1 == p.1) with
          | some (_, v) => pure (acc.add (if p.2 == 1 then v else v.smul p.2))
          | none => throw s!"claim {c.name}: no value for input {p.1}") with
    | error e => rw [hstep] at h; cases h
    | ok acc' =>
      rw [hstep] at h
      obtain ⟨h1, h2⟩ := foldl_step_ok c env acc p acc' hstep
      obtain ⟨h3, h4⟩ := ih acc' m h
      refine ⟨?_, ?_⟩
      · rw [h3, h1]; simp only [termExp, List.map_cons, List.sum_cons]; ring
      · intro q hq
        rcases List.mem_cons.mp hq with rfl | hq
        · exact h2
        · exact h4 q hq

theorem termValue_val {c : Claim} {env : List (String × Exp)} {term : List (String × Rat)} {m : Exp}
    (h : c.termValue env term = .ok m) :
    val A r m = termExp A r env term ∧ ∀ p ∈ term, p.2 ≠ 0 → ∃ v, lookupE env p.1 = some v := by
  obtain ⟨h1, h2⟩ := foldlM_val c env term Exp.one m h
  exact ⟨by simpa using h1, h2⟩

end termValue

section bounds

variable {A r}

theorem upper_nonneg_const {q : ℝ → ℝ} {e : Exp} (h : Upper A r q e) :
    ∃ C, 0 ≤ C ∧ ∀ N : ℝ, 1 ≤ N → q N ≤ C * N ^ (2 * val A r e) := by
  obtain ⟨C, hC⟩ := h
  refine ⟨max C 0, le_max_right _ _, fun N hN => (hC N hN).trans ?_⟩
  exact mul_le_mul_of_nonneg_right (le_max_left _ _) (Real.rpow_nonneg (by linarith) _)

/-- One factor Q^a of a term is bounded by a constant times N^(2 a v). -/
theorem factor_le {q : ℝ → ℝ} {v : Exp} {a : ℝ} (hq : ∀ N : ℝ, 1 ≤ N → 0 ≤ q N)
    (hu : 0 < a → Upper A r q v) (hl : a < 0 → Lower A r q v) :
    ∃ C, 0 ≤ C ∧ ∀ N : ℝ, 1 ≤ N → q N ^ a ≤ C * N ^ (2 * (a * val A r v)) := by
  rcases lt_trichotomy a 0 with ha | ha | ha
  · obtain ⟨c, hc, hcN⟩ := hl ha
    refine ⟨c ^ a, Real.rpow_nonneg hc.le _, fun N hN => ?_⟩
    have hN0 : 0 < N := by linarith
    have hpos : 0 < c * N ^ (2 * val A r v) := mul_pos hc (Real.rpow_pos_of_pos hN0 _)
    calc q N ^ a ≤ (c * N ^ (2 * val A r v)) ^ a := Real.rpow_le_rpow_of_nonpos hpos (hcN N hN) ha.le
      _ = c ^ a * N ^ (2 * (a * val A r v)) := by
        rw [Real.mul_rpow hc.le (Real.rpow_nonneg hN0.le _), ← Real.rpow_mul hN0.le]; ring_nf
  · subst ha
    exact ⟨1, zero_le_one, fun N hN => by simp⟩
  · obtain ⟨C, hC0, hC⟩ := upper_nonneg_const (hu ha)
    refine ⟨C ^ a, Real.rpow_nonneg hC0 _, fun N hN => ?_⟩
    have hN0 : 0 < N := by linarith
    calc q N ^ a ≤ (C * N ^ (2 * val A r v)) ^ a := Real.rpow_le_rpow (hq N hN) (hC N hN) ha.le
      _ = C ^ a * N ^ (2 * (a * val A r v)) := by
        rw [Real.mul_rpow hC0 (Real.rpow_nonneg hN0.le _), ← Real.rpow_mul hN0.le]; ring_nf

/-- A term's product is bounded by a constant times N^(2 × the term's exponent). -/
theorem termProd_le (Q : String → ℝ → ℝ) (env : List (String × Exp)) :
    ∀ term : List (String × Rat), (∀ p ∈ term, ∀ N : ℝ, 1 ≤ N → 0 ≤ Q p.1 N) → Scaled A r Q env term →
      (∀ p ∈ term, p.2 ≠ 0 → ∃ v, lookupE env p.1 = some v) →
      ∃ C, 0 ≤ C ∧ ∀ N : ℝ, 1 ≤ N → termProd Q N term ≤ C * N ^ (2 * termExp A r env term) := by
  intro term
  induction term with
  | nil => intro _ _ _; exact ⟨1, zero_le_one, fun N _ => by simp [termProd, termExp]⟩
  | cons p rest ih =>
    intro hQ hs hl
    obtain ⟨C, hC0, hC⟩ := ih (fun q hq => hQ q (List.mem_cons_of_mem _ hq))
      (fun q hq => hs q (List.mem_cons_of_mem _ hq)) (fun q hq => hl q (List.mem_cons_of_mem _ hq))
    have hfac : ∃ D, 0 ≤ D ∧ ∀ N : ℝ, 1 ≤ N → Q p.1 N ^ ((p.2 : ℚ) : ℝ) ≤
        D * N ^ (2 * (if p.2 = 0 then 0 else ((p.2 : ℚ) : ℝ) * ((lookupE env p.1).map (val A r)).getD 0)) := by
      by_cases h0 : p.2 = 0
      · exact ⟨1, zero_le_one, fun N _ => by simp [h0]⟩
      · obtain ⟨v, hv⟩ := hl p (List.mem_cons_self) h0
        obtain ⟨hu, hlo⟩ := hs p (List.mem_cons_self) v hv
        obtain ⟨D, hD0, hD⟩ := factor_le (a := ((p.2 : ℚ) : ℝ)) (hQ p List.mem_cons_self)
          (fun ha => hu (by exact_mod_cast ha)) (fun ha => hlo (by exact_mod_cast ha))
        exact ⟨D, hD0, fun N hN => by simpa [h0, hv] using hD N hN⟩
    obtain ⟨D, hD0, hD⟩ := hfac
    refine ⟨D * C, mul_nonneg hD0 hC0, fun N hN => ?_⟩
    have hN0 : 0 < N := by linarith
    simp only [termProd, List.map_cons, List.prod_cons, termExp, List.sum_cons] at hC ⊢
    calc Q p.1 N ^ ((p.2 : ℚ) : ℝ) * (rest.map fun p => Q p.1 N ^ ((p.2 : ℚ) : ℝ)).prod
        ≤ (D * N ^ (2 * (if p.2 = 0 then 0 else ((p.2 : ℚ) : ℝ) * ((lookupE env p.1).map (val A r)).getD 0)))
          * (C * N ^ (2 * termExp A r env rest)) := by
          apply mul_le_mul (hD N hN) (hC N hN)
          · exact List.prod_nonneg fun x hx => by
              obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hx
              exact Real.rpow_nonneg (hQ q (List.mem_cons_of_mem _ hq) N hN) _
          · exact mul_nonneg hD0 (Real.rpow_nonneg hN0.le _)
      _ = D * C * N ^ (2 * ((if p.2 = 0 then 0 else ((p.2 : ℚ) : ℝ) * ((lookupE env p.1).map (val A r)).getD 0)
          + termExp A r env rest)) := by
          rw [mul_add, Real.rpow_add hN0]; unfold termExp; ring

end bounds

section claims

variable {A r}

theorem mapM_forall₂ {α β : Type} (f : α → Except String β) :
    ∀ (xs : List α) (ys : List β), xs.mapM f = .ok ys → List.Forall₂ (fun x y => f x = .ok y) xs ys := by
  intro xs
  induction xs with
  | nil => intro ys h; simp only [List.mapM_nil] at h; cases h; exact List.Forall₂.nil
  | cons x xs ih =>
    intro ys h
    rw [List.mapM_cons] at h
    cases hx : f x with
    | error e => rw [hx] at h; cases h
    | ok y =>
      rw [hx] at h
      cases hxs : xs.mapM f with
      | error e => simp [hxs] at h; cases h
      | ok ys' =>
        simp only [hxs] at h
        cases h
        exact List.Forall₂.cons hx (ih ys' hxs)

/-- Generic soundness of a claim's exponent reading: the quantity is bounded by the claim's sum of products, the
    inputs have the environment's scales, so the quantity has the scale of the largest computed term. -/
theorem exponent_sound (c : Claim) (env : List (String × Exp)) (ts : List Exp) (s s' : Effects)
    (h : (c.exponent env).run s = .ok (ts, s')) (Q : String → ℝ → ℝ)
    (hQ : ∀ t ∈ c.terms, ∀ p ∈ t, ∀ N : ℝ, 1 ≤ N → 0 ≤ Q p.1 N)
    (hs : ∀ t ∈ c.terms, Scaled A r Q env t) (q : ℝ → ℝ)
    (hq : ∃ K, ∀ N : ℝ, 1 ≤ N → q N ≤ K * claimSum c Q N) : UpperSum A r q ts := by
  have hm : c.terms.mapM (c.termValue env) = .ok ts := by
    unfold Claim.exponent at h
    simp only [StateT.run, StateT.lift] at h
    cases hm : c.terms.mapM (c.termValue env) with
    | error e => rw [hm] at h; cases h
    | ok v => rw [hm] at h; cases h; rfl
  have h2 := mapM_forall₂ _ _ _ hm
  -- each term's product is bounded by its computed exponent
  have key : ∀ (terms : List (List (String × Rat))) (ms : List Exp),
      (∀ t ∈ terms, t ∈ c.terms) → List.Forall₂ (fun x y => c.termValue env x = .ok y) terms ms →
      ∃ C, 0 ≤ C ∧ ∀ N : ℝ, 1 ≤ N →
        (terms.map (termProd Q N)).sum ≤ C * (ms.map fun t => N ^ (2 * val A r t)).sum := by
    intro terms ms hsub hf
    induction hf with
    | nil => exact ⟨0, le_refl _, fun N _ => by simp⟩
    | @cons t m terms ms htm _ ih =>
      obtain ⟨C, hC0, hC⟩ := ih (fun u hu => hsub u (List.mem_cons_of_mem _ hu))
      have ht := hsub t List.mem_cons_self
      obtain ⟨hv, hl⟩ := termValue_val (A := A) (r := r) htm
      obtain ⟨D, hD0, hD⟩ := termProd_le Q env t (hQ t ht) (hs t ht) hl
      refine ⟨D + C, add_nonneg hD0 hC0, fun N hN => ?_⟩
      have hN0 : 0 < N := by linarith
      have hsum0 : 0 ≤ (ms.map fun t => N ^ (2 * val A r t)).sum :=
        List.sum_nonneg fun x hx => by
          obtain ⟨u, _, rfl⟩ := List.mem_map.mp hx
          exact Real.rpow_nonneg hN0.le _
      have hpow0 : 0 ≤ N ^ (2 * val A r m) := Real.rpow_nonneg hN0.le _
      simp only [List.map_cons, List.sum_cons]
      rw [← hv] at hD
      nlinarith [hD N hN, hC N hN]
  obtain ⟨C, hC0, hC⟩ := key c.terms ts (fun t ht => ht) h2
  obtain ⟨K, hK⟩ := hq
  refine ⟨max K 0 * C, fun N hN => ?_⟩
  have hcs : claimSum c Q N ≤ C * (ts.map fun t => N ^ (2 * val A r t)).sum := hC N hN
  have hcs0 : 0 ≤ claimSum c Q N := List.sum_nonneg fun x hx => by
    obtain ⟨t, ht, rfl⟩ := List.mem_map.mp hx
    exact List.prod_nonneg fun y hy => by
      obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hy
      exact Real.rpow_nonneg (hQ t ht p hp N hN) _
  calc q N ≤ K * claimSum c Q N := hK N hN
    _ ≤ max K 0 * claimSum c Q N := mul_le_mul_of_nonneg_right (le_max_left _ _) hcs0
    _ ≤ max K 0 * (C * (ts.map fun t => N ^ (2 * val A r t)).sum) :=
        mul_le_mul_of_nonneg_left hcs (le_max_right _ _)
    _ = max K 0 * C * (ts.map fun t => N ^ (2 * val A r t)).sum := by ring

/-- From the sum of terms to their max (`exponents.mono_max`): with every rate ≥ 0, each term's power is at most
    the max's. -/
theorem upper_of_upperSum (hr : ∀ a, 0 ≤ r a) {q : ℝ → ℝ} {ts : List Exp} {m : Exp}
    (h : UpperSum A r q ts) (hm : maxList ts = some m) : Upper A r q m := by
  obtain ⟨C, hC⟩ := h
  refine ⟨max C 0 * ts.length, fun N hN => ?_⟩
  have hN0 : 0 < N := by linarith
  have hle : (ts.map fun t => N ^ (2 * val A r t)).sum ≤ ts.length * N ^ (2 * val A r m) := by
    have : ∀ x ∈ ts.map (fun t => N ^ (2 * val A r t)), x ≤ N ^ (2 * val A r m) := by
      intro x hx
      obtain ⟨t, ht, rfl⟩ := List.mem_map.mp hx
      exact Real.rpow_le_rpow_of_exponent_le hN (by linarith [val_le_maxList A r hr hm t ht])
    simpa using List.sum_le_length_nsmul _ _ this
  have hsum0 : 0 ≤ (ts.map fun t => N ^ (2 * val A r t)).sum := List.sum_nonneg fun x hx => by
    obtain ⟨u, _, rfl⟩ := List.mem_map.mp hx
    exact Real.rpow_nonneg hN0.le _
  calc q N ≤ C * (ts.map fun t => N ^ (2 * val A r t)).sum := hC N hN
    _ ≤ max C 0 * (ts.map fun t => N ^ (2 * val A r t)).sum := mul_le_mul_of_nonneg_right (le_max_left _ _) hsum0
    _ ≤ max C 0 * (ts.length * N ^ (2 * val A r m)) := mul_le_mul_of_nonneg_left hle (le_max_right _ _)
    _ = max C 0 * ts.length * N ^ (2 * val A r m) := by ring

end claims

section present

variable {A r}

theorem sum_filter_of_zero {α : Type} (L : List α) (P : α → Bool) (f : α → ℝ) (h : ∀ x ∈ L, P x = false → f x = 0) :
    ((L.filter P).map f).sum = (L.map f).sum := by
  induction L with
  | nil => rfl
  | cons a L ih =>
    have ih' := ih (fun x hx => h x (List.mem_cons_of_mem _ hx))
    by_cases hp : P a = true
    · simp [hp, ih']
    · have hp' : P a = false := by simpa using hp
      simp [hp', ih', h a List.mem_cons_self hp']

/-- A term with an absent input (quantity 0, positive coefficient) vanishes. -/
theorem termProd_eq_zero (Q : String → ℝ → ℝ) (N : ℝ) (t : List (String × Rat)) (p : String × Rat) (hp : p ∈ t)
    (hpos : 0 < p.2) (hz : Q p.1 N = 0) : termProd Q N t = 0 := by
  unfold termProd
  apply List.prod_eq_zero
  refine List.mem_map.mpr ⟨p, hp, ?_⟩
  rw [hz, Real.zero_rpow]
  exact_mod_cast hpos.ne'

/-- Generic soundness of `rules._present`: the terms with an absent input (no change in this channel: its quantity
    is 0) are dropped, which is exact when each of them vanishes. -/
theorem present_sound (c : Claim) (inputs : List (String × Option Exp)) (ts : List Exp) (s s' : Effects)
    (h : (c.present inputs).run s = .ok (ts, s')) (Q : String → ℝ → ℝ)
    (hQ : ∀ t ∈ c.terms, ∀ p ∈ t, ∀ N : ℝ, 1 ≤ N → 0 ≤ Q p.1 N)
    (hs : ∀ t ∈ c.terms, Scaled A r Q (inputs.filterMap fun (n, v) => v.map fun x => (n, x)) t)
    (hdrop : ∀ t ∈ c.terms,
      (t.all fun (n, _) => (inputs.filterMap fun (n, v) => v.map fun x => (n, x)).any (·.1 == n)) = false →
      ∀ N : ℝ, 1 ≤ N → termProd Q N t = 0)
    (q : ℝ → ℝ) (hq : ∃ K, ∀ N : ℝ, 1 ≤ N → q N ≤ K * claimSum c Q N) : UpperSum A r q ts := by
  unfold Claim.present at h
  refine exponent_sound _ _ ts s s' h Q (fun t ht => hQ t (List.mem_filter.mp ht).1)
    (fun t ht => hs t (List.mem_filter.mp ht).1) q ?_
  obtain ⟨K, hK⟩ := hq
  refine ⟨K, fun N hN => (hK N hN).trans_eq ?_⟩
  congr 1
  unfold claimSum
  exact (sum_filter_of_zero _ _ _ fun t ht hP => hdrop t ht hP N hN).symm

end present

section counts

variable {A r}

/-- A size n = N^(val e) (exact), read as its square (the claims' convention). -/
theorem upper_count {n : ℝ → ℝ} {e : Exp} (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r e) :
    Upper A r (fun N => n N ^ 2) e :=
  ⟨1, fun N hN => by
    show n N ^ 2 ≤ _
    rw [hn N hN, one_mul, ← Real.rpow_natCast, ← Real.rpow_mul (by linarith)]
    norm_num [mul_comm]⟩

theorem lower_count {n : ℝ → ℝ} {e : Exp} (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r e) :
    Lower A r (fun N => n N ^ 2) e :=
  ⟨1, one_pos, fun N hN => by
    show _ ≤ n N ^ 2
    rw [hn N hN, one_mul, ← Real.rpow_natCast, ← Real.rpow_mul (by linarith)]
    norm_num [mul_comm]⟩

theorem upper_mono (hr : ∀ a, 0 ≤ r a) {q : ℝ → ℝ} {e g : Exp} (h : Upper A r q e) (hle : ∀ x, get e x ≤ get g x) :
    Upper A r q g := by
  obtain ⟨C, hC0, hC⟩ := upper_nonneg_const h
  refine ⟨C, fun N hN => (hC N hN).trans (mul_le_mul_of_nonneg_left ?_ hC0)⟩
  exact Real.rpow_le_rpow_of_exponent_le hN (by linarith [val_mono A r hr hle])

end counts

section maxterm

variable {A r}

theorem exponent_length (c : Claim) (env : List (String × Exp)) (ts : List Exp) (s s' : Effects)
    (h : (c.exponent env).run s = .ok (ts, s')) : ts.length = c.terms.length := by
  unfold Claim.exponent at h
  simp only [StateT.run, StateT.lift] at h
  cases hm : c.terms.mapM (c.termValue env) with
  | error e => rw [hm] at h; cases h
  | ok v =>
    rw [hm] at h; cases h
    exact ((mapM_forall₂ _ _ _ hm).length_eq).symm

theorem maxList_some {ts : List Exp} (h : ts ≠ []) : ∃ m, maxList ts = some m := by
  cases ts with
  | nil => exact absurd rfl h
  | cons e es => exact ⟨_, rfl⟩

/-- `exponent_sound` with the max taken (a claim with at least one term). -/
theorem exponent_sound_max (hr : ∀ a, 0 ≤ r a) (c : Claim) (hc : c.terms ≠ []) (env : List (String × Exp))
    (ts : List Exp) (s s' : Effects) (h : (c.exponent env).run s = .ok (ts, s')) (Q : String → ℝ → ℝ)
    (hQ : ∀ t ∈ c.terms, ∀ p ∈ t, ∀ N : ℝ, 1 ≤ N → 0 ≤ Q p.1 N)
    (hs : ∀ t ∈ c.terms, Scaled A r Q env t) (q : ℝ → ℝ)
    (hq : ∃ K, ∀ N : ℝ, 1 ≤ N → q N ≤ K * claimSum c Q N) : ∃ m, maxList ts = some m ∧ Upper A r q m := by
  have hlen := exponent_length c env ts s s' h
  obtain ⟨m, hm⟩ := maxList_some (ts := ts) (by
    intro hts; rw [hts] at hlen; exact hc (List.length_eq_zero_iff.mp hlen.symm))
  exact ⟨m, hm, upper_of_upperSum hr (exponent_sound c env ts s s' h Q hQ hs q hq) hm⟩

end maxterm

section prune

theorem pruneLe_iff (a b : Exp) : (Exp.one.le (b.sub a) = true) ↔ ∀ x, get a x ≤ get b x := by
  rw [le_true_iff]
  simp [sub_nonneg]

theorem mem_zip_range {ts : List Exp} {k : Nat} {u : Exp} :
    (k, u) ∈ (List.range ts.length).zip ts ↔ ∃ h : k < ts.length, ts[k] = u := by
  rw [List.mem_iff_getElem]
  constructor
  · rintro ⟨i, hi, he⟩
    simp only [List.length_zip, List.length_range, min_self] at hi
    simp only [List.getElem_zip, List.getElem_range, Prod.mk.injEq] at he
    obtain ⟨rfl, rfl⟩ := he
    exact ⟨hi, rfl⟩
  · rintro ⟨hk, rfl⟩
    exact ⟨k, by simpa using hk, by simp⟩

theorem mem_prune_of_kept (ts : List Exp) (j : Nat) (hj : j < ts.length)
    (hkeep : ∀ k (hk : k < ts.length), k ≠ j → (∀ x, get ts[j] x ≤ get ts[k] x) →
      (k < j ∨ ¬ ∀ x, get ts[k] x ≤ get ts[j] x) → False) :
    ts[j] ∈ prune ts := by
  unfold prune
  rw [List.mem_filterMap]
  refine ⟨(j, ts[j]), mem_zip_range.mpr ⟨hj, rfl⟩, ?_⟩
  simp only
  rw [if_neg]
  rw [List.any_eq_true]
  rintro ⟨⟨k, u⟩, hku, hc⟩
  obtain ⟨hk, rfl⟩ := mem_zip_range.mp hku
  simp only [Bool.and_eq_true, bne_iff_ne, ne_eq, Bool.or_eq_true, decide_eq_true_eq, Bool.not_eq_true',
    pruneLe_iff] at hc
  obtain ⟨⟨hne, hle⟩, hor⟩ := hc
  refine hkeep k hk hne hle ?_
  rcases hor with h | h
  · exact Or.inl h
  · right
    intro hall
    have := (pruneLe_iff ts[k] ts[j]).mpr hall
    rw [this] at h
    exact Bool.noConfusion h

/-- Every term is dominated (on every axis) by a term `_prune` keeps. -/
theorem prune_dominates (ts : List Exp) (t : Exp) (ht : t ∈ ts) :
    ∃ u ∈ prune ts, ∀ x, get t x ≤ get u x := by
  classical
  -- the axes in play, and a potential that increases strictly along strict domination
  let A0 : Finset String := (ts.flatMap Exp.axes).toFinset
  let pot : Exp → ℚ := fun u => ∑ a ∈ A0, get u a
  have hstrict : ∀ u v, u ∈ ts → v ∈ ts → (∀ x, get u x ≤ get v x) → ¬ (∀ x, get v x ≤ get u x) → pot u < pot v := by
    intro u v hu hv hle hnot
    simp only [not_forall, not_le] at hnot
    obtain ⟨x, hx⟩ := hnot
    have hxA : x ∈ A0 := by
      by_contra hxA
      have hu0 : get u x = 0 := get_eq_zero_of_not_mem u x (fun h => hxA (by
        simp only [A0, List.mem_toFinset, List.mem_flatMap]; exact ⟨u, hu, h⟩))
      have hv0 : get v x = 0 := get_eq_zero_of_not_mem v x (fun h => hxA (by
        simp only [A0, List.mem_toFinset, List.mem_flatMap]; exact ⟨v, hv, h⟩))
      rw [hu0, hv0] at hx; exact lt_irrefl _ hx
    exact Finset.sum_lt_sum (fun a _ => hle a) ⟨x, hxA, hx⟩
  obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem ht
  let S : Finset Nat := (Finset.range ts.length).filter fun k => ∃ hk : k < ts.length, ∀ x, get ts[i] x ≤ get ts[k] x
  have hiS : i ∈ S := by simp [S, hi]
  obtain ⟨j0, hj0S, hj0max⟩ := Finset.exists_max_image S (fun k => if hk : k < ts.length then pot ts[k] else 0) ⟨i, hiS⟩
  let S' : Finset Nat := S.filter fun k => (if hk : k < ts.length then pot ts[k] else 0) =
    (if hk : j0 < ts.length then pot ts[j0] else 0)
  have hS'ne : S'.Nonempty := ⟨j0, by simp [S', hj0S]⟩
  let j := S'.min' hS'ne
  have hjS' : j ∈ S' := Finset.min'_mem _ _
  have hjS : j ∈ S := (Finset.mem_filter.mp hjS').1
  obtain ⟨hj, hdom⟩ := (Finset.mem_filter.mp hjS).2
  refine ⟨ts[j], mem_prune_of_kept ts j hj ?_, hdom⟩
  intro k hk hne hle hor
  have hkS : k ∈ S := by
    simp only [S, Finset.mem_filter, Finset.mem_range]
    exact ⟨hk, hk, fun x => (hdom x).trans (hle x)⟩
  have hpotj : (if hk : j < ts.length then pot ts[j] else 0) = (if hk : j0 < ts.length then pot ts[j0] else 0) :=
    (Finset.mem_filter.mp hjS').2
  have hmaxk := hj0max k hkS
  rw [dif_pos hk] at hmaxk
  rw [dif_pos hj] at hpotj
  rcases hor with hlt | hnot
  · -- equal terms, an earlier index: contradicts the min
    by_cases heq : ∀ x, get ts[k] x ≤ get ts[j] x
    · have hpk : pot ts[k] = pot ts[j] := le_antisymm (Finset.sum_le_sum fun a _ => heq a)
        (Finset.sum_le_sum fun a _ => hle a)
      have hkS' : k ∈ S' := by
        simp only [S', Finset.mem_filter]
        exact ⟨hkS, by rw [dif_pos hk, hpk, hpotj]⟩
      have := Finset.min'_le S' k hkS'
      exact absurd hlt (not_lt.mpr this)
    · have := hstrict ts[j] ts[k] (List.getElem_mem hj) (List.getElem_mem hk) hle heq
      rw [hpotj] at this
      exact absurd hmaxk (not_le.mpr this)
  · have := hstrict ts[j] ts[k] (List.getElem_mem hj) (List.getElem_mem hk) hle hnot
    rw [hpotj] at this
    exact absurd hmaxk (not_le.mpr this)


/-- `_prune` keeps the scale: the pruned list bounds whatever the full list bounds. -/
theorem upperSum_prune {A : Finset String} {r : String → ℝ} (hr : ∀ a, 0 ≤ r a) {q : ℝ → ℝ} {ts : List Exp}
    (h : UpperSum A r q ts) : UpperSum A r q (prune ts) := by
  obtain ⟨C, hC⟩ := h
  refine ⟨max C 0 * ts.length, fun N hN => ?_⟩
  have hN0 : 0 < N := by linarith
  have hP0 : 0 ≤ ((prune ts).map fun t => N ^ (2 * val A r t)).sum := List.sum_nonneg fun x hx => by
    obtain ⟨u, _, rfl⟩ := List.mem_map.mp hx
    exact Real.rpow_nonneg hN0.le _
  have hle : (ts.map fun t => N ^ (2 * val A r t)).sum ≤ ts.length * ((prune ts).map fun t => N ^ (2 * val A r t)).sum := by
    have : ∀ x ∈ ts.map (fun t => N ^ (2 * val A r t)), x ≤ ((prune ts).map fun t => N ^ (2 * val A r t)).sum := by
      intro x hx
      obtain ⟨t, ht, rfl⟩ := List.mem_map.mp hx
      obtain ⟨u, hu, hdom⟩ := prune_dominates ts t ht
      calc N ^ (2 * val A r t) ≤ N ^ (2 * val A r u) :=
            Real.rpow_le_rpow_of_exponent_le hN (by linarith [val_mono A r hr hdom])
        _ ≤ _ := List.single_le_sum (fun y hy => by
            obtain ⟨w, _, rfl⟩ := List.mem_map.mp hy
            exact Real.rpow_nonneg hN0.le _) _ (List.mem_map.mpr ⟨u, hu, rfl⟩)
    simpa using List.sum_le_length_nsmul _ _ this
  have hS0 : 0 ≤ (ts.map fun t => N ^ (2 * val A r t)).sum := List.sum_nonneg fun x hx => by
    obtain ⟨u, _, rfl⟩ := List.mem_map.mp hx
    exact Real.rpow_nonneg hN0.le _
  calc q N ≤ C * (ts.map fun t => N ^ (2 * val A r t)).sum := hC N hN
    _ ≤ max C 0 * (ts.map fun t => N ^ (2 * val A r t)).sum := mul_le_mul_of_nonneg_right (le_max_left _ _) hS0
    _ ≤ max C 0 * (ts.length * ((prune ts).map fun t => N ^ (2 * val A r t)).sum) :=
        mul_le_mul_of_nonneg_left hle (le_max_right _ _)
    _ = max C 0 * ts.length * ((prune ts).map fun t => N ^ (2 * val A r t)).sum := by ring

end prune

end TensorEngine.Rules
