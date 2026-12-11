/- Soundness of `Ext.eqv` (`Core/Ext.lean`), the decision `Ix` extents are compared by: a `true` verdict means the two
   expressions agree under every integer assignment of the variables.

   Two steps. `norm_eval`: the polynomial `norm` returns evaluates like the expression (a floor by `n` is a polynomial
   once `n` divides every non-constant coefficient). `subst_eval`: writing each variable as `L·y + r` with `r` its
   residue mod `L`, the expression at the variables equals the substituted expression at the quotients `y`; the
   enumerated residue assignments include the actual one, so equal normal forms on all of them give equality. -/
import Mathlib.Tactic.Ring
import TensorEngine.Core.Ext

namespace TensorEngine.Core.Ext

theorem Mono.eval_perm {ρ : String → Int} {m m' : Mono} (h : m.Perm m') : Mono.eval ρ m = Mono.eval ρ m' := by
  induction h with
  | nil => rfl
  | cons x _ ih => simp [Mono.eval, ih]
  | swap x y l => simp only [Mono.eval]; ring
  | trans _ _ ih₁ ih₂ => exact ih₁.trans ih₂

theorem Mono.eval_append (ρ : String → Int) (a b : Mono) : Mono.eval ρ (a ++ b) = Mono.eval ρ a * Mono.eval ρ b := by
  induction a with
  | nil => simp [Mono.eval]
  | cons x a ih => simp [Mono.eval, ih, Int.mul_assoc]

theorem Mono.eval_mul (ρ : String → Int) (a b : Mono) : Mono.eval ρ (Mono.mul a b) = Mono.eval ρ a * Mono.eval ρ b :=
  (Mono.eval_perm (List.mergeSort_perm _ _)).trans (Mono.eval_append ρ a b)

theorem Poly.eval_append (ρ : String → Int) (p q : Poly) : Poly.eval ρ (p ++ q) = Poly.eval ρ p + Poly.eval ρ q := by
  induction p with
  | nil => simp [Poly.eval]
  | cons t p ih => obtain ⟨c, m⟩ := t; simp only [List.cons_append, Poly.eval, ih]; ring

theorem Poly.eval_perm {ρ : String → Int} {p q : Poly} (h : p.Perm q) : Poly.eval ρ p = Poly.eval ρ q := by
  induction h with
  | nil => rfl
  | cons t _ ih => obtain ⟨c, m⟩ := t; simp [Poly.eval, ih]
  | swap s t l => obtain ⟨c, m⟩ := s; obtain ⟨d, n⟩ := t; simp only [Poly.eval]; ring
  | trans _ _ ih₁ ih₂ => exact ih₁.trans ih₂

theorem Poly.eval_scale (ρ : String → Int) (s : Int × Mono) (q : Poly) :
    Poly.eval ρ (q.map fun t => (s.1 * t.1, Mono.mul s.2 t.2)) = s.1 * Mono.eval ρ s.2 * Poly.eval ρ q := by
  induction q with
  | nil => simp [Poly.eval]
  | cons t q ih => obtain ⟨c, m⟩ := t; simp only [List.map_cons, Poly.eval, Mono.eval_mul, ih]; ring

theorem Poly.eval_mul (ρ : String → Int) (p q : Poly) : Poly.eval ρ (Poly.mul p q) = Poly.eval ρ p * Poly.eval ρ q := by
  induction p with
  | nil => simp [Poly.mul, Poly.eval]
  | cons s p ih =>
    simp only [Poly.mul, List.flatMap_cons, Poly.eval_append] at ih ⊢
    rw [Poly.eval_scale, ih]
    obtain ⟨c, m⟩ := s
    simp only [Poly.eval]
    ring

theorem Poly.eval_addTerm (ρ : String → Int) (t : Int × Mono) (p : Poly) :
    Poly.eval ρ (Poly.addTerm t p) = t.1 * Mono.eval ρ t.2 + Poly.eval ρ p := by
  induction p with
  | nil => simp [Poly.addTerm, Poly.eval]
  | cons s p ih =>
    obtain ⟨c, m⟩ := s
    obtain ⟨d, n⟩ := t
    by_cases h : m = n
    · subst h; simp [Poly.addTerm, Poly.eval]; ring
    · simp [Poly.addTerm, h, Poly.eval, ih]; ring

theorem Poly.eval_foldr_addTerm (ρ : String → Int) (p : Poly) :
    Poly.eval ρ (p.foldr Poly.addTerm []) = Poly.eval ρ p := by
  induction p with
  | nil => rfl
  | cons t p ih => obtain ⟨c, m⟩ := t; simp [Poly.eval_addTerm, Poly.eval, ih]

theorem Poly.eval_filter (ρ : String → Int) (p : Poly) :
    Poly.eval ρ (p.filter fun t => t.1 != 0) = Poly.eval ρ p := by
  induction p with
  | nil => rfl
  | cons t p ih =>
    obtain ⟨c, m⟩ := t
    by_cases h : c = 0
    · simp [h, Poly.eval, ih]
    · simp [h, Poly.eval, ih]

/-- Verifies `canon`: the normal form is evaluation-preserving. -/
theorem Poly.canon_eval (ρ : String → Int) (p : Poly) : Poly.eval ρ p.canon = Poly.eval ρ p := by
  unfold Poly.canon
  rw [Poly.eval_perm (List.mergeSort_perm _ _), Poly.eval_filter, Poly.eval_foldr_addTerm]

theorem Poly.eval_split (ρ : String → Int) (p : Poly) : Poly.eval ρ p = p.const + Poly.eval ρ p.rest := by
  induction p with
  | nil => simp [Poly.const, Poly.rest, Poly.eval]
  | cons t p ih =>
    obtain ⟨c, m⟩ := t
    cases m with
    | nil => simp only [Poly.const, Poly.rest, List.filter_cons] at ih ⊢; simp [Poly.eval, Mono.eval, ih]; ring
    | cons x m => simp only [Poly.const, Poly.rest, List.filter_cons] at ih ⊢; simp [Poly.eval, ih]; ring

theorem Poly.eval_div (ρ : String → Int) (n : Nat) (q : Poly) (h : ∀ t ∈ q, (n : Int) ∣ t.1) :
    (n : Int) * Poly.eval ρ (q.map fun t => (t.1 / (n : Int), t.2)) = Poly.eval ρ q := by
  induction q with
  | nil => simp [Poly.eval]
  | cons t q ih =>
    obtain ⟨c, m⟩ := t
    have hc := h (c, m) (by simp)
    have ih := ih fun t ht => h t (List.mem_cons_of_mem _ ht)
    simp only [List.map_cons, Poly.eval]
    rw [Int.mul_add, ih, ← Int.mul_assoc, Int.mul_ediv_cancel' hc]

theorem fdiv_nat (a : Int) (n : Nat) : Int.fdiv a n = a / n := by
  rw [Int.fdiv_eq_ediv]
  simp

theorem fmod_nat (a : Int) (n : Nat) : Int.fmod a n = a % n := by
  rw [Int.fmod_eq_emod]
  simp

theorem Poly.eval_fdiv {p q : Poly} {n : Nat} (h : p.fdiv n = some q) (ρ : String → Int) :
    Poly.eval ρ q = Int.fdiv (Poly.eval ρ p) n := by
  unfold Poly.fdiv at h
  split at h
  · rename_i hd
    obtain ⟨hn, hd⟩ := hd
    cases h
    have hn' : (n : Int) ≠ 0 := by omega
    rw [Poly.eval_split ρ p, ← Poly.eval_div ρ n p.rest hd, Poly.eval_append]
    simp only [Poly.eval, Mono.eval, fdiv_nat]
    generalize Poly.eval ρ (p.rest.map fun t => (t.1 / (n : Int), t.2)) = k
    rw [Int.add_mul_ediv_left _ _ hn']
    ring
  · cases h

theorem Poly.eval_fmod {p q : Poly} {n : Nat} (h : p.fmod n = some q) (ρ : String → Int) :
    Poly.eval ρ q = Int.fmod (Poly.eval ρ p) n := by
  unfold Poly.fmod at h
  split at h
  · rename_i hd
    obtain ⟨hn, hd⟩ := hd
    cases h
    rw [Poly.eval_split ρ p, ← Poly.eval_div ρ n p.rest hd]
    simp only [Poly.eval, Mono.eval]
    generalize Poly.eval ρ (p.rest.map fun t => (t.1 / (n : Int), t.2)) = k
    rw [fmod_nat, fmod_nat, Int.add_mul_emod_self_left]
    ring
  · cases h


/-- The extreme (`max` if `isMax`, else `min`) of two values. -/
def opv (isMax : Bool) (a b : Int) : Int := if isMax then Max.max a b else Min.min a b

/-- `v` is the greatest (`isMax`) or least element of the list. -/
def Top (isMax : Bool) (l : List Int) (v : Int) : Prop := v ∈ l ∧ ∀ x ∈ l, if isMax then x ≤ v else v ≤ x

theorem Top.single (isMax : Bool) (v : Int) : Top isMax [v] v := by
  cases isMax <;> simp [Top]

theorem Top.append {isMax : Bool} {l l' : List Int} {v v' : Int} (h : Top isMax l v) (h' : Top isMax l' v') :
    Top isMax (l ++ l') (opv isMax v v') := by
  obtain ⟨hm, ha⟩ := h
  obtain ⟨hm', ha'⟩ := h'
  cases isMax
  · simp only [opv, Bool.false_eq_true, ite_false] at ha ha' ⊢
    refine ⟨?_, ?_⟩
    · rcases le_total v v' with hle | hle
      · rw [min_eq_left hle]; exact List.mem_append_left _ hm
      · rw [min_eq_right hle]; exact List.mem_append_right _ hm'
    · intro x hx
      rcases List.mem_append.1 hx with hx | hx
      · exact le_trans (min_le_left _ _) (ha x hx)
      · exact le_trans (min_le_right _ _) (ha' x hx)
  · simp only [opv, ite_true] at ha ha' ⊢
    refine ⟨?_, ?_⟩
    · rcases le_total v v' with hle | hle
      · rw [max_eq_right hle]; exact List.mem_append_right _ hm'
      · rw [max_eq_left hle]; exact List.mem_append_left _ hm
    · intro x hx
      rcases List.mem_append.1 hx with hx | hx
      · exact le_trans (ha x hx) (le_max_left _ _)
      · exact le_trans (ha' x hx) (le_max_right _ _)

theorem Top.unique {isMax : Bool} {l l' : List Int} {v v' : Int} (h : Top isMax l v) (h' : Top isMax l' v')
    (hm : ∀ x, x ∈ l ↔ x ∈ l') : v = v' := by
  have h1 := h.2 v' ((hm v').2 h'.1)
  have h2 := h'.2 v ((hm v).1 h.1)
  cases isMax <;> simp at h1 h2 <;> omega

theorem bound_eval (isMax : Bool) (a b : Ext) (ρ : String → Int) :
    (Ext.bound isMax a b).eval ρ = opv isMax (a.eval ρ) (b.eval ρ) := by
  cases isMax <;> rfl

theorem leaves_top (isMax : Bool) (e : Ext) (ρ : String → Int) :
    Top isMax ((e.leaves isMax).map (·.eval ρ)) (e.eval ρ) := by
  induction e with
  | max a b iha ihb =>
    cases isMax
    · simpa [Ext.leaves] using Top.single false _
    · simpa [Ext.leaves, Ext.eval, opv, List.map_append] using Top.append iha ihb
  | min a b iha ihb =>
    cases isMax
    · simpa [Ext.leaves, Ext.eval, opv, List.map_append] using Top.append iha ihb
    · simpa [Ext.leaves] using Top.single true _
  | _ => simpa [Ext.leaves] using Top.single isMax _

theorem fold_top (isMax : Bool) (xs : List Ext) (x : Ext) (ρ : String → Int) :
    Top isMax ((x :: xs).map (·.eval ρ)) ((Ext.fold isMax x xs).eval ρ) := by
  induction xs generalizing x with
  | nil => simpa [Ext.fold] using Top.single isMax _
  | cons y ys ih =>
    have := Top.append (Top.single isMax (x.eval ρ)) (ih y)
    simpa [Ext.fold, bound_eval] using this

theorem Mono.toExt_eval (T : List Ext) (ρ : String → Int) (m : Mono) :
    (Mono.toExt T m).eval ρ = Mono.eval (Ext.env T ρ) m := by
  induction m with
  | nil => simp [Mono.toExt, Mono.eval, Ext.eval]
  | cons x m ih => simp [Mono.toExt, Mono.eval, Ext.eval, ih, Ext.env]

theorem Poly.toExt_eval (T : List Ext) (ρ : String → Int) (p : Poly) :
    (Poly.toExt T p).eval ρ = Poly.eval (Ext.env T ρ) p := by
  induction p with
  | nil => simp [Poly.toExt, Poly.eval, Ext.eval]
  | cons t p ih => obtain ⟨c, m⟩ := t; simp [Poly.toExt, Poly.eval, Ext.eval, ih, Mono.toExt_eval]

theorem arg_top (isMax : Bool) (T : List Ext) (p : Poly) (ρ : String → Int) :
    Top isMax (((Ext.arg isMax T p)).map (·.eval ρ)) (Poly.eval (Ext.env T ρ) p) := by
  have hc := Poly.canon_eval (Ext.env T ρ) p
  unfold Ext.arg
  generalize p.canon = q at hc ⊢
  rw [← hc]
  split
  · rename_i x
    simp only [Poly.eval, Mono.eval, Ext.env]
    simpa using leaves_top isMax (Ext.atomExt T x) ρ
  · rename_i hne
    rw [List.map_singleton, Poly.toExt_eval]
    exact Top.single _ _

/-- The points above the lower bounds `lb` (a negative bound constrains nothing). -/
def Dom (lb ρ : String → Int) : Prop := ∀ x, 0 ≤ lb x → lb x ≤ ρ x

/-- A polynomial's value on `Dom` stays the same however the table grows. -/
def Stable (lb : String → Int) (T : List Ext) (p : Poly) (A : (String → Int) → Int) : Prop :=
  ∀ U ρ, Dom lb ρ → Poly.eval (Ext.env (T ++ U) ρ) p = A ρ

theorem Stable.grow {lb : String → Int} {T V : List Ext} {p : Poly} {A : (String → Int) → Int}
    (h : Stable lb T p A) : Stable lb (T ++ V) p A :=
  fun U ρ hd => by rw [List.append_assoc]; exact h (V ++ U) ρ hd

/-- Verifies `lower`: the bound holds at every point above `lb`. -/
theorem lower_sound {lb ρ : String → Int} (hd : Dom lb ρ) (e : Ext) {k : Int} (h : Ext.lower lb e = some k) :
    k ≤ e.eval ρ := by
  induction e generalizing k with
  | lit z => cases h; simp [Ext.eval]
  | var x =>
    simp only [Ext.lower] at h
    split at h
    · cases h; exact hd x ‹_›
    · cases h
  | add a b iha ihb =>
    simp only [Ext.lower, Option.bind_eq_some_iff, Option.map_eq_some_iff] at h
    obtain ⟨x, hx, y, hy, rfl⟩ := h
    have := iha hx
    have := ihb hy
    simp only [Ext.eval]; omega
  | mul a b iha ihb =>
    simp only [Ext.lower] at h
    split at h
    · cases h; simp [Ext.eval]
    · simp only [Option.bind_eq_some_iff] at h
      obtain ⟨x, hx, y, hy, h⟩ := h
      split at h
      · rename_i hxy
        cases h
        exact Int.mul_le_mul (iha hx) (ihb hy) hxy.2 (le_trans hxy.1 (iha hx))
      · cases h
  | max a b iha ihb =>
    simp only [Ext.lower, Ext.eval] at h ⊢
    cases ha : Ext.lower lb a with
    | none =>
      cases hb : Ext.lower lb b with
      | none => simp [ha, hb] at h
      | some y => simp only [ha, hb, Option.some.injEq] at h; subst h; have := ihb hb; omega
    | some x =>
      cases hb : Ext.lower lb b with
      | none => simp only [ha, hb, Option.some.injEq] at h; subst h; have := iha ha; omega
      | some y =>
        simp only [ha, hb, Option.some.injEq] at h; subst h
        have := iha ha; have := ihb hb; omega
  | min a b iha ihb =>
    simp only [Ext.lower, Option.bind_eq_some_iff, Option.map_eq_some_iff] at h
    obtain ⟨x, hx, y, hy, rfl⟩ := h
    have := iha hx
    have := ihb hy
    simp only [Ext.eval]; omega
  | fdiv a n _ => cases h
  | fmod a n _ => cases h

/-- Verifies `lbT`: the table's atoms keep their bounds at the point `env`. -/
theorem Dom.lbT {lb ρ : String → Int} (hd : Dom lb ρ) (T U : List Ext) : Dom (Ext.lbT lb T) (Ext.env (T ++ U) ρ) := by
  intro x hx
  by_cases ha : isAtom x = true
  · have hl : Ext.lbT lb T x = (match T[x.toList.length - 1]? with
        | some k => (Ext.lower lb k).getD (-1) | none => -1) := by
      unfold Ext.lbT; exact if_pos ha
    rw [hl] at hx ⊢
    cases hk : T[x.toList.length - 1]? with
    | none => simp [hk] at hx
    | some k =>
      simp only [hk] at hx ⊢
      cases hb : Ext.lower lb k with
      | none => simp [hb] at hx
      | some b =>
        simp only [hb, Option.getD_some]
        have hi : x.toList.length - 1 < T.length := (List.getElem?_eq_some_iff.1 hk).1
        have : Ext.env (T ++ U) ρ x = k.eval ρ := by
          simp [Ext.env, Ext.atomExt, ha, List.getElem?_append_left hi, hk]
        rw [this]
        exact lower_sound hd k hb
  · have hl : Ext.lbT lb T x = lb x := by simp [Ext.lbT, ha]
    rw [hl] at hx ⊢
    have : Ext.env (T ++ U) ρ x = ρ x := by simp [Ext.env, Ext.atomExt, ha, Ext.eval]
    rw [this]; exact hd x hx

theorem Mono.eval_lb {lb ρ : String → Int} (m : Mono) (h : ∀ x ∈ m, 0 ≤ lb x ∧ lb x ≤ ρ x) :
    0 ≤ Mono.eval lb m ∧ Mono.eval lb m ≤ Mono.eval ρ m := by
  induction m with
  | nil => simp [Mono.eval]
  | cons x m ih =>
    obtain ⟨h0, h1⟩ := ih fun y hy => h y (List.mem_cons_of_mem _ hy)
    obtain ⟨hx0, hx1⟩ := h x (by simp)
    exact ⟨Int.mul_nonneg hx0 h0, Int.mul_le_mul hx1 h1 h0 (le_trans hx0 hx1)⟩

theorem Poly.eval_lb {lb ρ : String → Int} (d : Poly)
    (h : ∀ t ∈ d, (∀ x ∈ t.2, 0 ≤ lb x ∧ lb x ≤ ρ x) ∧ (t.2 = [] ∨ 0 ≤ t.1)) :
    Poly.eval lb d ≤ Poly.eval ρ d := by
  induction d with
  | nil => simp [Poly.eval]
  | cons t d ih =>
    obtain ⟨c, m⟩ := t
    have ih := ih fun u hu => h u (List.mem_cons_of_mem _ hu)
    obtain ⟨hm, hc⟩ := h (c, m) (by simp)
    simp only [Poly.eval]
    have : c * Mono.eval lb m ≤ c * Mono.eval ρ m := by
      rcases hc with rfl | hc
      · simp [Mono.eval]
      · exact Int.mul_le_mul_of_nonneg_left (Mono.eval_lb m hm).2 hc
    omega

theorem nonneg_sound {lb : String → Int} {d : Poly} (h : Ext.nonneg lb d = true) {ρ : String → Int}
    (hd : Dom lb ρ) : 0 ≤ Poly.eval ρ d := by
  simp only [Ext.nonneg, Bool.and_eq_true, List.all_eq_true, Bool.or_eq_true, decide_eq_true_eq,
    Bool.not_eq_true'] at h
  obtain ⟨ha, h0⟩ := h
  have := Poly.eval_lb (lb := lb) (ρ := ρ) d fun t ht =>
    ⟨fun x hx => by have h := (ha t ht).1 x hx; exact ⟨h, hd x h⟩, by simpa using (ha t ht).2⟩
  omega

theorem Poly.eval_neg (ρ : String → Int) (q : Poly) : Poly.eval ρ (q.map fun t => (-t.1, t.2)) = - Poly.eval ρ q := by
  induction q with
  | nil => simp [Poly.eval]
  | cons t q ih => obtain ⟨c, m⟩ := t; simp only [List.map_cons, Poly.eval, ih]; ring

/-- Verifies `geq`: a certified `p ≥ q` holds at every point above the lower bounds. -/
theorem geq_sound {lb : String → Int} {p q : Poly} (h : Ext.geq lb p q = true) {ρ : String → Int}
    (hd : Dom lb ρ) : Poly.eval ρ q ≤ Poly.eval ρ p := by
  have := nonneg_sound h hd
  rw [Poly.canon_eval, Poly.eval_append, Poly.eval_neg] at this
  omega

theorem env_atom (T U : List Ext) {i : Nat} (hi : i < T.length) (ρ : String → Int) :
    Poly.eval (Ext.env (T ++ U) ρ) [(1, [atomName i])] = (T[i]).eval ρ := by
  have h1 : isAtom (atomName i) = true := by simp [isAtom, atomName, List.replicate_succ]
  have h2 : (atomName i).toList.length - 1 = i := by simp [atomName]
  simp [Poly.eval, Mono.eval, Ext.env, Ext.atomExt, h1, h2, List.getElem?_append_left hi, List.getElem?_eq_getElem hi]

theorem boundPoly_sound {lb : String → Int} {isMax : Bool} {p q r : Poly} {T T' : List Ext}
    {A B : (String → Int) → Int} (hp : Stable lb T p A) (hq : Stable lb T q B)
    (h : Ext.boundPoly lb isMax p q T = some (r, T')) :
    (∃ V, T' = T ++ V) ∧ Stable lb T' r fun ρ => opv isMax (A ρ) (B ρ) := by
  unfold Ext.boundPoly at h
  split at h
  · rename_i hg
    cases h
    refine ⟨⟨[], by simp⟩, fun U ρ hd => ?_⟩
    have hle := geq_sound hg (hd.lbT T U)
    rw [hp U ρ hd, hq U ρ hd] at hle
    cases isMax <;> simp [opv, hp U ρ hd, hq U ρ hd, hle]
  split at h
  · rename_i hg
    cases h
    refine ⟨⟨[], by simp⟩, fun U ρ hd => ?_⟩
    have hle := geq_sound hg (hd.lbT T U)
    rw [hp U ρ hd, hq U ρ hd] at hle
    cases isMax <;> simp [opv, hp U ρ hd, hq U ρ hd, hle]
  · split at h
    · cases h
    · rename_i x xs hl
      simp only at h
      have htop : ∀ ρ, Dom lb ρ → (Ext.fold isMax x xs).eval ρ = opv isMax (A ρ) (B ρ) := by
        intro ρ hd
        have h1 := hp [] ρ hd
        have h2 := hq [] ρ hd
        simp only [List.append_nil] at h1 h2
        have hs := Top.append (arg_top isMax T p ρ) (arg_top isMax T q ρ)
        rw [h1, h2, ← List.map_append] at hs
        refine Top.unique (fold_top isMax xs x ρ) hs fun y => ?_
        have : ∀ a, a ∈ x :: xs ↔ a ∈ Ext.arg isMax T p ++ Ext.arg isMax T q := fun a => by
          rw [← hl, List.mem_eraseDups, List.mem_mergeSort]
        simp only [List.mem_map]
        exact ⟨fun ⟨a, ha, e⟩ => ⟨a, (this a).1 ha, e⟩, fun ⟨a, ha, e⟩ => ⟨a, (this a).2 ha, e⟩⟩
      split at h
      · rename_i hi
        cases h
        refine ⟨⟨[], by simp⟩, fun U ρ hd => ?_⟩
        beta_reduce
        rw [env_atom T U hi, ← htop ρ hd]
        congr 1
        exact List.getElem_idxOf hi
      · cases h
        refine ⟨⟨_, rfl⟩, fun U ρ hd => ?_⟩
        beta_reduce
        rw [← htop ρ hd, List.append_assoc]
        simp [Poly.eval, Mono.eval, Ext.env, Ext.atomExt, atomName, isAtom, List.replicate_succ]

/-- Verifies `norm`: the polynomial is the expression's value however the table grows, and the table only grows. -/
theorem norm_sound {lb : String → Int} {e : Ext} {T T' : List Ext} {p : Poly} (hv : ∀ x ∈ e.vars, isAtom x = false)
    (h : Ext.norm lb e T = some (p, T')) :
    (∃ V, T' = T ++ V) ∧ Stable lb T' p e.eval := by
  induction e generalizing T T' p with
  | lit z => cases h; exact ⟨⟨[], by simp⟩, fun U ρ _ => by simp [Poly.eval, Mono.eval, Ext.eval]⟩
  | var x =>
    cases h
    refine ⟨⟨[], by simp⟩, fun U ρ _ => ?_⟩
    have := hv x (by simp [Ext.vars])
    simp [Poly.eval, Mono.eval, Ext.eval, Ext.env, Ext.atomExt, this]
  | add a b iha ihb | mul a b iha ihb =>
    simp only [Ext.vars, List.mem_append] at hv
    simp only [Ext.norm, Option.bind_eq_some_iff, Option.map_eq_some_iff] at h
    obtain ⟨⟨pa, T1⟩, ha, ⟨pb, T2⟩, hb, h⟩ := h
    obtain ⟨⟨V1, rfl⟩, sa⟩ := iha (fun x hx => hv x (Or.inl hx)) ha
    obtain ⟨⟨V2, rfl⟩, sb⟩ := ihb (fun x hx => hv x (Or.inr hx)) hb
    simp only [Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    refine ⟨⟨V1 ++ V2, by simp⟩, fun U ρ hd => ?_⟩
    have h1 := (sa.grow (V := V2)) U ρ hd
    have h2 := sb U ρ hd
    simp only [List.append_assoc] at h1 h2 ⊢
    first
    | (simp [Poly.eval_append, h1, h2, Ext.eval]; done)
    | simp [Poly.eval_mul, h1, h2, Ext.eval]
  | fdiv a n iha =>
    simp only [Ext.vars] at hv
    simp only [Ext.norm, Option.bind_eq_some_iff, Option.map_eq_some_iff] at h
    obtain ⟨⟨pa, T1⟩, ha, q, hq, h⟩ := h
    obtain ⟨hV, sa⟩ := iha hv ha
    simp only [Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    exact ⟨hV, fun U ρ hd => by simp [Poly.eval_fdiv hq, sa U ρ hd, Ext.eval]⟩
  | fmod a n iha =>
    simp only [Ext.vars] at hv
    simp only [Ext.norm, Option.bind_eq_some_iff, Option.map_eq_some_iff] at h
    obtain ⟨⟨pa, T1⟩, ha, q, hq, h⟩ := h
    obtain ⟨hV, sa⟩ := iha hv ha
    simp only [Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    exact ⟨hV, fun U ρ hd => by simp [Poly.eval_fmod hq, sa U ρ hd, Ext.eval]⟩
  | max a b iha ihb | min a b iha ihb =>
    simp only [Ext.vars, List.mem_append] at hv
    simp only [Ext.norm, Option.bind_eq_some_iff] at h
    obtain ⟨⟨pa, T1⟩, ha, ⟨pb, T2⟩, hb, h⟩ := h
    obtain ⟨⟨V1, rfl⟩, sa⟩ := iha (fun x hx => hv x (Or.inl hx)) ha
    obtain ⟨⟨V2, rfl⟩, sb⟩ := ihb (fun x hx => hv x (Or.inr hx)) hb
    obtain ⟨⟨V3, rfl⟩, sc⟩ := boundPoly_sound (sa.grow (V := V2)) sb h
    refine ⟨⟨V1 ++ V2 ++ V3, by simp⟩, fun U ρ hd => ?_⟩
    simpa [Ext.eval, opv] using sc U ρ hd

theorem subst_vars {L : Nat} {S : List String} {r : String → Int} (e : Ext) :
    ∀ x ∈ (e.subst L S r).vars, x ∈ e.vars := by
  induction e with
  | lit z => simp [Ext.subst, Ext.vars]
  | var y => intro x hx; by_cases hc : y ∈ S <;> simp_all [Ext.subst, Ext.vars]
  | add a b iha ihb | mul a b iha ihb | max a b iha ihb | min a b iha ihb =>
    intro x hx
    simp only [Ext.subst, Ext.vars, List.mem_append] at hx ⊢
    exact hx.imp (iha x) (ihb x)
  | fdiv a n iha | fmod a n iha => exact iha

/-- Verifies the residue split: at a point whose variables of `S` are `L·y + r` (`r` the residue), the expression equals
    the substituted expression at `y`. -/
theorem subst_eval {L : Nat} {S : List String} {r ρ : String → Int} (e : Ext)
    (h : ∀ x ∈ e.vars, x ∈ S → r x = Int.fmod (ρ x) L) :
    (e.subst L S r).eval (fun x => if x ∈ S then Int.fdiv (ρ x) L else ρ x) = e.eval ρ := by
  induction e with
  | lit z => rfl
  | var x =>
    by_cases hc : x ∈ S
    · simp only [Ext.subst, Ext.eval, hc, ite_true]
      rw [h x (by simp [Ext.vars]) hc, Int.mul_fdiv_add_fmod]
    · simp [Ext.subst, Ext.eval, hc]
  | add a b iha ihb | mul a b iha ihb | max a b iha ihb | min a b iha ihb =>
    simp only [Ext.vars, List.mem_append] at h
    simp [Ext.subst, Ext.eval, iha fun x hx => h x (Or.inl hx), ihb fun x hx => h x (Or.inr hx)]
  | fdiv a n iha | fmod a n iha => simp [Ext.subst, Ext.eval, iha h]

theorem lookup_assign {L : Nat} {f : String → Int} (vs : List String) (h : ∀ x ∈ vs, 0 ≤ f x ∧ f x < L) :
    ∃ a ∈ Ext.assigns L vs, ∀ x ∈ vs, Ext.lookup a x = f x := by
  induction vs with
  | nil => exact ⟨[], by simp [Ext.assigns], by simp⟩
  | cons x xs ih =>
    obtain ⟨a, ha, hl⟩ := ih fun y hy => h y (List.mem_cons_of_mem _ hy)
    obtain ⟨h0, h1⟩ := h x (by simp)
    refine ⟨(x, f x) :: a, ?_, ?_⟩
    · simp only [Ext.assigns, List.mem_flatMap, List.mem_range, List.mem_map]
      exact ⟨(f x).toNat, by omega, a, ha, by simp [Int.toNat_of_nonneg h0]⟩
    · intro y hy
      by_cases hxy : y = x
      · subst hxy; simp [Ext.lookup]
      · have hy' : y ∈ xs := by simpa [hxy] using hy
        have := hl y hy'
        simp only [Ext.lookup] at this ⊢
        rw [List.find?_cons_of_neg (by simp [Ne.symm hxy])]
        exact this

/-- A refuted premise fails at every point (its two sides differ by a nonzero constant). -/
theorem refuted_sound {lb : String → Int} {p : Ext × Ext} (hv : ∀ x ∈ p.1.vars ++ p.2.vars, isAtom x = false)
    (hr : Ext.refuted lb p = true) {ρ : String → Int} (hd : Dom lb ρ) : p.1.eval ρ ≠ p.2.eval ρ := by
  intro heq
  unfold Ext.refuted at hr
  split at hr
  · rename_i c hs
    simp only [Option.map_eq_some_iff] at hs
    obtain ⟨⟨q, T⟩, hn, hq⟩ := hs
    have hv' : ∀ x ∈ (Ext.sub p.1 p.2).vars, isAtom x = false := by
      intro x hx
      simp only [Ext.sub, Ext.vars, List.mem_append, List.not_mem_nil] at hx
      exact hv x (List.mem_append.2 (by rcases hx with h | h | h; exacts [Or.inl h, h.elim, Or.inr h]))
    have h1 := (norm_sound hv' hn).2 [] ρ hd
    have h0 : Poly.eval (Ext.env (T ++ []) ρ) q = 0 := by
      rw [h1]; simp [Ext.sub, Ext.eval, heq]
    have h2 := Poly.canon_eval (Ext.env (T ++ []) ρ) q
    simp only at hq
    rw [hq, h0] at h2
    simp [Poly.eval, Mono.eval] at h2
    simp [h2] at hr
  · cases hr

/-- Verifies `Ext.eqv`: a `true` verdict is equality of the two expressions at every integer point satisfying the
    premises, every count being at least 1. -/
theorem eqv_sound {cap : Nat} {ps : List (Ext × Ext)} {e e' : Ext} (h : Ext.eqv cap ps e e' = true)
    (ρ : String → Int) (hρ : ∀ x, 1 ≤ ρ x) (hps : ∀ p ∈ ps, p.1.eval ρ = p.2.eval ρ) :
    e.eval ρ = e'.eval ρ := by
  simp only [Ext.eqv, Bool.or_eq_true, beq_iff_eq, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true,
    Bool.not_eq_true'] at h
  rcases h with rfl | ⟨⟨⟨hv, hL⟩, -⟩, hall⟩
  · rfl
  · set es := e :: e' :: ps.flatMap fun p => [p.1, p.2] with hes
    set L := es.foldl (fun l x => Nat.lcm l x.modulus) 1
    set S := (es.flatMap Ext.fvars).eraseDups
    have hLi : (0 : Int) < L := by exact_mod_cast hL
    obtain ⟨a, ha, hl⟩ := lookup_assign (f := fun x => Int.fmod (ρ x) L) (L := L) S fun x _ => by
      rw [fmod_nat]
      exact ⟨Int.emod_nonneg _ (by omega), Int.emod_lt_of_pos _ hLi⟩
    have key := hall a ha
    set ρy : String → Int := fun x => if x ∈ S then Int.fdiv (ρ x) L else ρ x with hρy
    have hr : ∀ x, x ∈ S → Ext.lookup a x = Int.fmod (ρ x) L := fun x hx =>
      hl x (by simpa using hx)
    have hsub : ∀ x ∈ es, (x.subst L S (Ext.lookup a)).eval ρy = x.eval ρ := fun x _ =>
      subst_eval x fun y _ hy => hr y hy
    have hvs : ∀ x ∈ es, ∀ y ∈ (x.subst L S (Ext.lookup a)).vars, isAtom y = false := fun x hx y hy =>
      hv x hx y (subst_vars x y hy)
    have hd0 : ∀ x, 0 ≤ Ext.lbv S (Ext.lookup a) x ∧ Ext.lbv S (Ext.lookup a) x ≤ ρy x := fun x => by
      have hx := hρ x
      by_cases hS : x ∈ S
      · have hy : ρy x = Int.fdiv (ρ x) L := by simp [hρy, hS]
        have hlb : Ext.lbv S (Ext.lookup a) x = if Int.fmod (ρ x) L = 0 then 1 else 0 := by
          simp [Ext.lbv, hS, hr x hS]
        have hm := Int.mul_fdiv_add_fmod (ρ x) L
        have hq : 0 ≤ Int.fdiv (ρ x) L := by rw [fdiv_nat]; exact Int.ediv_nonneg (by omega) (by omega)
        rw [hy, hlb]
        by_cases h0 : Int.fmod (ρ x) L = 0
        · simp only [h0, ite_true]
          refine ⟨by omega, ?_⟩
          rw [h0, Int.add_zero] at hm
          by_contra hlt
          have hle : Int.fdiv (ρ x) L ≤ 0 := by omega
          have h1 := Int.mul_nonpos_of_nonneg_of_nonpos hLi.le hle
          rw [hm] at h1
          omega
        · simp [h0, hq]
      · simp [Ext.lbv, hS, hρy]
        omega
    have hd : Dom (Ext.lbv S (Ext.lookup a)) ρy := fun x _ => (hd0 x).2
    have mem_e : e ∈ es := by simp [hes]
    have mem_e' : e' ∈ es := by simp [hes]
    simp only [List.any_eq_true] at key
    rcases key with ⟨p, hp, hrf⟩ | key
    · have hpm : p ∈ ps := hp
      have : p.1 ∈ es ∧ p.2 ∈ es := by
        simp only [hes, List.mem_cons, List.mem_flatMap]
        exact ⟨Or.inr (Or.inr ⟨p, hpm, by simp⟩), Or.inr (Or.inr ⟨p, hpm, by simp⟩)⟩
      exact absurd (by rw [hsub _ this.1, hsub _ this.2]; exact hps p hpm)
        (refuted_sound (p := (p.1.subst L S (Ext.lookup a), p.2.subst L S (Ext.lookup a)))
          (fun y hy => by
            rcases List.mem_append.1 hy with hy | hy
            · exact hvs _ this.1 y hy
            · exact hvs _ this.2 y hy) hrf hd)
    · split at key
      · rename_i p T hp
        split at key
        · rename_i q T2 hq
          have hpq : p.canon = q.canon := by simpa using key
          obtain ⟨-, sp⟩ := norm_sound (hvs e mem_e) hp
          obtain ⟨⟨V2, rfl⟩, sq⟩ := norm_sound (hvs e' mem_e') hq
          have h1 := (sp.grow (V := V2)) [] ρy hd
          have h2 := sq [] ρy hd
          beta_reduce at h1 h2
          rw [← hsub e mem_e, ← hsub e' mem_e', ← h1, ← h2, ← Poly.canon_eval, hpq, Poly.canon_eval]
        · cases key
      · cases key

end TensorEngine.Core.Ext
