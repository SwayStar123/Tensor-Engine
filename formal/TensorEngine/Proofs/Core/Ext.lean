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

/-- Verifies `norm`: the polynomial it returns is the expression's value. -/
theorem norm_eval {e : Ext} {p : Poly} (h : e.norm = some p) (ρ : String → Int) : Poly.eval ρ p = e.eval ρ := by
  induction e generalizing p with
  | lit z => cases h; simp [Poly.eval, Mono.eval, Ext.eval]
  | var x => cases h; simp [Poly.eval, Mono.eval, Ext.eval]
  | add a b iha ihb =>
    simp only [Ext.norm, Option.bind_eq_some_iff, Option.map_eq_some_iff] at h
    obtain ⟨pa, ha, pb, hb, rfl⟩ := h
    simp [Poly.eval_append, iha ha, ihb hb, Ext.eval]
  | mul a b iha ihb =>
    simp only [Ext.norm, Option.bind_eq_some_iff, Option.map_eq_some_iff] at h
    obtain ⟨pa, ha, pb, hb, rfl⟩ := h
    simp [Poly.eval_mul, iha ha, ihb hb, Ext.eval]
  | fdiv a n iha =>
    simp only [Ext.norm, Option.bind_eq_some_iff] at h
    obtain ⟨pa, ha, hq⟩ := h
    simp [Poly.eval_fdiv hq, iha ha, Ext.eval]
  | fmod a n iha =>
    simp only [Ext.norm, Option.bind_eq_some_iff] at h
    obtain ⟨pa, ha, hq⟩ := h
    simp [Poly.eval_fmod hq, iha ha, Ext.eval]
  | max a b => cases h
  | min a b => cases h

theorem eval_congr {e : Ext} {ρ ρ' : String → Int} (h : ∀ x ∈ e.vars, ρ x = ρ' x) : e.eval ρ = e.eval ρ' := by
  induction e with
  | lit z => rfl
  | var x => exact h x (by simp [Ext.vars])
  | add a b iha ihb | mul a b iha ihb | max a b iha ihb | min a b iha ihb =>
    simp only [Ext.vars, List.mem_append] at h
    simp [Ext.eval, iha fun x hx => h x (Or.inl hx), ihb fun x hx => h x (Or.inr hx)]
  | fdiv a n iha | fmod a n iha => simp [Ext.eval, iha h]

/-- Verifies the residue split: at a point whose variables are `L·y + r` (`r` the residue), the expression equals the
    substituted expression at `y`. -/
theorem subst_eval {L : Nat} {r ρ : String → Int} (e : Ext)
    (h : ∀ x ∈ e.vars, r x = Int.fmod (ρ x) L) :
    (e.subst L r).eval (fun x => Int.fdiv (ρ x) L) = e.eval ρ := by
  induction e with
  | lit z => rfl
  | var x =>
    simp only [Ext.subst, Ext.eval]
    rw [h x (by simp [Ext.vars]), Int.mul_fdiv_add_fmod]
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

/-- Verifies `Ext.eqv`: a `true` verdict is equality of the two expressions at every integer point. -/
theorem eqv_sound {cap : Nat} {e e' : Ext} (h : Ext.eqv cap e e' = true) (ρ : String → Int) :
    e.eval ρ = e'.eval ρ := by
  simp only [Ext.eqv, Bool.or_eq_true, beq_iff_eq, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at h
  rcases h with rfl | ⟨⟨hL, -⟩, hall⟩
  · rfl
  · set L := (e.divisors ++ e'.divisors).prod
    set vs := (e.vars ++ e'.vars).eraseDups
    have hLi : (0 : Int) < L := by exact_mod_cast hL
    obtain ⟨a, ha, hl⟩ := lookup_assign (f := fun x => Int.fmod (ρ x) L) (L := L) vs fun x _ => by
      rw [fmod_nat]
      exact ⟨Int.emod_nonneg _ (by omega), Int.emod_lt_of_pos _ hLi⟩
    have key := hall a ha
    have hr : ∀ x ∈ e.vars ++ e'.vars, Ext.lookup a x = Int.fmod (ρ x) L := fun x hx =>
      hl x (List.mem_eraseDups.2 hx)
    split at key
    · rename_i p q hp hq
      have hpq : p.canon = q.canon := by simpa using key
      have h1 := subst_eval (L := L) e (r := Ext.lookup a) (ρ := ρ) fun x hx => hr x (List.mem_append_left _ hx)
      have h2 := subst_eval (L := L) e' (r := Ext.lookup a) (ρ := ρ) fun x hx => hr x (List.mem_append_right _ hx)
      rw [← h1, ← h2, ← norm_eval hp, ← norm_eval hq, ← Poly.canon_eval, ← Poly.canon_eval (p := q), hpq]
    · simp at key

end TensorEngine.Core.Ext
