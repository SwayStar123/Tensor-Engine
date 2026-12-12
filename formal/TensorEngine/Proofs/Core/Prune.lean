/- A symbolic pruning preserves the maximum when it drops only terms below kept ones by constants.
   Only in result positions can we use this or keep all terms: at any point respecting the pruning order this
   changes neither the maximum nor effects, and loses no term. -/
import TensorEngine.Proofs.Core.Floor

namespace TensorEngine.Rules

open Exp

private theorem kept_subset (ts : List Exp) : prune ts ⊆ ts := by
  intro t ht
  obtain ⟨⟨i, u⟩, hm, h⟩ := List.mem_filterMap.mp ht
  dsimp only at h
  split_ifs at h
  · cases h
    exact List.of_mem_zip hm |>.2

/-- Even exact maximum preservation never justifies selecting a term after symbolic pruning. -/
theorem prune_selector_refused (env : Env) (bound : List String) (b : Expr) (i : Nat) (count : Option Nat)
    (h : b.tainted bound = true) :
    (((Expr.prune b).term i count).unpruned env).linearResult env bound = false := by
  simp [Expr.unpruned, Expr.linearResult, Expr.linear, h]

/-- All the same upper bounds, including for an empty list. -/
def SameMax (v : Exp → ℝ) (xs ys : List Exp) : Prop :=
  ∀ q : ℝ, (∀ x ∈ xs, v x ≤ q) ↔ ∀ y ∈ ys, v y ≤ q

/-- The kept terms have the same maximum for arbitrary values of the unknowns. -/
theorem prune_exact {env : Env} {b : Expr} (h : pruneExact env b = true)
    (A : Finset String) (r : String → ℝ) (hr : ∀ k, k.startsWith "$" = false → 0 ≤ r k) :
    ∃ xs, (eval env b).run' {} = .ok xs ∧ SameMax (val A r) (prune xs) xs := by
  unfold pruneExact at h
  cases he : (eval env b).run' {} with
  | error =>
    rw [he] at h
    cases h
  | ok xs =>
    simp only [he, Except.toOption, Option.any_some, List.all_eq_true, List.any_eq_true] at h
    refine ⟨xs, rfl, fun q => ⟨fun hq x hx => ?_, fun hq x hx => hq x (kept_subset xs hx)⟩⟩
    obtain ⟨y, hy, hd⟩ := h x hx
    refine le_trans ?_ (hq y hy)
    apply Finset.sum_le_sum
    intro k _
    have hk := get_le_of_all (x.sub y) (List.all_eq_true.mpr hd) k
    rw [get_sub] at hk
    cases hb : k.startsWith "$" with
    | true => rw [sub_eq_zero.mp (hk.2 hb)]
    | false => exact mul_le_mul_of_nonneg_right (by exact_mod_cast sub_nonpos.mp hk.1) (hr k hb)

variable {v : Exp → ℝ} {xs ys us vs : List Exp}

/-- Each new term is below a retained one at this point. -/
def Expands (v : Exp → ℝ) (xs ys : List Exp) : Prop :=
  xs ⊆ ys ∧ ∀ y ∈ ys, ∃ x ∈ xs, v y ≤ v x

private theorem Expands.same (h : Expands v xs ys) : SameMax v xs ys := by
  refine fun q => ⟨fun hq y hy => ?_, fun hq x hx => hq x (h.1 hx)⟩
  obtain ⟨x, hx, hle⟩ := h.2 y hy
  exact hle.trans (hq x hx)

private theorem Expands.refl : Expands v xs xs := ⟨fun _ h => h, fun y hy => ⟨y, hy, le_rfl⟩⟩

private theorem Expands.cat (h : Expands v xs ys) (g : Expands v us vs) :
    Expands v (xs ++ us) (ys ++ vs) := by
  refine ⟨List.append_subset.mpr ⟨fun _ hx => List.mem_append_left _ (h.1 hx),
    fun _ hu => List.mem_append_right _ (g.1 hu)⟩, fun y hy => ?_⟩
  rcases List.mem_append.mp hy with hy | hy
  · obtain ⟨x, hx, le⟩ := h.2 y hy
    exact ⟨x, List.mem_append_left _ hx, le⟩
  · obtain ⟨x, hx, le⟩ := g.2 y hy
    exact ⟨x, List.mem_append_right _ hx, le⟩

private theorem Expands.sum (h : Expands v xs ys) (g : Expands v us vs)
    (add : ∀ x y, v (Exp.add x y) = v x + v y) :
    Expands v (xs.flatMap fun x => us.map x.add) (ys.flatMap fun y => vs.map y.add) := by
  constructor
  · intro z hz
    obtain ⟨x, hx, hz⟩ := List.mem_flatMap.mp hz
    exact List.mem_flatMap.mpr ⟨x, h.1 hx, List.map_subset _ g.1 hz⟩
  · intro z hz
    obtain ⟨y, hy, hz⟩ := List.mem_flatMap.mp hz
    obtain ⟨w, hw, rfl⟩ := List.mem_map.mp hz
    obtain ⟨x, hx, hle⟩ := h.2 y hy
    obtain ⟨u, hu, gle⟩ := g.2 w hw
    exact ⟨x.add u, List.mem_flatMap.mpr ⟨x, hx, List.mem_map.mpr ⟨u, hu, rfl⟩⟩,
      by
        rw [add, add]
        exact add_le_add hle gle⟩

/-- The local order facts at the prunings in result positions, in their evaluation environments. -/
def OrderedPrunes (v : Exp → ℝ) (env : Env) : Expr → Prop
  | .sum a b | .cat a b => OrderedPrunes v env a ∧ OrderedPrunes v env b
  | .seq _ b => OrderedPrunes v env b
  | .letE n a b => ∀ s xs s', (eval env a).run s = .ok (xs, s') →
      OrderedPrunes v { env with bound := (n, xs) :: env.bound } b
  | .prune b => ∀ s ts s', (eval env b).run s = .ok (ts, s') →
      ∀ t ∈ ts, ∃ u ∈ prune ts, v t ≤ v u
  | _ => True

private theorem bind_ok {α β} {m : RuleM α} {k : α → RuleM β} {s s' : Effects} {b : β}
    (h : (m >>= k).run s = .ok (b, s')) :
    ∃ a s₁, m.run s = .ok (a, s₁) ∧ (k a).run s₁ = .ok (b, s') := by
  rw [StateT.run_bind] at h
  cases he : m.run s with
  | error =>
    rw [he] at h
    cases h
  | ok p =>
    rw [he] at h
    exact ⟨_, _, rfl, h⟩

private theorem bind_run {α β} {m : RuleM α} {k : α → RuleM β} {s s' : Effects} {a : α}
    (h : m.run s = .ok (a, s')) : (m >>= k).run s = (k a).run s' := by
  rw [StateT.run_bind, h]
  rfl

private theorem expand_eval (add : ∀ x y, v (Exp.add x y) = v x + v y)
    (env analysis : Env) (e : Expr) (ord : OrderedPrunes v env e)
    {s s' : Effects} (run : (eval env e).run s = .ok (xs, s')) :
    ∃ ys, (eval env (e.unpruned analysis)).run s = .ok (ys, s') ∧ Expands v xs ys := by
  induction analysis, e using Expr.unpruned.induct generalizing env s s' xs with
  | case1 _ a b ia ib | case2 _ a b ia ib =>
    simp only [OrderedPrunes] at ord
    simp only [Expr.unpruned]
    simp only [eval] at run ⊢
    obtain ⟨as, s₁, ha, hr⟩ := bind_ok run
    obtain ⟨bs, s₂, hb, hr⟩ := bind_ok hr
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Except.ok.inj hr)
    obtain ⟨as', ha', ea⟩ := ia env ord.1 ha
    obtain ⟨bs', hb', eb⟩ := ib env ord.2 hb
    rw [bind_run ha', bind_run hb']
    first | exact ⟨_, rfl, ea.sum eb add⟩ | exact ⟨_, rfl, ea.cat eb⟩
  | case3 _ a b ib | case4 _ n a b ib =>
    simp only [OrderedPrunes] at ord
    simp only [Expr.unpruned]
    simp only [eval] at run ⊢
    obtain ⟨as, s₁, ha, hr⟩ := bind_ok run
    rw [bind_run ha]
    first | exact ib env ord hr | exact ib _ (ord _ _ _ ha) hr
  | case5 _ b ht =>
    simp only [Expr.unpruned, ht, ite_true]
    exact ⟨_, run, .refl⟩
  | case6 _ b ht =>
    simp only [Expr.unpruned, ht]
    simp only [OrderedPrunes] at ord
    simp only [eval] at run
    obtain ⟨ts, s₁, he, hr⟩ := bind_ok run
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Except.ok.inj hr)
    exact ⟨ts, he, kept_subset _, ord _ _ _ he⟩
  | case7 _ e => cases e <;> first | exact ⟨_, run, .refl⟩ | grind

theorem unpruned_max (A : Finset String) (r : String → ℝ) (env : Env) (e : Expr)
    (ord : OrderedPrunes (val A r) env e) {s s' : Effects} (run : (eval env e).run s = .ok (xs, s')) :
    ∃ ys, (eval env (e.unpruned env)).run s = .ok (ys, s') ∧ xs ⊆ ys ∧ SameMax (val A r) xs ys := by
  obtain ⟨ys, he, h⟩ := expand_eval (val_add A r) env env e ord run
  exact ⟨ys, he, h.1, h.same⟩

end TensorEngine.Rules
