/- A floored divisor's branch read in the core (`Linear.lean`: `floorExact`, `Expr.decided`, `Expr.overstated`,
   `Cert.floorPremised`). The read `ite (flag floor_bound) a b` evaluates the branch the op's flag takes
   (`eval_floor_read`). Where that branch is termwise at most the other by a constant (`floorExact`) it is the
   divisor's limit reading and the read is dropped (`floorExact_below`: below on every key, equal on every LP unknown,
   so below at every point of the unknowns). Otherwise the read is kept: a monotone position covers it, a non-monotone
   one names it (`floor_read_decided`), so a lower-bound row refuses its replay (`floor_read_overstated`); on its
   stated premise it is named nowhere (`floor_premised_read`, `Cert.floorPremised_stated`).
   Trusted: that a floored divisor D, D^2 = m + eps or max(m, eps), is at least sqrt m and sqrt eps, so each branch's
   reading is an upper bound of the divisor's and the smaller one is its limit reading
   (`primitives.norm.through_floor`); and the premise text matching the op line's `floor_bound`. -/
import TensorEngine.Core.CertData
import TensorEngine.Proofs.RuleCheck.Exp

namespace TensorEngine.Rules

open Exp

/-! ### The branch read -/

theorem get_le_of_all (e : Exp) (h : e.all fun (k, q) => !k.startsWith "$" && decide (q ≤ 0)) (k : String) :
    get e k ≤ 0 ∧ (k.startsWith "$" = true → get e k = 0) := by
  induction e with
  | nil => simp [get_nil]
  | cons p e ih =>
    obtain ⟨k0, q⟩ := p
    simp only [List.all_cons, Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq] at h
    obtain ⟨⟨h1, h2⟩, h3⟩ := h
    rw [get_cons]
    by_cases hk : k0 = k
    · subst hk
      exact ⟨by simpa using h2, fun h => by simp [h] at h1⟩
    · simpa [hk] using ih h3

theorem termsBelow_spec {xs ys : List Exp} (h : termsBelow xs ys = true) :
    xs.length = ys.length ∧ ∀ p ∈ xs.zip ys, ∀ k, get p.1 k ≤ get p.2 k ∧
      (k.startsWith "$" = true → get p.1 k = get p.2 k) := by
  unfold termsBelow at h
  simp only [Bool.and_eq_true, beq_iff_eq, List.all_eq_true] at h
  refine ⟨h.1, fun p hp k => ?_⟩
  obtain ⟨x, y⟩ := p
  have := get_le_of_all (x.sub y) (by simpa using h.2 (x, y) hp) k
  rw [get_sub] at this
  exact ⟨by linarith [this.1], fun hk => by linarith [this.2 hk]⟩

theorem floorExact_core {env : Env} {c o : Expr}
    (h : (match (eval env c).run' {}, (eval env o).run' {} with
      | .ok xs, .ok ys => termsBelow xs ys | _, _ => false) = true) :
    ∃ xs ys, (eval env c).run' {} = .ok xs ∧ (eval env o).run' {} = .ok ys ∧ xs.length = ys.length ∧
      ∀ p ∈ xs.zip ys, ∀ k, get p.1 k ≤ get p.2 k ∧ (k.startsWith "$" = true → get p.1 k = get p.2 k) := by
  rcases h1 : (eval env c).run' {} with _ | xs <;> rcases h2 : (eval env o).run' {} with _ | ys <;>
    simp only [h1, h2, Bool.false_eq_true] at h
  exact ⟨xs, ys, rfl, rfl, termsBelow_spec h⟩

/-- A floored divisor's branch read evaluates the branch the op's flag takes. -/
theorem eval_floor_read (env : Env) (a b : Expr) :
    eval env (.ite (.flag .floorBound) a b) = eval env (if env.flag .floorBound then a else b) := by
  simp only [eval, holds, pure_bind]
  split <;> rfl

/-- At its limit (`floorExact`) the branch taken is termwise at most the other at every point of the LP's unknowns:
    below on every key, equal on every unknown. -/
theorem floorExact_below (env : Env) (a b : Expr) (h : floorExact env a b = true) :
    ∃ xs ys, (eval env (if env.flag .floorBound then a else b)).run' {} = .ok xs ∧
      (eval env (if env.flag .floorBound then b else a)).run' {} = .ok ys ∧ xs.length = ys.length ∧
      ∀ p ∈ xs.zip ys, ∀ k, p.1.get k ≤ p.2.get k ∧ (k.startsWith "$" = true → p.1.get k = p.2.get k) := by
  unfold floorExact at h
  cases hf : env.flag .floorBound
  · simp only [hf] at h ⊢
    exact floorExact_core h
  · simp only [hf] at h ⊢
    exact floorExact_core h

theorem Expr.mem_overstated (env : Env) (own : Own) (e : Expr) (item : String)
    (h1 : item ∈ e.decided env own false) (h2 : item ∉ e.decided env own true) :
    label item ∈ e.overstated env own := by
  unfold Expr.overstated
  simp only [List.mem_eraseDups, List.mem_map, List.mem_filter]
  exact ⟨item, ⟨h1, by simpa using h2⟩, rfl⟩

/-- A kept read without its premise is named in a non-monotone position and covered in a monotone one. -/
theorem floor_read_decided (env : Env) (own : Own) (a b : Expr) (hp : own.floorPremised = false) :
    "floor bound (base.floor_bound)" ∈ (Expr.ite (.flag .floorBound) a b).decided env own false ∧
    (Expr.ite (.flag .floorBound) a b).decided env own true = a.decided env own true ++ b.decided env own true := by
  simp [Expr.decided, Flag.decided, hp]

/-- Covered, it is over-stated: its replay bounds no lower-bound row (`Cert.boundRead`). -/
theorem floor_read_overstated (env : Env) (own : Own) (a b : Expr) (hp : own.floorPremised = false)
    (hn : "floor bound (base.floor_bound)" ∉ a.decided env own true ++ b.decided env own true) :
    label "floor bound (base.floor_bound)" ∈ (Expr.ite (.flag .floorBound) a b).overstated env own := by
  obtain ⟨h1, h2⟩ := floor_read_decided env own a b hp
  exact Expr.mem_overstated env own _ _ h1 (by rw [h2]; exact hn)

/-- On its stated premise the read is named nowhere. -/
theorem floor_premised_read (env : Env) (own : Own) (a b : Expr) (m : Bool) (hp : own.floorPremised = true) :
    (Expr.ite (.flag .floorBound) a b).decided env own m = a.decided env own m ++ b.decided env own m := by
  simp [Expr.decided, Flag.decided, hp]

end TensorEngine.Rules

namespace TensorEngine.Core.Cert

open TensorEngine.Rules

/-- A premised branch rests on its table family's premise at the op, stated and not decided by the engine. -/
theorem floorPremised_stated (c : Cert) (g : GOp) (f : Protocol.Fields) (h : c.floorPremised g f = true) :
    ∃ family, (floorReading (Protocol.str f "floor_bound" "0" == "1"), family) ∈ Generated.readingsAt ∧
      s!"{family} at {g.out}" ∈ c.stated ∧ (c.decided.lookup s!"{family} at {g.out}").isNone = true := by
  unfold Cert.floorPremised at h
  simp only [List.any_eq_true, Bool.and_eq_true, beq_iff_eq, List.contains_iff_mem] at h
  obtain ⟨⟨key, family⟩, hm, hk, hs, hd⟩ := h
  subst hk
  exact ⟨family, hm, hs, hd⟩

end TensorEngine.Core.Cert
