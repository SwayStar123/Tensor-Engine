/- Group monomials by order: each class contributes its value at base gaps times a common power. -/
import TensorEngine.Proofs.Core.TimeBernstein
import TensorEngine.Proofs.Core.TimeOrder

namespace TensorEngine.Core.Time

noncomputable def Gaps.eval (f : Gaps) (g : ℝ × ℝ) : ℝ := f.num.eval g / f.den.eval g

/-- The gaps at batch B and K steps from base gaps `c`. -/
noncomputable def Clocks.gaps (k : Clocks) (c : ℝ × ℝ) (B K : ℝ) : ℝ × ℝ :=
  (c.1 * k.first.val B K, c.2 * k.second.val B K)

/-- The base gaps a reading speaks of: the given ones, else any in (0, 1). -/
def Clocks.Base (k : Clocks) (c : ℝ × ℝ) : Prop :=
  match k.base with
  | some g => c = ((g.1 : ℝ), (g.2 : ℝ)) ∧ 0 < c.1 ∧ 0 < c.2
  | none => 0 < c.1 ∧ c.1 < 1 ∧ 0 < c.2 ∧ c.2 < 1

theorem Late.of_all {P : ℝ → ℝ → Prop} (h : ∀ B ≥ 1, ∀ K ≥ 1, P B K) : Late P :=
  ⟨1, le_rfl, h⟩

theorem Reads.replace {f g : ℝ → ℝ → ℝ} {l : Lead} (h : Reads f l) (e : Late fun B K => g B K = f B K) :
    Reads g l := by
  rcases l with ⟨o, s⟩
  cases s <;> simp only [Reads] at h ⊢
  all_goals
    first
    | obtain ⟨a, ha, b, hb⟩ := h
      refine ⟨a, ha, b, ?_⟩
      exact (e.and hb).mono fun _ _ _ _ he => he.1.symm ▸ he.2
    | obtain ⟨b, hb⟩ := h
      refine ⟨b, ?_⟩
      exact (e.and hb).mono fun _ _ _ _ he => he.1.symm ▸ he.2

private theorem nodup_keys {α : Type} [BEq α] [LawfulBEq α] : ∀ l : List α, l.eraseDups.Nodup
  | [] => by simp
  | a :: as => by
    rw [List.eraseDups_cons, List.nodup_cons]
    refine ⟨by simp [List.mem_eraseDups], nodup_keys _⟩
termination_by l => l.length
decreasing_by exact Nat.lt_succ_of_le (List.length_filter_le _ _)

private theorem group_sum {α β R : Type} [BEq β] [LawfulBEq β] [DecidableEq β] [AddCommMonoid R]
    (p : List α) (key : α → β) (f : α → R) :
    (p.map f).sum =
      ((p.map key).eraseDups.map fun o => ((p.filter fun a => key a == o).map f).sum).sum := by
  rw [← List.sum_toFinset _ (nodup_keys _)]
  generalize hs : (p.map key).eraseDups.toFinset = s
  have hm : ∀ a ∈ p, key a ∈ s := by
    subst s
    exact fun a h => List.mem_toFinset.mpr (List.mem_eraseDups.mpr (List.mem_map_of_mem h))
  clear hs
  induction p with
  | nil => simp
  | cons a p ih =>
    rw [List.forall_mem_cons] at hm
    simp only [List.map_cons, List.sum_cons, List.filter_cons, beq_iff_eq]
    rw [ih hm.2]
    conv =>
      lhs
      lhs
      rw [← Finset.sum_ite_eq_of_mem s (key a) (fun _ => f a) hm.1]
    rw [← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro o _
    by_cases h : key a = o <;> simp [h]

namespace Poly

private theorem normal_map {R : Type} [AddCommMonoid R] (p : Poly) (f : ℕ × ℕ → ℚ →+ R) :
    (p.normal.map fun a => f a.1 a.2).sum = (p.map fun a => f a.1 a.2).sum := by
  rw [group_sum p Prod.fst]
  unfold normal
  generalize (p.map Prod.fst).eraseDups = ks
  induction ks with
  | nil => simp
  | cons k ks ih =>
    have e : ((p.filter (·.1 == k)).map fun a => f a.1 a.2) =
        ((p.filter (·.1 == k)).map fun a => f k a.2) := by
      exact List.map_congr_left fun a h => by rw [beq_iff_eq.mp (List.mem_filter.mp h).2]
    simp only [List.filterMap_cons, List.map_cons, List.sum_cons, e]
    have he := map_list_sum (f k) ((p.filter (·.1 == k)).map (·.2))
    simp only [List.map_map, Function.comp_def] at he
    rw [← he]
    generalize ((p.filter (·.1 == k)).map (·.2)).sum = w
    by_cases hw : w = 0 <;> simp [hw, ih]

noncomputable def subAt {R : Type} [CommRing R] (φ : ℚ →+* R) (u v : R) (p : Poly) : R :=
  (p.map fun a => φ a.2 * u ^ a.1.1 * v ^ a.1.2).sum

variable {R : Type} [CommRing R] (φ : ℚ →+* R) (u v : R) (p q : Poly)

theorem subAt_normal : subAt φ u v p.normal = subAt φ u v p :=
  normal_map p fun k => (AddMonoidHom.mulRight (v ^ k.2)).comp
    ((AddMonoidHom.mulRight (u ^ k.1)).comp φ.toAddMonoidHom)

theorem subAt_add : subAt φ u v (p.add q) = subAt φ u v p + subAt φ u v q := by
  rw [add, subAt_normal]
  simp [subAt]

theorem subAt_mul : subAt φ u v (p.mul q) = subAt φ u v p * subAt φ u v q := by
  rw [mul, subAt_normal]
  unfold subAt
  induction p with
  | nil => simp
  | cons a p ih =>
    simp only [List.flatMap_cons, List.map_append, List.sum_append, List.map_cons, List.sum_cons, ih, add_mul]
    congr 1
    rw [← List.sum_map_mul_left, List.map_map]
    congr 1
    apply List.map_congr_left
    intro b _
    simp only [Function.comp_apply, map_mul, pow_add]
    ring

theorem eval_normal (g : ℝ × ℝ) : p.normal.eval g = p.eval g := subAt_normal (Rat.castHom ℝ) g.1 g.2 p

theorem eval_add (g : ℝ × ℝ) : (p.add q).eval g = p.eval g + q.eval g := subAt_add (Rat.castHom ℝ) g.1 g.2 p q

theorem eval_neg (g : ℝ × ℝ) : p.neg.eval g = -p.eval g := by
  induction p <;> simp_all [neg, eval, add_comm]

theorem eval_base (g : ℚ × ℚ) : p.eval (g.1, g.2) = p.atBase g := by
  simp [eval, atBase, Rat.cast_list_sum, Function.comp_def]

end Poly

namespace Clocks

variable {k : Clocks} {c : ℝ × ℝ} {p : Poly}

def partLead (k : Clocks) (p : Poly) (o : Order) : Option Lead :=
  match k.base with
  | none => some ⟨o, p.signOnBox⟩
  | some g =>
    let a := p.atBase g
    if a = 0 then none else some ⟨o, if 0 < a then .pos else .neg⟩

private theorem val_order (k : Clocks) (i : ℕ × ℕ) {B K : ℝ} (hb : 0 < B) (hk : 0 < K) :
    (k.order i).val B K = k.first.val B K ^ i.1 * k.second.val B K ^ i.2 := by
  simp only [order, Order.val, Order.add, Order.smul, Rat.cast_add, Rat.cast_mul, Rat.cast_natCast,
    Real.rpow_add hb, Real.rpow_add hk, mul_pow]
  simp_rw [mul_comm (i.1 : ℝ), mul_comm (i.2 : ℝ), Real.rpow_mul_natCast hb.le, Real.rpow_mul_natCast hk.le]
  ring

private theorem part_spec (hc : k.Base c) (p : Poly) (o : Order) :
    match k.partLead p o with
    | none => p.eval c = 0
    | some l => Reads (fun B K => p.eval c * o.val B K) l := by
  have pos (h : 0 < p.eval c) : Reads (fun B K => p.eval c * o.val B K) ⟨o, .pos⟩ :=
    ⟨_, h, p.eval c, Late.of_all fun _ _ _ _ => ⟨le_rfl, le_rfl⟩⟩
  have neg (h : p.eval c < 0) : Reads (fun B K => p.eval c * o.val B K) ⟨o, .neg⟩ :=
    ⟨_, neg_pos.mpr h, -p.eval c, Late.of_all fun _ _ _ _ => by simp⟩
  unfold Base at hc
  unfold partLead
  cases he : k.base with
  | none =>
    rw [he] at hc
    cases hs : p.signOnBox with
    | pos => exact pos (Poly.signOnBox_pos hs ⟨hc.1, hc.2.1⟩ hc.2.2)
    | neg => exact neg (Poly.signOnBox_neg hs ⟨hc.1, hc.2.1⟩ hc.2.2)
    | nonneg =>
      simp only [Poly.signOnBox] at hs
      split_ifs at hs
    | unknown =>
      exact ⟨|p.eval c|, Late.of_all fun B hb K hk => by
        simp [abs_mul, abs_of_pos (o.val_pos hb hk)]⟩
  | some g =>
    rw [he] at hc
    have e : p.eval c = p.atBase g := by rw [hc.1, Poly.eval_base]
    dsimp only
    rcases lt_trichotomy 0 (p.atBase g) with h | h | h
    · simp only [ite_eq_right h.ne', ite_eq_left h]
      apply pos
      rw [e]
      exact_mod_cast h
    · simp [h.symm, e]
    · simp only [ite_eq_right h.ne, ite_eq_right h.not_gt]
      apply neg
      rw [e]
      exact_mod_cast h

def part (k : Clocks) (p : Poly) (o : Order) : Poly := p.filter fun a => k.order a.1 == o

theorem parts_eq (k : Clocks) (p : Poly) :
    k.parts p = (p.map fun a => k.order a.1).eraseDups.filterMap fun o => k.partLead (k.part p o) o := rfl

private theorem parts_spec (hc : k.Base c) (p : Poly) :
    ∃ fs, List.Forall₂ Reads fs (k.parts p) ∧ ∀ B > 0, ∀ K > 0,
      p.eval (k.gaps c B K) = (fs.map fun f => f B K).sum := by
  rw [parts_eq]
  suffices ∀ os : List Order, ∃ fs, List.Forall₂ Reads fs (os.filterMap fun o => k.partLead (k.part p o) o) ∧
      ∀ B > 0, ∀ K > 0, (os.map fun o => (k.part p o).eval (k.gaps c B K)).sum =
        (fs.map fun f => f B K).sum by
    obtain ⟨fs, hs, he⟩ := this (p.map fun a => k.order a.1).eraseDups
    refine ⟨fs, hs, fun B hb K hk => ?_⟩
    rw [← he B hb K hk]
    exact group_sum p (fun a => k.order a.1) _
  intro os
  induction os with
  | nil => exact ⟨[], .nil, fun _ _ _ _ => rfl⟩
  | cons o os ih =>
    obtain ⟨fs, hs, he⟩ := ih
    have e (B : ℝ) (hb : 0 < B) (K : ℝ) (hk : 0 < K) :
        (k.part p o).eval (k.gaps c B K) = (k.part p o).eval c * o.val B K := by
      unfold Poly.eval
      rw [← List.sum_map_mul_right]
      congr 1
      refine List.map_congr_left fun a ha => ?_
      dsimp only [gaps]
      rw [← beq_iff_eq.mp (List.mem_filter.mp ha).2, val_order k _ hb hk, mul_pow, mul_pow]
      ring
    have h := part_spec hc (k.part p o) o
    rw [List.filterMap_cons]
    cases hl : k.partLead (k.part p o) o <;> rw [hl] at h
    · change (k.part p o).eval c = 0 at h
      exact ⟨fs, hs, fun B hb K hk => by simp [e B hb K hk, h, he B hb K hk]⟩
    · exact ⟨_ :: fs, .cons h hs, fun B hb K hk => by simp [e B hb K hk, he B hb K hk]⟩

theorem polyLead_nil (h : k.polyLead p = .ok none) : k.parts p.normal = [] := by
  unfold polyLead at h
  cases hs : k.parts p.normal
  · rfl
  · rename_i a as
    rw [hs] at h
    cases he : Lead.sum (a :: as) <;> simp [he, Functor.map, Except.map] at h

theorem polyLead_reads (hc : k.Base c) {l : Lead} (h : k.polyLead p = .ok (some l)) :
    Reads (fun B K => p.eval (k.gaps c B K)) l := by
  obtain ⟨fs, hs, he⟩ := parts_spec hc p.normal
  have hh : Lead.sum (k.parts p.normal) = .ok l := by
    unfold polyLead at h
    cases hh : k.parts p.normal with
    | nil => simp [hh] at h
    | cons a as =>
      cases hx : Lead.sum (a :: as) <;> simp [hh, hx, Functor.map, Except.map] at h ⊢
      exact h
  exact (Lead.sum_reads hs hh).replace (Late.of_all fun B hb K hk => by
    rw [← he B (by linarith) K (by linarith), Poly.eval_normal])

theorem polyLead_zero (hc : k.Base c) (h : k.polyLead p = .ok none) :
    ∀ B > 0, ∀ K > 0, p.eval (k.gaps c B K) = 0 := by
  obtain ⟨fs, hs, he⟩ := parts_spec hc p.normal
  rw [polyLead_nil h] at hs
  cases hs
  simpa [Poly.eval_normal] using he

end Clocks

theorem bind_ok {α β : Type} {x : Except Refusal α} {f : α → Except Refusal β} {y : β} :
    (x >>= f) = .ok y ↔ ∃ a, x = .ok a ∧ f a = .ok y := by
  cases x <;> simp [Bind.bind, Except.bind]

namespace Clocks

variable {k : Clocks} {c : ℝ × ℝ} {f : Gaps} {l : Lead}

theorem lead_some (h : k.lead f = .ok (some l)) :
    ∃ d n, k.polyLead f.den = .ok (some d) ∧ k.polyLead f.num = .ok (some n) ∧ n.div d = .ok l := by
  unfold lead at h
  obtain ⟨_ | d, hd, h⟩ := bind_ok.mp h
  · contradiction
  obtain ⟨_ | n, hn, h⟩ := bind_ok.mp h
  · dsimp only at h
    split at h <;> cases h
  refine ⟨d, n, hd, hn, ?_⟩
  cases hx : n.div d <;> simp [hx, Functor.map, Except.map] at h ⊢
  exact h

theorem lead_none (h : k.lead f = .ok none) :
    (∃ d, k.polyLead f.den = .ok (some d) ∧ d.sign.exact) ∧ k.polyLead f.num = .ok none := by
  unfold lead at h
  obtain ⟨_ | d, hd, h⟩ := bind_ok.mp h
  · contradiction
  obtain ⟨_ | n, hn, h⟩ := bind_ok.mp h
  · dsimp only at h
    split at h
    · exact ⟨⟨d, hd, by assumption⟩, hn⟩
    · contradiction
  cases hx : n.div d <;> simp [hx, Functor.map, Except.map] at h

theorem lead_reads (hc : k.Base c) (h : k.lead f = .ok (some l)) :
    Reads (fun B K => f.eval (k.gaps c B K)) l := by
  obtain ⟨_, _, hd, hn, he⟩ := lead_some h
  exact Lead.div_reads (polyLead_reads hc hn) (polyLead_reads hc hd) he

theorem lead_zero (hc : k.Base c) (h : k.lead f = .ok none) :
    ∀ B > 0, ∀ K > 0, f.eval (k.gaps c B K) = 0 := by
  intro B hb K hk
  rw [Gaps.eval, polyLead_zero hc (lead_none h).2 B hb K hk, zero_div]

end Clocks
end TensorEngine.Core.Time
