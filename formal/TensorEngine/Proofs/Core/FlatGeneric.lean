/- Generic rays for flat monomials: past any ray, along a positive direction, all but finitely many steps give
   distinct canonical monomials distinct values, and small steps keep strict inequalities. The order search's
   completeness (`Proofs/Core/FlatSearch.lean`) and the summands' (`Proofs/Core/FlatNormal.lean`) rest on it. -/
import Mathlib.Algebra.Polynomial.Roots
import Mathlib.Data.Set.Finite.Basic
import Mathlib.Tactic.LinearCombination
import Mathlib.Topology.Algebra.Order.Field
import Mathlib.Topology.Instances.Real.Lemmas
import TensorEngine.Proofs.Core.Flat

namespace TensorEngine.Core.Flat

variable {r : Int → ℝ}

theorem val_perturb (r u : Int → ℝ) (ε : ℝ) (m : Mono) :
    val (fun i => r i + ε * u i) m = val r m + ε * val u m := by
  unfold val
  rw [← List.sum_map_mul_left, ← List.sum_map_add]
  congr 1
  refine List.map_congr_left fun p _ => ?_
  ring

open Polynomial

/-- A monomial as a polynomial: axis id ↦ degree, exponent ↦ coefficient. -/
private noncomputable def poly (m : Mono) : ℝ[X] :=
  ((Mono.pairs m).map fun p => C (p.2 : ℝ) * X ^ p.1.toNat).sum

private theorem sum_ite_eq_of_mem (l : List (Int × Rat)) (hl : (l.map (·.1)).Pairwise (· < ·))
    (h0 : ∀ p ∈ l, 0 ≤ p.1) (q : Int × Rat) (hq : q ∈ l) :
    (l.map fun p => if q.1.toNat = p.1.toNat then (p.2 : ℝ) else 0).sum = q.2 := by
  induction l with
  | nil => simp at hq
  | cons a t ih =>
    rw [List.map_cons, List.pairwise_cons] at hl
    have ha := h0 a List.mem_cons_self
    have ht : ∀ p ∈ t, 0 ≤ p.1 := fun p hp => h0 p (List.mem_cons_of_mem _ hp)
    have hlt : ∀ p ∈ t, a.1 < p.1 := fun p hp => hl.1 p.1 (List.mem_map_of_mem hp)
    rw [List.map_cons, List.sum_cons]
    rcases List.mem_cons.1 hq with rfl | hq
    · have hzero : (t.map fun p => if q.1.toNat = p.1.toNat then (p.2 : ℝ) else 0).sum = 0 := by
        refine List.sum_eq_zero fun x hx => ?_
        obtain ⟨p, hp, rfl⟩ := List.mem_map.1 hx
        have := hlt p hp
        exact ite_eq_right (by omega)
      rw [hzero, ite_eq_left rfl, add_zero]
    · have := hlt q hq
      rw [ite_eq_right (by omega), zero_add, ih hl.2 ht hq]

private theorem coeff_poly {m : Mono} (hm : Mono.wf m = true) (n : ℕ) :
    (poly m).coeff n = (Mono.get m n : ℝ) := by
  have hcoeff : (poly m).coeff n
      = ((Mono.pairs m).map fun p => if n = p.1.toNat then (p.2 : ℝ) else 0).sum := by
    unfold poly
    induction Mono.pairs m with
    | nil => simp
    | cons a t ih => simp only [List.map_cons, List.sum_cons, coeff_add, coeff_C_mul_X_pow, ih]
  obtain ⟨hl, hp⟩ := pairs_wf hm
  have h0 : ∀ p ∈ Mono.pairs m, 0 ≤ p.1 := fun p h => (hp p h).1
  rw [hcoeff]
  by_cases h : ∃ q ∈ Mono.pairs m, q.1 = (n : Int)
  · obtain ⟨q, hq, hqn⟩ := h
    have := sum_ite_eq_of_mem _ hl h0 q hq
    rw [← hqn, get_of_mem hm hq]
    simpa [hqn] using this
  · rw [get_of_not_mem fun p hp' hpn => h ⟨p, hp', hpn⟩, Rat.cast_zero]
    refine List.sum_eq_zero fun x hx => ?_
    obtain ⟨p, hp', rfl⟩ := List.mem_map.1 hx
    have := h0 p hp'
    exact ite_eq_right fun hn => h ⟨p, hp', by omega⟩

private theorem poly_injective {a b : Mono} (ha : Mono.wf a = true) (hb : Mono.wf b = true)
    (h : poly a = poly b) : a = b := by
  refine eq_of_get ha hb fun i => ?_
  by_cases hi : 0 ≤ i
  · have hc := congrArg (fun P : ℝ[X] => P.coeff i.toNat) h
    simp only [coeff_poly ha, coeff_poly hb, Int.toNat_of_nonneg hi] at hc
    exact_mod_cast hc
  · have hzero : ∀ m : Mono, Mono.wf m = true → Mono.get m i = 0 := by
      intro m hm
      refine get_of_not_mem fun p hp hpi => ?_
      have := ((pairs_wf hm).2 p hp).1
      omega
    rw [hzero a ha, hzero b hb]

private theorem val_eq_eval {m : Mono} (hm : Mono.wf m = true) (t : ℝ) :
    val (fun i => if 0 ≤ i then t ^ i.toNat else 1) m = (poly m).eval t := by
  have h0 : ∀ p ∈ Mono.pairs m, 0 ≤ p.1 := fun p h => ((pairs_wf hm).2 p h).1
  unfold val poly
  revert h0
  induction Mono.pairs m with
  | nil => simp
  | cons a l ih =>
    intro h0
    rw [List.forall_mem_cons] at h0
    simp only [List.map_cons, List.sum_cons, eval_add, eval_mul, eval_C, eval_pow, eval_X, ih h0.2, ite_eq_left h0.1]

/-- A positive direction separating the distinct canonical monomials of `S`: past any ray along it, all but finitely
    many steps give them distinct values. -/
theorem generic (S : List Mono) (hS : ∀ m ∈ S, Mono.wf m = true) :
    ∃ u : Int → ℝ, (∀ i, 0 < u i) ∧ ∀ r : Int → ℝ,
      Set.Finite {ε : ℝ | ∃ a ∈ S, ∃ b ∈ S, a ≠ b ∧ val (fun i => r i + ε * u i) a = val (fun i => r i + ε * u i) b} := by
  have hS' : (S.toFinset : Set Mono).Finite := S.toFinset.finite_toSet
  have hbad : (⋃ a ∈ (S.toFinset : Set Mono), ⋃ b ∈ (S.toFinset : Set Mono),
      {t : ℝ | a ≠ b ∧ (poly a - poly b).IsRoot t}).Finite := by
    refine hS'.biUnion fun a ha => hS'.biUnion fun b hb => ?_
    by_cases hab : a = b
    · simp [hab]
    have hne : poly a - poly b ≠ 0 := fun h =>
      hab (poly_injective (hS a (by simpa using ha)) (hS b (by simpa using hb)) (sub_eq_zero.1 h))
    exact (finite_setOfPred_isRoot hne).subset fun t ht => ht.2
  -- a positive `t` that is a root of no difference
  obtain ⟨t, ht, hgood⟩ := ((Set.Ioi_infinite (0 : ℝ)).sdiff hbad).nonempty
  let u : Int → ℝ := fun i => if 0 ≤ i then t ^ i.toNat else 1
  have hu : ∀ i, 0 < u i := by
    intro i
    dsimp only [u]
    split
    · exact pow_pos ht _
    · exact one_pos
  have hsep : ∀ a ∈ S, ∀ b ∈ S, a ≠ b → val u a ≠ val u b := by
    intro a ha b hb hab h
    rw [val_eq_eval (hS a ha), val_eq_eval (hS b hb)] at h
    refine hgood (Set.mem_biUnion (x := a) (by simpa using ha) (Set.mem_biUnion (x := b) (by simpa using hb) ?_))
    exact ⟨hab, by simp [h]⟩
  refine ⟨u, hu, fun r => ?_⟩
  have hfin : (⋃ a ∈ (S.toFinset : Set Mono), ⋃ b ∈ (S.toFinset : Set Mono),
      {ε : ℝ | a ≠ b ∧ val (fun i => r i + ε * u i) a = val (fun i => r i + ε * u i) b}).Finite := by
    refine hS'.biUnion fun a ha => hS'.biUnion fun b hb => Set.Subsingleton.finite ?_
    intro x hx y hy
    have hne := sub_ne_zero.2 (hsep a (by simpa using ha) b (by simpa using hb) hx.1)
    have hx' := hx.2
    have hy' := hy.2
    rw [val_perturb, val_perturb] at hx' hy'
    have hmul : (x - y) * (val u a - val u b) = 0 := by linear_combination hx' - hy'
    exact sub_eq_zero.1 ((mul_eq_zero.1 hmul).resolve_right hne)
  refine hfin.subset ?_
  rintro ε ⟨a, ha, b, hb, h⟩
  exact Set.mem_biUnion (x := a) (by simpa using ha) (Set.mem_biUnion (x := b) (by simpa using hb) h)

/-- Near a nonnegative ray, a nonnegative ray separating the distinct canonical monomials of `S` on which strict
    inequalities between monomials holding at the first still hold. -/
theorem exists_generic_near (S : List Mono) (hS : ∀ m ∈ S, Mono.wf m = true) (hr : ∀ i, 0 ≤ r i)
    (P : List (Mono × Mono)) (hP : ∀ p ∈ P, val r p.1 < val r p.2) :
    ∃ r' : Int → ℝ, (∀ i, 0 ≤ r' i) ∧ (∀ p ∈ P, val r' p.1 < val r' p.2) ∧
      ∀ a ∈ S, ∀ b ∈ S, a ≠ b → val r' a ≠ val r' b := by
  obtain ⟨u, hu, hfin⟩ := generic S hS
  have hstrict : ∀ᶠ ε in nhdsWithin (0 : ℝ) (Set.Ioi 0), ∀ p ∈ {p | p ∈ P},
      val r p.1 + ε * val u p.1 < val r p.2 + ε * val u p.2 := by
    refine (List.finite_toSet P).eventually_all.2 fun p hp => nhdsWithin_le_nhds ?_
    have hcont : ∀ m : Mono, Filter.Tendsto (fun ε : ℝ => val r m + ε * val u m) (nhds 0) (nhds (val r m)) := by
      intro m
      have h : Continuous fun ε : ℝ => val r m + ε * val u m := by fun_prop
      simpa using h.tendsto 0
    exact (hcont p.1).eventually_lt (hcont p.2) (hP p hp)
  -- small positive steps also miss the finitely many bad ones
  have havoid : ∀ᶠ ε in nhdsWithin (0 : ℝ) (Set.Ioi 0),
      ε ∉ {ε : ℝ | ∃ a ∈ S, ∃ b ∈ S, a ≠ b ∧ val (fun i => r i + ε * u i) a = val (fun i => r i + ε * u i) b}
        \ {0} := by
    refine nhdsWithin_le_nhds ?_
    exact (hfin r).sdiff.isClosed.isOpen_compl.mem_nhds fun h => h.2 rfl
  have hpos : ∀ᶠ ε in nhdsWithin (0 : ℝ) (Set.Ioi 0), 0 < ε := self_mem_nhdsWithin
  obtain ⟨ε, hlt, hnot, hε⟩ := (hstrict.and (havoid.and hpos)).exists
  refine ⟨fun i => r i + ε * u i, fun i => add_nonneg (hr i) (mul_pos hε (hu i)).le, fun p hp => ?_,
    fun a ha b hb hab h => hnot ⟨⟨a, ha, b, hb, hab, h⟩, hε.ne'⟩⟩
  rw [val_perturb, val_perturb]
  exact hlt p hp

end TensorEngine.Core.Flat
