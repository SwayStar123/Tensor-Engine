/- Keymask's score dependence projected onto queries. This is support, not a lower bound on
   the loss gradient: a singleton class, for instance, gives zero cross-entropy derivative. -/
import TensorEngine.Proofs.Core.ReadsCount

namespace TensorEngine.Core.Reads

private theorem rowFloors_valid {sh : Shape} {queries : Span} {n q lag : Nat}
    (hF : AtLeast (fun _ => 1) sh.ρ) (hn : sh.Has queries n) (hq : q < n) (hl : lag ≤ q) :
    AtLeast (rowFloors queries lag) sh.ρ := by
  intro i
  have h := hF i
  unfold rowFloors
  split
  · rename_i j
    split
    · subst j
      change (n : Int) = sh.E (.leaf i) at hn
      rw [sh.agrees _ _ (eval_of_inClass (e := .leaf i) (by simp [CExpr.inClass]) sh.ρ), CExpr.valueWith] at hn
      omega
    · exact h
  · exact h

private theorem short_sound {sh : Shape} {e : CExpr} {n need : Nat}
    (h : short e need) (hn : sh.Has (.expr e) n) : n < need := by
  obtain ⟨hc, hl⟩ := Bool.and_eq_true_iff.mp h
  have he := sh.agrees e _ (eval_of_inClass hc sh.ρ)
  change (n : Int) = sh.E e at hn
  cases hlim : e.limit with
  | inf => simp [hlim, Lim.le] at hl
  | fin v =>
    simp [hlim, Lim.le] at hl
    have := valueWith_le_limit hc hlim sh.ρ
    omega

/-- Sorting by score puts finite slots before all nonfinite ones, even with ties. -/
private theorem ranked_count (finite : Nat → Bool) (k : Nat) (ranked : List Nat)
    (order : ranked.Pairwise fun i j => finite j → finite i) :
    (ranked.take k).countP finite = min k (ranked.countP finite) := by
  induction ranked generalizing k with
  | nil => simp
  | cons i xs ih =>
    obtain ⟨hi, ht⟩ := List.pairwise_cons.mp order
    cases k with
    | zero => simp
    | succ k =>
      rw [List.take_succ_cons]
      by_cases h : finite i
      · simp only [List.countP_cons_of_pos h, ih k ht]
        omega
      · have hz : xs.countP finite = 0 := List.countP_eq_zero.mpr fun j hj hf => h (hi j hj hf)
        simp [h, ih k ht, hz]

private theorem prefix_count (finite : Nat → Bool) (K t : Nat)
    (h : ∀ i < K, finite i ↔ i < t) : (List.range K).countP finite = min K t := by
  induction K with
  | zero => simp
  | succ K ih =>
    rw [List.range_succ, List.countP_append, ih (fun i hi => h i (by omega))]
    simp only [List.countP_cons, List.countP_nil, h K (by omega)]
    split <;> omega

private theorem window_count (finite : Nat → Bool) (K q w : Nat)
    (h : ∀ i < K, finite i ↔ i ≤ q ∧ q < i + w) :
    (List.range K).countP finite = min K (q + 1) - (q + 1 - w) := by
  induction K with
  | zero => simp
  | succ K ih =>
    rw [List.range_succ, List.countP_append, ih (fun i hi => h i (by omega))]
    simp only [List.countP_cons, List.countP_nil, h K (by omega)]
    split <;> omega

/-- `keymask.visible` on finite scores before selection. In blocks mode there is no
    additional width cap. A window is certified only on matching query and key axes. -/
def MaskRow (ratio : Option Int) (n K w q : Nat) (finite : Nat → Bool) : Prop :=
  match ratio with
  | none => n = K ∧ ∀ i < K, finite i ↔ i ≤ q ∧ q < i + w
  | some r => w = K ∧ ∀ i < K, finite i ↔ i < q / r.toNat

private theorem row_count {n K k q w b c : Nat} {finite : Nat → Bool} {ratio : Option Int}
    (mask : MaskRow ratio n K w q finite) (hq : q < n)
    (hb : 0 < b) (hc : 0 < c) (hr : ratio.all (0 < ·))
    {ranked : List Nat} (slots : ranked.Perm (List.range K))
    (order : ranked.Pairwise fun i j => finite j → finite i) :
    let need := (c - 1) / b + 1
    let lag := match ratio with
      | some r => need * r.toNat
      | none => need - 1
    c ≤ (ranked.take (min k K)).countP finite * b ↔
      need ≤ K ∧ need ≤ k ∧ need ≤ w ∧ lag ≤ q := by
  have groups (x : Nat) : c ≤ x * b ↔ (c - 1) / b + 1 ≤ x := by
    rw [Nat.add_one_le_iff, Nat.div_lt_iff_lt_mul hb]
    omega
  rw [groups, ranked_count finite _ _ order, slots.countP_eq finite]
  cases ratio with
  | none =>
    obtain ⟨he, hw⟩ := mask
    rw [window_count finite _ _ _ hw]
    dsimp
    omega
  | some r =>
    obtain ⟨he, hw⟩ := mask
    rw [prefix_count finite _ _ hw]
    simp at hr
    have hd := Nat.le_div_iff_mul_le (x := (c - 1) / b + 1) (y := q) (by omega : 0 < r.toNat)
    dsimp
    omega

/-- Exact support of an existing query for a consumer needing c keys. The selected
    finite groups each expand to b members (b=1 ungrouped, k=K without selection).
    A short answer rules out competition at every query. No particular key is located. -/
theorem maskLag_sound {queries : Span} {keys count width : CExpr} {ratio : Option Int} {b c : Nat}
    {sh : Shape} (hF : AtLeast (fun _ => 1) sh.ρ) {n K k w q : Nat}
    (hn : sh.Has queries n) (hq : q < n)
    (hK : sh.Has (.expr keys) K) (hp : (Span.expr keys).Plain)
    (hk : sh.Has (.expr count) k) (hc : (Span.expr count).Plain)
    (hw : sh.Has (.expr width) w) (hd : (Span.expr width).Plain)
    {finite : Nat → Bool} (mask : MaskRow ratio n K w q finite)
    {ranked : List Nat} (slots : ranked.Perm (List.range K))
    (order : ranked.Pairwise fun i j => finite j → finite i) :
    let answer := maskLag queries keys count width ratio b c
    let members := (ranked.take (min k K)).countP finite * b
    (∀ lag, answer.1 = some lag → (c ≤ members ↔ lag ≤ q)) ∧ (answer.2 → members < c) := by
  simp only [maskLag]
  split
  · rename_i guard
    simp only [Bool.and_eq_true, decide_eq_true_eq] at guard
    obtain ⟨⟨hb, hpos⟩, hr⟩ := guard
    have hrow := row_count (k := k) mask hq hb hpos hr slots order
    dsimp only at hrow
    constructor
    · intro lag h
      simp only [ite_eq_iff, reduceCtorEq, and_false, or_false, Option.some.injEq, Bool.and_eq_true] at h
      obtain ⟨⟨⟨h1, h2⟩, h3⟩, rfl⟩ := h
      rw [hrow]
      refine ⟨fun h => h.2.2.2, fun hl => ?_⟩
      have hf := rowFloors_valid hF hn hq hl
      have e1 := (floorCmp_atLeast h1 hf).trans (lower_le_extent hp hK)
      have e2 := (floorCmp_atLeast h2 hf).trans (lower_le_extent hc hk)
      have e3 := (floorCmp_atLeast h3 hf).trans (lower_le_extent hd hw)
      exact ⟨by omega, by omega, by omega, hl⟩
    · intro bad
      apply Nat.lt_of_not_ge
      intro hge
      obtain ⟨h1, h2, h3, hl⟩ := hrow.mp hge
      simp only [Bool.or_eq_true] at bad
      rcases bad with ((h | h) | h) | h
      · exact Nat.not_lt_of_ge h1 (short_sound h hK)
      · exact Nat.not_lt_of_ge h2 (short_sound h hk)
      · exact Nat.not_lt_of_ge h3 (short_sound h hw)
      · cases queries with
        | expr e => exact Nat.not_lt_of_ge (Nat.lt_of_le_of_lt hl hq) (short_sound h hn)
        | _ => contradiction
  · simp

end TensorEngine.Core.Reads
