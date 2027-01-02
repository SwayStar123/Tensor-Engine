/- Soundness of flat monomials (`Core/Flat.lean`): a monomial's value on a ray of growth rates (`val`), what `add`,
   `sub`, `smul`, `le`, `nonpos`, `nonneg`, `get` and `dot` compute about it, that a canonical monomial is determined
   by its exponents, and the cone decision `positive`. -/
import TensorEngine.Core.Flat
import Mathlib.Basic.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Group.List
import Mathlib.Data.Int.Cast.Field
import Mathlib.Data.Rat.BigOperators
import Mathlib.Data.Rat.Cast.Order
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Ring

namespace TensorEngine.Core.Flat

/-- The triples from triple `i` on, as (axis id, exponent) pairs. -/
def Mono.pairsFrom (m : Mono) (i : Nat) : List (Int × Rat) :=
  if h : i + 2 < m.size then (m[i], (m[i+1] : Rat) / (m[i+2] : Rat)) :: Mono.pairsFrom m (i + 3) else []
termination_by m.size - i

def Mono.pairs (m : Mono) : List (Int × Rat) := Mono.pairsFrom m 0

/-- The exponent along the rates `r` (axis id ↦ rate): `Σ num / den * r id`. -/
noncomputable def val (r : Int → ℝ) (m : Mono) : ℝ := ((Mono.pairs m).map fun p => (p.2 : ℝ) * r p.1).sum

/-- The min over a group of its monomials' exponents (0 for no monomial, which the reader refuses). -/
noncomputable def gval (r : Int → ℝ) : List Mono → ℝ
  | [] => 0
  | [m] => val r m
  | m :: n :: g => min (val r m) (gval r (n :: g))

/-- The exponent of a scale along `r`: the max over groups of `gval` (0 for no group). -/
noncomputable def sval (r : Int → ℝ) : List (List Mono) → ℝ
  | [] => 0
  | [g] => gval r g
  | g :: h :: s => max (gval r g) (sval r (h :: s))

/-- Nonempty groups of canonical monomials: the scales the flat reader accepts. -/
def Canonical (s : List (List Mono)) : Prop := ∀ G ∈ s, G ≠ [] ∧ ∀ m ∈ G, Mono.wf m = true

variable {r : Int → ℝ} {a b m w : Mono}

/-- The exponent of `x` in a pair list (0 if absent). -/
private def look (x : Int) : List (Int × Rat) → Rat
  | [] => 0
  | p :: l => if p.1 = x then p.2 else look x l

/-- The triples a pair list is stored as. -/
private def flat (l : List (Int × Rat)) : List Int := l.flatMap fun p => [p.1, p.2.num, (p.2.den : Int)]

/-- Ids strictly increasing above `last`, exponents nonzero. -/
private def Sorted (last : Int) : List (Int × Rat) → Prop
  | [] => True
  | p :: l => last < p.1 ∧ p.2 ≠ 0 ∧ Sorted p.1 l

private def total (r : Int → ℝ) (l : List (Int × Rat)) : ℝ := (l.map fun p => (p.2 : ℝ) * r p.1).sum

private theorem sorted_mono {l : List (Int × Rat)} {x y : Int} (hxy : x ≤ y) (h : Sorted y l) : Sorted x l := by
  cases l with
  | nil => trivial
  | cons p l => exact ⟨lt_of_le_of_lt hxy h.1, h.2⟩

private theorem sorted_mem {l : List (Int × Rat)} {last : Int} (h : Sorted last l) :
    ∀ p ∈ l, last < p.1 ∧ p.2 ≠ 0 := by
  induction l generalizing last with
  | nil => simp
  | cons q l ih =>
    intro p hp
    rcases List.mem_cons.mp hp with rfl | hp
    · exact ⟨h.1, h.2.1⟩
    · have := ih h.2.2 p hp
      exact ⟨h.1.trans this.1, this.2⟩

private theorem sorted_pairwise {l : List (Int × Rat)} {last : Int} (h : Sorted last l) :
    (l.map (·.1)).Pairwise (· < ·) := by
  induction l generalizing last with
  | nil => simp
  | cons q l ih =>
    rw [List.map_cons, List.pairwise_cons]
    refine ⟨fun x hx => ?_, ih h.2.2⟩
    obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hx
    exact (sorted_mem h.2.2 p hp).1

private theorem look_of_not_mem {l : List (Int × Rat)} {x : Int} (h : ∀ p ∈ l, p.1 ≠ x) : look x l = 0 := by
  induction l with
  | nil => rfl
  | cons p l ih =>
    rw [look, ite_eq_right (h p (by simp))]
    exact ih fun q hq => h q (List.mem_cons_of_mem _ hq)

private theorem look_below {l : List (Int × Rat)} {x last : Int} (h : Sorted last l) (hx : x ≤ last) :
    look x l = 0 :=
  look_of_not_mem fun p hp => by
    have := (sorted_mem h p hp).1
    omega

private theorem look_of_mem {l : List (Int × Rat)} {last : Int} (h : Sorted last l) {p : Int × Rat}
    (hp : p ∈ l) : look p.1 l = p.2 := by
  induction l generalizing last with
  | nil => simp at hp
  | cons q l ih =>
    rw [look]
    rcases List.mem_cons.mp hp with rfl | hp
    · simp
    · have := (sorted_mem h.2.2 p hp).1
      rw [ite_eq_right (by omega)]
      exact ih h.2.2 hp

private theorem eq_of_look {l k : List (Int × Rat)} {x y : Int} (hl : Sorted x l) (hk : Sorted y k)
    (h : ∀ i, look i l = look i k) : l = k := by
  induction l generalizing k x y with
  | nil =>
    cases k with
    | nil => rfl
    | cons q k => exact absurd (by simpa [look] using (h q.1).symm) hk.2.1
  | cons p l ih =>
    cases k with
    | nil => exact absurd (by simpa [look] using h p.1) hl.2.1
    | cons q k =>
      have hpq : p.1 = q.1 := by
        rcases lt_trichotomy p.1 q.1 with hlt | heq | hlt
        · have h0 : look p.1 (q :: k) = 0 := by
            rw [look, ite_eq_right (by omega)]
            exact look_below hk.2.2 hlt.le
          have h1 := h p.1
          rw [h0, look, ite_eq_left rfl] at h1
          exact absurd h1 hl.2.1
        · exact heq
        · have h0 : look q.1 (p :: l) = 0 := by
            rw [look, ite_eq_right (by omega)]
            exact look_below hl.2.2 hlt.le
          have h1 := h q.1
          rw [h0, look, ite_eq_left rfl] at h1
          exact absurd h1.symm hk.2.1
      have hv : p.2 = q.2 := by simpa [look, hpq] using h p.1
      have htail : l = k := by
        refine ih hl.2.2 hk.2.2 fun i => ?_
        by_cases hi : p.1 = i
        · rw [look_below hl.2.2 hi.ge, look_below hk.2.2 (hi.symm.trans hpq).le]
        · simpa [look, hi, ← hpq] using h i
      rw [Prod.ext hpq hv, htail]

/-- Dividing out the gcd gives the rational's numerator and denominator. -/
private theorem reduce_eq (n d : Int) (hd : 0 < d) :
    n / (Nat.gcd n.natAbs d.natAbs : Int) = ((n : Rat) / d).num ∧
      d / (Nat.gcd n.natAbs d.natAbs : Int) = (((n : Rat) / d).den : Int) := by
  have hg : 0 < Nat.gcd n.natAbs d.natAbs := Nat.gcd_pos_of_pos_right _ (by omega)
  have hn : (Nat.gcd n.natAbs d.natAbs : Int) ∣ n := Int.natCast_dvd.mpr (Nat.gcd_dvd_left _ _)
  have hd' : (Nat.gcd n.natAbs d.natAbs : Int) ∣ d := Int.natCast_dvd.mpr (Nat.gcd_dvd_right _ _)
  have hcop : Nat.Coprime (n / (Nat.gcd n.natAbs d.natAbs : Int)).natAbs
      (d / (Nat.gcd n.natAbs d.natAbs : Int)).natAbs := by
    rw [Int.natAbs_ediv_of_dvd hn, Int.natAbs_ediv_of_dvd hd', Int.natAbs_natCast]
    exact Nat.coprime_div_gcd_div_gcd hg
  have hpos : 0 < d / (Nat.gcd n.natAbs d.natAbs : Int) :=
    Int.ediv_pos_of_pos_of_dvd hd (by omega) hd'
  have hg0 : ((Nat.gcd n.natAbs d.natAbs : Int) : Rat) ≠ 0 := by
    exact_mod_cast hg.ne'
  have hq : ((n / (Nat.gcd n.natAbs d.natAbs : Int) : Int) : Rat) /
      ((d / (Nat.gcd n.natAbs d.natAbs : Int) : Int) : Rat) = (n : Rat) / d := by
    rw [Int.cast_div hn hg0, Int.cast_div hd' hg0, div_div_div_cancel_right₀ hg0]
  rw [← hq]
  exact ⟨(Rat.num_div_eq_of_coprime hpos hcop).symm, (Rat.den_div_eq_of_coprime hpos hcop).symm⟩

private theorem addFrac_eq (n₁ d₁ n₂ d₂ : Int) (h₁ : 0 < d₁) (h₂ : 0 < d₂) :
    Mono.addFrac n₁ d₁ n₂ d₂ =
      (((n₁ : Rat) / d₁ + (n₂ : Rat) / d₂).num,
        ((((n₁ : Rat) / d₁ + (n₂ : Rat) / d₂).den : Nat) : Int)) := by
  unfold Mono.addFrac
  split
  · rename_i h
    simp only [Bool.and_eq_true, beq_iff_eq] at h
    obtain ⟨rfl, rfl⟩ := h
    simp only [Int.cast_one, div_one, ← Int.cast_add, Rat.num_intCast, Rat.den_intCast, Nat.cast_one]
  · have h := reduce_eq (n₁ * d₂ + n₂ * d₁) (d₁ * d₂) (Int.mul_pos h₁ h₂)
    have e : ((n₁ * d₂ + n₂ * d₁ : Int) : Rat) / ((d₁ * d₂ : Int) : Rat) =
        (n₁ : Rat) / d₁ + (n₂ : Rat) / d₂ := by
      have a₁ : (d₁ : Rat) ≠ 0 := by exact_mod_cast h₁.ne'
      have a₂ : (d₂ : Rat) ≠ 0 := by exact_mod_cast h₂.ne'
      push_cast
      rw [div_add_div _ _ a₁ a₂, mul_comm (d₁ : Rat) (n₂ : Rat)]
    rw [e] at h
    dsimp only
    split
    · rename_i hg
      rw [beq_iff_eq] at hg
      rw [hg, Int.ediv_one, Int.ediv_one] at h
      exact Prod.ext h.1 h.2
    · exact Prod.ext h.1 h.2

private theorem wf_step {last : Int} {i : Nat} (hw : Mono.wfFrom m last i = true) (h : i + 2 < m.size) :
    last < m[i] ∧ m[i+1] ≠ 0 ∧ 0 < m[i+2] ∧ Nat.Coprime m[i+1].natAbs m[i+2].natAbs ∧
      Mono.wfFrom m m[i] (i + 3) = true := by
  rw [Mono.wfFrom, dite_eq_left h] at hw
  simp only [Bool.and_eq_true, decide_eq_true_eq, bne_iff_ne, beq_iff_eq] at hw
  exact ⟨hw.1.1.1.1, hw.1.1.1.2, hw.1.1.2, hw.1.2, hw.2⟩

private theorem wf_end {last : Int} {i : Nat} (hw : Mono.wfFrom m last i = true) (h : ¬ i + 2 < m.size) :
    i = m.size := by
  rw [Mono.wfFrom, dite_eq_right h] at hw
  simpa using hw

private theorem pairsFrom_pos {i : Nat} (h : i + 2 < m.size) :
    Mono.pairsFrom m i = (m[i], (m[i+1] : Rat) / (m[i+2] : Rat)) :: Mono.pairsFrom m (i + 3) := by
  rw [Mono.pairsFrom, dite_eq_left h]

private theorem pairsFrom_neg {i : Nat} (h : ¬ i + 2 < m.size) : Mono.pairsFrom m i = [] := by
  rw [Mono.pairsFrom, dite_eq_right h]

private theorem drop_three {i : Nat} (h : i + 2 < m.size) :
    m.toList.drop i = m[i] :: m[i+1] :: m[i+2] :: m.toList.drop (i + 3) := by
  have h0 : i < m.toList.length := by
    rw [Array.length_toList]
    omega
  have h1 : i + 1 < m.toList.length := by
    rw [Array.length_toList]
    omega
  rw [List.drop_eq_getElem_cons h0, List.drop_eq_getElem_cons h1,
    List.drop_eq_getElem_cons (i := i + 2) (by simpa using h)]
  simp

private theorem of_wfFrom {last : Int} {i : Nat} (hw : Mono.wfFrom m last i = true) :
    m.toList.drop i = flat (Mono.pairsFrom m i) ∧ Sorted last (Mono.pairsFrom m i) := by
  induction i using Mono.pairsFrom.induct m generalizing last with
  | case1 i h ih =>
    obtain ⟨hlt, hn, hd, hc, ht⟩ := wf_step hw h
    obtain ⟨hf, hs⟩ := ih ht
    have hnum := Rat.num_div_eq_of_coprime hd hc
    have hden := Rat.den_div_eq_of_coprime hd hc
    rw [pairsFrom_pos h]
    refine ⟨?_, hlt, ?_, hs⟩
    · rw [drop_three h, hf]
      simp [flat, hnum, hden]
    · intro h0
      simp only [] at h0
      rw [h0] at hnum
      exact hn (by simpa using hnum.symm)
  | case2 i h =>
    rw [pairsFrom_neg h, wf_end hw h]
    simp [flat, Sorted]

private theorem to_wfFrom {l : List (Int × Rat)} {last : Int} {i : Nat} (hi : i ≤ m.size)
    (hf : m.toList.drop i = flat l) (hs : Sorted last l) :
    Mono.wfFrom m last i = true ∧ Mono.pairsFrom m i = l := by
  induction l generalizing last i with
  | nil =>
    have hlen := congrArg List.length hf
    simp [flat] at hlen
    have he : i = m.size := by omega
    have h : ¬ i + 2 < m.size := by omega
    rw [Mono.wfFrom, dite_eq_right h, pairsFrom_neg h]
    simpa using he
  | cons p l ih =>
    have hlen := congrArg List.length hf
    simp [flat] at hlen
    have h : i + 2 < m.size := by omega
    rw [drop_three h] at hf
    simp only [flat, List.flatMap_cons, List.cons_append, List.nil_append, List.cons.injEq] at hf
    obtain ⟨h0, h1, h2, htail⟩ := hf
    obtain ⟨ht, hp⟩ := ih (i := i + 3) (last := p.1) (by omega) htail hs.2.2
    have hq : (m[i+1] : Rat) / (m[i+2] : Rat) = p.2 := by
      rw [h1, h2, Int.cast_natCast, Rat.num_div_den]
    refine ⟨?_, ?_⟩
    · rw [Mono.wfFrom, dite_eq_left h]
      simp only [Bool.and_eq_true, decide_eq_true_eq, bne_iff_ne, beq_iff_eq]
      refine ⟨⟨⟨⟨h0 ▸ hs.1, ?_⟩, ?_⟩, ?_⟩, h0 ▸ ht⟩
      · rw [h1]
        exact Rat.num_ne_zero.mpr hs.2.1
      · rw [h2]
        exact_mod_cast p.2.den_pos
      · rw [h1, h2, Int.natAbs_natCast]
        exact p.2.reduced
    · rw [pairsFrom_pos h, hp, hq, h0]

private theorem toList_of_wf (hm : Mono.wf m = true) : m.toList = flat (Mono.pairs m) :=
  (of_wfFrom hm).1

private theorem sorted_of_wf (hm : Mono.wf m = true) : Sorted (-1) (Mono.pairs m) :=
  (of_wfFrom hm).2

private theorem of_toList {l : List (Int × Rat)} (hf : m.toList = flat l) (hs : Sorted (-1) l) :
    Mono.wf m = true ∧ Mono.pairs m = l :=
  to_wfFrom (Nat.zero_le _) hf hs

private theorem getFrom_eq (x : Int) (i : Nat) : Mono.getFrom m x i = look x (Mono.pairsFrom m i) := by
  induction i using Mono.pairsFrom.induct m with
  | case1 i h ih =>
    rw [Mono.getFrom, dite_eq_left h, pairsFrom_pos h, look, ih]
    simp only [beq_iff_eq]
  | case2 i h => rw [Mono.getFrom, dite_eq_right h, pairsFrom_neg h, look]

private theorem get_eq (x : Int) : Mono.get m x = look x (Mono.pairs m) :=
  getFrom_eq x 0

/-- The list model of `mergeFrom`. -/
private def merge (sign : Int) : List (Int × Rat) → List (Int × Rat) → List (Int × Rat)
  | [], k => k.map fun q => (q.1, (sign : Rat) * q.2)
  | p :: l, [] => p :: l
  | p :: l, q :: k =>
    if p.1 < q.1 then p :: merge sign l (q :: k)
    else if q.1 < p.1 then (q.1, (sign : Rat) * q.2) :: merge sign (p :: l) k
    else if p.2 + sign * q.2 = 0 then merge sign l k
    else (p.1, p.2 + sign * q.2) :: merge sign l k
termination_by l k => l.length + k.length

private theorem merge_nil_right (sign : Int) (l : List (Int × Rat)) : merge sign l [] = l := by
  cases l <;> simp [merge]

private theorem sorted_scale {s : Int} (hs : s ≠ 0) {l : List (Int × Rat)} {last : Int} (h : Sorted last l) :
    Sorted last (l.map fun q => (q.1, (s : Rat) * q.2)) := by
  induction l generalizing last with
  | nil => trivial
  | cons p l ih => exact ⟨h.1, mul_ne_zero (by exact_mod_cast hs) h.2.1, ih h.2.2⟩

private theorem sorted_merge {sign last : Int} (hsign : sign ≠ 0) {l k : List (Int × Rat)}
    (hl : Sorted last l) (hk : Sorted last k) : Sorted last (merge sign l k) := by
  induction l, k using merge.induct sign generalizing last with
  | case1 k =>
    rw [merge]
    exact sorted_scale hsign hk
  | case2 p l =>
    rw [merge]
    exact hl
  | case3 p l q k h ih =>
    rw [merge, ite_eq_left h]
    exact ⟨hl.1, hl.2.1, ih hl.2.2 ⟨h, hk.2⟩⟩
  | case4 p l q k h h' ih =>
    rw [merge, ite_eq_right h, ite_eq_left h']
    exact ⟨hk.1, mul_ne_zero (by exact_mod_cast hsign) hk.2.1, ih ⟨h', hl.2⟩ hk.2.2⟩
  | case5 p l q k h h' h0 ih =>
    rw [merge, ite_eq_right h, ite_eq_right h', ite_eq_left h0]
    have hpq : p.1 = q.1 := by omega
    exact ih (sorted_mono hl.1.le hl.2.2) (sorted_mono (hpq ▸ hl.1.le) hk.2.2)
  | case6 p l q k h h' h0 ih =>
    rw [merge, ite_eq_right h, ite_eq_right h', ite_eq_right h0]
    have hpq : p.1 = q.1 := by omega
    exact ⟨hl.1, h0, ih hl.2.2 (hpq ▸ hk.2.2)⟩

private theorem look_scale (s x : Int) (l : List (Int × Rat)) :
    look x (l.map fun q => (q.1, (s : Rat) * q.2)) = s * look x l := by
  induction l with
  | nil => simp [look]
  | cons p l ih =>
    simp only [List.map_cons, look, ih]
    split <;> rfl

private theorem look_merge (sign x : Int) {l k : List (Int × Rat)} {u v : Int} (hl : Sorted u l)
    (hk : Sorted v k) : look x (merge sign l k) = look x l + sign * look x k := by
  induction l, k using merge.induct sign generalizing u v with
  | case1 k => simp [merge, look_scale, look]
  | case2 p l => simp [merge, look]
  | case3 p l q k h ih =>
    rw [merge, ite_eq_left h, look, look.eq_2 x p l, ih hl.2.2 (show Sorted p.1 (q :: k) from ⟨h, hk.2⟩)]
    split
    · rename_i hx
      have h0 : look x (q :: k) = 0 :=
        look_below (show Sorted p.1 (q :: k) from ⟨h, hk.2⟩) hx.ge
      rw [h0, mul_zero, add_zero]
    · rfl
  | case4 p l q k h h' ih =>
    rw [merge, ite_eq_right h, ite_eq_left h', look, look.eq_2 x q k,
      ih (show Sorted q.1 (p :: l) from ⟨h', hl.2⟩) hk.2.2]
    split
    · rename_i hx
      have h0 : look x (p :: l) = 0 :=
        look_below (show Sorted q.1 (p :: l) from ⟨h', hl.2⟩) hx.ge
      rw [h0, zero_add]
    · rfl
  | case5 p l q k h h' h0 ih =>
    have hpq : q.1 = p.1 := by omega
    rw [merge, ite_eq_right h, ite_eq_right h', ite_eq_left h0, ih hl.2.2 hk.2.2, look, look, hpq]
    split
    · rename_i hx
      rw [look_below hl.2.2 hx.ge, look_below hk.2.2 (hpq ▸ hx.ge), h0, mul_zero, add_zero]
    · rfl
  | case6 p l q k h h' h0 ih =>
    have hpq : q.1 = p.1 := by omega
    rw [merge, ite_eq_right h, ite_eq_right h', ite_eq_right h0, look, look.eq_2 x p l, look.eq_2 x q k, hpq,
      ih hl.2.2 hk.2.2]
    split <;> rfl

private theorem total_scale (s : Int) (l : List (Int × Rat)) :
    total r (l.map fun q => (q.1, (s : Rat) * q.2)) = s * total r l := by
  induction l with
  | nil => simp [total]
  | cons p l ih =>
    simp only [total, List.map_cons, List.sum_cons] at ih ⊢
    rw [ih]
    push_cast
    ring

private theorem total_merge (sign : Int) {l k : List (Int × Rat)} {u v : Int} (hl : Sorted u l)
    (hk : Sorted v k) : total r (merge sign l k) = total r l + sign * total r k := by
  have cons : ∀ (p : Int × Rat) (l), total r (p :: l) = p.2 * r p.1 + total r l := fun _ _ => by
    simp [total]
  induction l, k using merge.induct sign generalizing u v with
  | case1 k =>
    rw [merge, total_scale]
    simp [total]
  | case2 p l => simp [merge, total]
  | case3 p l q k h ih =>
    rw [merge, ite_eq_left h, cons, cons p l, ih hl.2.2 (show Sorted p.1 (q :: k) from ⟨h, hk.2⟩)]
    ring
  | case4 p l q k h h' ih =>
    rw [merge, ite_eq_right h, ite_eq_left h', cons, cons q k,
      ih (show Sorted q.1 (p :: l) from ⟨h', hl.2⟩) hk.2.2]
    push_cast
    ring
  | case5 p l q k h h' h0 ih =>
    have hpq : q.1 = p.1 := by omega
    have h0' : (p.2 : ℝ) + sign * q.2 = 0 := by exact_mod_cast h0
    rw [merge, ite_eq_right h, ite_eq_right h', ite_eq_left h0, ih hl.2.2 hk.2.2, cons p l, cons q k, hpq]
    linear_combination (-(r p.1)) * h0'
  | case6 p l q k h h' h0 ih =>
    have hpq : q.1 = p.1 := by omega
    rw [merge, ite_eq_right h, ite_eq_right h', ite_eq_right h0, cons, cons p l, cons q k, hpq, ih hl.2.2 hk.2.2]
    push_cast
    ring

private theorem toList_push3 (out : Mono) (x y z : Int) :
    (((out.push x).push y).push z).toList = out.toList ++ [x, y, z] := by
  simp

private theorem flat_cons (p : Int × Rat) (l : List (Int × Rat)) :
    flat (p :: l) = [p.1, p.2.num, (p.2.den : Int)] ++ flat l := by
  simp [flat]

/-- The triple at `i` of a canonical tail is its rational's numerator and denominator. -/
private theorem num_den {last : Int} {i : Nat} (hw : Mono.wfFrom m last i = true) (h : i + 2 < m.size) :
    ((m[i+1] : Rat) / m[i+2]).num = m[i+1] ∧ ((((m[i+1] : Rat) / m[i+2]).den : Nat) : Int) = m[i+2] := by
  obtain ⟨_, _, hd, hc, _⟩ := wf_step hw h
  exact ⟨Rat.num_div_eq_of_coprime hd hc, Rat.den_div_eq_of_coprime hd hc⟩

private theorem num_den_sign {sign : Int} (hsign : sign = 1 ∨ sign = -1) (q : Rat) :
    ((sign : Rat) * q).num = sign * q.num ∧ ((sign : Rat) * q).den = q.den := by
  rcases hsign with rfl | rfl <;> simp

private theorem toList_merge {sign : Int} (hsign : sign = 1 ∨ sign = -1) {i j : Nat} {out : Mono} {u v : Int}
    (ha : Mono.wfFrom a u i = true) (hb : Mono.wfFrom b v j = true) :
    (Mono.mergeFrom sign a b i j out).toList =
      out.toList ++ flat (merge sign (Mono.pairsFrom a i) (Mono.pairsFrom b j)) := by
  induction i, j, out using Mono.mergeFrom.induct sign a b generalizing u v with
  | case1 i j out hi hj hlt ih =>
    obtain ⟨_, _, _, _, ha'⟩ := wf_step ha hi
    obtain ⟨hn, hd⟩ := num_den ha hi
    rw [Mono.mergeFrom, dite_eq_left hi, dite_eq_left hj, ite_eq_left hlt, ih ha' hb, toList_push3, pairsFrom_pos hi,
      pairsFrom_pos hj, merge, ite_eq_left hlt, flat_cons, hn, hd, List.append_assoc]
  | case2 i j out hi hj hlt hgt ih =>
    obtain ⟨_, _, _, _, hb'⟩ := wf_step hb hj
    obtain ⟨hn, hd⟩ := num_den hb hj
    obtain ⟨sn, sd⟩ := num_den_sign hsign ((b[j+1] : Rat) / b[j+2])
    rw [Mono.mergeFrom, dite_eq_left hi, dite_eq_left hj, ite_eq_right hlt, ite_eq_left hgt, ih ha hb', toList_push3,
      pairsFrom_pos hi, pairsFrom_pos hj, merge, ite_eq_right hlt, ite_eq_left hgt, flat_cons, sn, sd, hn, hd,
      List.append_assoc]
  | case3 i j out hi hj hlt hgt n d he ih =>
    obtain ⟨_, _, hda, _, ha'⟩ := wf_step ha hi
    obtain ⟨_, _, hdb, _, hb'⟩ := wf_step hb hj
    have hs : (a[i+1] : Rat) / a[i+2] + sign * ((b[j+1] : Rat) / b[j+2]) =
        (a[i+1] : Rat) / a[i+2] + ((sign * b[j+1] : Int) : Rat) / b[j+2] := by
      push_cast
      ring
    rw [addFrac_eq _ _ _ _ hda hdb, ← hs, Prod.mk.injEq] at he
    obtain ⟨rfl, rfl⟩ := he
    rw [Mono.mergeFrom, dite_eq_left hi, dite_eq_left hj, ite_eq_right hlt, ite_eq_right hgt,
      addFrac_eq _ _ _ _ hda hdb, ← hs]
    dsimp only
    have step := ih ha' hb'
    simp only [dite_eq_ite] at step
    rw [step, pairsFrom_pos hi, pairsFrom_pos hj, merge, ite_eq_right hlt, ite_eq_right hgt]
    simp only [beq_iff_eq, Rat.num_eq_zero]
    split
    · rfl
    · rw [toList_push3, flat_cons, List.append_assoc]
  | case4 i j out hi hj ih =>
    obtain ⟨_, _, _, _, ha'⟩ := wf_step ha hi
    obtain ⟨hn, hd⟩ := num_den ha hi
    rw [Mono.mergeFrom, dite_eq_left hi, dite_eq_right hj, ih ha' hb, toList_push3, pairsFrom_pos hi,
      pairsFrom_neg hj, merge_nil_right, merge_nil_right, flat_cons, hn, hd, List.append_assoc]
  | case5 i j out hi hj ih =>
    obtain ⟨_, _, _, _, hb'⟩ := wf_step hb hj
    obtain ⟨hn, hd⟩ := num_den hb hj
    obtain ⟨sn, sd⟩ := num_den_sign hsign ((b[j+1] : Rat) / b[j+2])
    rw [Mono.mergeFrom, dite_eq_right hi, dite_eq_left hj, ih ha hb', toList_push3, pairsFrom_neg hi,
      pairsFrom_pos hj, merge, merge, List.map_cons, flat_cons, sn, sd, hn, hd, List.append_assoc]
  | case6 i j out hi hj =>
    rw [Mono.mergeFrom, dite_eq_right hi, dite_eq_right hj, pairsFrom_neg hi, pairsFrom_neg hj]
    simp [merge, flat]

private theorem merge_spec {sign : Int} (hsign : sign = 1 ∨ sign = -1) (ha : Mono.wf a = true)
    (hb : Mono.wf b = true) {n : Nat} :
    let c := Mono.mergeFrom sign a b 0 0 (Array.emptyWithCapacity n)
    Mono.wf c = true ∧ Mono.pairs c = merge sign (Mono.pairs a) (Mono.pairs b) := by
  refine of_toList ?_ (sorted_merge (by omega) (sorted_of_wf ha) (sorted_of_wf hb))
  rw [toList_merge hsign ha hb]
  simp [Mono.pairs]

private theorem toList_smul (k : Int) {i : Nat} {out : Mono} {u : Int}
    (hm : Mono.wfFrom m u i = true) :
    (Mono.smulFrom k m i out).toList =
      out.toList ++ flat ((Mono.pairsFrom m i).map fun q => (q.1, (k : Rat) * q.2)) := by
  induction i, out using Mono.smulFrom.induct k m generalizing u with
  | case1 i out h n g ih =>
    obtain ⟨_, _, hd, _, hm'⟩ := wf_step hm h
    have hr := reduce_eq (k * m[i+1]) m[i+2] hd
    have e : ((k * m[i+1] : Int) : Rat) / m[i+2] = k * ((m[i+1] : Rat) / m[i+2]) := by
      push_cast
      ring
    rw [e] at hr
    rw [Mono.smulFrom, dite_eq_left h, ih hm', toList_push3, pairsFrom_pos h, List.map_cons, flat_cons,
      List.append_assoc]
    rw [hr.1, hr.2]
  | case2 i out h =>
    rw [Mono.smulFrom, dite_eq_right h, pairsFrom_neg h]
    simp [flat]

private theorem smul_spec {k : Int} (hk : k ≠ 0) (hm : Mono.wf m = true) :
    Mono.wf (Mono.smul k m) = true ∧
      Mono.pairs (Mono.smul k m) = (Mono.pairs m).map fun q => (q.1, (k : Rat) * q.2) := by
  refine of_toList ?_ (sorted_scale hk (sorted_of_wf hm))
  rw [Mono.smul, ite_eq_right (by simpa using hk), toList_smul k hm]
  simp [Mono.pairs]

private theorem smul_zero_eq : Mono.smul 0 m = #[] := by
  simp [Mono.smul]

private theorem empty_spec : Mono.wf #[] = true ∧ Mono.pairs #[] = [] :=
  of_toList rfl trivial

private theorem le_cons {p : Int × Rat} {l k : List (Int × Rat)} {c : Rat} (hl : look p.1 l = 0)
    (hk : look p.1 k = 0) :
    (∀ x, look x (p :: l) ≤ look x ((p.1, c) :: k)) ↔ p.2 ≤ c ∧ ∀ x, look x l ≤ look x k := by
  constructor
  · intro h
    refine ⟨by simpa [look] using h p.1, fun x => ?_⟩
    by_cases hx : p.1 = x
    · rw [← hx, hl, hk]
    · simpa [look, hx] using h x
  · intro h x
    simp only [look]
    split
    · exact h.1
    · exact h.2 x

private theorem le_cons_left {p : Int × Rat} {l k : List (Int × Rat)} (hl : look p.1 l = 0)
    (hk : look p.1 k = 0) :
    (∀ x, look x (p :: l) ≤ look x k) ↔ p.2 ≤ 0 ∧ ∀ x, look x l ≤ look x k := by
  have e : ∀ x, look x k = look x ((p.1, 0) :: k) := fun x => by
    rw [look]
    split
    · rename_i h
      rw [← h]
      exact hk
    · rfl
  rw [← le_cons hl hk]
  exact forall_congr' fun x => by rw [← e]

private theorem le_cons_right {q : Int × Rat} {l k : List (Int × Rat)} (hl : look q.1 l = 0)
    (hk : look q.1 k = 0) :
    (∀ x, look x l ≤ look x (q :: k)) ↔ 0 ≤ q.2 ∧ ∀ x, look x l ≤ look x k := by
  have e : ∀ x, look x l = look x ((q.1, 0) :: l) := fun x => by
    rw [look]
    split
    · rename_i h
      rw [← h]
      exact hl
    · rfl
  rw [← le_cons (p := (q.1, 0)) hl hk]
  exact forall_congr' fun x => by rw [← e]

private theorem leFrom_iff {i j : Nat} {u v : Int} (ha : Mono.wfFrom a u i = true)
    (hb : Mono.wfFrom b v j = true) :
    Mono.leFrom a b i j = true ↔ ∀ x, look x (Mono.pairsFrom a i) ≤ look x (Mono.pairsFrom b j) := by
  have num_nonpos : ∀ n d : Int, 0 < d → (n ≤ 0 ↔ (n : Rat) / d ≤ 0) := fun n d hd => by
    have hd' : (0 : Rat) < d := by exact_mod_cast hd
    rw [div_le_iff₀ hd', zero_mul, Int.cast_nonpos]
  have num_nonneg : ∀ n d : Int, 0 < d → (0 ≤ n ↔ 0 ≤ (n : Rat) / d) := fun n d hd => by
    have hd' : (0 : Rat) < d := by exact_mod_cast hd
    rw [le_div_iff₀ hd', zero_mul, Int.cast_nonneg_iff]
  induction i, j using Mono.leFrom.induct a b generalizing u v with
  | case1 i j hi hj hlt ih =>
    obtain ⟨_, _, hd, _, ha'⟩ := wf_step ha hi
    have sa := (of_wfFrom ha').2
    have sb : Sorted a[i] (Mono.pairsFrom b j) := by
      have := (of_wfFrom hb).2
      rw [pairsFrom_pos hj] at this ⊢
      exact ⟨hlt, this.2⟩
    rw [Mono.leFrom, dite_eq_left hi, dite_eq_left hj, ite_eq_left hlt, pairsFrom_pos hi,
      le_cons_left (look_below sa le_rfl) (look_below sb le_rfl), Bool.and_eq_true, decide_eq_true_eq]
    exact and_congr (num_nonpos _ _ hd) (ih ha' hb)
  | case2 i j hi hj hlt hgt ih =>
    obtain ⟨_, _, hd, _, hb'⟩ := wf_step hb hj
    have sb := (of_wfFrom hb').2
    have sa : Sorted b[j] (Mono.pairsFrom a i) := by
      have := (of_wfFrom ha).2
      rw [pairsFrom_pos hi] at this ⊢
      exact ⟨hgt, this.2⟩
    rw [Mono.leFrom, dite_eq_left hi, dite_eq_left hj, ite_eq_right hlt, ite_eq_left hgt, pairsFrom_pos hj,
      le_cons_right (look_below sa le_rfl) (look_below sb le_rfl), Bool.and_eq_true, decide_eq_true_eq]
    exact and_congr (num_nonneg _ _ hd) (ih ha hb')
  | case3 i j hi hj hlt hgt ih =>
    obtain ⟨_, _, hda, _, ha'⟩ := wf_step ha hi
    obtain ⟨_, _, hdb, _, hb'⟩ := wf_step hb hj
    have he : b[j] = a[i] := by omega
    have hq : (a[i+1] * b[j+2] ≤ b[j+1] * a[i+2]) ↔ (a[i+1] : Rat) / a[i+2] ≤ (b[j+1] : Rat) / b[j+2] := by
      have h1 : (0 : Rat) < a[i+2] := by exact_mod_cast hda
      have h2 : (0 : Rat) < b[j+2] := by exact_mod_cast hdb
      rw [div_le_div_iff₀ h1 h2]
      norm_cast
    have sa := (of_wfFrom ha').2
    have sb := (of_wfFrom hb').2
    rw [he] at sb
    rw [Mono.leFrom, dite_eq_left hi, dite_eq_left hj, ite_eq_right hlt, ite_eq_right hgt, pairsFrom_pos hi,
      pairsFrom_pos hj, he,
      le_cons (look_below sa le_rfl) (look_below sb le_rfl), Bool.and_eq_true, decide_eq_true_eq]
    exact and_congr hq (ih ha' hb')
  | case4 i j hi hj ih =>
    obtain ⟨_, _, hd, _, ha'⟩ := wf_step ha hi
    have sa := (of_wfFrom ha').2
    rw [Mono.leFrom, dite_eq_left hi, dite_eq_right hj, pairsFrom_pos hi,
      le_cons_left (look_below sa le_rfl) (by rw [pairsFrom_neg hj, look]), Bool.and_eq_true,
      decide_eq_true_eq]
    exact and_congr (num_nonpos _ _ hd) (ih ha' hb)
  | case5 i j hi hj ih =>
    obtain ⟨_, _, hd, _, hb'⟩ := wf_step hb hj
    have sb := (of_wfFrom hb').2
    rw [Mono.leFrom, dite_eq_right hi, dite_eq_left hj, pairsFrom_pos hj,
      le_cons_right (by rw [pairsFrom_neg hi, look]) (look_below sb le_rfl), Bool.and_eq_true,
      decide_eq_true_eq]
    exact and_congr (num_nonneg _ _ hd) (ih ha hb')
  | case6 i j hi hj =>
    rw [Mono.leFrom, dite_eq_right hi, dite_eq_right hj, pairsFrom_neg hi, pairsFrom_neg hj]
    simp

private theorem nonposFrom_pairs {i : Nat} (h : Mono.nonposFrom m i = true) :
    ∀ p ∈ Mono.pairsFrom m i, p.2 ≤ 0 := by
  induction i using Mono.pairsFrom.induct m with
  | case1 i hi ih =>
    rw [Mono.nonposFrom, dite_eq_left hi] at h
    simp only [Bool.and_eq_true, decide_eq_true_eq] at h
    rw [pairsFrom_pos hi]
    intro p hp
    rcases List.mem_cons.mp hp with rfl | hp
    · exact div_nonpos_of_nonpos_of_nonneg (by exact_mod_cast h.1.1) (by exact_mod_cast h.1.2.le)
    · exact ih h.2 p hp
  | case2 i hi => simp [pairsFrom_neg hi]

private theorem nonnegFrom_pairs {i : Nat} (h : Mono.nonnegFrom m i = true) :
    ∀ p ∈ Mono.pairsFrom m i, 0 ≤ p.2 := by
  induction i using Mono.pairsFrom.induct m with
  | case1 i hi ih =>
    rw [Mono.nonnegFrom, dite_eq_left hi] at h
    simp only [Bool.and_eq_true, decide_eq_true_eq] at h
    rw [pairsFrom_pos hi]
    intro p hp
    rcases List.mem_cons.mp hp with rfl | hp
    · exact div_nonneg (by exact_mod_cast h.1.1) (by exact_mod_cast h.1.2.le)
    · exact ih h.2 p hp
  | case2 i hi => simp [pairsFrom_neg hi]

private theorem look_nonneg {l : List (Int × Rat)} (h : ∀ p ∈ l, 0 ≤ p.2) (x : Int) : 0 ≤ look x l := by
  induction l with
  | nil => exact le_rfl
  | cons p l ih =>
    rw [look]
    split
    · exact h p (by simp)
    · exact ih fun q hq => h q (List.mem_cons_of_mem _ hq)

private theorem dotFrom_eq (w m : Mono) (i : Nat) :
    (Mono.dotFrom w m i : ℝ) = total (fun x => (Mono.get w x : ℝ)) (Mono.pairsFrom m i) := by
  induction i using Mono.pairsFrom.induct m with
  | case1 i h ih =>
    rw [Mono.dotFrom, dite_eq_left h, pairsFrom_pos h, Rat.cast_add, Rat.cast_mul, ih]
    simp [total]
  | case2 i h =>
    rw [Mono.dotFrom, dite_eq_right h, pairsFrom_neg h]
    simp [total]


theorem gval_le {g : List Mono} (hm : m ∈ g) : gval r g ≤ val r m := by
  induction g with
  | nil => simp at hm
  | cons n g ih =>
    cases g with
    | nil =>
      simp only [List.mem_singleton] at hm
      subst m
      exact le_rfl
    | cons k g =>
      rw [gval]
      rcases List.mem_cons.mp hm with rfl | hm
      · exact min_le_left _ _
      · exact (min_le_right _ _).trans (ih hm)

theorem exists_gval_eq {g : List Mono} (hg : g ≠ []) : ∃ m ∈ g, gval r g = val r m := by
  induction g with
  | nil => exact (hg rfl).elim
  | cons n g ih =>
    cases g with
    | nil => exact ⟨n, by simp, rfl⟩
    | cons k g =>
      rw [gval]
      rcases le_total (val r n) (gval r (k :: g)) with h | h
      · exact ⟨n, by simp, min_eq_left h⟩
      · obtain ⟨m, hm, he⟩ := ih (by simp)
        exact ⟨m, List.mem_cons_of_mem _ hm, (min_eq_right h).trans he⟩

theorem le_sval {s : List (List Mono)} {g : List Mono} (hg : g ∈ s) : gval r g ≤ sval r s := by
  induction s with
  | nil => simp at hg
  | cons h s ih =>
    cases s with
    | nil =>
      simp only [List.mem_singleton] at hg
      subst g
      exact le_rfl
    | cons k s =>
      rw [sval]
      rcases List.mem_cons.mp hg with rfl | hg
      · exact le_max_left _ _
      · exact (ih hg).trans (le_max_right _ _)

theorem exists_sval_eq {s : List (List Mono)} (hs : s ≠ []) : ∃ g ∈ s, sval r s = gval r g := by
  induction s with
  | nil => exact (hs rfl).elim
  | cons h s ih =>
    cases s with
    | nil => exact ⟨h, by simp, rfl⟩
    | cons k s =>
      rw [sval]
      rcases le_total (sval r (k :: s)) (gval r h) with hle | hle
      · exact ⟨h, by simp, max_eq_left hle⟩
      · obtain ⟨g, hg, he⟩ := ih (by simp)
        exact ⟨g, List.mem_cons_of_mem _ hg, (max_eq_right hle).trans he⟩

/-- A canonical monomial's pairs: nonnegative ids, strictly increasing, and nonzero exponents. -/
theorem pairs_wf (hm : Mono.wf m = true) :
    ((Mono.pairs m).map (·.1)).Pairwise (· < ·) ∧ ∀ p ∈ Mono.pairs m, 0 ≤ p.1 ∧ p.2 ≠ 0 := by
  have h := sorted_of_wf hm
  refine ⟨sorted_pairwise h, fun p hp => ?_⟩
  have := sorted_mem h p hp
  exact ⟨by omega, this.2⟩

theorem get_of_mem (hm : Mono.wf m = true) {p : Int × Rat} (hp : p ∈ Mono.pairs m) : Mono.get m p.1 = p.2 := by
  rw [get_eq]
  exact look_of_mem (sorted_of_wf hm) hp

theorem get_of_not_mem {i : Int} (hi : ∀ p ∈ Mono.pairs m, p.1 ≠ i) : Mono.get m i = 0 := by
  rw [get_eq]
  exact look_of_not_mem hi

/-- A canonical monomial is determined by its exponents. -/
theorem eq_of_get (ha : Mono.wf a = true) (hb : Mono.wf b = true) (h : ∀ i, Mono.get a i = Mono.get b i) :
    a = b := by
  have hp : Mono.pairs a = Mono.pairs b :=
    eq_of_look (sorted_of_wf ha) (sorted_of_wf hb) fun i => by
      rw [← get_eq, ← get_eq, h]
  apply Array.toList_inj.mp
  rw [toList_of_wf ha, toList_of_wf hb, hp]

theorem get_add (ha : Mono.wf a = true) (hb : Mono.wf b = true) (i : Int) :
    Mono.get (Mono.add a b) i = Mono.get a i + Mono.get b i := by
  rw [get_eq, get_eq, get_eq, Mono.add, (merge_spec (Or.inl rfl) ha hb).2,
    look_merge 1 i (sorted_of_wf ha) (sorted_of_wf hb), Int.cast_one, one_mul]

theorem get_sub (ha : Mono.wf a = true) (hb : Mono.wf b = true) (i : Int) :
    Mono.get (Mono.sub a b) i = Mono.get a i - Mono.get b i := by
  rw [get_eq, get_eq, get_eq, Mono.sub, (merge_spec (Or.inr rfl) ha hb).2,
    look_merge (-1) i (sorted_of_wf ha) (sorted_of_wf hb), Int.cast_neg, Int.cast_one, neg_one_mul,
    ← sub_eq_add_neg]

theorem get_smul (k : Int) (hm : Mono.wf m = true) (i : Int) : Mono.get (Mono.smul k m) i = k * Mono.get m i := by
  by_cases hk : k = 0
  · subst k
    rw [smul_zero_eq, get_eq, empty_spec.2]
    simp [look]
  · rw [get_eq, get_eq, (smul_spec hk hm).2, look_scale]

theorem val_add (ha : Mono.wf a = true) (hb : Mono.wf b = true) : val r (Mono.add a b) = val r a + val r b := by
  change total r _ = total r _ + total r _
  rw [Mono.add, (merge_spec (Or.inl rfl) ha hb).2, total_merge 1 (sorted_of_wf ha) (sorted_of_wf hb),
    Int.cast_one, one_mul]

theorem val_sub (ha : Mono.wf a = true) (hb : Mono.wf b = true) : val r (Mono.sub a b) = val r a - val r b := by
  change total r _ = total r _ - total r _
  rw [Mono.sub, (merge_spec (Or.inr rfl) ha hb).2, total_merge (-1) (sorted_of_wf ha) (sorted_of_wf hb),
    Int.cast_neg, Int.cast_one, neg_one_mul, ← sub_eq_add_neg]

theorem wf_add (ha : Mono.wf a = true) (hb : Mono.wf b = true) : Mono.wf (Mono.add a b) = true := by
  exact (merge_spec (Or.inl rfl) ha hb).1

theorem wf_sub (ha : Mono.wf a = true) (hb : Mono.wf b = true) : Mono.wf (Mono.sub a b) = true := by
  exact (merge_spec (Or.inr rfl) ha hb).1

theorem val_smul (k : Int) (hm : Mono.wf m = true) : val r (Mono.smul k m) = k * val r m := by
  change total r _ = k * total r _
  by_cases hk : k = 0
  · subst k
    rw [smul_zero_eq, empty_spec.2]
    simp [total]
  · rw [(smul_spec hk hm).2, total_scale]

theorem wf_smul (k : Int) (hm : Mono.wf m = true) : Mono.wf (Mono.smul k m) = true := by
  by_cases hk : k = 0
  · subst k
    rw [smul_zero_eq]
    exact empty_spec.1
  · exact (smul_spec hk hm).1

/-- `le` is the coordinatewise order. -/
theorem le_iff_get (ha : Mono.wf a = true) (hb : Mono.wf b = true) :
    Mono.le a b = true ↔ ∀ i, Mono.get a i ≤ Mono.get b i := by
  simp only [get_eq]
  exact leFrom_iff ha hb

/-- `le` is the coordinatewise order: at most on every nonnegative ray. -/
theorem val_le (ha : Mono.wf a = true) (hb : Mono.wf b = true) (h : Mono.le a b = true) (hr : ∀ i, 0 ≤ r i) :
    val r a ≤ val r b := by
  have hnn : ∀ p ∈ Mono.pairs (Mono.sub b a), 0 ≤ p.2 := fun p hp => by
    rw [← get_of_mem (wf_sub hb ha) hp, get_sub hb ha]
    exact sub_nonneg.mpr ((le_iff_get ha hb).mp h _)
  have h0 : 0 ≤ val r (Mono.sub b a) := by
    refine List.sum_nonneg fun v hv => ?_
    obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hv
    exact mul_nonneg (by exact_mod_cast hnn p hp) (hr _)
  rw [val_sub hb ha] at h0
  exact sub_nonneg.mp h0

theorem val_nonpos (h : Mono.nonpos m = true) (hr : ∀ i, 0 ≤ r i) : val r m ≤ 0 := by
  have hp := nonposFrom_pairs h
  have h0 : 0 ≤ (((Mono.pairs m).map fun p => (p.2 : ℝ) * r p.1).map Neg.neg).sum := by
    refine List.sum_nonneg fun v hv => ?_
    simp only [List.map_map, List.mem_map, Function.comp] at hv
    obtain ⟨p, hmem, rfl⟩ := hv
    exact neg_nonneg.mpr (mul_nonpos_of_nonpos_of_nonneg (Rat.cast_nonpos.mpr (hp p hmem)) (hr _))
  rw [← List.sum_neg] at h0
  exact neg_nonneg.mp h0

theorem get_nonneg (h : Mono.nonneg w = true) (i : Int) : 0 ≤ Mono.get w i := by
  rw [get_eq]
  exact look_nonneg (nonnegFrom_pairs h) i

/-- `dot w m` is `m`'s value on the ray `w` reads as rates. -/
theorem dot_eq_val (w m : Mono) : (Mono.dot w m : ℝ) = val (fun i => (Mono.get w i : ℝ)) m := by
  exact dotFrom_eq w m 0

private theorem combo_fold (terms : List (Mono × Int)) (acc : Mono) (hacc : Mono.wf acc = true)
    (hw : ∀ t ∈ terms, Mono.wf t.1 = true) :
    val r (terms.foldl (fun acc (row, k) => Mono.add acc (Mono.smul k row)) acc) =
      val r acc + (terms.map fun (row, k) => (k : ℝ) * val r row).sum := by
  induction terms generalizing acc with
  | nil => simp
  | cons t terms ih =>
    have ht := hw t (by simp)
    have hs := wf_smul t.2 ht
    rw [List.foldl_cons, ih _ (wf_add hacc hs) (fun u hu => hw u (List.mem_cons_of_mem _ hu)),
      val_add hacc hs, val_smul t.2 ht, List.map_cons, List.sum_cons, add_assoc]

private theorem weighted_rows_pos {rows : List Mono} {y : List Int} (hlen : y.length = rows.length)
    (hnn : ∀ k ∈ y, 0 ≤ k) (hpos : ∃ k ∈ y, 0 < k) (hrows : ∀ row ∈ rows, 0 < val r row) :
    0 < ((rows.zip y).map fun (row, k) => (k : ℝ) * val r row).sum := by
  induction rows generalizing y with
  | nil =>
    have : y = [] := by simpa using hlen
    subst y
    simp at hpos
  | cons row rows ih =>
    cases y with
    | nil => simp at hlen
    | cons k y =>
      have hlen' : y.length = rows.length := by simpa using hlen
      have hk : (0 : ℝ) ≤ k := by exact_mod_cast hnn k (by simp)
      have hrow := hrows row (by simp)
      have htail : ∀ row ∈ rows, 0 < val r row := fun row hm => hrows row (List.mem_cons_of_mem _ hm)
      simp only [List.zip_cons_cons, List.map_cons, List.sum_cons]
      obtain ⟨j, hj, hj'⟩ := hpos
      rcases List.mem_cons.mp hj with rfl | hj
      · apply add_pos_of_pos_of_nonneg (mul_pos (by exact_mod_cast hj') hrow)
        apply List.sum_nonneg
        intro v hv
        obtain ⟨⟨m, j⟩, hmem, rfl⟩ := List.mem_map.mp hv
        obtain ⟨hm, hj⟩ := List.of_mem_zip hmem
        exact mul_nonneg (by exact_mod_cast hnn j (List.mem_cons_of_mem _ hj)) (htail m hm).le
      · exact add_pos_of_nonneg_of_pos (mul_nonneg hk hrow.le)
          (ih hlen' (fun j hm => hnn j (List.mem_cons_of_mem _ hm)) ⟨j, hj, hj'⟩ htail)

private theorem certifies_refutes {rows : List Mono} {y : List Int} (hw : ∀ row ∈ rows, Mono.wf row = true)
    (h : certifies rows y = true) (hr : ∀ i, 0 ≤ r i) : ¬ ∀ row ∈ rows, 0 < val r row := by
  simp only [certifies, Bool.and_eq_true, beq_iff_eq, List.all_eq_true, List.any_eq_true,
    decide_eq_true_eq] at h
  obtain ⟨⟨⟨hlen, hnn⟩, hpos⟩, hcombo⟩ := h
  intro hrows
  have hval := val_nonpos (r := r) hcombo hr
  have h0 : val r (#[] : Mono) = 0 := by
    rw [val, empty_spec.2]
    rfl
  rw [combo, combo_fold _ _ empty_spec.1 (fun t ht => hw _ (List.of_mem_zip ht).1), h0, zero_add] at hval
  exact (not_lt_of_ge hval) (weighted_rows_pos hlen hnn hpos hrows)

/-- `positive` answering no ray: no nonnegative ray is positive on every (canonical) row. -/
theorem positive_none {rows : List Mono} (hw : ∀ row ∈ rows, Mono.wf row = true) (h : positive rows = .ok none)
    (hr : ∀ i, 0 ≤ r i) : ¬ ∀ row ∈ rows, 0 < val r row := by
  intro hrows
  unfold positive at h
  split at h
  · rename_i hempty
    obtain ⟨row, hrow, he⟩ := List.any_eq_true.mp hempty
    have h0 : val r row = 0 := by
      rw [Array.isEmpty_iff.mp he, val, empty_spec.2]
      rfl
    exact lt_irrefl (0 : ℝ) (h0 ▸ hrows row hrow)
  split at h
  · cases h
  split at h
  · split at h <;> cases h
  · rename_i y _
    split at h
    · rename_i hc
      exact certifies_refutes hw hc hr hrows
    · cases h
  · cases h

end TensorEngine.Core.Flat
