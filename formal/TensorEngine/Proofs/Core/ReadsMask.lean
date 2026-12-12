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

/-- Top-k ranks every finite slot before every nonfinite slot. Its order within either part,
    including the tie break, does not matter. -/
private theorem survivor {k keys : Nat} {finite : Nat → Prop} {ranked : List Nat}
    (hk : 0 < k) (slots : ∀ i, i ∈ ranked ↔ i < keys)
    (order : ranked.Pairwise fun i j => finite j → finite i) :
    (∃ i ∈ ranked.take (min k keys), finite i) ↔ ∃ i < keys, finite i := by
  constructor
  · rintro ⟨i, hi, h⟩
    exact ⟨i, (slots i).mp (List.mem_of_mem_take hi), h⟩
  · rintro ⟨i, hi, h⟩
    have hm := (slots i).mpr hi
    cases ranked with
    | nil => contradiction
    | cons j js =>
      have hp : 0 < min k keys := by omega
      refine ⟨j, ?_, ?_⟩
      · cases he : min k keys with
        | zero => omega
        | succ => simp
      · rcases List.mem_cons.mp hm with he | ht
        · exact he ▸ h
        · exact (List.pairwise_cons.mp order).1 i ht h

/-- `members` expands only complete groups. For ungrouped keys take b = 1. -/
private theorem expanded {S b K : Nat} (hb : 0 < b) (fit : S / b = K) (chosen : Nat → Prop) :
    (∃ j < S, j / b < K ∧ chosen (j / b)) ↔ ∃ i < K, chosen i := by
  constructor
  · rintro ⟨j, _, hj⟩
    exact ⟨j / b, hj⟩
  · rintro ⟨i, hi, h⟩
    have lt : i * b < S := calc
      _ < K * b := Nat.mul_lt_mul_of_pos_right hi hb
      _ ≤ S := fit ▸ Nat.div_mul_le_self S b
    exact ⟨i * b, lt, by simpa [Nat.mul_div_cancel _ hb] using And.intro hi h⟩

/-- At each existing query the lag map reads that row exactly when an earlier-block key is
    visible (or an own-position window shows its diagonal), also after a positive top-k.
    `finite` names the selector's finite slots, before the top-k. A grouped selection ranks
    complete groups, each of which has at least one member. -/
theorem maskLag_sound {queries : Span} {keys count : CExpr} {ratio : Option Int} {lag : Nat}
    (h : maskLag queries keys count ratio = some lag) {sh : Shape} (hF : AtLeast (fun _ => 1) sh.ρ)
    {n K k q : Nat} (hn : sh.Has queries n) (hq : q < n)
    (hk : sh.Has (.expr count) k) (hc : (Span.expr count).Plain)
    (hK : sh.Has (.expr keys) K) (hp : (Span.expr keys).Plain)
    {finite : Nat → Prop} (mask : match ratio with
      | none => n = K ∧ ∃ w > 0, ∀ i < K, finite i ↔ i ≤ q ∧ q < i + w
      | some r => ∀ i < K, finite i ↔ i < q / r.toNat) :
    ((∃ i < K, finite i) ↔ lag ≤ q) ∧
    ∀ ranked : List Nat, (∀ i, i ∈ ranked ↔ i < K) →
      (ranked.Pairwise fun i j => finite j → finite i) → ∀ S b : Nat, 0 < b → S / b = K →
      ((∃ j < S, j / b < K ∧ j / b ∈ ranked.take (min k K) ∧ finite (j / b)) ↔ lag ≤ q) := by
  simp only [maskLag] at h
  split at h
  · rename_i guard
    simp only [Bool.and_eq_true] at guard
    obtain ⟨⟨hr, hcount⟩, hkeys⟩ := guard
    have hpos := atLeastAt_sound hcount hF hc hk
    suffices support : (∃ i < K, finite i) ↔ lag ≤ q by
      refine ⟨support, ?_⟩
      intro ranked slots order S b hb fit
      rw [expanded hb fit (fun i => i ∈ ranked.take (min k K) ∧ finite i), ← support,
        ← survivor (by omega : 0 < k) slots order]
      exact ⟨fun ⟨i, _, hi⟩ => ⟨i, hi⟩, fun ⟨i, hi, hf⟩ =>
        ⟨i, (slots i).mp (List.mem_of_mem_take hi), hi, hf⟩⟩
    cases ratio with
    | none =>
      simp at h
      obtain ⟨he, w, hw, hwnd⟩ := mask
      exact iff_of_true ⟨q, by omega, (hwnd q (by omega)).mpr (by omega)⟩ (by omega)
    | some r =>
      simp at h hr
      have hdiv : 0 < q / r.toNat ↔ lag ≤ q := by
        rw [Nat.div_pos_iff]
        omega
      constructor
      · rintro ⟨i, hi, hf⟩
        exact hdiv.mp (Nat.zero_lt_of_lt ((mask i hi).mp hf))
      · intro hl
        have hf := rowFloors_valid hF hn hq hl
        rw [← h] at hf
        have hne := (floorCmp_atLeast hkeys hf).trans (lower_le_extent hp hK)
        exact ⟨0, by omega, (mask 0 (by omega)).mpr (hdiv.mpr hl)⟩
  · contradiction

end TensorEngine.Core.Reads
