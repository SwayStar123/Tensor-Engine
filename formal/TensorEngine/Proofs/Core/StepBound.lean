/- Soundness of `stepBound` (`Core/StepBound.lean`): a bounded verdict is the Cauchy-Schwarz constant for every
   history, an unsupported one a weight pair a_k ≠ 0 = b_k, a growing one a history whose ratio exceeds every bound. -/
import Mathlib.Analysis.SpecificLimits.Normed
import Mathlib.Algebra.Order.Field.GeomSum
import Mathlib.Data.Rat.BigOperators
import TensorEngine.Core.StepBound
import TensorEngine.Proofs.UpdateActions.AdamClock
import TensorEngine.Proofs.UpdateActions.StepBound

namespace TensorEngine.Core.Time

open Finset

/-! ### Tail sums, normalisation and the top tail -/

theorem tailSum_cons (t : Rat × Rat) (ts : List (Rat × Rat)) (k : Nat) :
    tailSum (t :: ts) k = t.1 * t.2 ^ k + tailSum ts k := by simp [tailSum]

theorem tailSum_addTail (t : Rat × Rat) (ss : List (Rat × Rat)) (k : Nat) :
    tailSum (addTail t ss) k = t.1 * t.2 ^ k + tailSum ss k := by
  induction ss with
  | nil => simp [addTail, tailSum]
  | cons s ss ih =>
    unfold addTail
    split_ifs with h
    · simp only [tailSum_cons, h]; ring
    · rw [tailSum_cons, ih, tailSum_cons]; ring

theorem tailSum_foldr (ts : List (Rat × Rat)) (k : Nat) : tailSum (ts.foldr addTail []) k = tailSum ts k := by
  induction ts with
  | nil => rfl
  | cons t ts ih => rw [List.foldr_cons, tailSum_addTail, ih, tailSum_cons]

theorem tailSum_filter (p : Rat × Rat → Bool) (k : Nat) (ts : List (Rat × Rat))
    (h : ∀ t ∈ ts, p t = false → t.1 * t.2 ^ k = 0) : tailSum (ts.filter p) k = tailSum ts k := by
  induction ts with
  | nil => rfl
  | cons t ts ih =>
    have ih := ih fun s hs => h s (List.mem_cons_of_mem _ hs)
    by_cases hp : p t = true
    · rw [List.filter_cons_of_pos hp, tailSum_cons, tailSum_cons, ih]
    · rw [List.filter_cons_of_neg hp, tailSum_cons, ih,
        h t (List.mem_cons_self ..) (by simpa using hp), zero_add]

theorem tailSum_split (p : Rat × Rat → Bool) (k : Nat) (ts : List (Rat × Rat)) :
    tailSum ts k = tailSum (ts.filter p) k + tailSum (ts.filter fun t => !p t) k := by
  induction ts with
  | nil => simp [tailSum]
  | cons t ts ih =>
    by_cases hp : p t = true
    · rw [List.filter_cons_of_pos hp, List.filter_cons_of_neg (by simp [hp]), tailSum_cons, tailSum_cons, ih]; ring
    · rw [List.filter_cons_of_neg hp, List.filter_cons_of_pos (by simpa using hp), tailSum_cons, tailSum_cons, ih]
      ring

theorem RFilter.weight_normal (f : RFilter) : f.normal.weight = f.weight := by
  funext k
  unfold RFilter.weight RFilter.normal
  dsimp only
  split_ifs with hk
  · rfl
  · rw [tailSum_filter, tailSum_foldr]
    intro t _ hp
    simp only [Bool.and_eq_false_iff, bne_eq_false_iff_eq, Bool.or_eq_false_iff, List.isEmpty_eq_false_iff] at hp
    rcases hp with h | ⟨h, hne⟩
    · simp [h]
    · have : k ≠ 0 := by
        have := List.length_pos_iff.2 hne
        omega
      simp [h, this]

theorem RFilter.normal_coeff (f : RFilter) : ∀ t ∈ f.normal.tails, t.1 ≠ 0 := by
  intro t ht
  simp only [RFilter.normal, List.mem_filter, Bool.and_eq_true, bne_iff_ne, ne_eq] at ht
  exact ht.2.1

theorem magnitude_eq (r : Rat) : magnitude r = |r| := by
  unfold magnitude
  split_ifs with h
  · exact (abs_of_neg h).symm
  · exact (abs_of_nonneg (not_lt.1 h)).symm

theorem foldl_peak (key : Rat × Rat → Rat) (ts : List (Rat × Rat)) (t₀ : Rat × Rat) :
    ∃ r, ts.foldl (fun best s => if key best < key s then s else best) t₀ = r ∧ r ∈ t₀ :: ts ∧
      ∀ s ∈ t₀ :: ts, key s ≤ key r := by
  induction ts generalizing t₀ with
  | nil => exact ⟨t₀, rfl, by simp, by simp⟩
  | cons u ts ih =>
    obtain ⟨r, hr, hmem, hmax⟩ := ih (if key t₀ < key u then u else t₀)
    refine ⟨r, hr, ?_, ?_⟩
    · by_cases hlt : key t₀ < key u
      · simp only [hlt, ↓reduceIte] at hmem
        simp only [List.mem_cons] at hmem ⊢
        tauto
      · simp only [hlt, ↓reduceIte] at hmem
        simp only [List.mem_cons] at hmem ⊢
        tauto
    · intro s hs
      by_cases hlt : key t₀ < key u
      · simp only [hlt, ↓reduceIte] at hmax
        rcases List.mem_cons.1 hs with rfl | hs
        · exact (hlt.le).trans (hmax u (List.mem_cons_self ..))
        · exact hmax s hs
      · simp only [hlt, ↓reduceIte] at hmax
        rcases List.mem_cons.1 hs with rfl | hs
        · exact hmax _ (List.mem_cons_self ..)
        · rcases List.mem_cons.1 hs with rfl | hs
          · exact (not_lt.1 hlt).trans (hmax t₀ (List.mem_cons_self ..))
          · exact hmax s (List.mem_cons_of_mem _ hs)

theorem peak_spec {key : Rat × Rat → Rat} {ts : List (Rat × Rat)} {t : Rat × Rat} (h : peak key ts = some t) :
    t ∈ ts ∧ ∀ s ∈ ts, key s ≤ key t := by
  cases ts with
  | nil => simp [peak] at h
  | cons t₀ ts =>
    obtain ⟨r, hr, hmem, hmax⟩ := foldl_peak key ts t₀
    simp only [peak, hr, Option.some.injEq] at h
    subst h
    exact ⟨hmem, hmax⟩

theorem peak_none {key : Rat × Rat → Rat} {ts : List (Rat × Rat)} (h : peak key ts = none) : ts = [] := by
  cases ts <;> simp_all [peak]

theorem le_topMagnitude {ts : List (Rat × Rat)} {s : Rat × Rat} (hs : s ∈ ts) : magnitude s.2 ≤ topMagnitude ts := by
  unfold topMagnitude
  cases h : peak (magnitude ·.2) ts with
  | none => simp [peak_none h] at hs
  | some t => exact (peak_spec h).2 s hs

theorem exists_topMagnitude {ts : List (Rat × Rat)} (hs : ts ≠ []) : ∃ t ∈ ts, magnitude t.2 = topMagnitude ts := by
  unfold topMagnitude
  cases h : peak (magnitude ·.2) ts with
  | none => exact absurd (peak_none h) hs
  | some t => exact ⟨t, (peak_spec h).1, rfl⟩

/-! ### Positive denominators -/

theorem RFilter.positive_head {b : RFilter} (h : b.positive = true) : ∀ x ∈ b.heads, 0 ≤ x := by
  simpa [RFilter.positive] using (Bool.and_eq_true_iff.1 h).1

theorem RFilter.positive_tail {b : RFilter} (h : b.positive = true) : ∀ t ∈ b.tails, 0 < t.1 ∧ 0 < t.2 ∧ t.2 < 1 := by
  simpa [RFilter.positive] using (Bool.and_eq_true_iff.1 h).2

theorem tailSum_nonneg {ts : List (Rat × Rat)} {k : Nat} (h : ∀ t ∈ ts, 0 ≤ t.1 * t.2 ^ k) : 0 ≤ tailSum ts k := by
  induction ts with
  | nil => simp [tailSum]
  | cons t ts ih =>
    rw [tailSum_cons]
    exact add_nonneg (h t (List.mem_cons_self ..)) (ih fun s hs => h s (List.mem_cons_of_mem _ hs))

theorem tailSum_ge {ts : List (Rat × Rat)} {k : Nat} (h : ∀ t ∈ ts, 0 ≤ t.1 * t.2 ^ k) {t : Rat × Rat}
    (ht : t ∈ ts) : t.1 * t.2 ^ k ≤ tailSum ts k := by
  induction ts with
  | nil => simp at ht
  | cons s ts ih =>
    have hs := tailSum_nonneg fun u hu => h u (List.mem_cons_of_mem _ hu)
    rw [tailSum_cons]
    rcases List.mem_cons.1 ht with rfl | ht
    · linarith
    · have := ih (fun u hu => h u (List.mem_cons_of_mem _ hu)) ht
      linarith [h s (List.mem_cons_self ..)]

theorem tailSum_le {ts : List (Rat × Rat)} {ρ : Rat} (h : ∀ t ∈ ts, 0 ≤ t.1 ∧ 0 ≤ t.2 ∧ t.2 ≤ ρ) (k : Nat) :
    tailSum ts k ≤ (ts.map (·.1)).sum * ρ ^ k := by
  induction ts with
  | nil => simp [tailSum]
  | cons s ts ih =>
    have ih := ih fun u hu => h u (List.mem_cons_of_mem _ hu)
    obtain ⟨h1, h2, h3⟩ := h s (List.mem_cons_self ..)
    rw [tailSum_cons, List.map_cons, List.sum_cons, add_mul]
    exact add_le_add (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ h2 h3 k) h1) ih

theorem RFilter.weight_nonneg {b : RFilter} (h : b.positive = true) (k : Nat) : 0 ≤ b.weight k := by
  unfold RFilter.weight
  split_ifs with hk
  · exact b.positive_head h _ (by rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hk]; exact List.getElem_mem hk)
  · refine tailSum_nonneg fun t ht => ?_
    obtain ⟨h1, h2, -⟩ := b.positive_tail h t ht
    positivity

theorem RFilter.weight_tail (f : RFilter) {k : Nat} (hk : ¬ k < f.heads.length) : f.weight k = tailSum f.tails k := by
  simp [RFilter.weight, hk]

/-! ### Cauchy-Schwarz -/

theorem list_cs (xs : List Rat) : xs.sum ^ 2 ≤ xs.length * (xs.map (· ^ 2)).sum := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    have hQ : 0 ≤ (xs.map (· ^ 2)).sum := List.sum_nonneg (by simp [List.mem_map]; intro y _; positivity)
    generalize hS : xs.sum = S at ih
    generalize hQ' : (xs.map (· ^ 2)).sum = Q at ih hQ
    generalize hn : (xs.length : Rat) = n at ih
    have hn0 : 0 ≤ n := by rw [← hn]; positivity
    simp only [List.sum_cons, List.length_cons, List.map_cons, hS, hQ']
    push_cast
    rw [hn]
    rcases hn0.eq_or_lt with h0 | hpos
    · subst h0
      nlinarith
    · have key : 0 ≤ n * ((n + 1) * (x ^ 2 + Q) - (x + S) ^ 2) := by
        nlinarith [sq_nonneg (n * x - S), mul_nonneg (by linarith : 0 ≤ n + 1) (sub_nonneg.2 ih)]
      by_contra hc
      nlinarith [mul_pos hpos (by linarith : 0 < (x + S) ^ 2 - (n + 1) * (x ^ 2 + Q))]

theorem cs_bound (a b : ℕ → ℝ) (c : ℝ) (hb : ∀ k, 0 ≤ b k) (hab : ∀ k, a k ≠ 0 → 0 < b k)
    (hc : ∀ t, ∑ k ∈ range t, a k ^ 2 / b k ≤ c) (t : ℕ) (x : ℕ → ℝ) :
    (∑ k ∈ range t, a k * x k) ^ 2 ≤ c * ∑ k ∈ range t, b k * x k ^ 2 := by
  have h := sum_sq_le_sum_mul_sum_of_sq_le_mul (range t) (r := fun k => a k * x k) (f := fun k => a k ^ 2 / b k)
    (g := fun k => b k * x k ^ 2) (fun k _ => div_nonneg (sq_nonneg _) (hb k))
    (fun k _ => mul_nonneg (hb k) (sq_nonneg _)) (fun k _ => by
      by_cases ha : a k = 0
      · simp [ha]
      · have := (hab k ha).ne'
        field_simp
        rfl)
  exact h.trans (mul_le_mul_of_nonneg_right (hc t) (sum_nonneg fun k _ => mul_nonneg (hb k) (sq_nonneg _)))

/-! ### Sums over the history -/

theorem list_range_sum {α : Type} [AddCommMonoid α] (f : ℕ → α) (n : ℕ) :
    ((List.range n).map f).sum = ∑ k ∈ range n, f k := by
  induction n with
  | zero => simp
  | succ n ih => rw [List.range_succ, List.map_append, List.sum_append, ih, sum_range_succ]; simp

theorem sum_range_le_split (f : ℕ → Rat) (hf : ∀ k, 0 ≤ f k) (K t : ℕ) :
    ∑ k ∈ range t, f k ≤ ∑ k ∈ range K, f k + ∑ k ∈ Ico K (max t K), f k := by
  rw [sum_range_add_sum_Ico f (le_max_right t K)]
  exact sum_le_sum_of_subset_of_nonneg (range_mono (le_max_left t K)) fun k _ _ => hf k

theorem sum_list_map_comm {α : Type} (s : Finset ℕ) (ts : List α) (h : α → ℕ → Rat) :
    ∑ k ∈ s, (ts.map (h · k)).sum = (ts.map fun t => ∑ k ∈ s, h t k).sum := by
  induction ts with
  | nil => simp
  | cons t ts ih => simp [sum_add_distrib, ih]

theorem list_sum_div {α : Type} (ts : List α) (f : α → Rat) (D : Rat) :
    (ts.map f).sum / D = (ts.map fun t => f t / D).sum := by
  induction ts with
  | nil => simp
  | cons t ts ih => simp [add_div, ih]

/-! ### Bounded -/

@[simp] theorem unsupported_ne_bounded {b : RFilter} {K k : Nat} {c : Rat} : unsupported b K k ≠ .bounded c := by
  unfold unsupported
  split <;> simp

@[simp] theorem unsupported_ne_growing {b : RFilter} {K k : Nat} {r ρ : Rat} : unsupported b K k ≠ .growing r ρ := by
  unfold unsupported
  split <;> simp

theorem unsupported_eq {b : RFilter} {K j k : Nat} (h : unsupported b K j = .unsupported k) :
    j = k ∧ ∃ i, b.weight i ≠ 0 := by
  unfold unsupported at h
  split at h
  · rename_i hs
    obtain ⟨i, -, hi⟩ := List.any_eq_true.mp hs
    exact ⟨by simpa using h, i, by simpa using hi⟩
  · cases h

theorem verdict_bounded {a b : RFilter} {c : Rat} (h : verdict a b = .bounded c) :
    (∀ k, 0 ≤ b.weight k) ∧ (∀ k, a.weight k ≠ 0 → 0 < b.weight k) ∧
      ∀ t, ∑ k ∈ range t, a.weight k ^ 2 / b.weight k ≤ c := by
  unfold verdict at h
  dsimp only at h
  by_cases hp : (!b.positive) = true
  · simp [hp] at h
  have hb : b.positive = true := by simpa using hp
  have hnn := RFilter.weight_nonneg hb
  have hf : ∀ k, 0 ≤ a.weight k ^ 2 / b.weight k := fun k => div_nonneg (sq_nonneg _) (hnn k)
  rcases hfind : (List.range (max a.heads.length b.heads.length)).find?
    (fun k => a.weight k != 0 && b.weight k == 0) with _ | k
  swap
  · simp [hp, hfind] at h
  rw [List.find?_eq_none] at hfind
  have hlt : ∀ k, k < max a.heads.length b.heads.length → a.weight k ≠ 0 → 0 < b.weight k := by
    intro k hk ha
    refine lt_of_le_of_ne (hnn k) fun h0 => hfind k (List.mem_range.2 hk) ?_
    simp [ha, ← h0]
  simp only [hp, Bool.false_eq_true, ↓reduceIte, List.find?_eq_none.2 hfind] at h
  by_cases hts : a.tails.isEmpty = true
  · simp only [hts, ↓reduceIte] at h
    cases h
    have hz : ∀ k, ¬ k < max a.heads.length b.heads.length → a.weight k = 0 := by
      intro k hk
      rw [RFilter.weight_tail a (by omega), List.isEmpty_iff.1 hts]
      rfl
    refine ⟨hnn, fun k ha => hlt k ?_ ha, fun t => ?_⟩
    · by_contra hk
      exact ha (hz k hk)
    · refine (sum_range_le_split _ hf (max a.heads.length b.heads.length) t).trans ?_
      rw [sum_eq_zero (s := Ico _ _) (fun k hk => by simp [hz k (by simp at hk; omega)]), add_zero,
        partialRatio, list_range_sum]
  simp only [hts, Bool.false_eq_true, ↓reduceIte] at h
  rcases hpk : peak (·.2) b.tails with _ | top
  · simp only [hpk] at h
    split at h <;> simp at h
  simp only [hpk] at h
  by_cases hq : topMagnitude a.tails ^ 2 < top.2
  swap
  · simp only [hq, ↓reduceIte] at h
    split at h <;> simp at h
  simp only [hq, ↓reduceIte] at h
  cases h
  obtain ⟨hmem, -⟩ := peak_spec hpk
  obtain ⟨hd, hρ0, hρ1⟩ := RFilter.positive_tail hb top hmem
  have hbk : ∀ k, max a.heads.length b.heads.length ≤ k → top.1 * top.2 ^ k ≤ b.weight k := by
    intro k hk
    rw [RFilter.weight_tail b (by omega)]
    exact tailSum_ge (fun t ht => by
      obtain ⟨h1, h2, -⟩ := RFilter.positive_tail hb t ht
      positivity) hmem
  have hpos : ∀ k, max a.heads.length b.heads.length ≤ k → 0 < b.weight k := fun k hk =>
    lt_of_lt_of_le (by positivity) (hbk k hk)
  refine ⟨hnn, fun k ha => ?_, fun t => ?_⟩
  · by_cases hk : k < max a.heads.length b.heads.length
    · exact hlt k hk ha
    · exact hpos k (not_lt.1 hk)
  have hq' : ∀ s ∈ a.tails, 0 ≤ s.2 ^ 2 / top.2 ∧ s.2 ^ 2 / top.2 < 1 := by
    intro s hs
    refine ⟨by positivity, (div_lt_one hρ0).2 (lt_of_le_of_lt ?_ hq)⟩
    rw [← sq_abs, ← magnitude_eq]
    exact pow_le_pow_left₀ (by rw [magnitude_eq]; exact abs_nonneg _) (le_topMagnitude hs) 2
  have hterm : ∀ k, max a.heads.length b.heads.length ≤ k →
      a.weight k ^ 2 / b.weight k ≤
        a.tails.length * (a.tails.map fun s => s.1 ^ 2 * (s.2 ^ 2 / top.2) ^ k / top.1).sum := by
    intro k hk
    have hak : a.weight k = (a.tails.map fun s => s.1 * s.2 ^ k).sum := by
      rw [RFilter.weight_tail a (by omega)]
      rfl
    have hcs := list_cs (a.tails.map fun s => s.1 * s.2 ^ k)
    rw [List.length_map, List.map_map, ← hak] at hcs
    have hD : 0 < top.1 * top.2 ^ k := by positivity
    calc a.weight k ^ 2 / b.weight k ≤ a.weight k ^ 2 / (top.1 * top.2 ^ k) :=
          div_le_div_of_nonneg_left (sq_nonneg _) hD (hbk k hk)
      _ ≤ a.tails.length * ((a.tails.map fun s => (s.1 * s.2 ^ k) ^ 2).sum) / (top.1 * top.2 ^ k) :=
          div_le_div_of_nonneg_right hcs hD.le
      _ = _ := by
          rw [mul_div_assoc, list_sum_div]
          congr 2
          apply List.map_congr_left
          intro s _
          have h1 : top.2 ≠ 0 := hρ0.ne'
          have h2 : top.1 ≠ 0 := hd.ne'
          rw [div_pow]
          field_simp
          ring
  have hsum : ∀ n, ∑ k ∈ Ico (max a.heads.length b.heads.length) n, a.weight k ^ 2 / b.weight k ≤
      tailRatio a (max a.heads.length b.heads.length) top := by
    intro n
    calc _ ≤ ∑ k ∈ Ico (max a.heads.length b.heads.length) n,
          (a.tails.length : Rat) * (a.tails.map fun s => s.1 ^ 2 * (s.2 ^ 2 / top.2) ^ k / top.1).sum :=
          sum_le_sum fun k hk => hterm k (mem_Ico.1 hk).1
      _ = a.tails.length * (a.tails.map fun s => ∑ k ∈ Ico (max a.heads.length b.heads.length) n,
          s.1 ^ 2 * (s.2 ^ 2 / top.2) ^ k / top.1).sum := by
          rw [← mul_sum, sum_list_map_comm]
      _ ≤ _ := by
          refine mul_le_mul_of_nonneg_left (List.sum_le_sum fun s hs => ?_) (Nat.cast_nonneg _)
          obtain ⟨h0, h1⟩ := hq' s hs
          have hg := geom_sum_Ico_le_of_lt_one (m := max a.heads.length b.heads.length) (n := n) h0 h1
          calc ∑ k ∈ Ico (max a.heads.length b.heads.length) n, s.1 ^ 2 * (s.2 ^ 2 / top.2) ^ k / top.1
              = s.1 ^ 2 / top.1 * ∑ k ∈ Ico (max a.heads.length b.heads.length) n, (s.2 ^ 2 / top.2) ^ k := by
                rw [mul_sum]
                exact sum_congr rfl fun k _ => by ring
            _ ≤ s.1 ^ 2 / top.1 * ((s.2 ^ 2 / top.2) ^ max a.heads.length b.heads.length / (1 - s.2 ^ 2 / top.2)) :=
                mul_le_mul_of_nonneg_left hg (by positivity)
            _ = _ := div_mul_div_comm _ _ _ _
  exact (sum_range_le_split _ hf _ t).trans (by
    rw [partialRatio, list_range_sum]
    exact add_le_add le_rfl (hsum _))

/-! ### Unsupported -/

theorem verdict_unsupported {a b : RFilter} {k : Nat} (h : verdict a b = .unsupported k) :
    a.weight k ≠ 0 ∧ b.weight k = 0 ∧ ∃ i, b.weight i ≠ 0 := by
  unfold verdict at h
  dsimp only at h
  by_cases hp : (!b.positive) = true
  · simp [hp] at h
  simp only [hp, Bool.false_eq_true, ↓reduceIte] at h
  rcases hfind : (List.range (max a.heads.length b.heads.length)).find?
    (fun k => a.weight k != 0 && b.weight k == 0) with _ | j
  · simp only [hfind] at h
    by_cases hts : a.tails.isEmpty = true
    · simp [hts] at h
    simp only [hts, Bool.false_eq_true, ↓reduceIte] at h
    rcases hpk : peak (·.2) b.tails with _ | top
    · simp only [hpk] at h
      rcases hs : (List.range a.tails.length).find? (fun i => a.weight (max a.heads.length b.heads.length + i) != 0)
        with _ | i
      · simp [hs] at h
      · simp only [hs] at h
        obtain ⟨rfl, h0⟩ := unsupported_eq h
        have := List.find?_some hs
        refine ⟨by simpa using this, ?_, h0⟩
        rw [RFilter.weight_tail b (by omega), peak_none hpk]
        rfl
    · simp only [hpk] at h
      by_cases hq : topMagnitude a.tails ^ 2 < top.2
      · simp [hq] at h
      · simp only [hq, ↓reduceIte] at h
        split at h <;> simp at h
  · simp only [hfind] at h
    obtain ⟨rfl, h0⟩ := unsupported_eq h
    have := List.find?_some hfind
    simp only [Bool.and_eq_true, bne_iff_ne, ne_eq, beq_iff_eq] at this
    exact ⟨this.1, this.2, h0⟩

/-! ### Growing -/

/-- The real tail sum of a list. -/
noncomputable def realTail (ts : List (Rat × Rat)) (k : ℕ) : ℝ := (ts.map fun t => (t.1 : ℝ) * (t.2 : ℝ) ^ k).sum

theorem cast_tailSum (ts : List (Rat × Rat)) (k : ℕ) : (tailSum ts k : ℝ) = realTail ts k := by
  induction ts with
  | nil => simp [tailSum, realTail]
  | cons t ts ih =>
    rw [tailSum_cons]
    push_cast
    rw [ih]
    simp [realTail]

theorem rest_small (r : ℝ) (hr : 0 < |r|) (R : List (Rat × Rat)) (hR : ∀ s ∈ R, |(s.2 : ℝ)| < |r|) :
    ∀ ε > 0, ∃ N : ℕ, ∀ k ≥ N, |realTail R k| ≤ ε * |r| ^ k := by
  induction R with
  | nil => exact fun ε hε => ⟨0, fun k _ => by simp [realTail]; positivity⟩
  | cons s R ih =>
    intro ε hε
    obtain ⟨N₁, h₁⟩ := ih (fun u hu => hR u (List.mem_cons_of_mem _ hu)) (ε / 2) (by positivity)
    have hq : |(s.2 : ℝ)| / |r| < 1 := (div_lt_one hr).2 (hR s (List.mem_cons_self ..))
    have hlim := (tendsto_pow_atTop_nhds_zero_of_lt_one (div_nonneg (abs_nonneg _) hr.le) hq).const_mul
      (|(s.1 : ℝ)| + 1)
    rw [mul_zero] at hlim
    obtain ⟨N₂, h₂⟩ := Filter.eventually_atTop.1 (hlim.eventually (gt_mem_nhds (by positivity : (0 : ℝ) < ε / 2)))
    refine ⟨max N₁ N₂, fun k hk => ?_⟩
    have e1 := h₁ k (le_of_max_le_left hk)
    have e2 := h₂ k (le_of_max_le_right hk)
    have hs : |(s.1 : ℝ) * (s.2 : ℝ) ^ k| ≤ ε / 2 * |r| ^ k := by
      rw [abs_mul, abs_pow]
      have : |(s.2 : ℝ)| ^ k = (|(s.2 : ℝ)| / |r|) ^ k * |r| ^ k := by
        rw [div_pow]
        field_simp
      rw [this, ← mul_assoc]
      refine mul_le_mul_of_nonneg_right ?_ (by positivity)
      have : 0 ≤ (|(s.2 : ℝ)| / |r|) ^ k := by positivity
      nlinarith
    calc |realTail (s :: R) k| = |(s.1 : ℝ) * (s.2 : ℝ) ^ k + realTail R k| := by simp [realTail]
      _ ≤ |(s.1 : ℝ) * (s.2 : ℝ) ^ k| + |realTail R k| := abs_add_le _ _
      _ ≤ ε / 2 * |r| ^ k + ε / 2 * |r| ^ k := add_le_add hs e1
      _ = ε * |r| ^ k := by ring

theorem dominant (c r : ℝ) (hc : c ≠ 0) (hr : 0 < |r|) (R : List (Rat × Rat))
    (hR : ∀ s ∈ R, |(s.2 : ℝ)| < |r|) :
    ∃ N : ℕ, ∀ k ≥ N, |c| / 2 * |r| ^ k ≤ |c * r ^ k + realTail R k| := by
  obtain ⟨N, h⟩ := rest_small r hr R hR (|c| / 2) (by positivity)
  refine ⟨N, fun k hk => ?_⟩
  have h1 := h k hk
  have h2 := abs_add_le (c * r ^ k + realTail R k) (-realTail R k)
  simp only [add_neg_cancel_right, abs_neg] at h2
  rw [abs_mul, abs_pow] at h2
  linarith

theorem ratio_form (c x ρ B : ℝ) (k : ℕ) (hρ : 0 < ρ) (hB : 0 < B) :
    (|c| / 2 * x ^ k) ^ 2 / (B * ρ ^ k) = c ^ 2 / (4 * B) * (x ^ 2 / ρ) ^ k := by
  rw [mul_pow, div_pow, sq_abs, div_pow]
  field_simp
  ring

theorem verdict_growing {a b : RFilter} {r ρ : Rat} (h : verdict a b = .growing r ρ)
    (hnz : ∀ t ∈ a.tails, t.1 ≠ 0) :
    (∀ k, 0 ≤ b.weight k) ∧ (∀ k, a.weight k ≠ 0 → 0 < b.weight k) ∧
      ∃ (δ : ℝ) (N : ℕ), 0 < δ ∧ ∀ k ≥ N, δ ≤ (a.weight k : ℝ) ^ 2 / (b.weight k : ℝ) := by
  unfold verdict at h
  dsimp only at h
  by_cases hp : (!b.positive) = true
  · simp [hp] at h
  have hb : b.positive = true := by simpa using hp
  have hnn := RFilter.weight_nonneg hb
  simp only [hp, Bool.false_eq_true, ↓reduceIte] at h
  rcases hfind : (List.range (max a.heads.length b.heads.length)).find?
    (fun k => a.weight k != 0 && b.weight k == 0) with _ | j
  swap
  · simp [hfind] at h
  rw [List.find?_eq_none] at hfind
  have hlt : ∀ k, k < max a.heads.length b.heads.length → a.weight k ≠ 0 → 0 < b.weight k := by
    intro k hk ha
    refine lt_of_le_of_ne (hnn k) fun h0 => hfind k (List.mem_range.2 hk) ?_
    simp [ha, ← h0]
  simp only [List.find?_eq_none.2 hfind] at h
  by_cases hts : a.tails.isEmpty = true
  · simp [hts] at h
  simp only [hts, Bool.false_eq_true, ↓reduceIte] at h
  rcases hpk : peak (·.2) b.tails with _ | top
  · simp only [hpk] at h
    split at h <;> simp at h
  simp only [hpk] at h
  by_cases hq : topMagnitude a.tails ^ 2 < top.2
  · simp [hq] at h
  simp only [hq, ↓reduceIte] at h
  rcases hfilt : a.tails.filter (fun t => magnitude t.2 == topMagnitude a.tails) with _ | ⟨t, _ | ⟨u, rest⟩⟩
  · simp [hfilt] at h
  swap
  · simp [hfilt] at h
  clear h
  obtain ⟨hmem, hmax⟩ := peak_spec hpk
  obtain ⟨hd, hρ0, hρ1⟩ := RFilter.positive_tail hb top hmem
  have hbk : ∀ k, max a.heads.length b.heads.length ≤ k → top.1 * top.2 ^ k ≤ b.weight k := by
    intro k hk
    rw [RFilter.weight_tail b (by omega)]
    exact tailSum_ge (fun t ht => by
      obtain ⟨h1, h2, -⟩ := RFilter.positive_tail hb t ht
      positivity) hmem
  have hpos : ∀ k, max a.heads.length b.heads.length ≤ k → 0 < b.weight k := fun k hk =>
    lt_of_lt_of_le (by positivity) (hbk k hk)
  refine ⟨hnn, fun k ha => ?_, ?_⟩
  · by_cases hk : k < max a.heads.length b.heads.length
    · exact hlt k hk ha
    · exact hpos k (not_lt.1 hk)
  -- the unique top numerator tail
  have htm : t ∈ a.tails ∧ magnitude t.2 = topMagnitude a.tails := by
    have := List.mem_filter.1 (hfilt ▸ List.mem_cons_self : t ∈ a.tails.filter _)
    exact ⟨this.1, by simpa using this.2⟩
  set R := a.tails.filter (fun s => !(magnitude s.2 == topMagnitude a.tails)) with hR
  have hRlt : ∀ s ∈ R, |(s.2 : ℝ)| < |(t.2 : ℝ)| := by
    intro s hs
    obtain ⟨hs1, hs2⟩ := List.mem_filter.1 hs
    have h1 := le_topMagnitude hs1
    have h2 : magnitude s.2 ≠ topMagnitude a.tails := by simpa using hs2
    have : |s.2| < |t.2| := by
      rw [← magnitude_eq, ← magnitude_eq, htm.2]
      exact lt_of_le_of_ne h1 h2
    exact_mod_cast this
  have hsplit : ∀ k, tailSum a.tails k = t.1 * t.2 ^ k + tailSum R k := by
    intro k
    rw [tailSum_split (fun s => magnitude s.2 == topMagnitude a.tails) k a.tails, hfilt, tailSum_cons]
    simp [tailSum, hR]
  have hρ_le : (top.2 : ℝ) ≤ |(t.2 : ℝ)| ^ 2 := by
    have : top.2 ≤ |t.2| ^ 2 := by
      rw [← magnitude_eq, htm.2]
      exact not_lt.1 hq
    exact_mod_cast this
  have hρ : (0 : ℝ) < top.2 := by exact_mod_cast hρ0
  have hr0 : 0 < |(t.2 : ℝ)| :=
    lt_of_le_of_ne (abs_nonneg _) fun h0 => by
      have := lt_of_lt_of_le hρ hρ_le
      rw [← h0] at this
      simp at this
  have hc : ((t.1 : ℚ) : ℝ) ≠ 0 := by exact_mod_cast hnz t htm.1
  obtain ⟨N₁, hN₁⟩ := dominant (t.1 : ℝ) (t.2 : ℝ) hc hr0 R hRlt
  have hbup : ∀ k, max a.heads.length b.heads.length ≤ k →
      (b.weight k : ℝ) ≤ ((b.tails.map (·.1)).sum : ℚ) * (top.2 : ℝ) ^ k := by
    intro k hk
    rw [RFilter.weight_tail b (by omega)]
    have := tailSum_le (ρ := top.2) (fun s hs => by
      obtain ⟨h1, h2, -⟩ := RFilter.positive_tail hb s hs
      exact ⟨h1.le, h2.le, hmax s hs⟩) k
    exact_mod_cast this
  set K0 := max (max a.heads.length b.heads.length) N₁ with hK0
  have hKK : max a.heads.length b.heads.length ≤ K0 := le_max_left _ _
  have hB : (0 : ℝ) < (((b.tails.map (·.1)).sum : ℚ) : ℝ) := by
    have h1 : (0 : ℝ) < b.weight K0 := by exact_mod_cast hpos K0 hKK
    have h2 := lt_of_lt_of_le h1 (hbup K0 hKK)
    by_contra hB'
    push Not at hB'
    nlinarith [mul_nonneg (neg_nonneg.2 hB') (pow_pos hρ K0).le]
  set B : ℝ := (((b.tails.map (·.1)).sum : ℚ) : ℝ) with hBdef
  refine ⟨(t.1 : ℝ) ^ 2 / (4 * B), K0, by positivity, fun k hk => ?_⟩
  have hkK : max a.heads.length b.heads.length ≤ k := le_trans hKK hk
  have hak : (a.weight k : ℝ) = (t.1 : ℝ) * (t.2 : ℝ) ^ k + realTail R k := by
    rw [RFilter.weight_tail a (by omega), hsplit, ← cast_tailSum]
    push_cast
    rfl
  have hlow := hN₁ k (le_trans (le_max_right _ _) hk)
  rw [← hak] at hlow
  have hbpos : (0 : ℝ) < b.weight k := by exact_mod_cast hpos k hkK
  have hDpos : 0 < B * (top.2 : ℝ) ^ k := by positivity
  have h1 : (|(t.1 : ℝ)| / 2 * |(t.2 : ℝ)| ^ k) ^ 2 ≤ (a.weight k : ℝ) ^ 2 := by
    rw [← sq_abs (a.weight k : ℝ)]
    exact pow_le_pow_left₀ (by positivity) hlow 2
  have h2 : (a.weight k : ℝ) ^ 2 / (B * (top.2 : ℝ) ^ k) ≤ (a.weight k : ℝ) ^ 2 / (b.weight k : ℝ) :=
    div_le_div_of_nonneg_left (sq_nonneg _) hbpos (hbup k hkK)
  have h3 := div_le_div_of_nonneg_right h1 hDpos.le
  have h4 : (t.1 : ℝ) ^ 2 / (4 * B) ≤
      (|(t.1 : ℝ)| / 2 * |(t.2 : ℝ)| ^ k) ^ 2 / (B * (top.2 : ℝ) ^ k) := by
    have e : (|(t.1 : ℝ)| / 2 * |(t.2 : ℝ)| ^ k) ^ 2 / (B * (top.2 : ℝ) ^ k) =
        (t.1 : ℝ) ^ 2 / (4 * B) * (|(t.2 : ℝ)| ^ 2 / top.2) ^ k := by
      exact ratio_form _ _ _ _ _ hρ hB
    rw [e]
    have : 1 ≤ (|(t.2 : ℝ)| ^ 2 / top.2) ^ k := one_le_pow₀ ((one_le_div hρ).2 hρ_le)
    have : 0 ≤ (t.1 : ℝ) ^ 2 / (4 * B) := by positivity
    nlinarith
  exact h4.trans (h3.trans h2)

/-- A tail bounded below by `δ` makes the partial sums of nonnegative terms grow by `δ` a lag. -/
theorem sum_ge_of_tail {f : ℕ → ℝ} (hf : ∀ k, 0 ≤ f k) {δ : ℝ} {N : ℕ} (hN : ∀ k ≥ N, δ ≤ f k) (n : ℕ) :
    n * δ ≤ ∑ k ∈ range (N + n), f k :=
  calc (n : ℝ) * δ = ∑ k ∈ Ico N (N + n), δ := by simp [mul_comm]
    _ ≤ ∑ k ∈ Ico N (N + n), f k := sum_le_sum fun k hk => hN k (mem_Ico.1 hk).1
    _ ≤ _ := sum_le_sum_of_subset_of_nonneg (fun k hk => mem_range.2 (mem_Ico.1 hk).2) fun k _ _ => hf k

theorem grow (a b : ℕ → ℝ) (hb : ∀ k, 0 ≤ b k) (hab : ∀ k, a k ≠ 0 → 0 < b k) (δ : ℝ) (hδ : 0 < δ) (N : ℕ)
    (hN : ∀ k ≥ N, δ ≤ a k ^ 2 / b k) (M : ℝ) :
    ∃ (t : ℕ) (x : ℕ → ℝ), M * ∑ k ∈ range t, b k * x k ^ 2 < (∑ k ∈ range t, a k * x k) ^ 2 := by
  obtain ⟨n, hn⟩ := exists_nat_gt ((|M| + 1) / δ)
  refine ⟨N + n, fun k => a k / b k, ?_⟩
  have h1 : ∑ k ∈ range (N + n), a k * (a k / b k) = ∑ k ∈ range (N + n), a k ^ 2 / b k :=
    sum_congr rfl fun k _ => by ring
  have h2 : ∑ k ∈ range (N + n), b k * (a k / b k) ^ 2 = ∑ k ∈ range (N + n), a k ^ 2 / b k := by
    refine sum_congr rfl fun k _ => ?_
    by_cases ha : a k = 0
    · simp [ha]
    · have := (hab k ha).ne'
      field_simp
  rw [h1, h2]
  have hS := sum_ge_of_tail (fun k => div_nonneg (sq_nonneg (a k)) (hb k)) hN n
  have hnδ : |M| + 1 < n * δ := by rwa [div_lt_iff₀ hδ] at hn
  generalize ∑ k ∈ range (N + n), a k ^ 2 / b k = S at hS ⊢
  nlinarith [le_abs_self M, abs_nonneg M]

/-! ### The theorems -/

theorem stepBound_bounded {a b : RFilter} {c : Rat} (h : stepBound a b = .bounded c) :
    (∀ k, 0 ≤ (b.weight k : ℝ)) ∧ ∀ (t : ℕ) (x : ℕ → ℝ),
      (∑ k ∈ range t, (a.weight k : ℝ) * x k) ^ 2 ≤ (c : ℝ) * ∑ k ∈ range t, (b.weight k : ℝ) * x k ^ 2 := by
  obtain ⟨hb, hab, hc⟩ := verdict_bounded h
  simp only [RFilter.weight_normal] at hb hab hc
  have hb' : ∀ k, 0 ≤ (b.weight k : ℝ) := fun k => by exact_mod_cast hb k
  refine ⟨hb', fun t x => cs_bound (fun k => (a.weight k : ℝ)) (fun k => (b.weight k : ℝ)) c hb'
    (fun k ha => by exact_mod_cast hab k (by exact_mod_cast ha)) (fun t => ?_) t x⟩
  have := (Rat.cast_le (K := ℝ)).2 (hc t)
  push_cast at this
  exact this

theorem verdict_unsupported_nonneg {a b : RFilter} {k : Nat} (h : verdict a b = .unsupported k) (j : Nat) :
    0 ≤ b.weight j := by
  unfold verdict at h
  dsimp only at h
  by_cases hp : (!b.positive) = true
  · simp [hp] at h
  exact RFilter.weight_nonneg (by simpa using hp) j

theorem stepBound_unsupported {a b : RFilter} {k : Nat} (h : stepBound a b = .unsupported k) :
    (∀ j, 0 ≤ (b.weight j : ℝ)) ∧ a.weight k ≠ 0 ∧ b.weight k = 0 ∧ ∃ i, 0 < (b.weight i : ℝ) := by
  have := verdict_unsupported h
  have hn := verdict_unsupported_nonneg h
  simp only [RFilter.weight_normal] at this hn
  obtain ⟨i, hi⟩ := this.2.2
  have h0 : (0 : ℝ) < b.weight i := by exact_mod_cast lt_of_le_of_ne (hn i) (by simpa [RFilter.weight_normal] using hi.symm)
  exact ⟨fun j => by exact_mod_cast hn j, this.1, this.2.1, i, h0⟩

theorem stepBound_growing {a b : RFilter} {r ρ : Rat} (h : stepBound a b = .growing r ρ) :
    (∀ k, 0 ≤ (b.weight k : ℝ)) ∧ ∀ M : ℝ, ∃ (t : ℕ) (x : ℕ → ℝ),
      M * ∑ k ∈ range t, (b.weight k : ℝ) * x k ^ 2 < (∑ k ∈ range t, (a.weight k : ℝ) * x k) ^ 2 := by
  obtain ⟨hb, hab, δ, N, hδ, hN⟩ := verdict_growing h (RFilter.normal_coeff a)
  simp only [RFilter.weight_normal] at hb hab hN
  have hb' : ∀ k, 0 ≤ (b.weight k : ℝ) := fun k => by exact_mod_cast hb k
  exact ⟨hb', grow (fun k => (a.weight k : ℝ)) (fun k => (b.weight k : ℝ)) hb'
    (fun k ha => by exact_mod_cast hab k (by exact_mod_cast ha)) δ hδ N hN⟩

/-! ### The refusals: the verdict, then claim `step_bound` (e) -/

theorem stepBound_growing_diverges {a b : RFilter} {r ρ : Rat} (h : stepBound a b = .growing r ρ) :
    (∀ k, 0 ≤ (b.weight k : ℝ)) ∧ ∀ B : ℝ, ∃ t, B < ∑ k ∈ range t, (a.weight k : ℝ) ^ 2 / (b.weight k : ℝ) := by
  obtain ⟨hb, -, δ, N, hδ, hN⟩ := verdict_growing h (RFilter.normal_coeff a)
  simp only [RFilter.weight_normal] at hb hN
  have hb' : ∀ k, 0 ≤ (b.weight k : ℝ) := fun k => by exact_mod_cast hb k
  refine ⟨hb', fun B => ?_⟩
  obtain ⟨n, hn⟩ := exists_nat_gt (|B| / δ)
  refine ⟨N + n, lt_of_le_of_lt (le_abs_self B) (lt_of_lt_of_le ?_
    (sum_ge_of_tail (fun k => div_nonneg (sq_nonneg _) (hb' k)) hN n))⟩
  rwa [div_lt_iff₀ hδ] at hn

/-- A growing verdict makes the step unbounded for per-weight premises at a cofinal set of steps (`step_unbounded`). -/
theorem stepBound_growing_unbounded {a b : RFilter} {r ρ : Rat} (h : stepBound a b = .growing r ρ)
    {a' b' : ℕ → ℕ → ℝ} {φ : ℕ → ℝ → ℝ} {T : Set ℕ} {m mb M Φ : ℝ} (hm : 0 < m) (hmb : 0 < mb) (hM : 0 < M)
    (hT : ∀ n, ∃ t ∈ T, n ≤ t)
    (ha : ∀ t ∈ T, ∀ k < t, m * (a.weight k : ℝ) ^ 2 ≤ a' t k * (a.weight k : ℝ))
    (hb' : ∀ t ∈ T, ∀ k < t, mb * (b.weight k : ℝ) ≤ b' t k ∧ b' t k ≤ M * (b.weight k : ℝ))
    (hφ : ∀ t ∈ T, ∀ v, mb / M ≤ v → v ≤ 1 → 0 < φ t v ∧ φ t v ≤ Φ) (B : ℝ) :
    ∃ t ∈ T, ∃ x : ℕ → ℝ, mb / M ≤ ∑ k ∈ range t, b' t k * x k ^ 2 ∧ ∑ k ∈ range t, b' t k * x k ^ 2 ≤ 1 ∧
      B < |∑ k ∈ range t, a' t k * x k| / φ t (∑ k ∈ range t, b' t k * x k ^ 2) := by
  obtain ⟨hb, hS⟩ := stepBound_growing_diverges h
  exact Rules.Actions.step_unbounded_diverging hm hmb hM hb hT ha hb' hφ hS B

/-- An unsupported verdict, whose denominator weighs some lag, makes it unbounded (`step_unbounded_support`). -/
theorem stepBound_unsupported_unbounded {a b : RFilter} {k : Nat} (h : stepBound a b = .unsupported k)
    {a' b' : ℕ → ℕ → ℝ} {φ : ℕ → ℝ → ℝ} {T : Set ℕ} {m mb M Φ : ℝ} (hm : 0 < m) (hmb : 0 < mb) (hM : 0 < M)
    (hT : ∀ n, ∃ t ∈ T, n ≤ t)
    (ha : ∀ t ∈ T, ∀ k < t, m * (a.weight k : ℝ) ^ 2 ≤ a' t k * (a.weight k : ℝ))
    (hb' : ∀ t ∈ T, ∀ k < t, mb * (b.weight k : ℝ) ≤ b' t k ∧ b' t k ≤ M * (b.weight k : ℝ))
    (hφ : ∀ t ∈ T, ∀ v, mb / M ≤ v → v ≤ 1 → 0 < φ t v ∧ φ t v ≤ Φ) (B : ℝ) :
    ∃ t ∈ T, ∃ x : ℕ → ℝ, mb / M ≤ ∑ k ∈ range t, b' t k * x k ^ 2 ∧ ∑ k ∈ range t, b' t k * x k ^ 2 ≤ 1 ∧
      B < |∑ k ∈ range t, a' t k * x k| / φ t (∑ k ∈ range t, b' t k * x k ^ 2) := by
  obtain ⟨-, hak, hbk, i, hbi⟩ := stepBound_unsupported h
  exact Rules.Actions.step_unbounded_support hm hmb hM hbi hT ha hb' hφ (by exact_mod_cast hak) (by exact_mod_cast hbk) B

/-! ### Adam's instance -/

/-- The EMA `Filter.ema β` at a rational `β`: heads `[1 - β]`, tails `[(1 - β, β)]`. -/
def emaR (β : Rat) : RFilter := ⟨[1 - β], [(1 - β, β)]⟩

theorem emaR_weight (β : Rat) (k : ℕ) : ((emaR β).weight k : ℝ) = (1 - (β : ℝ)) * (β : ℝ) ^ k := by
  rcases k with _ | k
  · simp [emaR, RFilter.weight]
  · simp [emaR, RFilter.weight, tailSum]

/-- Bias-corrected Adam at constant betas, on `Rules.Actions.adamDir` (the object part (h) proves equal to
    `Ops.adamUpdate`): a growing or unsupported core verdict for its pair `(ema β₁, ema β₂)` makes the step unbounded
    over counts and gradient histories, at every `ε ≥ 0` (`step_unbounded` with `m = m_b = 1`, `M = 1/(1 - β₂)`,
    `φ = √· + ε`). -/
theorem stepBound_adam_unbounded {β₁ β₂ : Rat} (h1 : 0 ≤ β₁) (h1' : β₁ < 1) (h2 : 0 < β₂) (h2' : β₂ < 1) {ε : ℝ}
    (hε : 0 ≤ ε)
    (h : (∃ r ρ, stepBound (emaR β₁) (emaR β₂) = .growing r ρ) ∨ ∃ k, stepBound (emaR β₁) (emaR β₂) = .unsupported k)
    (B : ℝ) : ∃ (t : ℕ) (g : ℕ → ℝ), B < |Rules.Actions.adamDir β₁ β₂ ε g t| := by
  have hb1 : (0 : ℝ) ≤ β₁ := by exact_mod_cast h1
  have hb1' : (β₁ : ℝ) < 1 := by exact_mod_cast h1'
  have hb2 : (0 : ℝ) < β₂ := by exact_mod_cast h2
  have hb2' : (β₂ : ℝ) < 1 := by exact_mod_cast h2'
  have hw1 : ∀ k, 0 ≤ ((emaR β₁).weight k : ℝ) := fun k => by
    rw [emaR_weight]
    exact mul_nonneg (by linarith) (pow_nonneg hb1 k)
  have hw2 : ∀ k, 0 < ((emaR β₂).weight k : ℝ) := fun k => by
    rw [emaR_weight]
    exact mul_pos (by linarith) (pow_pos hb2 k)
  -- the weights of adamDir at count t, by age (lag k is position t - 1 - k)
  set a' : ℕ → ℕ → ℝ := fun t k => ((emaR β₁).weight k : ℝ) / (1 - (β₁ : ℝ) ^ t)
  set b' : ℕ → ℕ → ℝ := fun t k => ((emaR β₂).weight k : ℝ) / (1 - (β₂ : ℝ) ^ t)
  have hden : ∀ (c : ℝ), 0 ≤ c → c < 1 → ∀ t, 1 ≤ t → 0 < 1 - c ^ t ∧ 1 - c ^ t ≤ 1 := fun c hc hc1 t ht =>
    ⟨sub_pos.2 (pow_lt_one₀ hc hc1 (by omega)), by linarith [pow_nonneg hc t]⟩
  have hbM : ∀ t, 1 ≤ t → ∀ k, 1 * ((emaR β₂).weight k : ℝ) ≤ b' t k ∧
      b' t k ≤ (1 - (β₂ : ℝ))⁻¹ * ((emaR β₂).weight k : ℝ) := by
    intro t ht k
    obtain ⟨hp, hle⟩ := hden _ hb2.le hb2' t ht
    have hw := hw2 k
    have hlow : 1 - (β₂ : ℝ) ≤ 1 - (β₂ : ℝ) ^ t := by
      have := pow_le_of_le_one hb2.le hb2'.le (show t ≠ 0 by omega)
      linarith
    refine ⟨(le_div_iff₀ hp).2 (by nlinarith), ?_⟩
    show _ / _ ≤ _
    rw [div_le_iff₀ hp, inv_mul_eq_div, div_mul_eq_mul_div, le_div_iff₀ (by linarith)]
    nlinarith
  have haM : ∀ t, 1 ≤ t → ∀ k, 1 * ((emaR β₁).weight k : ℝ) ^ 2 ≤ a' t k * ((emaR β₁).weight k : ℝ) := by
    intro t ht k
    obtain ⟨hp, hle⟩ := hden _ hb1 hb1' t ht
    have e : a' t k * ((emaR β₁).weight k : ℝ) = ((emaR β₁).weight k : ℝ) ^ 2 / (1 - (β₁ : ℝ) ^ t) := by
      show _ / _ * _ = _
      ring
    rw [e, one_mul, le_div_iff₀ hp]
    nlinarith [mul_nonneg (sq_nonneg ((emaR β₁).weight k : ℝ)) (sub_nonneg.2 hle)]
  have hM : 0 < (1 - (β₂ : ℝ))⁻¹ := inv_pos.2 (by linarith)
  have hT : ∀ n : ℕ, ∃ t ∈ {t : ℕ | 1 ≤ t}, n ≤ t := fun n => ⟨n + 1, by simp, by omega⟩
  have hφ : ∀ t ∈ {t : ℕ | 1 ≤ t}, ∀ v : ℝ, 1 / (1 - (β₂ : ℝ))⁻¹ ≤ v → v ≤ 1 →
      0 < (fun (_ : ℕ) (v : ℝ) => Real.sqrt v + ε) t v ∧ (fun (_ : ℕ) (v : ℝ) => Real.sqrt v + ε) t v ≤ 1 + ε := by
    intro t _ v hv hv1
    have hv0 : 0 < v := lt_of_lt_of_le (one_div_pos.2 hM) hv
    have := Real.sqrt_pos.2 hv0
    have := Real.sqrt_le_one.2 hv1
    constructor <;> dsimp only <;> linarith
  have hfin : (∃ t ∈ {t : ℕ | 1 ≤ t}, ∃ x : ℕ → ℝ, 1 / (1 - (β₂ : ℝ))⁻¹ ≤ ∑ k ∈ range t, b' t k * x k ^ 2 ∧
      B < |∑ k ∈ range t, a' t k * x k| / (Real.sqrt (∑ k ∈ range t, b' t k * x k ^ 2) + ε)) →
      ∃ (t : ℕ) (g : ℕ → ℝ), B < |Rules.Actions.adamDir β₁ β₂ ε g t| := by
    rintro ⟨t, -, x, hlo, hlt⟩
    refine ⟨t, fun p => x (t - 1 - p), ?_⟩
    have hD : 0 < Real.sqrt (∑ k ∈ range t, b' t k * x k ^ 2) + ε :=
      add_pos_of_pos_of_nonneg (Real.sqrt_pos.2 (lt_of_lt_of_le (one_div_pos.2 hM) hlo)) hε
    have e1 : ∑ p ∈ range t, Rules.Actions.adamW β₁ t p * x (t - 1 - p) = ∑ k ∈ range t, a' t k * x k := by
      rw [← sum_range_reflect (fun k => a' t k * x k) t]
      refine sum_congr rfl fun p hp => ?_
      simp [a', Rules.Actions.adamW, emaR_weight]
    have e2 : ∑ p ∈ range t, Rules.Actions.adamW β₂ t p * x (t - 1 - p) ^ 2 = ∑ k ∈ range t, b' t k * x k ^ 2 := by
      rw [← sum_range_reflect (fun k => b' t k * x k ^ 2) t]
      refine sum_congr rfl fun p hp => ?_
      simp [b', Rules.Actions.adamW, emaR_weight]
    rw [Rules.Actions.adamDir_eq_sum, e1, e2, abs_div, abs_of_pos hD]
    exact hlt
  rcases h with ⟨r, ρ, hg⟩ | ⟨k, hu⟩
  · obtain ⟨t, ht, x, hlo, -, hlt⟩ := stepBound_growing_unbounded hg (a' := a') (b' := b') one_pos one_pos hM hT
      (fun t ht k _ => haM t ht k) (fun t ht k _ => hbM t ht k) hφ B
    exact hfin ⟨t, ht, x, hlo, hlt⟩
  · obtain ⟨t, ht, x, hlo, -, hlt⟩ := stepBound_unsupported_unbounded hu (a' := a') (b' := b') one_pos one_pos hM
      hT (fun t ht k _ => haM t ht k) (fun t ht k _ => hbM t ht k) hφ B
    exact hfin ⟨t, ht, x, hlo, hlt⟩

end TensorEngine.Core.Time
