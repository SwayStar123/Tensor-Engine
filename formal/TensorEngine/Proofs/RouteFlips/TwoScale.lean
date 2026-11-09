import TensorEngine.OpsReal.Route
import TensorEngine.Proofs.RouteFlips.Gate

/-!
# Multi-scale order stability of the executed top-`k` router

Scores `s = Σ_j w_j c_j + ρ`: ordered scales `c_j` (coarsest first) with weights `w_j ≥ 0` and a remainder `ρ`. A set
`S` that wins the lexicographic order of `(c_0, c_1, …)` strictly (every member beats every non-member at some level
`j`, tied at all coarser levels and ahead by `γ_j` at `j`) is the strict top-`k` of `s` when each level's gap beats
everything finer: `2 Σ_{i>j} w_i B_i + 2 r < w_j γ_j` (`|c_i| ≤ B_i`, `|ρ| ≤ r`). The executed selection
`Ops.routeSel` of any strictly increasing map of `s` (`exp` for the normalised route, the identity for a router that
ranks its input) is then `S`. This is the lexicographic reading of the Tensor Programs limit's `topk_mask`.
-/

namespace TensorEngine.RouteFlips

open Finset

/-- The executed selection of a strictly increasing map of the scores is the strict top-`k` set of the scores. -/
theorem routeSel_comp_eq_of_strictTopK {N : ℕ} (k : ℕ) (A : Finset (Fin N)) (s : Fin N → ℝ) (φ : ℝ → ℝ)
    (hφ : StrictMono φ) (hA : StrictTopK k A s) : Ops.routeSel (fun e => φ (s e)) k none = A := by
  have hkN : k ≤ N := hA.1 ▸ (card_le_univ A).trans_eq (Fintype.card_fin N)
  have hcard : (Ops.routeSel (fun e => φ (s e)) k none).card = k := by
    rw [Ops.routeSel_card, Nat.min_eq_left hkN]
  have hge := Ops.routeSel_key_ge (fun e => φ (s e)) k none
  simp only [add_zero] at hge
  apply eq_of_subset_of_card_le _ (by rw [hcard, hA.1])
  intro i hi
  by_contra hiA
  obtain ⟨j, hjA, hjsel⟩ : ∃ j ∈ A, j ∉ Ops.routeSel (fun e => φ (s e)) k none := by
    by_contra hn
    push Not at hn
    exact hiA (eq_of_subset_of_card_le hn (by rw [hcard, hA.1]) ▸ hi)
  exact absurd (hφ.le_iff_le.1 (hge i hi j hjsel)) (not_le.2 (hA.2 j hjA i hiA))

/-- `S` is the strict top-`k` of `Σ_j w_j c_j + ρ` under nested margins. -/
theorem strictTopK_multiScale {N J : ℕ} (k : ℕ) (S : Finset (Fin N)) (c : Fin J → Fin N → ℝ) (w γ B : Fin J → ℝ)
    (ρ : Fin N → ℝ) (r : ℝ) (hS : S.card = k) (hw : ∀ j, 0 ≤ w j)
    (hlex : ∀ e ∈ S, ∀ f ∉ S, ∃ j, (∀ i < j, c i e = c i f) ∧ γ j ≤ c j e - c j f)
    (hc : ∀ j : Fin J, 0 < (j : ℕ) → ∀ e, |c j e| ≤ B j) (hρ : ∀ e, |ρ e| ≤ r)
    (hm : ∀ j, 2 * ∑ i ∈ Ioi j, w i * B i + 2 * r < w j * γ j) :
    StrictTopK k S (fun e => ∑ j, w j * c j e + ρ e) := by
  refine ⟨hS, fun e he f hf => ?_⟩
  obtain ⟨j, htie, hgap⟩ := hlex e he f hf
  have hterm : ∀ i, (if i = j then w j * γ j else 0) + (if j < i then -(2 * (w i * B i)) else 0) ≤
      w i * c i e - w i * c i f := by
    intro i
    rcases lt_trichotomy i j with h | h | h
    · simp [h.ne, not_lt.2 h.le, htie i h]
    · subst h
      simp only [if_true, lt_irrefl, if_false, add_zero]
      nlinarith [hw i]
    · have hi0 : 0 < (i : ℕ) := lt_of_le_of_lt (Nat.zero_le _) h
      have h1 := abs_le.1 (hc i hi0 e)
      have h2 := abs_le.1 (hc i hi0 f)
      simp only [h.ne', if_false, h, if_true, zero_add]
      nlinarith [hw i]
  have hsum := Finset.sum_le_sum (fun i (_ : i ∈ (univ : Finset (Fin J))) => hterm i)
  rw [Finset.sum_add_distrib, Finset.sum_ite_eq' univ j, Finset.sum_sub_distrib] at hsum
  simp only [mem_univ, if_true] at hsum
  have htail : ∑ i, (if j < i then -(2 * (w i * B i)) else 0) = -(2 * ∑ i ∈ Ioi j, w i * B i) := by
    rw [← Finset.sum_filter, Finset.mul_sum, ← Finset.sum_neg_distrib]
    congr 1
    ext i
    simp
  rw [htail] at hsum
  have hρe := abs_le.1 (hρ e)
  have hρf := abs_le.1 (hρ f)
  have := hm j
  show ∑ j, w j * c j f + ρ f < ∑ j, w j * c j e + ρ e
  linarith

/-- The executed selection of a strictly increasing map of multi-scale scores is the lexicographic winner. -/
theorem routeSel_multiScale {N J : ℕ} (k : ℕ) (S : Finset (Fin N)) (c : Fin J → Fin N → ℝ) (w γ B : Fin J → ℝ)
    (ρ : Fin N → ℝ) (r : ℝ) (φ : ℝ → ℝ) (hφ : StrictMono φ) (hS : S.card = k) (hw : ∀ j, 0 ≤ w j)
    (hlex : ∀ e ∈ S, ∀ f ∉ S, ∃ j, (∀ i < j, c i e = c i f) ∧ γ j ≤ c j e - c j f)
    (hc : ∀ j : Fin J, 0 < (j : ℕ) → ∀ e, |c j e| ≤ B j) (hρ : ∀ e, |ρ e| ≤ r)
    (hm : ∀ j, 2 * ∑ i ∈ Ioi j, w i * B i + 2 * r < w j * γ j) :
    Ops.routeSel (fun e => φ (∑ j, w j * c j e + ρ e)) k none = S :=
  routeSel_comp_eq_of_strictTopK k S _ φ hφ (strictTopK_multiScale k S c w γ B ρ r hS hw hlex hc hρ hm)

/-- Two scales `s = a + δ (b + R)`: coarse `a`, fine `b`, remainder `R` (`δ > 0`; at `δ = 0` coarse ties stay ties). -/
theorem routeSel_twoScale {N : ℕ} (k : ℕ) (S : Finset (Fin N)) (a b R : Fin N → ℝ)
    (δ γ0 γ1 B u : ℝ) (φ : ℝ → ℝ) (hφ : StrictMono φ) (hδ : 0 < δ) (hS : S.card = k)
    (hlex : ∀ e ∈ S, ∀ f ∉ S, γ0 ≤ a e - a f ∨ (a e = a f ∧ γ1 ≤ b e - b f))
    (hb : ∀ e, |b e| ≤ B) (hR : ∀ e, |R e| ≤ u) (h0 : 2 * δ * (B + u) < γ0) (h1 : 2 * u < γ1) :
    StrictTopK k S (fun e => a e + δ * (b e + R e)) ∧
      Ops.routeSel (fun e => φ (a e + δ * (b e + R e))) k none = S := by
  have hIoi : (Ioi (0 : Fin 2)) = {1} := by
    ext i
    fin_cases i <;> simp
  have hIoi1 : (Ioi (1 : Fin 2)) = ∅ := by
    ext i
    fin_cases i <;> simp
  have hfun : (fun e => ∑ j : Fin 2, ![1, δ] j * ![a, b] j e + δ * R e) = fun e => a e + δ * (b e + R e) := by
    funext e
    simp [Fin.sum_univ_two]
    ring
  have key := strictTopK_multiScale k S ![a, b] ![1, δ] ![γ0, γ1] ![0, B] (fun e => δ * R e) (δ * u) hS
    (by intro j; fin_cases j <;> simp [hδ.le]) (by
      intro e he f hf
      rcases hlex e he f hf with h | ⟨h, h'⟩
      · exact ⟨0, by simp, by simpa using h⟩
      · exact ⟨1, by
          intro i hi
          fin_cases i
          · simpa using h
          · exact absurd hi (by decide), by simpa using h'⟩)
    (by
      intro j hj e
      fin_cases j
      · simp at hj
      · simpa using hb e)
    (fun e => by rw [abs_mul, abs_of_pos hδ]; exact mul_le_mul_of_nonneg_left (hR e) hδ.le)
    (by
      intro j
      fin_cases j
      · simp [hIoi]
        nlinarith
      · simp [hIoi1]
        nlinarith)
  rw [hfun] at key
  refine ⟨key, ?_⟩
  have := routeSel_comp_eq_of_strictTopK k S _ φ hφ key
  simpa [hfun] using this

/-- Nonvacuity (`N = 3`, `k = 1`, `u > 0`, `R ≠ 0`): expert 0 beats expert 2 on the coarse scale and ties expert 1
coarsely but beats it on the fine field, so both branches are used. The router ranks its input (`φ = id`). -/
theorem twoScale_witness :
    Ops.routeSel (fun e => (fun x : ℝ => x) ((![0, 0, -5] : Fin 3 → ℝ) e +
      (1 / 2 : ℝ) * ((![1, 0, 0] : Fin 3 → ℝ) e + (![1 / 10, -1 / 10, 0] : Fin 3 → ℝ) e))) 1 none = {0} := by
  refine (routeSel_twoScale 1 {0} _ _ _ (1 / 2) 5 1 1 (1 / 10) (fun x => x) strictMono_id (by norm_num) (by simp)
    ?_ ?_ ?_ (by norm_num) (by norm_num)).2
  · intro e he f hf
    have he' : e = 0 := by simpa using he
    subst he'
    fin_cases f
    · exact absurd (by simp) hf
    · right
      norm_num
    · left
      norm_num
  · intro e
    fin_cases e <;> norm_num
  · intro e
    fin_cases e <;> norm_num

end TensorEngine.RouteFlips
