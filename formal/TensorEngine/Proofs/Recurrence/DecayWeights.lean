/- The decay weights of the executed scan `Ops.deltaRuleScan` with erase = false. A write at position s reaches the
   read at t carried by w_s = ∏_{s<j≤t} decay_j (`deltaRuleScan_read`). With 0 < α_j ≤ ρ < 1 the weights' effective
   count H₁²/H₂ is at most (1+ρ)/(1-ρ) and at most the number of positions, with a lower bound from a floor on the
   decay; a constant decay has the exact closed form; the lag-weighted sums of the weights are at most ρ/(1-ρ)². -/
import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Algebra.Order.Chebyshev
import Mathlib.Algebra.Field.GeomSum
import Mathlib.Analysis.Convex.SpecificFunctions.Basic
import Mathlib.Analysis.SpecialFunctions.Exp
import TensorEngine.OpsReal.Recurrence

open Finset

namespace TensorEngine

namespace DecayWeights

/-! ### The executed scan's weights -/

lemma prod_Ioc_val {T : ℕ} (f : ℕ → ℝ) (s t : Fin T) :
    ∏ p ∈ Finset.Ioc s t, f p.val = ∏ n ∈ Finset.Ioc s.val t.val, f n := by
  rw [← Fin.map_valEmbedding_Ioc, Finset.prod_map]
  rfl

/-- The state after the first n writes of the scan is the sum of the writes, each carried by the decays after it. -/
lemma scan_state {T dk dv : ℕ} (k : Fin T → Fin dk → ℝ) (v : Fin T → Fin dv → ℝ)
    (decay : Fin T → Fin dk → ℝ) (β : Fin T → ℝ) (d : ℕ → Fin dk → ℝ)
    (hd : ∀ p : Fin T, d p.val = decay p) :
    ∀ n, n ≤ T → ∀ i j,
      ((List.finRange T).take n).foldl
          (fun state p => Ops.deltaRuleStep false (k p) (v p) (decay p) (β p) state)
          (fun _ _ => (0 : ℝ)) i j
        = ∑ s : Fin T, if s.val < n then
            (∏ p ∈ Finset.Ico (s.val + 1) n, d p i) * (β s * k s i * v s j) else 0 := by
  intro n
  induction n with
  | zero => intro _ i j; simp
  | succ n ih =>
    intro hn i j
    have hnT : n < T := hn
    set p : Fin T := ⟨n, hnT⟩ with hp
    have hget : (List.finRange T)[n]? = some p := by simp [hp, hnT]
    have hstep : ∀ state : Fin dk → Fin dv → ℝ,
        Ops.deltaRuleStep false (k p) (v p) (decay p) (β p) state i j
          = decay p i * state i j + β p * k p i * v p j := by
      intro state
      simp [Ops.deltaRuleStep_apply]
    rw [List.take_add_one, hget, Option.toList_some, List.foldl_append, List.foldl_cons, List.foldl_nil, hstep,
      ih hnT.le]
    have hdn : d n i = decay p i := by
      rw [← hd p]
    have key : ∀ s : Fin T,
        (if s.val < n + 1 then (∏ q ∈ Finset.Ico (s.val + 1) (n + 1), d q i) * (β s * k s i * v s j) else 0)
          = decay p i * (if s.val < n then
              (∏ q ∈ Finset.Ico (s.val + 1) n, d q i) * (β s * k s i * v s j) else 0)
            + (if s = p then β s * k s i * v s j else 0) := by
      intro s
      rcases lt_trichotomy s.val n with h | h | h
      · have hne : s ≠ p := fun e => by simp [e, hp] at h
        have h1 : s.val < n + 1 := by omega
        simp only [h1, h, hne, ↓reduceIte, Finset.prod_Ico_succ_top (show s.val + 1 ≤ n by omega), hdn]
        ring
      · have hs : s = p := Fin.ext h
        subst hs
        simp [h]
      · have hne : s ≠ p := fun e => by simp [e, hp] at h
        have h1 : ¬ s.val < n + 1 := by omega
        have h2 : ¬ s.val < n := by omega
        simp only [h1, h2, hne, ↓reduceIte]
        ring
    rw [Finset.sum_congr rfl fun s _ => key s, Finset.sum_add_distrib, ← Finset.mul_sum]
    simp

/-- The scan's read is the sum over the writes up to t of the carried score times the value. -/
theorem deltaRuleScan_read {T dk dv : ℕ} (q k : Fin T → Fin dk → ℝ) (v : Fin T → Fin dv → ℝ)
    (decay : Fin T → Fin dk → ℝ) (β : Fin T → ℝ) (t : Fin T) (j : Fin dv) :
    Ops.deltaRuleScan false q k v decay β t j
      = ∑ s ∈ Finset.Iic t, β s * v s j * ∑ i, q t i * ((∏ p ∈ Finset.Ioc s t, decay p i) * k s i) := by
  classical
  let d : ℕ → Fin dk → ℝ := fun p i => if h : p < T then decay ⟨p, h⟩ i else 0
  have hd : ∀ p : Fin T, d p.val = decay p := fun p => by
    funext i
    simp [d, p.isLt]
  have hf : (Finset.univ.filter fun s : Fin T => s.val < t.val + 1) = Finset.Iic t := by
    ext s
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_Iic, Fin.le_iff_val_le_val]
    omega
  have hw : ∀ (s : Fin T) (i : Fin dk),
      ∏ p ∈ Finset.Ico (s.val + 1) (t.val + 1), d p i = ∏ p ∈ Finset.Ioc s t, decay p i := by
    intro s i
    have hI : Finset.Ico (s.val + 1) (t.val + 1) = Finset.Ioc s.val t.val := by
      ext x
      simp only [Finset.mem_Ico, Finset.mem_Ioc]
      omega
    rw [hI, ← prod_Ioc_val (fun n => d n i)]
    exact Finset.prod_congr rfl fun p _ => by rw [hd p]
  simp only [Ops.deltaRuleScan, Ops.sumFin_eq_sum]
  simp_rw [scan_state k v decay β d hd (t.val + 1) (by omega)]
  simp_rw [Finset.mul_sum, mul_ite, mul_zero]
  simp_rw [← Finset.sum_filter, hf]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun s _ => ?_
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [hw]
  ring

/-- With a decay shared by the key channels, the read's weights are the scalars w_s = ∏_{s<j≤t} a_j. -/
theorem deltaRuleScan_read_scalar {T dk dv : ℕ} (q k : Fin T → Fin dk → ℝ) (v : Fin T → Fin dv → ℝ)
    (a : ℕ → ℝ) (β : Fin T → ℝ) (t : Fin T) (j : Fin dv) :
    Ops.deltaRuleScan false q k v (fun p _ => a p.val) β t j
      = ∑ s ∈ Finset.Iic t, (∏ n ∈ Finset.Ioc s.val t.val, a n) *
          (β s * v s j * ∑ i, q t i * k s i) := by
  rw [deltaRuleScan_read]
  refine Finset.sum_congr rfl fun s _ => ?_
  have hp : ∏ p ∈ Finset.Ioc s t, a p.val = ∏ n ∈ Finset.Ioc s.val t.val, a n := prod_Ioc_val a s t
  simp only [hp, Finset.mul_sum]
  exact Finset.sum_congr rfl fun i _ => by ring

/-! ### The weights' moments -/

section moments

variable {a : ℕ → ℝ} {t : ℕ}

lemma prod_Ioc_succ {s : ℕ} (hs : s < t) :
    ∏ j ∈ Finset.Ioc s t, a j = a (s + 1) * ∏ j ∈ Finset.Ioc (s + 1) t, a j := by
  rw [← Finset.prod_Ioc_consecutive a (Nat.le_succ s) (Nat.succ_le_of_lt hs), Nat.Ioc_succ_singleton,
    Finset.prod_singleton]

lemma weight_nonneg (h : ∀ j, 0 < j → j ≤ t → 0 ≤ a j) (s : ℕ) : 0 ≤ ∏ j ∈ Finset.Ioc s t, a j :=
  Finset.prod_nonneg fun j hj => by
    have := Finset.mem_Ioc.1 hj
    exact h j (by omega) this.2

lemma weight_le_pow {ρ : ℝ} (h : ∀ j, 0 < j → j ≤ t → 0 ≤ a j ∧ a j ≤ ρ) (s : ℕ) :
    ∏ j ∈ Finset.Ioc s t, a j ≤ ρ ^ (t - s) := by
  calc ∏ j ∈ Finset.Ioc s t, a j ≤ ∏ j ∈ Finset.Ioc s t, ρ :=
        Finset.prod_le_prod₀
          (fun j hj => (h j (by have := Finset.mem_Ioc.1 hj; omega) (Finset.mem_Ioc.1 hj).2).1)
          (fun j hj => (h j (by have := Finset.mem_Ioc.1 hj; omega) (Finset.mem_Ioc.1 hj).2).2)
    _ = ρ ^ (t - s) := by simp

lemma pow_le_weight {ρ₀ : ℝ} (h0 : 0 ≤ ρ₀) (h : ∀ j, 0 < j → j ≤ t → ρ₀ ≤ a j) (s : ℕ) :
    ρ₀ ^ (t - s) ≤ ∏ j ∈ Finset.Ioc s t, a j := by
  calc ρ₀ ^ (t - s) = ∏ j ∈ Finset.Ioc s t, ρ₀ := by simp
    _ ≤ ∏ j ∈ Finset.Ioc s t, a j :=
        Finset.prod_le_prod₀ (fun _ _ => h0)
          (fun j hj => h j (by have := Finset.mem_Ioc.1 hj; omega) (Finset.mem_Ioc.1 hj).2)

lemma weight_le_one (h : ∀ j, 0 < j → j ≤ t → 0 ≤ a j ∧ a j ≤ 1) (s : ℕ) :
    ∏ j ∈ Finset.Ioc s t, a j ≤ 1 :=
  Finset.prod_le_one₀
    (fun j hj => (h j (by have := Finset.mem_Ioc.1 hj; omega) (Finset.mem_Ioc.1 hj).2).1)
    (fun j hj => (h j (by have := Finset.mem_Ioc.1 hj; omega) (Finset.mem_Ioc.1 hj).2).2)

/-- Weights that each shrink by ρ from one position to the next have (Σ w)² ≤ (1+ρ)/(1-ρ) Σ w². -/
lemma sq_sum_le (w : ℕ → ℝ) (ρ : ℝ) (n : ℕ) (hρ0 : 0 ≤ ρ)
    (hw0 : ∀ s < n, 0 ≤ w s) (hw : ∀ s, s + 1 < n → w s ≤ ρ * w (s + 1)) :
    (1 - ρ) * (∑ s ∈ range n, w s) ^ 2 ≤ (1 + ρ) * ∑ s ∈ range n, w s ^ 2 := by
  have hA : ∀ m, m < n → (1 - ρ) * ∑ s ∈ range m, w s ≤ ρ * w m := by
    intro m
    induction m with
    | zero => intro h; simpa using mul_nonneg hρ0 (hw0 0 h)
    | succ m ih =>
      intro h
      have h1 := ih (by omega)
      have h2 := hw m h
      rw [sum_range_succ]
      nlinarith
  have hB : ∀ m, m ≤ n → (1 - ρ) * (∑ s ∈ range m, w s) ^ 2 ≤ (1 + ρ) * ∑ s ∈ range m, w s ^ 2 := by
    intro m
    induction m with
    | zero => intro _; simp
    | succ m ih =>
      intro h
      have h1 := ih (by omega)
      have h2 := hA m (by omega)
      have h3 := hw0 m (by omega)
      rw [sum_range_succ, sum_range_succ]
      nlinarith [mul_le_mul_of_nonneg_left h2 h3]
  exact hB n le_rfl

lemma min_le_two_mul_min (n : ℝ) {ρ : ℝ} (hρ1 : ρ < 1) (hn : 0 ≤ n) :
    min n ((1 + ρ) / (1 - ρ)) ≤ 2 * min n (1 / (1 - ρ)) := by
  have h1 : 0 < 1 - ρ := by linarith
  have hr : (1 + ρ) / (1 - ρ) ≤ 2 * (1 / (1 - ρ)) := by
    rw [← mul_div_assoc, div_le_div_iff_of_pos_right h1]
    linarith
  rcases le_total n (1 / (1 - ρ)) with h | h
  · rw [min_eq_left h]
    exact (min_le_left _ _).trans (by linarith)
  · rw [min_eq_right h]
    exact (min_le_right _ _).trans hr

/-- (35): the weights' effective count is at least one, at most the number of positions and, for a decay
    in (0, ρ], at most (1+ρ)/(1-ρ), hence at most twice min(positions, 1/(1-ρ)). -/
theorem effective_count_bounds {ρ : ℝ} (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1)
    (h : ∀ j, 0 < j → j ≤ t → 0 < a j ∧ a j ≤ ρ) :
    (∑ s ∈ range (t + 1), (∏ j ∈ Finset.Ioc s t, a j) ^ 2)
        ≤ (∑ s ∈ range (t + 1), ∏ j ∈ Finset.Ioc s t, a j) ^ 2 ∧
      (∑ s ∈ range (t + 1), ∏ j ∈ Finset.Ioc s t, a j) ^ 2
        ≤ ((t : ℝ) + 1) * ∑ s ∈ range (t + 1), (∏ j ∈ Finset.Ioc s t, a j) ^ 2 ∧
      (∑ s ∈ range (t + 1), ∏ j ∈ Finset.Ioc s t, a j) ^ 2
        ≤ (∑ s ∈ range (t + 1), (∏ j ∈ Finset.Ioc s t, a j) ^ 2) * ((1 + ρ) / (1 - ρ)) ∧
      (∑ s ∈ range (t + 1), ∏ j ∈ Finset.Ioc s t, a j) ^ 2
        ≤ 2 * min ((t : ℝ) + 1) (1 / (1 - ρ)) * ∑ s ∈ range (t + 1), (∏ j ∈ Finset.Ioc s t, a j) ^ 2 := by
  have hpos : 0 < 1 - ρ := by linarith
  have h0 : ∀ j, 0 < j → j ≤ t → 0 ≤ a j := fun j hj hjt => (h j hj hjt).1.le
  have hnn : ∀ s ∈ range (t + 1), 0 ≤ ∏ j ∈ Finset.Ioc s t, a j := fun s _ => weight_nonneg h0 s
  have hstep : ∀ s, s + 1 < t + 1 →
      ∏ j ∈ Finset.Ioc s t, a j ≤ ρ * ∏ j ∈ Finset.Ioc (s + 1) t, a j := by
    intro s hs
    rw [prod_Ioc_succ (by omega)]
    exact mul_le_mul_of_nonneg_right (h (s + 1) (by omega) (by omega)).2 (weight_nonneg h0 _)
  have hmain := sq_sum_le (fun s => ∏ j ∈ Finset.Ioc s t, a j) ρ (t + 1) hρ0
    (fun s hs => weight_nonneg h0 s) hstep
  have ha : (∑ s ∈ range (t + 1), ∏ j ∈ Finset.Ioc s t, a j) ^ 2
      ≤ (∑ s ∈ range (t + 1), (∏ j ∈ Finset.Ioc s t, a j) ^ 2) * ((1 + ρ) / (1 - ρ)) := by
    rw [mul_div_assoc', le_div_iff₀ hpos]
    linarith
  have hc : (∑ s ∈ range (t + 1), ∏ j ∈ Finset.Ioc s t, a j) ^ 2
      ≤ ((t : ℝ) + 1) * ∑ s ∈ range (t + 1), (∏ j ∈ Finset.Ioc s t, a j) ^ 2 := by
    simpa using sq_sum_le_card_mul_sum_sq (s := range (t + 1)) (f := fun s => ∏ j ∈ Finset.Ioc s t, a j)
  have hH2 : 0 ≤ ∑ s ∈ range (t + 1), (∏ j ∈ Finset.Ioc s t, a j) ^ 2 :=
    Finset.sum_nonneg fun s _ => sq_nonneg _
  refine ⟨Finset.sum_sq_le_sq_sum_of_nonneg hnn, hc, ha, ?_⟩
  have hmin : (∑ s ∈ range (t + 1), ∏ j ∈ Finset.Ioc s t, a j) ^ 2
      ≤ min ((t : ℝ) + 1) ((1 + ρ) / (1 - ρ)) *
        ∑ s ∈ range (t + 1), (∏ j ∈ Finset.Ioc s t, a j) ^ 2 := by
    rcases le_total ((t : ℝ) + 1) ((1 + ρ) / (1 - ρ)) with hl | hl
    · rw [min_eq_left hl]
      exact hc
    · rw [min_eq_right hl]
      linarith
  exact hmin.trans (mul_le_mul_of_nonneg_right
    (min_le_two_mul_min _ hρ1 (by positivity)) hH2)

end moments

/-! ### A constant decay -/

section constant

lemma sum_pow_reflect (x : ℝ) (t : ℕ) : ∑ s ∈ range (t + 1), x ^ (t - s) = ∑ l ∈ range (t + 1), x ^ l := by
  simpa using Finset.sum_range_reflect (fun l => x ^ l) (t + 1)

lemma one_sub_exp_ge {x : ℝ} (h0 : 0 ≤ x) (h1 : x ≤ 1) : (1 - Real.exp (-1)) * x ≤ 1 - Real.exp (-x) := by
  have := convexOn_exp.2 (Set.mem_univ 0) (Set.mem_univ (-1)) (sub_nonneg.2 h1) h0 (by ring)
  simp at this
  linarith

/-- (31), lower half: a geometric sum of ratio α reaches (1 - e⁻¹) min(positions, 1/(1-α)). -/
lemma geom_sum_lower {α : ℝ} (h0 : 0 < α) (h1 : α < 1) (t : ℕ) :
    (1 - Real.exp (-1)) * min ((t : ℝ) + 1) (1 / (1 - α)) ≤ ∑ l ∈ range (t + 1), α ^ l := by
  have hδ : 0 < 1 - α := by linarith
  have hsum : ∑ l ∈ range (t + 1), α ^ l = (1 - α ^ (t + 1)) / (1 - α) := by
    rw [geom_sum_eq h1.ne, ← neg_div_neg_eq]
    ring_nf
  have hpow : α ^ (t + 1) ≤ Real.exp (-((1 - α) * ((t : ℝ) + 1))) := by
    calc α ^ (t + 1) ≤ Real.exp (-(1 - α)) ^ (t + 1) :=
          pow_le_pow_left₀ h0.le (by have := Real.add_one_le_exp (-(1 - α)); linarith) _
      _ = Real.exp (-((1 - α) * ((t : ℝ) + 1))) := by
          rw [← Real.exp_nat_mul]
          push_cast
          ring_nf
  have hc : 0 ≤ 1 - Real.exp (-1) := by
    have := Real.exp_lt_one_iff.2 (show (-1 : ℝ) < 0 by norm_num)
    linarith
  rw [hsum, le_div_iff₀ hδ]
  rcases le_total ((1 - α) * ((t : ℝ) + 1)) 1 with hx | hx
  · have hM : min ((t : ℝ) + 1) (1 / (1 - α)) ≤ (t : ℝ) + 1 := min_le_left _ _
    have := one_sub_exp_ge (by positivity : 0 ≤ (1 - α) * ((t : ℝ) + 1)) hx
    nlinarith [mul_le_mul_of_nonneg_left hM (mul_nonneg hc hδ.le)]
  · have hM : min ((t : ℝ) + 1) (1 / (1 - α)) * (1 - α) ≤ 1 := by
      rw [← le_div_iff₀ hδ]
      exact min_le_right _ _
    have hexp : Real.exp (-((1 - α) * ((t : ℝ) + 1))) ≤ Real.exp (-1) :=
      Real.exp_le_exp.2 (by linarith)
    nlinarith [mul_le_mul_of_nonneg_left hM hc]

/-- (30)–(31): a constant decay α ∈ (0, 1), weights α^(t-s): H₁, H₂ and H₁²/H₂ in closed form, and
    (1 - e⁻¹) min(t+1, 1/(1-α)) ≤ H₁²/H₂ ≤ 2 min(t+1, 1/(1-α)). -/
theorem constant_decay {α : ℝ} (h0 : 0 < α) (h1 : α < 1) (t : ℕ) :
    (∑ s ∈ range (t + 1), α ^ (t - s)) = (1 - α ^ (t + 1)) / (1 - α) ∧
    (∑ s ∈ range (t + 1), (α ^ (t - s)) ^ 2) = (1 - (α ^ (t + 1)) ^ 2) / (1 - α ^ 2) ∧
    (∑ s ∈ range (t + 1), α ^ (t - s)) ^ 2 / (∑ s ∈ range (t + 1), (α ^ (t - s)) ^ 2)
      = (1 + α) / (1 - α) * ((1 - α ^ (t + 1)) / (1 + α ^ (t + 1))) ∧
    (1 - Real.exp (-1)) * min ((t : ℝ) + 1) (1 / (1 - α))
      ≤ (∑ s ∈ range (t + 1), α ^ (t - s)) ^ 2 / ∑ s ∈ range (t + 1), (α ^ (t - s)) ^ 2 ∧
    (∑ s ∈ range (t + 1), α ^ (t - s)) ^ 2 / (∑ s ∈ range (t + 1), (α ^ (t - s)) ^ 2)
      ≤ 2 * min ((t : ℝ) + 1) (1 / (1 - α)) := by
  have hδ : 0 < 1 - α := by linarith
  have hα2 : α ^ 2 < 1 := pow_lt_one₀ h0.le h1 (by norm_num)
  have hn : α ^ (t + 1) < 1 := pow_lt_one₀ h0.le h1 (by omega)
  have hn0 : 0 < α ^ (t + 1) := pow_pos h0 _
  have hH1 : (∑ s ∈ range (t + 1), α ^ (t - s)) = (1 - α ^ (t + 1)) / (1 - α) := by
    rw [sum_pow_reflect, geom_sum_eq h1.ne, ← neg_div_neg_eq]
    ring_nf
  have hH2 : (∑ s ∈ range (t + 1), (α ^ (t - s)) ^ 2) = (1 - (α ^ (t + 1)) ^ 2) / (1 - α ^ 2) := by
    have : ∀ s, (α ^ (t - s)) ^ 2 = (α ^ 2) ^ (t - s) := fun s => by rw [← pow_mul, ← pow_mul, mul_comm]
    simp_rw [this]
    rw [sum_pow_reflect, geom_sum_eq hα2.ne, ← neg_div_neg_eq, ← pow_mul, ← pow_mul, mul_comm 2 (t + 1)]
    ring_nf
  have hne1 : 1 - α ^ (t + 1) ≠ 0 := by linarith
  have hne2 : 1 - (α ^ (t + 1)) ^ 2 ≠ 0 := by nlinarith
  have hne3 : 1 - α ^ 2 ≠ 0 := by linarith
  have hne4 : 1 + α ^ (t + 1) ≠ 0 := by linarith
  have hratio : (∑ s ∈ range (t + 1), α ^ (t - s)) ^ 2 / (∑ s ∈ range (t + 1), (α ^ (t - s)) ^ 2)
      = (1 - α ^ (t + 1)) / (1 - α) * ((1 + α) / (1 + α ^ (t + 1))) := by
    rw [hH1, hH2]
    field_simp
    ring
  have hclosed : (∑ s ∈ range (t + 1), α ^ (t - s)) ^ 2 / (∑ s ∈ range (t + 1), (α ^ (t - s)) ^ 2)
      = (1 + α) / (1 - α) * ((1 - α ^ (t + 1)) / (1 + α ^ (t + 1))) := by
    rw [hratio]
    field_simp
  have hfac1 : 1 ≤ (1 + α) / (1 + α ^ (t + 1)) := by
    rw [le_div_iff₀ (by linarith)]
    have : α ^ (t + 1) ≤ α := pow_le_of_le_one h0.le h1.le (by omega)
    linarith
  have hfac2 : (1 + α) / (1 + α ^ (t + 1)) ≤ 2 := by
    rw [div_le_iff₀ (by linarith)]
    linarith
  have hH1nn : 0 ≤ (1 - α ^ (t + 1)) / (1 - α) := div_nonneg (by linarith) hδ.le
  have hlow := geom_sum_lower h0 h1 t
  rw [← sum_pow_reflect α t] at hlow
  have hup1 : (∑ s ∈ range (t + 1), α ^ (t - s)) ≤ (t : ℝ) + 1 := by
    calc (∑ s ∈ range (t + 1), α ^ (t - s)) ≤ ∑ s ∈ range (t + 1), (1 : ℝ) :=
          Finset.sum_le_sum fun s _ => pow_le_one₀ h0.le h1.le
      _ = (t : ℝ) + 1 := by simp
  have hup2 : (∑ s ∈ range (t + 1), α ^ (t - s)) ≤ 1 / (1 - α) := by
    rw [hH1]
    exact div_le_div_of_nonneg_right (by linarith) hδ.le
  refine ⟨hH1, hH2, hclosed, ?_, ?_⟩
  · rw [hratio, ← hH1]
    exact hlow.trans (le_mul_of_one_le_right (hH1 ▸ hH1nn) hfac1)
  · rw [hratio, ← hH1]
    calc _ ≤ (∑ s ∈ range (t + 1), α ^ (t - s)) * 2 := mul_le_mul_of_nonneg_left hfac2 (hH1 ▸ hH1nn)
      _ ≤ 2 * min ((t : ℝ) + 1) (1 / (1 - α)) := by
        have := le_min hup1 hup2
        linarith

end constant

/-! ### Lower bound from a floor on the decay, and the lag-weighted sums -/

section floor

variable {a : ℕ → ℝ} {t : ℕ}

/-- The effective count is at least (1 - e⁻¹) min(t+1, 1/(1-ρ₀)) for a decay in [ρ₀, 1]. -/
theorem effective_count_lower {ρ₀ : ℝ} (h0 : 0 < ρ₀) (h1 : ρ₀ < 1)
    (h : ∀ j, 0 < j → j ≤ t → ρ₀ ≤ a j ∧ a j ≤ 1) :
    (1 - Real.exp (-1)) * min ((t : ℝ) + 1) (1 / (1 - ρ₀)) *
        ∑ s ∈ range (t + 1), (∏ j ∈ Finset.Ioc s t, a j) ^ 2
      ≤ (∑ s ∈ range (t + 1), ∏ j ∈ Finset.Ioc s t, a j) ^ 2 := by
  have hn : ∀ j, 0 < j → j ≤ t → 0 ≤ a j ∧ a j ≤ 1 := fun j hj hjt =>
    ⟨h0.le.trans (h j hj hjt).1, (h j hj hjt).2⟩
  have hw0 : ∀ s, 0 ≤ ∏ j ∈ Finset.Ioc s t, a j := fun s => (weight_nonneg (fun j hj hjt => (hn j hj hjt).1) s)
  have hw1 : ∀ s, ∏ j ∈ Finset.Ioc s t, a j ≤ 1 := weight_le_one hn
  have hH2 : ∑ s ∈ range (t + 1), (∏ j ∈ Finset.Ioc s t, a j) ^ 2
      ≤ ∑ s ∈ range (t + 1), ∏ j ∈ Finset.Ioc s t, a j :=
    Finset.sum_le_sum fun s _ => by nlinarith [hw0 s, hw1 s]
  have hH2nn : 0 ≤ ∑ s ∈ range (t + 1), (∏ j ∈ Finset.Ioc s t, a j) ^ 2 :=
    Finset.sum_nonneg fun s _ => sq_nonneg _
  have hlow := geom_sum_lower h0 h1 t
  rw [← sum_pow_reflect ρ₀ t] at hlow
  have hH1 : ∑ s ∈ range (t + 1), ρ₀ ^ (t - s) ≤ ∑ s ∈ range (t + 1), ∏ j ∈ Finset.Ioc s t, a j :=
    Finset.sum_le_sum fun s _ => pow_le_weight h0.le (fun j hj hjt => (h j hj hjt).1) s
  have hH1' := hlow.trans hH1
  have hc : 0 ≤ 1 - Real.exp (-1) := by
    have := Real.exp_lt_one_iff.2 (show (-1 : ℝ) < 0 by norm_num)
    linarith
  have hδ : 0 < 1 - ρ₀ := by linarith
  have hC : 0 ≤ (1 - Real.exp (-1)) * min ((t : ℝ) + 1) (1 / (1 - ρ₀)) :=
    mul_nonneg hc (le_min (by positivity) (by positivity))
  calc (1 - Real.exp (-1)) * min ((t : ℝ) + 1) (1 / (1 - ρ₀)) *
          ∑ s ∈ range (t + 1), (∏ j ∈ Finset.Ioc s t, a j) ^ 2
      ≤ (∑ s ∈ range (t + 1), ∏ j ∈ Finset.Ioc s t, a j) *
          ∑ s ∈ range (t + 1), (∏ j ∈ Finset.Ioc s t, a j) ^ 2 :=
        mul_le_mul_of_nonneg_right hH1' hH2nn
    _ ≤ (∑ s ∈ range (t + 1), ∏ j ∈ Finset.Ioc s t, a j) *
          ∑ s ∈ range (t + 1), ∏ j ∈ Finset.Ioc s t, a j :=
        mul_le_mul_of_nonneg_left hH2 (hC.trans hH1')
    _ = _ := by ring

/-- Σ_{l<n} l ρ^l (1-ρ)² = ρ - n ρⁿ + (n-1) ρⁿ⁺¹. -/
lemma sum_lag_pow (ρ : ℝ) (n : ℕ) :
    (1 - ρ) ^ 2 * ∑ l ∈ range n, (l : ℝ) * ρ ^ l = ρ - n * ρ ^ n + ((n : ℝ) - 1) * ρ ^ (n + 1) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [sum_range_succ, mul_add, ih]
    push_cast
    ring

lemma sum_lag_pow_le {ρ : ℝ} (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) (n : ℕ) :
    ∑ l ∈ range n, (l : ℝ) * ρ ^ l ≤ ρ / (1 - ρ) ^ 2 := by
  have hpos : 0 < (1 - ρ) ^ 2 := by nlinarith
  rw [le_div_iff₀ hpos, mul_comm, sum_lag_pow]
  have : 0 ≤ ρ ^ n * ((n : ℝ) * (1 - ρ) + ρ) := by
    have : 0 ≤ (n : ℝ) * (1 - ρ) := mul_nonneg (by positivity) (by linarith)
    positivity
  nlinarith [pow_succ ρ n]

/-- (36): for a decay in (0, ρ], Σ_s (t-s) w_s ≤ ρ/(1-ρ)², and so the gate-tangent sum Σ_s w_s |Σ_{s<j≤t} τ_j|
    is at most L ρ/(1-ρ)² for tangents bounded by L. -/
theorem lag_sums_le {ρ : ℝ} (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1)
    (h : ∀ j, 0 < j → j ≤ t → 0 < a j ∧ a j ≤ ρ) :
    (∑ s ∈ range (t + 1), ((t - s : ℕ) : ℝ) * ∏ j ∈ Finset.Ioc s t, a j) ≤ ρ / (1 - ρ) ^ 2 ∧
    ∀ (L : ℝ) (τ : ℕ → ℝ), (∀ j, |τ j| ≤ L) →
      (∑ s ∈ range (t + 1), (∏ j ∈ Finset.Ioc s t, a j) * |∑ j ∈ Finset.Ioc s t, τ j|)
        ≤ L * (ρ / (1 - ρ) ^ 2) := by
  have h0 : ∀ j, 0 < j → j ≤ t → 0 ≤ a j := fun j hj hjt => (h j hj hjt).1.le
  have hρ : ∀ j, 0 < j → j ≤ t → 0 ≤ a j ∧ a j ≤ ρ := fun j hj hjt => ⟨h0 j hj hjt, (h j hj hjt).2⟩
  have hfirst : (∑ s ∈ range (t + 1), ((t - s : ℕ) : ℝ) * ∏ j ∈ Finset.Ioc s t, a j) ≤ ρ / (1 - ρ) ^ 2 := by
    calc (∑ s ∈ range (t + 1), ((t - s : ℕ) : ℝ) * ∏ j ∈ Finset.Ioc s t, a j)
        ≤ ∑ s ∈ range (t + 1), ((t - s : ℕ) : ℝ) * ρ ^ (t - s) :=
          Finset.sum_le_sum fun s _ => mul_le_mul_of_nonneg_left (weight_le_pow hρ s) (by positivity)
      _ = ∑ l ∈ range (t + 1), (l : ℝ) * ρ ^ l := by
          simpa using Finset.sum_range_reflect (fun l => (l : ℝ) * ρ ^ l) (t + 1)
      _ ≤ ρ / (1 - ρ) ^ 2 := sum_lag_pow_le hρ0 hρ1 _
  refine ⟨hfirst, fun L τ hτ => ?_⟩
  have hL : 0 ≤ L := (abs_nonneg _).trans (hτ 0)
  calc (∑ s ∈ range (t + 1), (∏ j ∈ Finset.Ioc s t, a j) * |∑ j ∈ Finset.Ioc s t, τ j|)
      ≤ ∑ s ∈ range (t + 1), L * (((t - s : ℕ) : ℝ) * ∏ j ∈ Finset.Ioc s t, a j) := by
        refine Finset.sum_le_sum fun s _ => ?_
        have h1 : |∑ j ∈ Finset.Ioc s t, τ j| ≤ ((t - s : ℕ) : ℝ) * L :=
          calc _ ≤ ∑ j ∈ Finset.Ioc s t, |τ j| := Finset.abs_sum_le_sum_abs _ _
            _ ≤ ∑ j ∈ Finset.Ioc s t, L := Finset.sum_le_sum fun j _ => hτ j
            _ = _ := by simp
        calc (∏ j ∈ Finset.Ioc s t, a j) * |∑ j ∈ Finset.Ioc s t, τ j|
            ≤ (∏ j ∈ Finset.Ioc s t, a j) * (((t - s : ℕ) : ℝ) * L) :=
              mul_le_mul_of_nonneg_left h1 (weight_nonneg h0 s)
          _ = L * (((t - s : ℕ) : ℝ) * ∏ j ∈ Finset.Ioc s t, a j) := by ring
    _ = L * ∑ s ∈ range (t + 1), ((t - s : ℕ) : ℝ) * ∏ j ∈ Finset.Ioc s t, a j := by rw [Finset.mul_sum]
    _ ≤ L * (ρ / (1 - ρ) ^ 2) := mul_le_mul_of_nonneg_left hfirst hL

end floor

end DecayWeights

end TensorEngine
