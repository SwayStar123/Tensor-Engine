/- The decay weights of the executed scan `Ops.deltaRuleScan` with erase = false. A write at position s reaches the
   read at t carried by w_s = ∏_{s<j≤t} decay_j (`deltaRuleScan_read`). With 0 ≤ α_j ≤ ρ < 1 their sum H₁ is at most
   min(positions, 1/(1-ρ)) and their squares' sum H₂ at most H₁. -/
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

/-! ### The weights' sums -/

section sums

variable {a : ℕ → ℝ} {t : ℕ}

lemma weight_le_pow {ρ : ℝ} (h : ∀ j, 0 < j → j ≤ t → 0 ≤ a j ∧ a j ≤ ρ) (s : ℕ) :
    ∏ j ∈ Finset.Ioc s t, a j ≤ ρ ^ (t - s) := by
  calc ∏ j ∈ Finset.Ioc s t, a j ≤ ∏ j ∈ Finset.Ioc s t, ρ :=
        Finset.prod_le_prod₀
          (fun j hj => (h j (by have := Finset.mem_Ioc.1 hj; omega) (Finset.mem_Ioc.1 hj).2).1)
          (fun j hj => (h j (by have := Finset.mem_Ioc.1 hj; omega) (Finset.mem_Ioc.1 hj).2).2)
    _ = ρ ^ (t - s) := by simp

/-- With 0 ≤ a_j ≤ ρ < 1 the weights' sum H₁ is at most the number of positions and the horizon 1/(1-ρ), and their
    squares' sum H₂ is at most H₁ (each weight is in [0, 1]). -/
theorem weight_sums_le {ρ : ℝ} (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) (h : ∀ j, 0 < j → j ≤ t → 0 ≤ a j ∧ a j ≤ ρ) :
    (∑ s ∈ range (t + 1), ∏ j ∈ Finset.Ioc s t, a j) ≤ (t : ℝ) + 1 ∧
      (∑ s ∈ range (t + 1), ∏ j ∈ Finset.Ioc s t, a j) ≤ 1 / (1 - ρ) ∧
      (∑ s ∈ range (t + 1), (∏ j ∈ Finset.Ioc s t, a j) ^ 2)
        ≤ ∑ s ∈ range (t + 1), ∏ j ∈ Finset.Ioc s t, a j := by
  have hw0 : ∀ s, 0 ≤ ∏ j ∈ Finset.Ioc s t, a j := fun s => Finset.prod_nonneg fun j hj =>
    (h j (by have := Finset.mem_Ioc.1 hj; omega) (Finset.mem_Ioc.1 hj).2).1
  have hw1 : ∀ s, ∏ j ∈ Finset.Ioc s t, a j ≤ 1 := fun s =>
    (weight_le_pow h s).trans (pow_le_one₀ hρ0 hρ1.le)
  refine ⟨?_, ?_, Finset.sum_le_sum fun s _ => ?_⟩
  · simpa using Finset.sum_le_sum fun s (_ : s ∈ range (t + 1)) => hw1 s
  · have hpos : 0 < 1 - ρ := by linarith
    calc (∑ s ∈ range (t + 1), ∏ j ∈ Finset.Ioc s t, a j) ≤ ∑ s ∈ range (t + 1), ρ ^ (t - s) :=
          Finset.sum_le_sum fun s _ => weight_le_pow h s
      _ = ∑ l ∈ range (t + 1), ρ ^ l := Finset.sum_range_reflect (fun l => ρ ^ l) (t + 1)
      _ = (1 - ρ ^ (t + 1)) / (1 - ρ) := by
          rw [eq_div_iff hpos.ne', mul_comm, mul_neg_geom_sum]
      _ ≤ 1 / (1 - ρ) := div_le_div_of_nonneg_right (by linarith [pow_nonneg hρ0 (t + 1)]) hpos.le
  · nlinarith [hw0 s, hw1 s]

end sums

end DecayWeights

end TensorEngine
