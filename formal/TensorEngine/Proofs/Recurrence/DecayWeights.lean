/- The decay weights of the executed scan `Ops.deltaRuleScan`. With erase = false a write at position s reaches the
   read at t carried by w_s = ∏_{s<j≤t} decay_j (`deltaRuleScan_read`); with 0 ≤ α_j ≤ ρ < 1 their sum H₁ is at most
   min(positions, 1/(1-ρ)) and their squares' sum H₂ at most H₁. For either erase flag and a per-channel decay
   |α| ≤ ρ < 1 (erasing with β (2 - β ‖k‖²) ≥ 0) the weights shrink like ρ^(t-s) (`read_weights_le`). -/
import TensorEngine.Proofs.ChainBound
import TensorEngine.Proofs.Recurrence.WriteErasure

open Finset

namespace TensorEngine

namespace DecayWeights

/-! ### The executed scan's weights -/

lemma prod_Ioc_val {T : ℕ} (f : ℕ → ℝ) (s t : Fin T) :
    ∏ p ∈ Finset.Ioc s t, f p.val = ∏ n ∈ Finset.Ioc s.val t.val, f n := by
  rw [← Fin.map_valEmbedding_Ioc, Finset.prod_map]
  rfl

/-- The scan's read is the sum over the writes up to t of the carried score times the value. -/
theorem deltaRuleScan_read {T dk dv : ℕ} (q k : Fin T → Fin dk → ℝ) (v : Fin T → Fin dv → ℝ)
    (decay : Fin T → Fin dk → ℝ) (β : Fin T → ℝ) (t : Fin T) (j : Fin dv) :
    Ops.deltaRuleScan false q k v decay β t j
      = ∑ s ∈ Finset.Iic t, β s * v s j * ∑ i, q t i * ((∏ p ∈ Finset.Ioc s t, decay p i) * k s i) := by
  classical
  let d : ℕ → Fin dk → ℝ := fun p i => if h : p < T then decay ⟨p, h⟩ i else 0
  let Φ : ℕ → ℕ → (Fin dk → ℝ) → Fin dk → ℝ := fun p s x i => (∏ n ∈ Finset.Ico s p, d n i) * x i
  have hΦ0 : ∀ p x, Φ p p x = x := fun p x => by
    funext i
    simp [Φ]
  have hΦ : ∀ (t : Fin T) (s : ℕ) (x : Fin dk → ℝ), s ≤ t.val → Φ (t.val + 1) s x =
      fun i => decay t i * Φ t.val s x i - (if false then 1 else 0) * β t * k t i *
        ∑ l, k t l * (decay t l * Φ t.val s x l) := fun t s x hs => by
    funext i
    simp only [Φ, Finset.prod_Ico_succ_top hs, Bool.false_eq_true, ↓reduceIte, zero_mul, sub_zero]
    simp only [d, t.isLt, ↓reduceDIte]
    ring
  have hw : ∀ (s : Fin T) (i : Fin dk),
      ∏ p ∈ Finset.Ico (s.val + 1) (t.val + 1), d p i = ∏ p ∈ Finset.Ioc s t, decay p i := by
    intro s i
    have hI : Finset.Ico (s.val + 1) (t.val + 1) = Finset.Ioc s.val t.val := by
      ext x
      simp only [Finset.mem_Ico, Finset.mem_Ioc]
      omega
    rw [hI, ← prod_Ioc_val (fun n => d n i)]
    exact Finset.prod_congr rfl fun p _ => by simp [d, p.isLt]
  rw [RecurrenceProofs.WriteErasure.scan_read false k decay v β Φ hΦ0 hΦ q t j, ← Finset.sum_filter]
  have hf : (Finset.univ.filter fun s : Fin T => s ≤ t) = Finset.Iic t := by
    ext s
    simp
  rw [hf]
  refine Finset.sum_congr rfl fun s _ => ?_
  simp only [Φ, hw, Finset.mul_sum, Finset.sum_mul]
  exact Finset.sum_congr rfl fun i _ => by ring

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

/-- The weights are a chain's response (`Chain.response`) to unit forcings with ratios a_{s+1}. -/
lemma weights_response (a : ℕ → ℝ) (t : ℕ) :
    ∑ s ∈ range (t + 1), ∏ j ∈ Finset.Ioc s t, a j = Chain.response (fun s => a (s + 1)) (fun _ => 1) t :=
  sum_congr rfl fun s _ => by rw [mul_one, prod_Ico_add' a s t 1, Finset.Ico_add_one_add_one_eq_Ioc]

/-- With 0 ≤ a_j ≤ ρ < 1 the weights' sum H₁ is at most the number of positions and the horizon 1/(1-ρ) (the chain's
    marginal and contractive regimes), and their squares' sum H₂ is at most H₁ (each weight is in [0, 1]). -/
theorem weight_sums_le {ρ : ℝ} (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) (h : ∀ j, 0 < j → j ≤ t → 0 ≤ a j ∧ a j ≤ ρ) :
    (∑ s ∈ range (t + 1), ∏ j ∈ Finset.Ioc s t, a j) ≤ (t : ℝ) + 1 ∧
      (∑ s ∈ range (t + 1), ∏ j ∈ Finset.Ioc s t, a j) ≤ 1 / (1 - ρ) ∧
      (∑ s ∈ range (t + 1), (∏ j ∈ Finset.Ioc s t, a j) ^ 2)
        ≤ ∑ s ∈ range (t + 1), ∏ j ∈ Finset.Ioc s t, a j := by
  -- the ratios past t never enter the weights up to t: read them as ρ
  let b : ℕ → ℝ := fun j => if j ≤ t then a j else ρ
  have hb : ∀ s, 0 ≤ b (s + 1) ∧ b (s + 1) ≤ ρ := fun s => by
    simp only [b]
    split_ifs with hs
    · exact h (s + 1) (Nat.succ_pos s) hs
    · exact ⟨hρ0, le_rfl⟩
  have hw : ∀ s, ∏ j ∈ Finset.Ioc s t, a j = ∏ j ∈ Finset.Ioc s t, b j := fun s =>
    prod_congr rfl fun j hj => by simp [b, (Finset.mem_Ioc.1 hj).2]
  have hw01 : ∀ s, 0 ≤ ∏ j ∈ Finset.Ioc s t, a j ∧ ∏ j ∈ Finset.Ioc s t, a j ≤ 1 := fun s => by
    rw [hw, ← Finset.Ico_add_one_add_one_eq_Ioc, ← prod_Ico_add' b s t 1]
    exact ⟨prod_nonneg fun j _ => (hb j).1, prod_le_one₀ (fun j _ => (hb j).1) fun j _ => (hb j).2.trans hρ1.le⟩
  simp only [hw, weights_response b]
  refine ⟨?_, Chain.contractive (fun s => hb s) hρ1 fun _ => ⟨zero_le_one, le_rfl⟩, ?_⟩
  · simpa using Chain.marginal (T := t) (fun s => ⟨(hb s).1, (hb s).2.trans hρ1.le⟩) fun _ => zero_le_one
  · rw [← weights_response b]
    refine Finset.sum_le_sum fun s _ => ?_
    have := hw01 s
    rw [hw] at this
    nlinarith

end sums

/-! ### Either erase flag, per-channel decay: the weights contract by ρ -/

section contraction

/-- One transition with |a| ≤ ρ and c (2 - c ‖k‖²) ≥ 0 shrinks a vector's energy by ρ². -/
lemma step_energy_le {n : ℕ} (c ρ : ℝ) (a kk x : Fin n → ℝ) (ha : ∀ i, |a i| ≤ ρ)
    (hc : 0 ≤ c * (2 - c * ∑ i, kk i ^ 2)) :
    ∑ i, (a i * x i - c * kk i * ∑ l, kk l * (a l * x l)) ^ 2 ≤ ρ ^ 2 * ∑ i, x i ^ 2 := by
  rw [RecurrenceProofs.erase_sq_sum]
  have := RecurrenceProofs.decay_sq_sum_le ρ a x ha
  nlinarith [mul_nonneg hc (sq_nonneg (∑ l, kk l * (a l * x l)))]

/-- The geometric weights over the positions up to t: the response of a chain of ratio ρ to unit forcings. -/
lemma geom_fin_sum {T : ℕ} (t : Fin T) (ρ : ℝ) :
    ∑ s : Fin T, (if s ≤ t then ρ ^ (t.val - s.val) else 0) = Chain.response (fun _ => ρ) (fun _ => 1) t.val := by
  have h := Fin.sum_univ_eq_sum_range (fun s => if s ≤ t.val then ρ ^ (t.val - s) else 0) T
  simp only [Chain.response, Fin.le_iff_val_le_val, h, Finset.prod_const, Nat.card_Ico, mul_one, ← Finset.sum_filter]
  congr 1
  ext s
  simp only [Finset.mem_filter, Finset.mem_range]
  have := t.isLt
  omega

variable {T n : ℕ} (erase : Bool) (k α : Fin T → Fin n → ℝ) (β : Fin T → ℝ)
  (Φ : ℕ → ℕ → (Fin n → ℝ) → Fin n → ℝ)
  (hΦ0 : ∀ t x, Φ t t x = x)
  (hΦ : ∀ (t : Fin T) (s : ℕ) (x : Fin n → ℝ), s ≤ t.val → Φ (t.val + 1) s x =
    fun i => α t i * Φ t.val s x i - (if erase then 1 else 0) * β t * k t i * ∑ l, k t l * (α t l * Φ t.val s x l))

include hΦ0 hΦ in
/-- The transitions from s to p shrink a vector's energy by (ρ²)^(p - s). -/
lemma transport_energy_le {ρ : ℝ} (hα : ∀ s i, |α s i| ≤ ρ)
    (hβ : erase = true → ∀ s, 0 ≤ β s * (2 - β s * ∑ i, k s i ^ 2)) (x : Fin n → ℝ) (s : ℕ) :
    ∀ p, s ≤ p → p ≤ T → ∑ i, Φ p s x i ^ 2 ≤ (ρ ^ 2) ^ (p - s) * ∑ i, x i ^ 2 := by
  intro p
  induction p with
  | zero =>
    intro hs _
    obtain rfl : s = 0 := by omega
    simp [hΦ0]
  | succ p ih =>
    intro hs hp
    rcases Nat.eq_or_lt_of_le hs with h | h
    · subst h
      simp [hΦ0]
    · have hpt : p < T := hp
      have hsp : s ≤ p := by omega
      have hc : 0 ≤ (if erase then 1 else 0) * β ⟨p, hpt⟩ *
          (2 - (if erase then 1 else 0) * β ⟨p, hpt⟩ * ∑ i, k ⟨p, hpt⟩ i ^ 2) := by
        cases erase
        · simp
        · simpa using hβ rfl ⟨p, hpt⟩
      have hstep := hΦ ⟨p, hpt⟩ s x hsp
      simp only at hstep
      simp only [hstep]
      calc _ ≤ ρ ^ 2 * ∑ i, Φ p s x i ^ 2 := step_energy_le _ ρ (α ⟨p, hpt⟩) (k ⟨p, hpt⟩) (Φ p s x) (hα _) hc
        _ ≤ ρ ^ 2 * ((ρ ^ 2) ^ (p - s) * ∑ i, x i ^ 2) :=
          mul_le_mul_of_nonneg_left (ih hsp hpt.le) (sq_nonneg ρ)
        _ = (ρ ^ 2) ^ (p + 1 - s) * ∑ i, x i ^ 2 := by
          rw [show p + 1 - s = (p - s) + 1 by omega, pow_succ]
          ring

include hΦ0 hΦ in
/-- With |α| ≤ ρ < 1 on every key channel and, when erasing, β_s (2 - β_s ‖k_s‖²) ≥ 0, the read's weights
    w_s = β_s (q_t · Φ(t + 1, s + 1) k_s) satisfy |w_s| ≤ B ρ^(t - s) for any B ≥ 0 with B² ≥ β_s² ‖q_t‖² ‖k_s‖², so
    Σ |w_s| ≤ B min(t + 1, 1/(1 - ρ)) and Σ w_s² ≤ B²/(1 - ρ). -/
theorem read_weights_le (q : Fin T → Fin n → ℝ) (t : Fin T) {ρ B : ℝ} (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) (hB : 0 ≤ B)
    (hα : ∀ s i, |α s i| ≤ ρ) (hβ : erase = true → ∀ s, 0 ≤ β s * (2 - β s * ∑ i, k s i ^ 2))
    (hqk : ∀ s, s ≤ t → β s ^ 2 * (∑ i, q t i ^ 2) * ∑ i, k s i ^ 2 ≤ B ^ 2) :
    (∀ s, s ≤ t → |β s * ∑ i, q t i * Φ (t.val + 1) (s.val + 1) (k s) i| ≤ B * ρ ^ (t.val - s.val)) ∧
    ∑ s : Fin T, (if s ≤ t then |β s * ∑ i, q t i * Φ (t.val + 1) (s.val + 1) (k s) i| else 0)
      ≤ B * ((t.val : ℝ) + 1) ∧
    ∑ s : Fin T, (if s ≤ t then |β s * ∑ i, q t i * Φ (t.val + 1) (s.val + 1) (k s) i| else 0) ≤ B / (1 - ρ) ∧
    ∑ s : Fin T, (if s ≤ t then (β s * ∑ i, q t i * Φ (t.val + 1) (s.val + 1) (k s) i) ^ 2 else 0)
      ≤ B ^ 2 / (1 - ρ) := by
  have hw : ∀ s, s ≤ t → |β s * ∑ i, q t i * Φ (t.val + 1) (s.val + 1) (k s) i| ≤ B * ρ ^ (t.val - s.val) := by
    intro s hs
    have hst : s.val ≤ t.val := hs
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (q t) (Φ (t.val + 1) (s.val + 1) (k s))
    have htr := transport_energy_le erase k α β Φ hΦ0 hΦ hα hβ (k s) (s.val + 1) (t.val + 1) (by omega) t.isLt
    rw [show t.val + 1 - (s.val + 1) = t.val - s.val by omega, ← pow_mul, mul_comm 2, pow_mul] at htr
    have hsq : (β s * ∑ i, q t i * Φ (t.val + 1) (s.val + 1) (k s) i) ^ 2 ≤ (B * ρ ^ (t.val - s.val)) ^ 2 := by
      have hq0 : 0 ≤ ∑ i, q t i ^ 2 := Finset.sum_nonneg fun i _ => sq_nonneg _
      calc (β s * ∑ i, q t i * Φ (t.val + 1) (s.val + 1) (k s) i) ^ 2
          ≤ β s ^ 2 * ((∑ i, q t i ^ 2) * ∑ i, Φ (t.val + 1) (s.val + 1) (k s) i ^ 2) := by
            rw [mul_pow]
            exact mul_le_mul_of_nonneg_left hcs (sq_nonneg _)
        _ ≤ β s ^ 2 * ((∑ i, q t i ^ 2) * ((ρ ^ (t.val - s.val)) ^ 2 * ∑ i, k s i ^ 2)) :=
            mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left htr hq0) (sq_nonneg _)
        _ = (β s ^ 2 * (∑ i, q t i ^ 2) * ∑ i, k s i ^ 2) * (ρ ^ (t.val - s.val)) ^ 2 := by ring
        _ ≤ B ^ 2 * (ρ ^ (t.val - s.val)) ^ 2 := mul_le_mul_of_nonneg_right (hqk s hs) (sq_nonneg _)
        _ = (B * ρ ^ (t.val - s.val)) ^ 2 := by ring
    have := sq_le_sq.mp hsq
    rwa [abs_of_nonneg (mul_nonneg hB (pow_nonneg hρ0 _))] at this
  have hρ : ∀ _ : ℕ, 0 ≤ ρ ∧ ρ ≤ ρ := fun _ => ⟨hρ0, le_rfl⟩
  have hH1 : ∑ s : Fin T, (if s ≤ t then ρ ^ (t.val - s.val) else 0) ≤ (t.val : ℝ) + 1 := by
    simpa [geom_fin_sum] using Chain.marginal (T := t.val) (fun _ => ⟨hρ0, hρ1.le⟩) fun _ => zero_le_one
  have hH : ∑ s : Fin T, (if s ≤ t then ρ ^ (t.val - s.val) else 0) ≤ 1 / (1 - ρ) := by
    simpa [geom_fin_sum] using Chain.contractive (T := t.val) hρ hρ1 fun _ => ⟨zero_le_one, le_rfl⟩
  have habs : ∑ s : Fin T, (if s ≤ t then |β s * ∑ i, q t i * Φ (t.val + 1) (s.val + 1) (k s) i| else 0)
      ≤ B * ∑ s : Fin T, (if s ≤ t then ρ ^ (t.val - s.val) else 0) := by
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun s _ => ?_
    split_ifs with hs
    · exact hw s hs
    · simp
  have hsq : ∑ s : Fin T, (if s ≤ t then (β s * ∑ i, q t i * Φ (t.val + 1) (s.val + 1) (k s) i) ^ 2 else 0)
      ≤ B ^ 2 * ∑ s : Fin T, (if s ≤ t then ρ ^ (t.val - s.val) else 0) := by
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun s _ => ?_
    split_ifs with hs
    · have hp0 : 0 ≤ ρ ^ (t.val - s.val) := pow_nonneg hρ0 _
      have hp1 : ρ ^ (t.val - s.val) ≤ 1 := pow_le_one₀ hρ0 hρ1.le
      have h1 := hw s hs
      rw [← sq_abs]
      calc |β s * ∑ i, q t i * Φ (t.val + 1) (s.val + 1) (k s) i| ^ 2 ≤ (B * ρ ^ (t.val - s.val)) ^ 2 :=
            pow_le_pow_left₀ (abs_nonneg _) h1 2
        _ = B ^ 2 * ρ ^ (t.val - s.val) * ρ ^ (t.val - s.val) := by ring
        _ ≤ B ^ 2 * ρ ^ (t.val - s.val) * 1 :=
            mul_le_mul_of_nonneg_left hp1 (mul_nonneg (sq_nonneg B) hp0)
        _ = B ^ 2 * ρ ^ (t.val - s.val) := mul_one _
    · simp
  refine ⟨hw, habs.trans (mul_le_mul_of_nonneg_left hH1 hB), ?_, ?_⟩
  · calc _ ≤ _ := habs
      _ ≤ B * (1 / (1 - ρ)) := mul_le_mul_of_nonneg_left hH hB
      _ = B / (1 - ρ) := by ring
  · calc _ ≤ _ := hsq
      _ ≤ B ^ 2 * (1 / (1 - ρ)) := mul_le_mul_of_nonneg_left hH (sq_nonneg B)
      _ = B ^ 2 / (1 - ρ) := by ring

end contraction

end DecayWeights

end TensorEngine
