/- Write-erasure telescoping of the erasing delta rule (`Ops.deltaRuleScan` with `erase = true`): the read's
   weights, the identity that the writes' squared weights plus the surviving read of the initial state equal the
   query's energy (exactly without decay, bounded with it), and the uniform bound on the sum of squared weights
   that certifies the engine's `STATE` reading. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Probability.Moments.Basic
import TensorEngine.OpsReal.Recurrence

open Finset MeasureTheory

namespace TensorEngine

namespace RecurrenceProofs

/-- ‖y - c k (k · y)‖² = ‖y‖² - c (2 - c ‖k‖²) (k · y)² for the decayed column y = α ⊙ x. -/
lemma erase_sq_sum {n : ℕ} (c : ℝ) (α k x : Fin n → ℝ) :
    ∑ i, (α i * x i - c * k i * ∑ l, k l * (α l * x l)) ^ 2
      = ∑ i, (α i * x i) ^ 2 - c * (2 - c * ∑ i, k i ^ 2) * (∑ l, k l * (α l * x l)) ^ 2 := by
  generalize hd : ∑ l, k l * (α l * x l) = d
  have h : ∑ i, (α i * x i - c * k i * d) ^ 2
      = ∑ i, (α i * x i) ^ 2 - 2 * c * d * (∑ i, k i * (α i * x i)) + c ^ 2 * d ^ 2 * ∑ i, k i ^ 2 := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [h, hd]
  ring

/-- A decay bounded by amax in absolute value shrinks the squared norm by at most amax². -/
lemma decay_sq_sum_le {n : ℕ} (amax : ℝ) (α x : Fin n → ℝ) (h : ∀ i, |α i| ≤ amax) :
    ∑ i, (α i * x i) ^ 2 ≤ amax ^ 2 * ∑ i, x i ^ 2 := by
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun i _ => ?_
  have ha : α i ^ 2 ≤ amax ^ 2 := by
    rw [← sq_abs]
    exact pow_le_pow_left₀ (abs_nonneg _) (h i) 2
  rw [mul_pow]
  exact mul_le_mul_of_nonneg_right ha (sq_nonneg _)

/-- A sum of random terms times fixed weights, the terms pairwise orthogonal in L²: its second moment is the sum of
    the weights' squares times the terms' second moments. -/
lemma sum_sq_integral {Ω : Type*} [MeasureSpace Ω] {T : ℕ} (a : Fin T → Ω → ℝ) (v : Fin T → ℝ)
    (hL2 : ∀ s, MemLp (a s) 2) (horth : ∀ s s', s ≠ s' → ∫ ω, a s ω * a s' ω = 0) :
    ∫ ω, (∑ s, a s ω * v s) ^ 2 = ∑ s, v s ^ 2 * ∫ ω, (a s ω) ^ 2 := by
  have hint : ∀ s s', Integrable (fun ω => a s ω * a s' ω) := fun s s' => (hL2 s).integrable_mul (hL2 s')
  have hcross : ∀ s s', ∫ ω, a s ω * a s' ω = if s = s' then ∫ ω, (a s ω) ^ 2 else 0 := by
    intro s s'
    split_ifs with h
    · subst h
      simp [sq]
    · exact horth s s' h
  calc ∫ ω, (∑ s, a s ω * v s) ^ 2
      = ∫ ω, ∑ s, ∑ s', (a s ω * a s' ω) * (v s * v s') := by
        congr 1
        ext ω
        rw [sq, Finset.sum_mul_sum]
        exact Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun s' _ => by ring
    _ = ∑ s, ∑ s', (∫ ω, a s ω * a s' ω) * (v s * v s') := by
        rw [integral_finsetSum _ fun s _ => integrable_finsetSum _ fun s' _ => (hint s s').mul_const _]
        refine Finset.sum_congr rfl fun s _ => ?_
        rw [integral_finsetSum _ fun s' _ => (hint s s').mul_const _]
        exact Finset.sum_congr rfl fun s' _ => integral_mul_const _ _
    _ = ∑ s, v s ^ 2 * ∫ ω, (a s ω) ^ 2 := by
        simp only [hcross, ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ite_true]
        exact Finset.sum_congr rfl fun s _ => by ring

namespace WriteErasure

variable {T n : ℕ}

/-- The transpose of one executed transition (decay, then erasure) applied to a query:
    A^T q = α ⊙ (q - β k (k · q)). -/
def adj (α k : Fin n → ℝ) (β : ℝ) (q : Fin n → ℝ) : Fin n → ℝ :=
  fun i => α i * (q i - β * k i * ∑ l, k l * q l)

/-- The writes' squared scores, each times β (2 - β ‖k‖²), over the first p steps. -/
def writes (k : Fin T → Fin n → ℝ) (β : Fin T → ℝ) (Φ : ℕ → ℕ → (Fin n → ℝ) → Fin n → ℝ) (p : ℕ)
    (q : Fin n → ℝ) : ℝ :=
  ∑ s : Fin T, if s.val < p then
    β s * (2 - β s * ∑ i, k s i ^ 2) * (∑ i, q i * Φ p (s.val + 1) (k s) i) ^ 2 else 0

/-- The squared norm of P^T q for the product P of the first p transitions. -/
def survive (Φ : ℕ → ℕ → (Fin n → ℝ) → Fin n → ℝ) (p : ℕ) (q : Fin n → ℝ) : ℝ :=
  ∑ i, (∑ l, q l * Φ p 0 (Pi.single i 1) l) ^ 2

/-- One transition's adjoint keeps the query's energy up to the write's term. -/
lemma adj_energy_le (α k q : Fin n → ℝ) (β : ℝ) (hα : ∀ i, |α i| ≤ 1) :
    ∑ i, adj α k β q i ^ 2 + β * (2 - β * ∑ i, k i ^ 2) * (∑ i, q i * k i) ^ 2 ≤ ∑ i, q i ^ 2 := by
  have h := erase_sq_sum β (fun _ => (1 : ℝ)) k q
  simp only [one_mul] at h
  have hd : ∑ l, k l * q l = ∑ i, q i * k i := Finset.sum_congr rfl fun _ _ => mul_comm _ _
  have hx := decay_sq_sum_le 1 α (fun i => q i - β * k i * ∑ l, k l * q l) hα
  have : ∑ i, adj α k β q i ^ 2 ≤ ∑ i, q i ^ 2 - β * (2 - β * ∑ i, k i ^ 2) * (∑ i, q i * k i) ^ 2 := by
    simp only [adj, one_pow, one_mul] at hx ⊢
    rw [← hd]
    linarith
  linarith

/-- Without decay it is an equality. -/
lemma adj_energy_eq (α k q : Fin n → ℝ) (β : ℝ) (hα : ∀ i, α i = 1) :
    ∑ i, adj α k β q i ^ 2 + β * (2 - β * ∑ i, k i ^ 2) * (∑ i, q i * k i) ^ 2 = ∑ i, q i ^ 2 := by
  have h := erase_sq_sum β (fun _ => (1 : ℝ)) k q
  simp only [one_mul] at h
  have hd : ∑ l, k l * q l = ∑ i, q i * k i := Finset.sum_congr rfl fun _ _ => mul_comm _ _
  have : ∑ i, adj α k β q i ^ 2 = ∑ i, (q i - β * k i * ∑ l, k l * q l) ^ 2 :=
    Finset.sum_congr rfl fun i _ => by simp [adj, hα i]
  rw [this, h, hd]
  ring

section Step

variable (k α : Fin T → Fin n → ℝ) (β : Fin T → ℝ) (Φ : ℕ → ℕ → (Fin n → ℝ) → Fin n → ℝ)
  (hΦ0 : ∀ t x, Φ t t x = x)
  (hΦ : ∀ (t : Fin T) (s : ℕ) (x : Fin n → ℝ), s ≤ t.val → Φ (t.val + 1) s x =
    fun i => α t i * Φ t.val s x i - β t * k t i * ∑ l, k t l * (α t l * Φ t.val s x l))

include hΦ in
/-- A query read through one more transition is the adjoint query read through the earlier ones. -/
lemma read_adj (t : Fin T) (s : ℕ) (x q : Fin n → ℝ) (hs : s ≤ t.val) :
    ∑ i, q i * Φ (t.val + 1) s x i = ∑ i, adj (α t) (k t) (β t) q i * Φ t.val s x i := by
  rw [hΦ t s x hs]
  simp only [adj]
  generalize Φ t.val s x = y
  generalize hc : ∑ l, k t l * (α t l * y l) = c
  have h1 : ∑ i, q i * (α t i * y i - β t * k t i * c)
      = ∑ i, q i * (α t i * y i) - β t * c * ∑ i, k t i * q i := by
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  have h2 : ∑ i, α t i * (q i - β t * k t i * ∑ l, k t l * q l) * y i
      = ∑ i, q i * (α t i * y i) - β t * (∑ l, k t l * q l) * ∑ i, k t i * (α t i * y i) := by
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [h1, h2, hc]
  ring

lemma writes_zero (q : Fin n → ℝ) : writes k β Φ 0 q = 0 := by
  simp [writes]

include hΦ0 in
lemma survive_zero (q : Fin n → ℝ) : survive Φ 0 q = ∑ i, q i ^ 2 := by
  simp [survive, hΦ0, Pi.single_apply]

include hΦ0 hΦ in
/-- The telescoping step: the first p + 1 transitions' writes and surviving read of a query are those of its adjoint
    through the first p, plus the last write's term. -/
lemma telescope_step (t : Fin T) (q : Fin n → ℝ) :
    writes k β Φ (t.val + 1) q + survive Φ (t.val + 1) q
      = writes k β Φ t.val (adj (α t) (k t) (β t) q) + survive Φ t.val (adj (α t) (k t) (β t) q)
        + β t * (2 - β t * ∑ i, k t i ^ 2) * (∑ i, q i * k t i) ^ 2 := by
  have hw : writes k β Φ (t.val + 1) q = writes k β Φ t.val (adj (α t) (k t) (β t) q)
      + β t * (2 - β t * ∑ i, k t i ^ 2) * (∑ i, q i * k t i) ^ 2 := by
    unfold writes
    rw [show β t * (2 - β t * ∑ i, k t i ^ 2) * (∑ i, q i * k t i) ^ 2
      = ∑ s : Fin T, if s = t then β t * (2 - β t * ∑ i, k t i ^ 2) * (∑ i, q i * k t i) ^ 2 else 0
      by simp, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun s _ => ?_
    by_cases h1 : s.val < t.val
    · have hne : s ≠ t := fun h => by simp [h] at h1
      rw [if_pos (by omega), if_pos h1, if_neg hne, add_zero,
        read_adj k α β Φ hΦ t (s.val + 1) (k s) q (by omega)]
    · by_cases h2 : s = t
      · subst h2
        rw [if_pos (by omega), if_neg h1, if_pos rfl, zero_add, hΦ0]
      · have : ¬ s.val < t.val + 1 := by
          intro h
          exact h2 (Fin.ext (by omega))
        rw [if_neg this, if_neg h1, if_neg h2, add_zero]
  have hs : survive Φ (t.val + 1) q = survive Φ t.val (adj (α t) (k t) (β t) q) := by
    unfold survive
    exact Finset.sum_congr rfl fun i _ => by
      rw [read_adj k α β Φ hΦ t 0 (Pi.single i 1) q (Nat.zero_le _)]
  rw [hw, hs]
  ring

include hΦ0 hΦ in
/-- The telescoping inequality: writes plus the surviving read are at most the query's energy. -/
lemma telescope_le (hα : ∀ s i, |α s i| ≤ 1) :
    ∀ p, p ≤ T → ∀ q : Fin n → ℝ, writes k β Φ p q + survive Φ p q ≤ ∑ i, q i ^ 2 := by
  intro p
  induction p with
  | zero =>
    intro _ q
    rw [writes_zero, survive_zero Φ hΦ0]
    simp
  | succ p ih =>
    intro hp q
    have hpt : p < T := hp
    have h := telescope_step k α β Φ hΦ0 hΦ ⟨p, hpt⟩ q
    simp only at h
    have h2 := ih hpt.le (adj (α ⟨p, hpt⟩) (k ⟨p, hpt⟩) (β ⟨p, hpt⟩) q)
    have h3 := adj_energy_le (α ⟨p, hpt⟩) (k ⟨p, hpt⟩) q (β ⟨p, hpt⟩) (hα _)
    linarith

include hΦ0 hΦ in
/-- Without decay the telescoping is exact. -/
lemma telescope_eq (hα : ∀ s i, α s i = 1) :
    ∀ p, p ≤ T → ∀ q : Fin n → ℝ, writes k β Φ p q + survive Φ p q = ∑ i, q i ^ 2 := by
  intro p
  induction p with
  | zero =>
    intro _ q
    rw [writes_zero, survive_zero Φ hΦ0]
    simp
  | succ p ih =>
    intro hp q
    have hpt : p < T := hp
    have h := telescope_step k α β Φ hΦ0 hΦ ⟨p, hpt⟩ q
    simp only at h
    have h2 := ih hpt.le (adj (α ⟨p, hpt⟩) (k ⟨p, hpt⟩) (β ⟨p, hpt⟩) q)
    have h3 := adj_energy_eq (α ⟨p, hpt⟩) (k ⟨p, hpt⟩) q (β ⟨p, hpt⟩) (hα _)
    linarith

end Step

section Scan

variable {m : ℕ} (k α : Fin T → Fin n → ℝ) (v : Fin T → Fin m → ℝ) (β : Fin T → ℝ)
  (Φ : ℕ → ℕ → (Fin n → ℝ) → Fin n → ℝ)

/-- The scan's state after the first p steps, as `Ops.deltaRuleScan` folds it. -/
def stateAfter (p : ℕ) : Fin n → Fin m → ℝ :=
  ((List.finRange T).take p).foldl
    (fun state s => Ops.deltaRuleStep true (k s) (v s) (α s) (β s) state) fun _ _ => 0

lemma stateAfter_succ (p : ℕ) (hp : p < T) :
    stateAfter k α v β (p + 1) = Ops.deltaRuleStep true (k ⟨p, hp⟩) (v ⟨p, hp⟩) (α ⟨p, hp⟩) (β ⟨p, hp⟩)
      (stateAfter k α v β p) := by
  unfold stateAfter
  have hp' : p < (List.finRange T).length := by simpa using hp
  rw [List.take_add_one, List.foldl_append, List.getElem?_eq_getElem hp']
  simp

/-- A sum of rank-one terms carried by one transition. -/
lemma carry_sum (U : Fin T → ℝ) (y : Fin T → Fin n → ℝ) (a kk : Fin n → ℝ) (b : ℝ) (i : Fin n) :
    ∑ s, U s * (a i * y s i - b * kk i * ∑ l, kk l * (a l * y s l))
      = a i * ∑ s, U s * y s i - b * kk i * ∑ c, kk c * (a c * ∑ s, U s * y s c) := by
  have hl : ∑ c, kk c * (a c * ∑ s, U s * y s c) = ∑ s, U s * ∑ l, kk l * (a l * y s l) := by
    simp only [Finset.mul_sum]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun l _ => by ring
  rw [hl, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun s _ => by ring

variable (hΦ0 : ∀ t x, Φ t t x = x)
  (hΦ : ∀ (t : Fin T) (s : ℕ) (x : Fin n → ℝ), s ≤ t.val → Φ (t.val + 1) s x =
    fun i => α t i * Φ t.val s x i - β t * k t i * ∑ l, k t l * (α t l * Φ t.val s x l))

include hΦ0 hΦ in
/-- The unrolled state: the sum of the past writes, each carried by the later transitions. -/
lemma stateAfter_unroll (j : Fin m) : ∀ p, p ≤ T → ∀ i,
    stateAfter k α v β p i j = ∑ s : Fin T,
      (if s.val < p then β s * v s j else 0) * Φ p (s.val + 1) (k s) i := by
  intro p
  induction p with
  | zero =>
    intro _ i
    simp [stateAfter]
  | succ p ih =>
    intro hp i
    have hpt : p < T := hp
    rw [stateAfter_succ k α v β p hpt, Ops.deltaRuleStep_apply]
    simp only [if_true, ih hpt.le]
    have hΦ' : ∀ (s : ℕ) (x : Fin n → ℝ), s ≤ p → Φ (p + 1) s x =
        fun i => α ⟨p, hpt⟩ i * Φ p s x i - β ⟨p, hpt⟩ * k ⟨p, hpt⟩ i *
          ∑ l, k ⟨p, hpt⟩ l * (α ⟨p, hpt⟩ l * Φ p s x l) := fun s x hs => hΦ ⟨p, hpt⟩ s x hs
    have hsum : ∑ s : Fin T, (if s.val < p + 1 then β s * v s j else 0) * Φ (p + 1) (s.val + 1) (k s) i
        = ∑ s : Fin T, (if s.val < p then β s * v s j else 0) *
            (α ⟨p, hpt⟩ i * Φ p (s.val + 1) (k s) i - β ⟨p, hpt⟩ * k ⟨p, hpt⟩ i *
              ∑ l, k ⟨p, hpt⟩ l * (α ⟨p, hpt⟩ l * Φ p (s.val + 1) (k s) l))
          + β ⟨p, hpt⟩ * k ⟨p, hpt⟩ i * v ⟨p, hpt⟩ j := by
      rw [show β ⟨p, hpt⟩ * k ⟨p, hpt⟩ i * v ⟨p, hpt⟩ j
        = ∑ s : Fin T, if s = ⟨p, hpt⟩ then β ⟨p, hpt⟩ * k ⟨p, hpt⟩ i * v ⟨p, hpt⟩ j else 0 by simp,
        ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun s _ => ?_
      by_cases h1 : s.val < p
      · have hne : s ≠ ⟨p, hpt⟩ := fun h => by simp [h] at h1
        rw [if_pos (by omega), if_pos h1, if_neg hne, add_zero, hΦ' (s.val + 1) (k s) (by omega)]
      · by_cases h2 : s = ⟨p, hpt⟩
        · subst h2
          rw [if_pos (by simp), if_neg h1, if_pos rfl, zero_mul, zero_add]
          simp only [hΦ0]
          ring
        · have : ¬ s.val < p + 1 := by
            intro h
            exact h2 (Fin.ext (by simp only; omega))
          rw [if_neg this, if_neg h1, if_neg h2]
          simp
    rw [hsum, carry_sum]

include hΦ0 hΦ in
/-- The executed scan's read: the sum of the past writes' scores times the values. -/
lemma scan_read (q : Fin T → Fin n → ℝ) (t : Fin T) (j : Fin m) :
    Ops.deltaRuleScan true q k v α β t j =
      ∑ s : Fin T, if s ≤ t then β s * (∑ i, q t i * Φ (t.val + 1) (s.val + 1) (k s) i) * v s j else 0 := by
  have hle : ∀ s : Fin T, s ≤ t ↔ s.val < t.val + 1 := fun s => by
    rw [Fin.le_def]
    omega
  have hscan : Ops.deltaRuleScan true q k v α β t j
      = ∑ i, q t i * stateAfter k α v β (t.val + 1) i j := by
    simp only [Ops.deltaRuleScan, Ops.sumFin_eq_sum, stateAfter]
  rw [hscan]
  simp only [stateAfter_unroll k α v β Φ hΦ0 hΦ j (t.val + 1) t.isLt, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun s _ => ?_
  by_cases h : s ≤ t
  · rw [if_pos h, if_pos ((hle s).1 h)]
    simp only [Finset.sum_mul]
    exact Finset.sum_congr rfl fun i _ => by ring
  · rw [if_neg h, if_neg fun h' => h ((hle s).2 h')]
    simp

end Scan

end WriteErasure

end RecurrenceProofs

open RecurrenceProofs.WriteErasure

/-- The write-erasure telescoping of the executed erasing delta rule, and the bound it gives on the read's weights. -/
theorem write_erasure_telescope {T n m : ℕ} (q k : Fin T → Fin n → ℝ) (v : Fin T → Fin m → ℝ)
    (α : Fin T → Fin n → ℝ) (β : Fin T → ℝ) (Φ : ℕ → ℕ → (Fin n → ℝ) → Fin n → ℝ)
    (hΦ0 : ∀ t x, Φ t t x = x)
    (hΦ : ∀ (t : Fin T) (s : ℕ) (x : Fin n → ℝ), s ≤ t.val → Φ (t.val + 1) s x =
      fun i => α t i * Φ t.val s x i - β t * k t i * ∑ l, k t l * (α t l * Φ t.val s x l))
    (t : Fin T) :
    (∀ j, Ops.deltaRuleScan true q k v α β t j =
      ∑ s : Fin T, if s ≤ t then β s * (∑ i, q t i * Φ (t.val + 1) (s.val + 1) (k s) i) * v s j else 0) ∧
    ((∀ s i, |α s i| ≤ 1) →
      ∑ s : Fin T, (if s ≤ t then β s * (2 - β s * ∑ i, k s i ^ 2) *
          (∑ i, q t i * Φ (t.val + 1) (s.val + 1) (k s) i) ^ 2 else 0)
        + ∑ i, (∑ l, q t l * Φ (t.val + 1) 0 (Pi.single i 1) l) ^ 2 ≤ ∑ i, q t i ^ 2) ∧
    ((∀ s i, α s i = 1) →
      ∑ s : Fin T, (if s ≤ t then β s * (2 - β s * ∑ i, k s i ^ 2) *
          (∑ i, q t i * Φ (t.val + 1) (s.val + 1) (k s) i) ^ 2 else 0)
        + ∑ i, (∑ l, q t l * Φ (t.val + 1) 0 (Pi.single i 1) l) ^ 2 = ∑ i, q t i ^ 2) ∧
    (∀ C : ℝ, 0 ≤ C → (∀ s i, |α s i| ≤ 1) → (∀ s, 0 ≤ β s ∧ β s ≤ C * (2 - β s * ∑ i, k s i ^ 2)) →
      ∑ s : Fin T, (if s ≤ t then (β s * ∑ i, q t i * Φ (t.val + 1) (s.val + 1) (k s) i) ^ 2 else 0)
        ≤ C * ∑ i, q t i ^ 2) ∧
    (∀ b c : ℝ, (∀ s i, |α s i| ≤ 1) → (∀ s, β s = b ∧ ∑ i, k s i ^ 2 = c) → 0 < b * c → b * c < 2 →
      ∑ s : Fin T, (if s ≤ t then (β s * ∑ i, q t i * Φ (t.val + 1) (s.val + 1) (k s) i) ^ 2 else 0)
        ≤ b ^ 2 * c / (b * c * (2 - b * c)) * ∑ i, q t i ^ 2) ∧
    (∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] (V : Fin T → Fin m → Ω → ℝ)
      (j : Fin m) (ν2 : ℝ), (∀ s, MemLp (V s j) 2) → (∀ s s', s ≠ s' → ∫ ω, V s j ω * V s' j ω = 0) →
      (∀ s, ∫ ω, (V s j ω) ^ 2 = ν2) →
      ∫ ω, (Ops.deltaRuleScan true q k (fun s i => V s i ω) α β t j) ^ 2 = ν2 *
        ∑ s : Fin T, (if s ≤ t then (β s * ∑ i, q t i * Φ (t.val + 1) (s.val + 1) (k s) i) ^ 2 else 0) ∧
      ((∀ s i, |α s i| ≤ 1) → 0 ≤ ν2 → ∀ C : ℝ, 0 ≤ C →
        (∀ s, 0 ≤ β s ∧ β s ≤ C * (2 - β s * ∑ i, k s i ^ 2)) →
        ∫ ω, (Ops.deltaRuleScan true q k (fun s i => V s i ω) α β t j) ^ 2 ≤ ν2 * (C * ∑ i, q t i ^ 2))) := by
  have hle : ∀ s : Fin T, s ≤ t ↔ s.val < t.val + 1 := fun s => by
    rw [Fin.le_def]
    omega
  have hb : t.val + 1 ≤ T := t.isLt
  have hsurv : 0 ≤ survive Φ (t.val + 1) (q t) := Finset.sum_nonneg fun i _ => sq_nonneg _
  have hcap : ∀ C : ℝ, 0 ≤ C → (∀ s i, |α s i| ≤ 1) → (∀ s, 0 ≤ β s ∧ β s ≤ C * (2 - β s * ∑ i, k s i ^ 2)) →
      ∑ s : Fin T, (if s ≤ t then (β s * ∑ i, q t i * Φ (t.val + 1) (s.val + 1) (k s) i) ^ 2 else 0)
        ≤ C * ∑ i, q t i ^ 2 := by
    intro C hC hα hCs
    have h := telescope_le k α β Φ hΦ0 hΦ hα (t.val + 1) hb (q t)
    have hw : writes k β Φ (t.val + 1) (q t) ≤ ∑ i, q t i ^ 2 := by
      linarith
    calc ∑ s : Fin T, (if s ≤ t then (β s * ∑ i, q t i * Φ (t.val + 1) (s.val + 1) (k s) i) ^ 2 else 0)
        ≤ C * writes k β Φ (t.val + 1) (q t) := by
          rw [writes, Finset.mul_sum]
          refine Finset.sum_le_sum fun s _ => ?_
          by_cases hs : s ≤ t
          · rw [if_pos hs, if_pos ((hle s).1 hs)]
            have hx := mul_nonneg (mul_nonneg (hCs s).1 (sq_nonneg (∑ i, q t i * Φ (t.val + 1) (s.val + 1) (k s) i)))
              (sub_nonneg.2 (hCs s).2)
            nlinarith [hx]
          · rw [if_neg hs, if_neg fun h' => hs ((hle s).2 h')]
            simp
      _ ≤ C * ∑ i, q t i ^ 2 := mul_le_mul_of_nonneg_left hw hC
  refine ⟨fun j => ?_, fun hα => ?_, fun hα => ?_, hcap, fun b c hα hbk h0 h2 => ?_, ?_⟩
  · exact scan_read k α v β Φ hΦ0 hΦ q t j
  · have h := telescope_le k α β Φ hΦ0 hΦ hα (t.val + 1) hb (q t)
    simpa only [writes, survive, ← hle] using h
  · have h := telescope_eq k α β Φ hΦ0 hΦ hα (t.val + 1) hb (q t)
    simpa only [writes, survive, ← hle] using h
  · have hc0 : 0 ≤ c := by
      obtain ⟨_, hc⟩ := hbk t
      rw [← hc]
      exact Finset.sum_nonneg fun i _ => sq_nonneg _
    have hbp : 0 < b := by
      by_contra hneg
      nlinarith [mul_nonneg (neg_nonneg.2 (not_lt.1 hneg)) hc0]
    have hcp : 0 < c := by
      by_contra hneg
      nlinarith [mul_nonneg hbp.le (neg_nonneg.2 (not_lt.1 hneg))]
    have h2' : 0 < 2 - b * c := by linarith
    have hCe : b ^ 2 * c / (b * c * (2 - b * c)) * (2 - b * c) = b := by
      field_simp
    have hC0 : 0 ≤ b ^ 2 * c / (b * c * (2 - b * c)) :=
      div_nonneg (mul_nonneg (sq_nonneg b) hc0) (mul_nonneg h0.le h2'.le)
    refine hcap _ hC0 hα fun s => ?_
    obtain ⟨h1, h3⟩ := hbk s
    rw [h1, h3, hCe]
    exact ⟨hbp.le, le_rfl⟩
  · intro Ω _ _ V j ν2 hL2 horth hvar
    have hread : ∀ ω, Ops.deltaRuleScan true q k (fun s i => V s i ω) α β t j = ∑ s : Fin T, V s j ω *
        (if s ≤ t then β s * ∑ i, q t i * Φ (t.val + 1) (s.val + 1) (k s) i else 0) := by
      intro ω
      rw [scan_read k α (fun s i => V s i ω) β Φ hΦ0 hΦ q t j]
      refine Finset.sum_congr rfl fun s _ => ?_
      split_ifs
      · ring
      · simp
    have hmom : ∫ ω, (Ops.deltaRuleScan true q k (fun s i => V s i ω) α β t j) ^ 2 = ν2 *
        ∑ s : Fin T, (if s ≤ t then (β s * ∑ i, q t i * Φ (t.val + 1) (s.val + 1) (k s) i) ^ 2 else 0) := by
      have h2 : ∫ ω, (∑ s : Fin T, V s j ω *
          (if s ≤ t then β s * ∑ i, q t i * Φ (t.val + 1) (s.val + 1) (k s) i else 0)) ^ 2
          = ∑ s : Fin T, (if s ≤ t then β s * ∑ i, q t i * Φ (t.val + 1) (s.val + 1) (k s) i else 0) ^ 2 *
            ∫ ω, (V s j ω) ^ 2 :=
        RecurrenceProofs.sum_sq_integral (fun s => V s j) _ hL2 horth
      simp only [hread]
      rw [h2]
      simp only [hvar]
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun s _ => by split_ifs <;> simp [mul_comm]
    exact ⟨hmom, fun hα hν C hC hCs => by
      rw [hmom]
      exact mul_le_mul_of_nonneg_left (hcap C hC hα hCs) hν⟩

end TensorEngine
