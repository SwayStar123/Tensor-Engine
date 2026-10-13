/- SGD with momentum (the identity structure, claims `sgd_momentum`): the step is lr times the momentum buffer, a
   linear function of the gradients, so its action is NOT bounded without bounding the gradients. What the engine's
   "aligned" gain n² needs is exactly this: for every draw, the gradient matrices (every step of the history) have
   mean-square entries at most γ (ΣΣ g² ≤ m n γ), the gradient's own scale; then the step and the grown part have
   Frobenius norm at most (steps)² ηm √(m n γ) and act with the worst-case gain n² and entry scale ~ ηm² γ.
   The "independent" gain n (CLT) needs more (independent mean-zero rows: `updateAction_independent`, not a bound). -/
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.UpdateActions.Entries

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Actions

open Exp Claims

variable {A : Finset String} {r : String → ℝ}
variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

/-- The executed SGD momentum buffer after s steps (zero-initialised): m_{s+1} = b m_s + g_s. -/
def sgdBuf (b : ℝ) (g : ℕ → ℝ) : ℕ → ℝ
  | 0 => 0
  | s + 1 => b * sgdBuf b g s + g s

/-- The buffer is the weighted sum Σ_{k<s} b^(s-1-k) g_k (claims.SGD_MOMENTUM). -/
theorem sgdBuf_eq (b : ℝ) (g : ℕ → ℝ) (s : ℕ) : sgdBuf b g s = ∑ k ∈ Finset.range s, b ^ (s - 1 - k) * g k := by
  induction s with
  | zero => simp [sgdBuf]
  | succ s ih =>
    rw [sgdBuf, ih, Finset.sum_range_succ, Finset.mul_sum]
    simp only [Nat.sub_self, Nat.sub_zero, pow_zero, one_mul, Nat.add_sub_cancel]
    congr 1
    refine Finset.sum_congr rfl fun k hk => ?_
    have : s - k = (s - 1 - k) + 1 := by
      have := Finset.mem_range.1 hk
      omega
    rw [this, pow_succ]; ring

/-- (Σ_{k<s} b^(s-1-k) g_k)² ≤ s Σ_{k<s} g_k² for 0 ≤ b ≤ 1. -/
theorem sgdBuf_sq_le {b : ℝ} (hb0 : 0 ≤ b) (hb1 : b ≤ 1) (g : ℕ → ℝ) (s : ℕ) :
    sgdBuf b g s ^ 2 ≤ s * ∑ k ∈ Finset.range s, g k ^ 2 := by
  rw [sgdBuf_eq]
  calc (∑ k ∈ Finset.range s, b ^ (s - 1 - k) * g k) ^ 2
      ≤ (Finset.range s).card * ∑ k ∈ Finset.range s, (b ^ (s - 1 - k) * g k) ^ 2 := sq_sum_le_card_mul_sum_sq
    _ ≤ s * ∑ k ∈ Finset.range s, g k ^ 2 := by
        rw [Finset.card_range]
        refine mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun k _ => ?_) (Nat.cast_nonneg _)
        have h2 : (b ^ (s - 1 - k)) ^ 2 ≤ 1 := pow_le_one₀ (pow_nonneg hb0 _) (pow_le_one₀ hb0 hb1)
        calc (b ^ (s - 1 - k) * g k) ^ 2 = (b ^ (s - 1 - k)) ^ 2 * g k ^ 2 := by ring
          _ ≤ 1 * g k ^ 2 := mul_le_mul_of_nonneg_right h2 (sq_nonneg _)
          _ = g k ^ 2 := one_mul _

/-- The Frobenius norm of the momentum buffer of matrix-valued gradients: ΣΣ (buf_s)² ≤ s² m n γ when every
    gradient matrix of the history has ΣΣ g² ≤ m n γ. -/
theorem frobenius_sgdBuf {m n : ℕ} {b : ℝ} (hb0 : 0 ≤ b) (hb1 : b ≤ 1) (g : Fin m → Fin n → ℕ → ℝ) (γ : ℝ) (s : ℕ)
    (hg : ∀ k, k < s → ∑ i, ∑ j, g i j k ^ 2 ≤ m * n * γ) :
    ∑ i, ∑ j, sgdBuf b (g i j) s ^ 2 ≤ (s : ℝ) ^ 2 * (m * n * γ) := by
  have hswap : ∑ i, ∑ j, ∑ k ∈ Finset.range s, g i j k ^ 2 = ∑ k ∈ Finset.range s, ∑ i, ∑ j, g i j k ^ 2 := by
    calc ∑ i, ∑ j, ∑ k ∈ Finset.range s, g i j k ^ 2 = ∑ i, ∑ k ∈ Finset.range s, ∑ j, g i j k ^ 2 :=
          Finset.sum_congr rfl fun i _ => Finset.sum_comm
      _ = _ := Finset.sum_comm
  calc ∑ i, ∑ j, sgdBuf b (g i j) s ^ 2
      ≤ ∑ i, ∑ j, (s : ℝ) * ∑ k ∈ Finset.range s, g i j k ^ 2 :=
        Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => sgdBuf_sq_le hb0 hb1 _ s
    _ = (s : ℝ) * ∑ k ∈ Finset.range s, ∑ i, ∑ j, g i j k ^ 2 := by
        simp only [← Finset.mul_sum]
        rw [hswap]
    _ ≤ (s : ℝ) * ∑ _k ∈ Finset.range s, ((m : ℝ) * n * γ) :=
        mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun k hk => hg k (Finset.mem_range.1 hk)) (Nat.cast_nonneg _)
    _ = (s : ℝ) ^ 2 * (m * n * γ) := by simp [sq, mul_assoc]

/-- **SGD with momentum: the step and the grown part act at most with the aligned gain, given the gradients'
    scale.** The step at count t ≥ 1 is ΔW = −η_t · (momentum buffer of the gradient history g_0, …, g_{t-1}), the
    grown part G = −Σ_{1 ≤ s < t} η_s · buffer_s, |η_s| ≤ ηm, 0 ≤ momentum ≤ 1. Hypothesis on the gradients, for every
    draw (the gradient's own scale, not an expectation): every gradient matrix has ΣΣ g² ≤ m n γ. Then the `actions`
    field holds with Gq = n² and qmu ~ t² ηm² γ (`hmu`: ηm² γ has the scale μ, learning rate times gradient). -/
theorem actions_of_sgd {m nn : ℝ → ℕ} (L : LinLayer Ω m nn) (X : ∀ N, Ω N → Fin (nn N) → ℝ)
    (DX : Fin 3 → ∀ N, Ω N → Fin (nn N) → ℝ) {μ gr : Exp} {gs : List Exp}
    (hm : ∀ N, 0 < m N) (hn : ∀ N, 0 < nn N)
    (hX2 : ∀ N j, MemLp (fun ω => X N ω j) 2) (hD2 : ∀ c N j, MemLp (fun ω => DX c N ω j) 2)
    (hW2 : ∀ N i j, MemLp (L.W0 N i j) 2)
    (hindD : ∀ c N i, IndepFun (fun ω j => L.W0 N i j ω) (fun ω j => DX c N ω j))
    (hΔm : ∀ N i j, AEStronglyMeasurable (fun ω => L.ΔW N ω i j) volume)
    (hGm : ∀ N i j, AEStronglyMeasurable (fun ω => L.G N ω i j) volume)
    {b : ℝ} (hb0 : 0 ≤ b) (hb1 : b ≤ 1) (g : ∀ N, Ω N → Fin (m N) → Fin (nn N) → ℕ → ℝ) (γ : ℝ → ℝ)
    (hγ : Nonneg γ) (t : ℕ) (ht : 1 ≤ t)
    (hg : ∀ N ω k, k < t → ∑ i, ∑ j, g N ω i j k ^ 2 ≤ m N * nn N * γ N)
    (η : ℕ → ℝ → ℝ) (ηm : ℝ → ℝ) (hη : ∀ s, 1 ≤ s → s ≤ t → ∀ N, |η s N| ≤ ηm N)
    (hΔ : ∀ N ω i j, L.ΔW N ω i j = -(η t N) * sgdBuf b (g N ω i j) t)
    (hG : ∀ N ω i j, L.G N ω i j = -∑ s ∈ Finset.Ico 1 t, η s N * sgdBuf b (g N ω i j) s)
    (hmu : Upper A r (fun N => ηm N ^ 2 * γ N) μ) (hgr : Upper A r (fun N => ηm N ^ 2 * γ N) gr)
    (hgs : UpperSum A r (fun N => (nn N : ℝ) ^ 2) gs) :
    ActionsField L A r X DX μ gr gs := by
  set Tg : ℝ := max 1 ((t : ℝ) - 1) with hTg
  have hT : 1 ≤ Tg := le_max_left _ _
  have hle : ((t : ℝ) - 1) ≤ Tg := le_max_right _ _
  have hη0 : 0 ≤ ((t : ℝ) - 1) := by
    rcases eq_or_lt_of_le ht with h | h
    · rw [← h]; simp
    · have : (1 : ℝ) < t := by exact_mod_cast h
      linarith
  have hsq : ∀ s, 1 ≤ s → s ≤ t → ∀ N, (η s N) ^ 2 ≤ ηm N ^ 2 := fun s h1 h2 N => by
    calc (η s N) ^ 2 = |η s N| ^ 2 := (sq_abs _).symm
      _ ≤ ηm N ^ 2 := pow_le_pow_left₀ (abs_nonneg _) (hη s h1 h2 N) 2
  have hq0 : Nonneg (fun N => (t : ℝ) ^ 2 * (ηm N ^ 2 * γ N)) := fun N hN =>
    mul_nonneg (sq_nonneg _) (mul_nonneg (sq_nonneg _) (hγ N hN))
  -- the buffers' Frobenius norms
  have hbuf : ∀ N ω s, s ≤ t → ∑ i, ∑ j, sgdBuf b (g N ω i j) s ^ 2 ≤ (s : ℝ) ^ 2 * (m N * nn N * γ N) :=
    fun N ω s hs => frobenius_sgdBuf hb0 hb1 (g N ω) (γ N) s fun k hk => hg N ω k (lt_of_lt_of_le hk hs)
  refine actions_of_frobenius L X DX hm hn hX2 hD2 hW2 hindD hΔm hGm (fun N => (t : ℝ) ^ 2 * (ηm N ^ 2 * γ N))
    Tg hT hq0 (fun N ω => ?_) (fun N ω => ?_) (upper_cmul (sq_nonneg _) hmu) (upper_cmul (sq_nonneg _) hgr) hgs
  · calc ∑ i, ∑ j, L.ΔW N ω i j ^ 2 = ∑ i, ∑ j, (η t N) ^ 2 * sgdBuf b (g N ω i j) t ^ 2 :=
          Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by rw [hΔ, neg_mul, neg_sq, mul_pow]
      _ = (η t N) ^ 2 * ∑ i, ∑ j, sgdBuf b (g N ω i j) t ^ 2 := by
          simp only [Finset.mul_sum]
      _ ≤ ηm N ^ 2 * ((t : ℝ) ^ 2 * (m N * nn N * γ N)) :=
          mul_le_mul (hsq t ht le_rfl N) (hbuf N ω t le_rfl) (Finset.sum_nonneg fun _ _ =>
            Finset.sum_nonneg fun _ _ => sq_nonneg _) (sq_nonneg _)
      _ = m N * nn N * ((t : ℝ) ^ 2 * (ηm N ^ 2 * γ N)) := by ring
  · have hmng : 0 ≤ (m N : ℝ) * nn N * γ N :=
      le_trans (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _) (hg N ω 0 (by omega))
    have hpt : ∀ i j, L.G N ω i j ^ 2
        ≤ ((t : ℝ) - 1) * ∑ s ∈ Finset.Ico 1 t, (ηm N ^ 2) * sgdBuf b (g N ω i j) s ^ 2 := fun i j => by
      rw [hG N ω i j, neg_sq]
      calc (∑ s ∈ Finset.Ico 1 t, η s N * sgdBuf b (g N ω i j) s) ^ 2
          ≤ (Finset.Ico 1 t).card * ∑ s ∈ Finset.Ico 1 t, (η s N * sgdBuf b (g N ω i j) s) ^ 2 :=
            sq_sum_le_card_mul_sum_sq
        _ ≤ ((t : ℝ) - 1) * ∑ s ∈ Finset.Ico 1 t, (ηm N ^ 2) * sgdBuf b (g N ω i j) s ^ 2 := by
            rw [Nat.card_Ico, Nat.cast_sub ht, Nat.cast_one]
            refine mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun s hs => ?_) hη0
            obtain ⟨h1, h2⟩ := Finset.mem_Ico.1 hs
            rw [mul_pow]
            exact mul_le_mul_of_nonneg_right (hsq s h1 h2.le N) (sq_nonneg _)
    have hP : 0 ≤ (t : ℝ) ^ 2 * ηm N ^ 2 * ((m N : ℝ) * nn N * γ N) :=
      mul_nonneg (mul_nonneg (sq_nonneg _) (sq_nonneg _)) hmng
    have hc : ((t : ℝ) - 1) ^ 2 ≤ Tg ^ 2 := pow_le_pow_left₀ hη0 hle 2
    have heswap : ∑ i, ∑ j, ∑ s ∈ Finset.Ico 1 t, (ηm N ^ 2) * sgdBuf b (g N ω i j) s ^ 2
        = ∑ s ∈ Finset.Ico 1 t, (ηm N ^ 2) * ∑ i, ∑ j, sgdBuf b (g N ω i j) s ^ 2 := by
      calc ∑ i, ∑ j, ∑ s ∈ Finset.Ico 1 t, (ηm N ^ 2) * sgdBuf b (g N ω i j) s ^ 2
          = ∑ i, ∑ s ∈ Finset.Ico 1 t, ∑ j, (ηm N ^ 2) * sgdBuf b (g N ω i j) s ^ 2 :=
            Finset.sum_congr rfl fun i _ => Finset.sum_comm
        _ = ∑ s ∈ Finset.Ico 1 t, ∑ i, ∑ j, (ηm N ^ 2) * sgdBuf b (g N ω i j) s ^ 2 := Finset.sum_comm
        _ = _ := by simp only [Finset.mul_sum]
    calc ∑ i, ∑ j, L.G N ω i j ^ 2
        ≤ ∑ i, ∑ j, ((t : ℝ) - 1) * ∑ s ∈ Finset.Ico 1 t, (ηm N ^ 2) * sgdBuf b (g N ω i j) s ^ 2 :=
          Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => hpt i j
      _ = ((t : ℝ) - 1) * ∑ i, ∑ j, ∑ s ∈ Finset.Ico 1 t, (ηm N ^ 2) * sgdBuf b (g N ω i j) s ^ 2 := by
          simp only [Finset.mul_sum]
      _ = ((t : ℝ) - 1) * ∑ s ∈ Finset.Ico 1 t, (ηm N ^ 2) * ∑ i, ∑ j, sgdBuf b (g N ω i j) s ^ 2 := by
          rw [heswap]
      _ ≤ ((t : ℝ) - 1) * ∑ _s ∈ Finset.Ico 1 t, (ηm N ^ 2) * ((t : ℝ) ^ 2 * (m N * nn N * γ N)) := by
          refine mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun s hs => ?_) hη0
          obtain ⟨h1, h2⟩ := Finset.mem_Ico.1 hs
          have hs' : (s : ℝ) ^ 2 ≤ (t : ℝ) ^ 2 := pow_le_pow_left₀ (Nat.cast_nonneg _) (by exact_mod_cast h2.le) 2
          exact mul_le_mul_of_nonneg_left ((hbuf N ω s h2.le).trans (mul_le_mul_of_nonneg_right hs' hmng))
            (sq_nonneg _)
      _ = ((t : ℝ) - 1) ^ 2 * ((t : ℝ) ^ 2 * ηm N ^ 2 * ((m N : ℝ) * nn N * γ N)) := by
          rw [Finset.sum_const, Nat.card_Ico, nsmul_eq_mul, Nat.cast_sub ht]; push_cast; ring
      _ ≤ Tg ^ 2 * ((t : ℝ) ^ 2 * ηm N ^ 2 * ((m N : ℝ) * nn N * γ N)) := mul_le_mul_of_nonneg_right hc hP
      _ = m N * nn N * (Tg ^ 2 * ((t : ℝ) ^ 2 * (ηm N ^ 2 * γ N))) := by ring

end TensorEngine.Rules.Actions
