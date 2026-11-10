/- Head shares (`claims/head_scores.py`): a head maximum over a positive head mean bounds every share, and shares of
   q, k, v and their changes at most β give the per-head conditions `HeadSup` of the trained attention block. -/
import Mathlib.Tactic.FinCases
import TensorEngine.Proofs.TrainedAttention.Quant2Basic
import TensorEngine.Proofs.TrainedAttention.QuantClaims

open Finset

namespace TensorEngine.HeadScores

open Rules Rules.TrainedAttn Ops

/-- A head maximum c over a head mean at least μ > 0 bounds every head's share by c / μ. -/
theorem share_le {H : ℕ} (D : Fin H → ℝ) (c μ : ℝ) (hμ : 0 < μ) (hc : ∀ h, D h ≤ c)
    (hmean : μ ≤ (∑ h, D h) / H) (h : Fin H) : D h ≤ c / μ * ((∑ h', D h') / H) := by
  have hH : (0 : ℝ) < H := by exact_mod_cast Fin.pos h
  have hm : (∑ h', D h') / H ≤ c := by
    rw [div_le_iff₀ hH]
    calc ∑ h', D h' ≤ ∑ _h' : Fin H, c := Finset.sum_le_sum fun h' _ => hc h'
      _ = c * H := by rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_comm]
  calc D h ≤ c := hc h
    _ = c / μ * μ := by field_simp
    _ ≤ c / μ * ((∑ h', D h') / H) := mul_le_mul_of_nonneg_left hmean (div_nonneg (by linarith) hμ.le)

/-- The same for a vector of H heads of D coordinates: the head mean of the squared norms is D·ms. -/
theorem headSq_share_le {H D : ℕ} (x : Fin (H * D) → ℝ) (c μ : ℝ) (hμ : 0 < μ) (hc : ∀ h, headSq x h ≤ c)
    (hmean : μ ≤ D * meanSquare (H * D) x) (h : Fin H) : headSq x h ≤ c / μ * D * meanSquare (H * D) x := by
  have hH : (H : ℝ) ≠ 0 := by exact_mod_cast (Fin.pos h).ne'
  have hm : (∑ h', headSq x h') / H = D * meanSquare (H * D) x := by
    rw [sum_headSq_ms]
    push_cast
    field_simp
  rw [mul_assoc, ← hm]
  exact share_le (headSq x) c μ hμ hc (hm ▸ hmean) h

/-- Every head's share of q, k, v and of their changes (its squared norm over the head mean D·ms) is at most β. -/
structure ShareSup (β : ℝ) {V H D T : ℕ} (I : Inst V H D T) : Prop where
  hq : ∀ hd, headSq I.q hd ≤ β * D * meanSquare (H * D) I.q
  hk : ∀ s hd, headSq (I.k s) hd ≤ β * D * meanSquare (H * D) (I.k s)
  hv : ∀ s hd, headSq (I.v s) hd ≤ β * D * meanSquare (H * D) (I.v s)
  hdq : ∀ c hd, headSq (I.dq c) hd ≤ β * D * meanSquare (H * D) (I.dq c)
  hdk : ∀ c s hd, headSq (I.dk c s) hd ≤ β * D * meanSquare (H * D) (I.dk c s)
  hdv : ∀ c s hd, headSq (I.dv c s) hd ≤ β * D * meanSquare (H * D) (I.dv c s)

/-- No head exceeds H times the mean: every realisation has shares at most H. -/
theorem shareSup_card {V H D T : ℕ} (I : Inst V H D T) : ShareSup H I := by
  have h : ∀ (x : Fin (H * D) → ℝ) hd, headSq x hd ≤ H * D * meanSquare (H * D) x := fun x hd => by
    have := headSq_le_total x hd
    rwa [← sum_headSq, sum_headSq_ms, Nat.cast_mul] at this
  exact ⟨h _, fun _ => h _, fun _ => h _, fun _ => h _, fun _ _ => h _, fun _ _ => h _⟩

/-- **Shares at most β give the per-head conditions** of a realisation satisfying `Cond`, with the prefix's
    mean-square bounds. -/
theorem headSup_of_shares (A : Finset String) (r : String → ℝ) (p : Par) (V H D T : ℝ → ℕ) (N β : ℝ)
    (hNW : 0 < NW A r N) (I : Inst (V N) (H N) (D N) (T N)) (hC : Cond p N I) (hβ : 0 ≤ β)
    (hS : ShareSup β I) : HeadSup β (q3 A r p V H D) (q4 A r p V H D) (q5 A r p V H D) N I := by
  obtain ⟨-, -, hq, hk, hv⟩ := prefix_chain A r p V H D T N hNW I hC
  have f : ∀ (x : Fin (H N * D N) → ℝ) (B : ℝ) hd, headSq x hd ≤ β * D N * meanSquare (H N * D N) x →
      meanSquare (H N * D N) x ≤ B → headSq x hd ≤ β * D N * B := fun x B hd h1 h2 =>
    h1.trans (mul_le_mul_of_nonneg_left h2 (mul_nonneg hβ (Nat.cast_nonneg _)))
  exact ⟨fun hd => f _ _ hd (hS.hq hd) hq.1, fun s hd => f _ _ hd (hS.hk s hd) (hk s).1,
    fun s hd => f _ _ hd (hS.hv s hd) (hv s).1, fun c hd => f _ _ hd (hS.hdq c hd) (hq.2 c),
    fun c s hd => f _ _ hd (hS.hdk c s hd) ((hk s).2 c), fun c s hd => f _ _ hd (hS.hdv c s hd) ((hv s).2 c)⟩

/-- Nondegenerate witness: head values 1, 3 with maximum 3 and mean 2: head 1's share 3 / 2 attains c / μ. -/
theorem share_witness : (∀ h, (![1, 3] : Fin 2 → ℝ) h ≤ 3) ∧ (2 : ℝ) ≤ (∑ h, (![1, 3] : Fin 2 → ℝ) h) / 2 ∧
    (![1, 3] : Fin 2 → ℝ) 1 = 3 / 2 * ((∑ h, (![1, 3] : Fin 2 → ℝ) h) / 2) := by
  refine ⟨fun h => ?_, ?_, ?_⟩
  · fin_cases h <;> norm_num
  · norm_num [Fin.sum_univ_two]
  · norm_num [Fin.sum_univ_two]

end TensorEngine.HeadScores
