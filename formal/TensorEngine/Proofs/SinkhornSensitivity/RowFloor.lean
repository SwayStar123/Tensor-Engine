import TensorEngine.Proofs.StreamMix

/-! Entry bounds for row normalization of an executed Sinkhorn mixer. -/

namespace TensorEngine.SinkhornSensitivity

open scoped BigOperators

/-- Entrywise floors pass explicitly through a row normalization. -/
theorem rows_floor_bridge {n : ℕ} (ε ℓ u : ℝ) (X : Fin n → Fin n → ℝ)
    (hε : 0 ≤ ε) (hℓ : 0 < ℓ) (hX : ∀ i j, ℓ / n ≤ X i j ∧ X i j ≤ u / n) :
    ∀ i j, ℓ / (n * (u + ε)) ≤ Ops.sinkhornRows ε X i j ∧
      Ops.sinkhornRows ε X i j ≤ u / (n * (ℓ + ε)) := by
  intro i j
  have hn : 0 < n := by
    by_contra hz
    have : n = 0 := Nat.eq_zero_of_not_pos hz
    subst n
    exact Fin.elim0 i
  have hrs_lo : ℓ ≤ ∑ k, X i k := by
    calc
      ℓ = ∑ _k : Fin n, ℓ / n := by
        rw [Finset.sum_const, Finset.card_fin, nsmul_eq_mul]
        field_simp
      _ ≤ ∑ k, X i k := Finset.sum_le_sum fun k _ => (hX i k).1
  have hrs_hi : ∑ k, X i k ≤ u := by
    calc
      ∑ k, X i k ≤ ∑ _k : Fin n, u / n := Finset.sum_le_sum fun k _ => (hX i k).2
      _ = u := by
        rw [Finset.sum_const, Finset.card_fin, nsmul_eq_mul]
        field_simp
  have hdenlo : 0 < (∑ k, X i k) + ε := by linarith
  have hud : 0 < u + ε := by linarith
  have hld : 0 < ℓ + ε := by linarith
  rw [Ops.sinkhornRows_apply]
  constructor
  · apply (div_le_div_iff₀ (mul_pos (by positivity) hud) hdenlo).2
    have hij := (hX i j).1
    have hn' : (0 : ℝ) < n := by positivity
    rw [div_le_iff₀ hn'] at hij
    nlinarith
  · apply (div_le_div_iff₀ hdenlo (mul_pos (by positivity) hld)).2
    have hij := (hX i j).2
    have hn' : (0 : ℝ) < n := by positivity
    rw [le_div_iff₀ hn'] at hij
    nlinarith

/-- The executed Sinkhorn floor remains quantitative after one further row step. -/
theorem sinkhorn_rows_floor {n : ℕ} (iters : ℕ) (ε H : ℝ) (Z : Fin n → Fin n → ℝ)
    (hn : 1 ≤ n) (hZ : ∀ i j, |Z i j| ≤ H) (hε : 0 ≤ ε)
    (hsmall : 4 * Real.exp (8 * H) * ε ≤ 1) :
    ∀ i j, 1 / (9 * Real.exp (8 * H) ^ 2 * n) ≤ Ops.sinkhornRows ε (Ops.sinkhorn iters ε Z) i j ∧
      Ops.sinkhornRows ε (Ops.sinkhorn iters ε Z) i j ≤ 8 * Real.exp (8 * H) ^ 2 / n := by
  let E := Real.exp (8 * H)
  have hE : 0 < E := Real.exp_pos _
  have hεE : ε ≤ 1 / (4 * E) := by
    rw [le_div_iff₀ (by positivity)]
    simpa [E, mul_comm, mul_left_comm, mul_assoc] using hsmall
  have hH : 0 ≤ H := by
    let i₀ : Fin n := ⟨0, hn⟩
    exact (abs_nonneg (Z i₀ i₀)).trans (hZ i₀ i₀)
  have hEone : 1 ≤ E := by
    simpa only [E, Real.exp_zero] using Real.exp_le_exp.mpr (by linarith : 0 ≤ 8 * H)
  have hentries : ∀ i j, 1 / (4 * E) / n ≤ Ops.sinkhorn iters ε Z i j ∧
      Ops.sinkhorn iters ε Z i j ≤ (2 * E) / n := by
    simpa only [E, div_div] using
      (sinkhorn_entries_uniform iters ε H Z hn hZ hε hsmall)
  have hbridge := rows_floor_bridge ε (1 / (4 * E)) (2 * E)
    (Ops.sinkhorn iters ε Z) hε (by positivity) hentries
  intro i j
  have hb := hbridge i j
  constructor
  · calc
      1 / (9 * Real.exp (8 * H) ^ 2 * n) =
          (1 / (4 * E)) / (n * ((9 / 4) * E)) := by
            simp only [E]
            field_simp
      _ ≤ (1 / (4 * E)) / (n * (2 * E + ε)) := by
        have hden : 2 * E + ε ≤ (9 / 4) * E := by
          have hEinv : 1 / (4 * E) ≤ E / 4 := by
            rw [div_le_div_iff₀ (by positivity) (by positivity)]
            nlinarith
          linarith
        exact div_le_div_of_nonneg_left (by positivity)
          (mul_pos (by positivity) (add_pos_of_pos_of_nonneg (by positivity) hε))
          (mul_le_mul_of_nonneg_left hden (by positivity))
      _ ≤ Ops.sinkhornRows ε (Ops.sinkhorn iters ε Z) i j := hb.1
  · calc
      Ops.sinkhornRows ε (Ops.sinkhorn iters ε Z) i j ≤
          (2 * E) / (n * (1 / (4 * E) + ε)) := hb.2
      _ ≤ 8 * Real.exp (8 * H) ^ 2 / n := by
        have hden : 0 < n * (1 / (4 * E) + ε) := by positivity
        rw [div_le_iff₀ hden]
        have hn' : (0 : ℝ) < n := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hn)
        simp only [E]
        field_simp
        nlinarith [Real.exp_pos (8 * H)]


end TensorEngine.SinkhornSensitivity
