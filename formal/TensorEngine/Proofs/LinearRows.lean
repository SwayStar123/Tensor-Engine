/- `linear_lookup_rows` (area Linear): a lookup row's mean-loss gradient under the executed weight VJP; kept apart
   from `Proofs/Linear.lean` so that the rule model's `param_activation` link does not depend on the linear limits. -/
import Mathlib.Algebra.Order.Chebyshev
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import TensorEngine.Generated.Linear
import TensorEngine.OpsReal

namespace TensorEngine

open Ops

/-- Row t of the weight VJP of one-hot inputs: k times the sum of the holding uses' δ. -/
theorem linearWeightVjp_single_row {m V U : ℕ} (k : ℝ) (ids : Fin U → Fin V) (δ : Fin U → Fin m → ℝ) (i : Fin m)
    (t : Fin V) :
    Ops.linearWeightVjp k δ (fun u => (Pi.single (ids u) (1 : ℝ) : Fin V → ℝ)) i t =
      k * ∑ u ∈ Finset.univ.filter (fun u => ids u = t), δ u i := by
  rw [linearWeightVjp_apply, Finset.sum_filter]
  congr 1
  refine Finset.sum_congr rfl fun u _ => ?_
  by_cases h : ids u = t
  · simp [h]
  · simp [h, Ne.symm h]

theorem linear_lookup_rows_identity_holds : linear_lookup_rows_identity := by
  intro m V U k B ids g c hc
  have hrow : ∀ i t, Ops.linearWeightVjp k (fun u i' => g u i' / (U : ℝ))
      (fun u => (Pi.single (ids u) (1 : ℝ) : Fin V → ℝ)) i t =
      k * ((∑ u ∈ Finset.univ.filter (fun u => ids u = t), g u i) / (U : ℝ)) := fun i t => by
    rw [linearWeightVjp_single_row, Finset.sum_div]
  have hcU : ∀ t, c t ≤ U := fun t => by
    rw [hc t]
    simpa using Finset.card_filter_le (Finset.univ : Finset (Fin U)) (fun u => ids u = t)
  refine ⟨hrow, fun hB t => ?_, ?_, fun t ht => ?_, fun hinj t => ?_⟩
  · set S := Finset.univ.filter (fun u => ids u = t)
    have hS : (S.card : ℝ) = c t := by rw [hc t]
    simp only [hrow]
    rcases Nat.eq_zero_or_pos m with hm | hm
    · subst hm
      simp only [Finset.univ_eq_empty, Finset.sum_empty, CharP.cast_eq_zero, div_zero]
      rcases S.eq_empty_or_nonempty with he | ⟨u, -⟩
      · simp [← hS, he]
      · have := hB u
        simp only [Finset.univ_eq_empty, Finset.sum_empty, CharP.cast_eq_zero, div_zero] at this
        positivity
    have hm' : (0 : ℝ) < m := by exact_mod_cast hm
    have hg : ∀ u, ∑ i, g u i ^ 2 ≤ m * B := fun u => by
      have := hB u
      rwa [div_le_iff₀ hm', mul_comm] at this
    -- Cauchy–Schwarz over the holding uses, then each use's mean square ≤ B
    have key : ∑ i, (∑ u ∈ S, g u i) ^ 2 ≤ (S.card : ℝ) * (S.card * (m * B)) := by
      calc ∑ i, (∑ u ∈ S, g u i) ^ 2 ≤ ∑ i, (S.card : ℝ) * ∑ u ∈ S, g u i ^ 2 :=
            Finset.sum_le_sum fun i _ => sq_sum_le_card_mul_sum_sq
        _ = (S.card : ℝ) * ∑ u ∈ S, ∑ i, g u i ^ 2 := by rw [← Finset.mul_sum, Finset.sum_comm]
        _ ≤ (S.card : ℝ) * ∑ _u ∈ S, m * B :=
            mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun u _ => hg u) (Nat.cast_nonneg _)
        _ = (S.card : ℝ) * (S.card * (m * B)) := by rw [Finset.sum_const, nsmul_eq_mul]
    have hexp : ∑ i, (k * ((∑ u ∈ S, g u i) / (U : ℝ))) ^ 2 =
        k ^ 2 / (U : ℝ) ^ 2 * ∑ i, (∑ u ∈ S, g u i) ^ 2 := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun i _ => by ring
    rw [hexp, div_le_iff₀ hm', ← hS]
    calc k ^ 2 / (U : ℝ) ^ 2 * ∑ i, (∑ u ∈ S, g u i) ^ 2
        ≤ k ^ 2 / (U : ℝ) ^ 2 * ((S.card : ℝ) * (S.card * (m * B))) :=
          mul_le_mul_of_nonneg_left key (by positivity)
      _ = ((S.card : ℝ) / (U : ℝ)) ^ 2 * (k ^ 2 * B) * m := by ring
  · simp only [hc]
    exact (Finset.card_eq_sum_card_fiberwise (f := ids) (fun _ _ => Finset.mem_univ _)).symm.trans
      (by simp)
  · have hU : (0 : ℝ) < U := by exact_mod_cast lt_of_lt_of_le ht (hcU t)
    refine ⟨div_le_div_of_nonneg_right (by exact_mod_cast ht) hU.le, ?_⟩
    rw [div_le_one hU]
    exact_mod_cast hcU t
  · have h1 : c t ≤ 1 := by
      rw [hc t]
      refine Finset.card_le_one.mpr fun a ha b hb => hinj ?_
      simp only [Finset.mem_filter] at ha hb
      rw [ha.2, hb.2]
    exact div_le_div_of_nonneg_right (by exact_mod_cast h1) (Nat.cast_nonneg _)

/-- A bound by either alternative is a bound by their max (N ≥ 1, the bound nonnegative). -/
theorem le_rpow_max_of_or {N C ρ a b : ℝ} (hN : 1 ≤ N) (hρ : 0 ≤ ρ)
    (h : ρ ≤ C * N ^ a ∨ ρ ≤ C * N ^ b) : ρ ≤ C * N ^ max a b := by
  have hpos : ∀ x : ℝ, 0 < N ^ x := fun x => Real.rpow_pos_of_pos (by linarith) x
  have hC : 0 ≤ C := by
    rcases h with h | h
    · by_contra hneg
      nlinarith [hpos a]
    · by_contra hneg
      nlinarith [hpos b]
  rcases h with h | h
  · exact h.trans (mul_le_mul_of_nonneg_left (Real.rpow_le_rpow_of_exponent_le hN (le_max_left _ _)) hC)
  · exact h.trans (mul_le_mul_of_nonneg_left (Real.rpow_le_rpow_of_exponent_le hN (le_max_right _ _)) hC)

theorem linear_lookup_rows_scaling_holds : linear_lookup_rows_scaling := by
  intro N s u C m V U k B ids g t hN hB hg h
  set c : Fin V → ℕ := fun t => (Finset.univ.filter (fun w => ids w = t)).card
  have hrow := (linear_lookup_rows_identity_holds m V U k B ids g c (fun _ => rfl)).2.1 hg t
  have hshare : 0 ≤ (c t : ℝ) / (U : ℝ) := by positivity
  have hmax := le_rpow_max_of_or hN hshare h
  refine hrow.trans (mul_le_mul_of_nonneg_right ?_ (by positivity))
  exact pow_le_pow_left₀ hshare hmax 2

/-- Row t held by the one use u: k g_u / U entrywise. -/
theorem linearWeightVjp_one_holder {m V U : ℕ} (k : ℝ) (ids : Fin U → Fin V) (g : Fin U → Fin m → ℝ) (t : Fin V)
    (u : Fin U) (h : Finset.univ.filter (fun w => ids w = t) = {u}) (i : Fin m) :
    Ops.linearWeightVjp k (fun w i' => g w i' / (U : ℝ)) (fun w => (Pi.single (ids w) (1 : ℝ) : Fin V → ℝ)) i t =
      k * g u i / (U : ℝ) := by
  rw [linearWeightVjp_single_row, h, Finset.sum_singleton]
  ring

theorem linear_lookup_rows_exact_term_1_holds : linear_lookup_rows_exact_term_1 := by
  intro m V U k ids g
  have ms : ∀ (t : Fin V) (u : Fin U), Finset.univ.filter (fun w => ids w = t) = {u} →
      (∑ i, Ops.linearWeightVjp k (fun w i' => g w i' / (U : ℝ))
        (fun w => (Pi.single (ids w) (1 : ℝ) : Fin V → ℝ)) i t ^ 2) / (m : ℝ) =
      (1 / (U : ℝ)) ^ 2 * (k ^ 2 * ((∑ i, g u i ^ 2) / (m : ℝ))) := fun t u h => by
    simp only [linearWeightVjp_one_holder k ids g t u h]
    rw [show ∑ i, (k * g u i / (U : ℝ)) ^ 2 = (1 / (U : ℝ)) ^ 2 * k ^ 2 * ∑ i, g u i ^ 2 by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun i _ => by ring]
    ring
  refine ⟨fun t u h => ⟨linearWeightVjp_one_holder k ids g t u h, ms t u h⟩, fun hinj u => ms _ u ?_⟩
  ext w
  simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_singleton]
  exact ⟨fun h => hinj h, fun h => h ▸ rfl⟩

/-- Two holders of one id with opposite gradients give an exactly zero row: the one-use floor is not attained without
    the holders' noncancellation (a row held once is exact: `linear_lookup_rows_exact_term_1_holds`). -/
theorem linear_lookup_rows_two_holders_cancel {m V U : ℕ} (k : ℝ) (ids : Fin U → Fin V) (g : Fin U → Fin m → ℝ)
    (t : Fin V) (u v : Fin U) (huv : u ≠ v) (h : Finset.univ.filter (fun w => ids w = t) = {u, v})
    (hg : g v = -g u) (i : Fin m) :
    Ops.linearWeightVjp k (fun w i' => g w i' / (U : ℝ)) (fun w => (Pi.single (ids w) (1 : ℝ) : Fin V → ℝ)) i t =
      0 := by
  rw [linearWeightVjp_single_row, h, Finset.sum_pair huv, hg]
  simp only [Pi.neg_apply]
  ring

end TensorEngine
