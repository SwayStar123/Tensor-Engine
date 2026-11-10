/- `rank_fraction_spread`: a trace-spread bound λ_max ≤ K tr H / P with tr H > 0 gives a (1 - δ²) / (K - δ²)
   fraction of normalised squared singular values at δ² / P; tr H = 0 and conditioning alone give none. -/
import TensorEngine.Generated.StepShare

open Finset

namespace TensorEngine
namespace StepShare

theorem rank_fraction_bound {P : ℕ} (lam : Fin P → ℝ) (K δ : ℝ) (hP : 0 < P)
    (hT : 0 < ∑ k, lam k) (hK : ∀ k, lam k ≤ K * (∑ l, lam l) / P) (hδ : 0 < δ) (hδ1 : δ < 1) :
    (1 - δ ^ 2) / (K - δ ^ 2) ≤ ((univ.filter (fun k => δ ^ 2 / P ≤ lam k / ∑ l, lam l)).card : ℝ) / P := by
  set T := ∑ l, lam l
  have hP' : (0 : ℝ) < P := by exact_mod_cast hP
  have hK1 : 1 ≤ K := by
    have h : T ≤ ∑ _k : Fin P, K * T / P := sum_le_sum fun k _ => hK k
    rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_div_cancel₀ _ hP'.ne'] at h
    nlinarith
  set p : Fin P → Prop := fun k => δ ^ 2 / P ≤ lam k / T
  have hin : ∑ k ∈ univ.filter p, lam k ≤ ((univ.filter p).card : ℝ) * (K * T / P) := by
    rw [← nsmul_eq_mul, ← sum_const]
    exact sum_le_sum fun k _ => hK k
  have hout : ∑ k ∈ univ.filter (fun k => ¬ p k), lam k
      ≤ ((univ.filter (fun k => ¬ p k)).card : ℝ) * (δ ^ 2 * T / P) := by
    rw [← nsmul_eq_mul, ← sum_const]
    refine sum_le_sum fun k hk => ?_
    have h := (mem_filter.1 hk).2
    simp only [p, not_le, div_lt_div_iff₀ hT hP'] at h
    rw [le_div_iff₀ hP']
    linarith
  have hsplit := sum_filter_add_sum_filter_not univ p lam
  have hcard := card_filter_add_card_filter_not (s := univ) p
  rw [card_univ, Fintype.card_fin] at hcard
  set s := ((univ.filter p).card : ℝ)
  set c := ((univ.filter (fun k => ¬ p k)).card : ℝ)
  have hsc : s + c = P := by simp only [s, c]; exact_mod_cast hcard
  have hmain : T * P ≤ T * (s * K + c * δ ^ 2) := by
    have : T ≤ s * (K * T / P) + c * (δ ^ 2 * T / P) := by linarith
    rw [show s * (K * T / P) + c * (δ ^ 2 * T / P) = T * (s * K + c * δ ^ 2) / P by ring,
      le_div_iff₀ hP'] at this
    linarith
  have hPle : (P : ℝ) ≤ s * K + c * δ ^ 2 := le_of_mul_le_mul_left hmain hT
  rw [div_le_div_iff₀ (by nlinarith) hP']
  nlinarith

/-- A hypothesis-necessity example: H = 0 meets the spread bound but has no direction at δ² / P (0 / 0 = 0). -/
theorem rank_fraction_zero {P : ℕ} (δ : ℝ) (hδ : 0 < δ) :
    (univ.filter (fun _k : Fin P => δ ^ 2 / P ≤ (0 : ℝ) / ∑ _l : Fin P, (0 : ℝ))).card = 0 := by
  rw [card_eq_zero, filter_eq_empty_iff]
  intro k _
  have : (0 : ℝ) < P := by exact_mod_cast k.pos
  simp only [sum_const_zero, div_zero, not_le]
  positivity

theorem rank_fraction_spread : rank_fraction_spread_identity := by
  refine ⟨fun lam K δ hP hT hK hδ hδ1 => rank_fraction_bound lam K δ hP hT hK hδ hδ1,
    fun K δ hδ _ => ⟨fun _ => by simp, rank_fraction_zero δ hδ⟩, fun P δ hP hδ hδ1 hδP => ?_⟩
  · have hP' : (2 : ℝ) ≤ P := by exact_mod_cast hP
    have hc0 : 0 < ((P : ℝ) ^ 3)⁻¹ := by positivity
    have hc1 : ((P : ℝ) ^ 3)⁻¹ ≤ 1 := inv_le_one_of_one_le₀ (one_le_pow₀ (by linarith))
    set f : Fin P → ℝ := fun l => if (l : ℕ) = 0 then 1 else ((P : ℝ) ^ 3)⁻¹
    have hf1 : ∀ l, f l ≤ 1 := fun l => by simp only [f]; split_ifs <;> linarith
    have hf0 : ∀ l, 0 ≤ f l := fun l => by simp only [f]; split_ifs <;> linarith
    have i0 : (⟨0, by omega⟩ : Fin P) ∈ univ := mem_univ _
    have hT1 : 1 ≤ ∑ l, f l := by
      have := single_le_sum (fun l _ => hf0 l) i0
      simpa [f] using this
    have hTP : ∑ l, f l ≤ P := by
      calc ∑ l, f l ≤ ∑ _l : Fin P, (1 : ℝ) := sum_le_sum fun l _ => hf1 l
        _ = P := by simp
    rw [card_eq_one]
    refine ⟨⟨0, by omega⟩, ?_⟩
    ext k
    simp only [mem_filter, mem_univ, true_and, mem_singleton]
    constructor
    · intro hk
      by_contra hne
      have hk0 : (k : ℕ) ≠ 0 := fun h => hne (Fin.ext h)
      have hfk : f k = ((P : ℝ) ^ 3)⁻¹ := by simp [f, hk0]
      change δ ^ 2 / P ≤ f k / ∑ l, f l at hk
      rw [hfk] at hk
      have h1 : ((P : ℝ) ^ 3)⁻¹ / ∑ l, f l ≤ ((P : ℝ) ^ 3)⁻¹ := div_le_self hc0.le hT1
      have h2 : ((P : ℝ) ^ 3)⁻¹ < δ ^ 2 / P := by
        rw [lt_div_iff₀ (by linarith), show ((P : ℝ) ^ 3)⁻¹ * P = ((P : ℝ) ^ 2)⁻¹ by field_simp]
        rw [inv_lt_iff_one_lt_mul₀ (by positivity)]
        linarith
      linarith
    · rintro rfl
      change δ ^ 2 / P ≤ f ⟨0, _⟩ / ∑ l, f l
      have hf : f ⟨0, by omega⟩ = 1 := by simp [f]
      rw [hf]
      calc δ ^ 2 / P ≤ 1 / P := div_le_div_of_nonneg_right (by nlinarith) (by linarith)
        _ ≤ 1 / ∑ l, f l := one_div_le_one_div_of_le (by linarith) hTP

end StepShare
end TensorEngine
