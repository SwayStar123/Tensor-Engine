/- The moment and Gram inequalities behind `Core/Overlap.lean`'s carry and fixed-support reads.
   The structural checks are in `Proofs/Core/Overlap.lean`; instantiating the draw symmetries,
   moment hypotheses and normalisers on the graph is not proved here. -/
import TensorEngine.Proofs.Core.Orthogonal

namespace TensorEngine.Core.Overlap

open Finset MeasureTheory

/-- Aggregate a convex row by id. Its lookup Gram quadratic form is bounded below
    using the size of the id space, independent of how often the ids repeat. -/
theorem id_gram_lower {m k : ℕ} (p : Fin m → ℝ) (idx : Fin m → Fin k) (hs : ∑ i, p i = 1) :
    1 / (k : ℝ) ≤ ∑ i, ∑ j, if idx i = idx j then p i * p j else 0 := by
  let mass := fun r => ∑ i, if idx i = r then p i else 0
  have hm : ∑ r, mass r = 1 := by
    unfold mass
    rw [sum_comm]
    simpa using hs
  have h : (1 : ℝ) ≤ k * ∑ r, mass r ^ 2 := by
    simpa [hm] using sq_sum_le_card_mul_sum_sq (s := univ) (f := mass)
  have he : ∑ r, mass r ^ 2 = ∑ i, ∑ j, if idx i = idx j then p i * p j else 0 := by
    simp only [mass, sq, sum_mul_sum]
    rw [sum_comm]
    refine sum_congr rfl fun i _ => ?_
    rw [sum_comm]
    exact sum_congr rfl fun j _ => by simp [ite_mul, eq_comm (a := idx j)]
  rw [← he]
  rcases Nat.eq_zero_or_pos k with rfl | hk
  · simp at hm
  · rw [div_le_iff₀ (by exact_mod_cast hk : (0 : ℝ) < k), mul_comm]
    exact h

/-- A fixed id space also suffices from above: each id receives at most unit mass. -/
theorem id_average_upper {m k : ℕ} (p : Fin m → ℝ) (idx : Fin m → Fin k) (v : Fin k → ℝ)
    (hp : ∀ i, 0 ≤ p i) (hs : ∑ i, p i = 1) :
    (∑ i, p i * v (idx i)) ^ 2 ≤ ∑ r, v r ^ 2 := by
  refine (Orthogonal.convex_upper p (v ∘ idx) hp hs).trans ?_
  calc ∑ i, p i * v (idx i) ^ 2 ≤ ∑ i, p i * ∑ r, v r ^ 2 :=
        sum_le_sum fun i _ => mul_le_mul_of_nonneg_left
          (single_le_sum (f := fun r => v r ^ 2) (fun _ _ => sq_nonneg _) (mem_univ _)) (hp i)
    _ = _ := by rw [← sum_mul, hs, one_mul]

/-- Prefix energy cannot exceed the full depth sum when the fresh writes (include the seed as
    one term) are pairwise orthogonal in second moment. -/
theorem prefix_energy_le {Ω τ : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    {S T : Finset τ} {w : τ → Ω → ℝ} (h : S ⊆ T) (hL : ∀ t ∈ T, MemLp (w t) 2 μ)
    (hc : ∀ t ∈ T, ∀ u ∈ T, u ≠ t → ∫ ω, w t ω * w u ω ∂μ = 0) :
    ∫ ω, (∑ t ∈ S, w t ω) ^ 2 ∂μ ≤ ∫ ω, (∑ t ∈ T, w t ω) ^ 2 ∂μ := by
  rw [Orthogonal.sum_second_moment_of_cross (fun t ht => hL t (h ht))
      (fun t ht u hu => hc t (h ht) u (h hu)), Orthogonal.sum_second_moment_of_cross hL hc]
  exact sum_le_sum_of_subset_of_nonneg h fun _ _ _ => integral_nonneg fun _ => sq_nonneg _

/-- One normalised lookup row against a prefix of fresh writes at any other position.
    Output-row swaps preserve the seed; distinct projected terms are orthogonal (flip
    the later write, or just its output row). Only the *unweighted* depth energy C is
    needed: no fourth-moment bound uniform in depth. -/
theorem stream_cross_bound {Ω τ : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {d : ℕ}
    (T : Finset τ) (l : Fin d → Ω → ℝ) (w : τ → Fin d → Ω → ℝ) (C : ℝ)
    (r : Fin d) (hl : ∀ ω, ∑ k, l k ω ^ 2 = (d : ℝ))
    (hL : ∀ t ∈ T, ∀ k j, MemLp (fun ω => l k ω * w t j ω) 2 μ)
    (hc : ∀ z ∈ T ×ˢ (univ : Finset (Fin d)), ∀ y ∈ T ×ˢ (univ : Finset (Fin d)), y ≠ z →
      ∫ ω, (l z.2 ω * w z.1 z.2 ω) * (l y.2 ω * w y.1 y.2 ω) ∂μ = 0)
    (hs : ∀ t ∈ T, ∀ k, ∃ σ : Ω ≃ᵐ Ω, MeasurePreserving σ μ μ ∧
      (∀ ω, l k (σ ω) = l k ω) ∧ ∀ ω, w t k (σ ω) = w t r ω)
    (he : (∑ t ∈ T, ∫ ω, w t r ω ^ 2 ∂μ) ≤ C) :
    (∫ ω, ((∑ k, l k ω * ∑ t ∈ T, w t k ω) / d) ^ 2 ∂μ) ≤ C / d := by
  let A := fun z : τ × Fin d => fun ω => l z.2 ω * w z.1 z.2 ω
  have hh := Orthogonal.sum_second_moment_of_cross (A := A)
    (fun z hz => hL z.1 (mem_product.mp hz).1 z.2 z.2) hc
  simp only [sum_product, A] at hh
  simp_rw [mul_sum, sum_comm (s := univ) (t := T), div_pow]
  rw [integral_div, hh]
  have hdiag : ∀ t ∈ T, (∑ k, ∫ ω, (l k ω * w t k ω) ^ 2 ∂μ) =
      d * ∫ ω, w t r ω ^ 2 ∂μ := by
    intro t ht
    calc ∑ k, ∫ ω, (l k ω * w t k ω) ^ 2 ∂μ = ∑ k, ∫ ω, (l k ω * w t r ω) ^ 2 ∂μ := by
          refine sum_congr rfl fun k _ => ?_
          obtain ⟨σ, hσ, ha, hb⟩ := hs t ht k
          rw [← hσ.integral_comp' (f := σ) (fun ω => (l k ω * w t k ω) ^ 2)]
          simp only [ha, hb]
      _ = _ := by
          have hint : ∀ k, Integrable (fun ω => (l k ω * w t r ω) ^ 2) μ := fun k => by
            simp only [sq]
            exact (hL t ht k r).integrable_mul (hL t ht k r)
          rw [← integral_finsetSum _ (fun k _ => hint k), ← integral_const_mul]
          simp_rw [mul_pow, ← sum_mul, hl]
  rw [sum_congr rfl hdiag, ← mul_sum]
  have hd : (0 : ℝ) < d := by exact_mod_cast Fin.pos r
  calc (d * ∑ t ∈ T, ∫ ω, w t r ω ^ 2 ∂μ) / (d : ℝ) ^ 2 =
        (∑ t ∈ T, ∫ ω, w t r ω ^ 2 ∂μ) / d := by field_simp
    _ ≤ _ := div_le_div_of_nonneg_right he hd.le

private theorem gram_expand {m d : ℕ} (p : Fin m → ℝ) (a b : Fin m → Fin d → ℝ) :
    ∑ k, (∑ i, p i * a i k) * (∑ j, p j * b j k) =
      ∑ i, ∑ j, p i * p j * ∑ k, a i k * b j k := by
  simp_rw [sum_mul_sum, mul_sum]
  rw [sum_comm]
  refine sum_congr rfl fun i _ => ?_
  rw [sum_comm]
  exact sum_congr rfl fun j _ => sum_congr rfl fun k _ => by ring

/-- Any prefix of writes, even for data-dependent weights. `L` is the lookup component,
    `a` the row normalisations. Charge finite-width errors entrywise, before taking the convex
    combination. At zero error the lower bound is the lookup share divided by the key count. -/
theorem stream_gram_lower {m d : ℕ} {τ : Type*} (T : Finset τ) (p a : Fin m → ℝ)
    (L : Fin m → Fin d → ℝ) (W : τ → Fin m → Fin d → ℝ) (v b ε δ : ℝ)
    (hp : ∀ i, 0 ≤ p i) (hs : ∑ i, p i = 1) (ha : ∀ i, b ≤ a i) (hb : 0 ≤ b) (hv : 0 ≤ v)
    (hl : ∀ i j, (if i = j then v else 0) ≤ (∑ k, L i k * L j k) + ε)
    (hc : ∀ i j, -δ ≤ ∑ k, L i k * ∑ t ∈ T, W t j k) :
    b ^ 2 * v / m ≤ (∑ k, (∑ i, p i * a i * (L i k + ∑ t ∈ T, W t i k)) ^ 2) +
      (ε + 2 * δ) * (∑ i, p i * a i) ^ 2 := by
  let q := fun i => p i * a i
  let R := fun i k => ∑ t ∈ T, W t i k
  have hq : ∀ i, 0 ≤ q i := fun i => mul_nonneg (hp i) (hb.trans (ha i))
  have hd : (1 : ℝ) ≤ m * ∑ i, p i ^ 2 := by
    simpa [hs] using sq_sum_le_card_mul_sum_sq (s := univ) (f := p)
  have hdiag : b ^ 2 * v / m ≤ ∑ i, q i * q i * v := by
    rcases Nat.eq_zero_or_pos m with rfl | hm
    · simp at hs
    have hm' : (0 : ℝ) < m := by exact_mod_cast hm
    calc b ^ 2 * v / m ≤ ∑ i, (p i * b) ^ 2 * v := by
          simp_rw [mul_pow, ← sum_mul]
          rw [div_le_iff₀ hm']
          nlinarith [mul_le_mul_of_nonneg_right hd (mul_nonneg (sq_nonneg b) hv)]
      _ ≤ _ := sum_le_sum fun i _ => mul_le_mul_of_nonneg_right (by
        rw [sq]
        exact mul_self_le_mul_self (mul_nonneg (hp i) hb)
          (mul_le_mul_of_nonneg_left (ha i) (hp i))) hv
  have hentry : (∑ i, q i * q i * v) ≤
      (∑ k, (∑ i, q i * L i k) * (∑ j, q j * L j k)) +
      2 * (∑ k, (∑ i, q i * L i k) * (∑ j, q j * R j k)) + (ε + 2 * δ) * (∑ i, q i) ^ 2 := by
    rw [gram_expand, gram_expand, sq, sum_mul_sum]
    rw [mul_sum, mul_sum, ← sum_add_distrib, ← sum_add_distrib]
    refine sum_le_sum fun i _ => ?_
    rw [mul_sum, mul_sum, ← sum_add_distrib, ← sum_add_distrib]
    conv_lhs => rw [show q i * q i * v = ∑ j, q i * q j * (if i = j then v else 0) by simp]
    refine sum_le_sum fun j _ => ?_
    have h := mul_nonneg (hq i) (hq j)
    have h1 := mul_le_mul_of_nonneg_left (hl i j) h
    have h2 := mul_le_mul_of_nonneg_left (hc i j) h
    dsimp only [R]
    linarith
  refine hdiag.trans (hentry.trans (add_le_add ?_ le_rfl))
  rw [mul_sum, ← sum_add_distrib]
  refine sum_le_sum fun k _ => ?_
  change _ ≤ (∑ i, q i * (L i k + R i k)) ^ 2
  simp_rw [mul_add, sum_add_distrib]
  nlinarith [sq_nonneg (∑ i, q i * R i k)]

end TensorEngine.Core.Overlap
