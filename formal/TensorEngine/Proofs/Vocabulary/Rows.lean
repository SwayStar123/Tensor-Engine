/- A lookup row's gradient moments under i.i.d. ids, and the Adam moment recursions of a sparsely hit row. -/
import TensorEngine.Generated.Vocabulary

namespace TensorEngine.Vocabulary

open Finset

/-- A product of per-use factors has a factorised expectation over i.i.d. id maps. -/
private lemma expect_prod {V U : ℕ} (π : Fin V → ℝ) (h : Fin U → Fin V → ℝ) :
    ∑ ids : Fin U → Fin V, (∏ u, π (ids u)) * ∏ u, h u (ids u) = ∏ u, ∑ j, π j * h u j := by
  simp only [prod_univ_sum, Fintype.piFinset_univ, prod_mul_distrib]

/-- One use hits row t with probability π t. -/
private lemma expect_hit {V U : ℕ} (π : Fin V → ℝ) (hπ : ∑ k, π k = 1) (t : Fin V) (a : Fin U) :
    ∑ ids : Fin U → Fin V, (∏ u, π (ids u)) * (if ids a = t then 1 else 0) = π t := by
  have h := expect_prod π (fun u j => if u = a then (if j = t then 1 else 0) else 1)
  simp only [Fintype.prod_ite_eq'] at h
  rw [h, Fintype.prod_eq_single a fun u hu => by simp [hu, hπ]]
  simp

/-- Two uses both hit row t with probability π t ^ 2 when distinct, π t when equal. -/
private lemma expect_hit_pair {V U : ℕ} (π : Fin V → ℝ) (hπ : ∑ k, π k = 1) (t : Fin V) (a b : Fin U) :
    ∑ ids : Fin U → Fin V, (∏ u, π (ids u)) * ((if ids a = t then 1 else 0) * (if ids b = t then 1 else 0))
      = π t ^ 2 + if a = b then π t * (1 - π t) else 0 := by
  split_ifs with hab
  · subst hab
    have h : ∀ ids : Fin U → Fin V, ((if ids a = t then 1 else 0) * (if ids a = t then 1 else 0) : ℝ)
        = if ids a = t then 1 else 0 := fun ids => by split_ifs <;> simp
    simp only [h]
    rw [expect_hit π hπ]
    ring
  · have h := expect_prod π (fun u j =>
      (if u = a then (if j = t then 1 else 0) else 1) * (if u = b then (if j = t then 1 else 0) else 1))
    simp only [prod_mul_distrib, Fintype.prod_ite_eq'] at h
    rw [h, Fintype.prod_eq_mul a b hab fun u hu => by simp [hu.1, hu.2, hπ]]
    simp [hab, Ne.symm hab, sq]

theorem row_gradient_moments : row_gradient_moments_identity := by
  intro V U m π g t hπ E G
  have hG : ∀ ids i, G ids i = (∑ u, (if ids u = t then 1 else 0) * g u i) / (U : ℝ) := fun ids i => by
    simp only [G, ite_mul, one_mul, zero_mul]
  constructor
  · intro i
    calc E (fun ids => G ids i)
        = (∑ u, (∑ ids : Fin U → Fin V, (∏ w, π (ids w)) * (if ids u = t then 1 else 0)) * g u i) / U := by
          simp only [E, hG, mul_div_assoc', ← sum_div, mul_sum, sum_mul, mul_assoc]
          rw [sum_comm]
      _ = π t * ((∑ u, g u i) / (U : ℝ)) := by
          simp only [expect_hit π hπ, ← mul_sum, mul_div_assoc]
  · have hsq : ∀ i, E (fun ids => G ids i ^ 2)
        = (π t ^ 2 * (∑ u, g u i) ^ 2 + π t * (1 - π t) * ∑ u, g u i ^ 2) / (U : ℝ) ^ 2 := by
      intro i
      have hexp : E (fun ids => G ids i ^ 2)
          = (∑ a, ∑ b, (∑ ids : Fin U → Fin V, (∏ w, π (ids w))
              * ((if ids a = t then 1 else 0) * (if ids b = t then 1 else 0))) * (g a i * g b i))
            / (U : ℝ) ^ 2 := by
        simp only [E, hG, div_pow, mul_div_assoc', ← sum_div]
        congr 1
        simp only [sq (∑ u, _ * g u i), sum_mul]
        simp only [mul_sum]
        rw [sum_comm]
        refine sum_congr rfl fun a _ => ?_
        rw [sum_comm]
        exact sum_congr rfl fun b _ => sum_congr rfl fun ids _ => by ring
      rw [hexp]
      congr 1
      simp only [expect_hit_pair π hπ]
      simp only [add_mul, ite_mul, zero_mul, sum_add_distrib, sum_ite_eq, mem_univ, ite_true, ← mul_sum,
        sq (∑ u, g u i), sq (g _ i), sum_mul_sum]
    have hswap : E (fun ids => ∑ i, G ids i ^ 2) = ∑ i, E (fun ids => G ids i ^ 2) := by
      simp only [E, mul_sum]
      exact sum_comm
    have hcomm : ∑ u, ∑ i, g u i ^ 2 = ∑ i, ∑ u, g u i ^ 2 := sum_comm
    rw [hswap, hcomm]
    simp only [hsq, div_pow, ← sum_div, sum_add_distrib, ← mul_sum]
    ring

theorem sparse_row_adam_moments : sparse_row_adam_moments_identity := by
  intro b1 b2 q g M S W ⟨hM, hS, hW⟩ hrec hb1 t
  have hb : 1 + b1 ≠ 0 := by positivity
  induction t with
  | zero => simp [hM, hS, hW]
  | succ t ih =>
    obtain ⟨ihM, ihS, ihW⟩ := ih
    obtain ⟨rM, rS, rW⟩ := hrec t
    refine ⟨?_, ?_, ?_⟩
    · rw [rM, ihM, pow_succ]
      ring
    · rw [rS, rM, ihS, ihM, Nat.mul_succ, pow_add, pow_mul']
      field_simp
      ring
    · rw [rW, ihW, pow_succ]
      ring

end TensorEngine.Vocabulary
