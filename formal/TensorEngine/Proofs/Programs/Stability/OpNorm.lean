/- Stability of programs (round 3): the operator norm of a Gaussian matrix.

   `opNormBoundC_eight M : OpNormBoundC M 8`: for every matrix w of the family `matsLaw M n` (iid N(0, 1)
   entries), P(‖W_w / √n‖ > 8) ≤ (81 e^(−8))^n → 0. Proof: a (1/4)-net N of the unit ball with |N| ≤ 9^n
   (`exists_net`); on the event uᵀ W v < 4 √n for all u, v ∈ N, ‖W / √n‖ ≤ 4 / (1 − 2/4) = 8
   (`opNormLe_of_net`); each uᵀ W v is N(0, ‖u‖² ‖v‖²) with variance ≤ 1, so P(uᵀ W v ≥ 4 √n) ≤ e^(−8n)
   (`bilinear_tail`); union bound over the |N|² ≤ 81^n pairs. (The sharp constant is 2 + o(1); 8 is what this
   argument gives.) `opNormBound_holds M : OpNormBound M`. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Stability.Basic
import TensorEngine.Proofs.Programs.Stability.Net
import TensorEngine.Proofs.Programs.Stability.Reduce
import TensorEngine.Proofs.Programs.Stability.Tail

open MeasureTheory ProbabilityTheory Filter Finset

noncomputable section

namespace TensorEngine.Programs.Stab

lemma eighty_one_exp_lt_one : 81 * Real.exp (-8) < 1 := by
  have h2 : (3 : ℝ) < Real.exp 2 := by
    have := Real.add_one_lt_exp (x := 2) (by norm_num)
    linarith
  have h8 : (81 : ℝ) < Real.exp 8 := by
    have : Real.exp 8 = Real.exp 2 ^ 4 := by rw [← Real.exp_nat_mul]; norm_num
    rw [this]
    calc (81 : ℝ) = 3 ^ 4 := by norm_num
      _ < Real.exp 2 ^ 4 := by gcongr
  rw [Real.exp_neg, ← div_eq_mul_inv, div_lt_one (Real.exp_pos 8)]
  exact h8

/-- Law-free union bound: if every net bilinear form exceeds t √n with probability ≤ δ under P, then
    ‖W_w / √n‖ > 2 t with probability ≤ 81^n δ. -/
lemma opNorm_bad_le_of_tail {M n : ℕ} (P : Measure (Idx M n → ℝ)) (w : Fin M) {t δ : ℝ} (ht : 0 ≤ t)
    (hδ : 0 ≤ δ) (htail : ∀ u v : Fin n → ℝ, (∑ i, u i ^ 2) * (∑ j, v j ^ 2) ≤ 1 →
      P {Ws | t * Real.sqrt n ≤ ∑ i, ∑ j, u i * Ws (w, i, j) * v j} ≤ ENNReal.ofReal δ) :
    P {Ws | ¬ OpNormLe (fun i j => blk Ws w i j / Real.sqrt n) (2 * t)} ≤ ENNReal.ofReal (81 ^ n * δ) := by
  obtain ⟨N, hN1, hcov, hcard⟩ := exists_net (n := n) (by norm_num : (0 : ℝ) < 1 / 4)
  have hsub : {Ws : Idx M n → ℝ | ¬ OpNormLe (fun i j => blk Ws w i j / Real.sqrt n) (2 * t)}
      ⊆ ⋃ p ∈ N ×ˢ N, {Ws | t * Real.sqrt n ≤ ∑ i, ∑ j, p.1 i * Ws (w, i, j) * p.2 j} := by
    intro Ws hW
    by_contra hcon
    simp only [Set.mem_iUnion, not_exists, Set.mem_ofPred_eq, not_le] at hcon
    apply hW
    have h := opNormLe_of_net (fun i j => blk Ws w i j / Real.sqrt n) (ε := 1 / 4) (t := t)
      (by norm_num) (by norm_num) ht N hN1 hcov (fun u hu v hv => ?_)
    · have h8 : t / (1 - 2 * (1 / 4)) = 2 * t := by ring
      rwa [h8] at h
    have hlt := hcon (u, v) (mem_product.2 ⟨hu, hv⟩)
    rcases Nat.eq_zero_or_pos n with hn | hn
    · subst hn
      simpa using ht
    have hs : 0 < Real.sqrt n := Real.sqrt_pos.2 (Nat.cast_pos.2 hn)
    have he : ∑ i, ∑ j, u i * (blk Ws w i j / Real.sqrt n) * v j
        = (∑ i, ∑ j, u i * Ws (w, i, j) * v j) / Real.sqrt n := by
      rw [sum_div]
      refine sum_congr rfl fun i _ => ?_
      rw [sum_div]
      refine sum_congr rfl fun j _ => ?_
      simp only [blk]
      ring
    rw [he, div_le_iff₀ hs]
    exact hlt.le
  have hnorm : ∀ x ∈ N, ∑ i, x i ^ 2 ≤ 1 := by
    intro x hx
    rw [← EuclideanSpace.real_norm_sq_eq]
    have := hN1 x hx
    have h0 := norm_nonneg x
    nlinarith
  have hcard9 : (N.card : ℝ) ≤ 9 ^ n := by
    have : (1 + 2 / (1 / 4 : ℝ)) = 9 := by norm_num
    rwa [this] at hcard
  calc P {Ws | ¬ OpNormLe (fun i j => blk Ws w i j / Real.sqrt n) (2 * t)}
      ≤ P (⋃ p ∈ N ×ˢ N, {Ws | t * Real.sqrt n ≤ ∑ i, ∑ j, p.1 i * Ws (w, i, j) * p.2 j}) :=
        measure_mono hsub
    _ ≤ ∑ p ∈ N ×ˢ N, P {Ws | t * Real.sqrt n ≤ ∑ i, ∑ j, p.1 i * Ws (w, i, j) * p.2 j} :=
        measure_biUnion_finset_le _ _
    _ ≤ ∑ p ∈ N ×ˢ N, ENNReal.ofReal δ := by
        refine sum_le_sum fun p hp => ?_
        obtain ⟨hp1, hp2⟩ := mem_product.1 hp
        exact htail p.1 p.2
          (by
            have := mul_le_mul (hnorm _ hp1) (hnorm _ hp2) (sum_nonneg fun _ _ => sq_nonneg _) zero_le_one
            linarith)
    _ = ENNReal.ofReal ((N.card : ℝ) * N.card * δ) := by
        rw [sum_const, card_product, nsmul_eq_mul, ENNReal.ofReal_mul (by positivity),
          ENNReal.ofReal_mul (by positivity), ENNReal.ofReal_natCast, Nat.cast_mul]
    _ ≤ ENNReal.ofReal (81 ^ n * δ) := by
        refine ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_right ?_ hδ)
        rw [show (81 : ℝ) ^ n = 9 ^ n * 9 ^ n by rw [← mul_pow]; norm_num]
        have h0 : (0 : ℝ) ≤ N.card := Nat.cast_nonneg _
        exact mul_le_mul hcard9 hcard9 h0 (by positivity)

/-- The bad event of one matrix at width n has probability at most (81 e^(−8))^n. -/
lemma opNorm_bad_le (M : ℕ) (w : Fin M) (n : ℕ) :
    matsLaw M n {Ws | ¬ OpNormLe (fun i j => blk Ws w i j / Real.sqrt n) 8}
      ≤ ENNReal.ofReal ((81 * Real.exp (-8)) ^ n) := by
  have hexp : Real.exp (-((4 * Real.sqrt n) ^ 2) / 2) = Real.exp (-8) ^ n := by
    rw [← Real.exp_nat_mul, mul_pow, Real.sq_sqrt (Nat.cast_nonneg n)]
    congr 1
    ring
  have h := opNorm_bad_le_of_tail (matsLaw M n) w (t := 4) (δ := Real.exp (-8) ^ n) (by norm_num)
    (by positivity) fun u v huv => by
      rw [← hexp]
      exact bilinear_tail w u v huv (by positivity)
  rwa [show (2 : ℝ) * 4 = 8 by norm_num, ← mul_pow] at h

/-- Every matrix of the family, scaled by 1/√n, has operator norm ≤ 8 with probability → 1. -/
theorem opNormBoundC_eight (M : ℕ) : OpNormBoundC M 8 := by
  intro w
  have hr0 : 0 ≤ 81 * Real.exp (-8) := by positivity
  have hpow : Tendsto (fun n : ℕ => ENNReal.ofReal ((81 * Real.exp (-8)) ^ n)) atTop (nhds 0) := by
    have := ENNReal.tendsto_ofReal (tendsto_pow_atTop_nhds_zero_of_lt_one hr0 eighty_one_exp_lt_one)
    simpa using this
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hpow (fun _ => zero_le)
    (opNorm_bad_le M w)

/-- `OpNormBound M` holds for the Gaussian law (with C = 8). -/
theorem opNormBound_holds (M : ℕ) : OpNormBound M := ⟨8, opNormBoundC_eight M⟩

end TensorEngine.Programs.Stab
