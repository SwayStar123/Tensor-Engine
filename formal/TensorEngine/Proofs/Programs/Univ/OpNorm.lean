/- Universality (task 41): the operator norm of a matrix with independent sub-Gaussian entries.

   `bilinear_tail_subG`: P(Σ_ij u_i W_ij v_j ≥ s) ≤ exp(−s²/(2c)) when every entry is sub-Gaussian with parameter c
   and ‖u‖² ‖v‖² ≤ 1 (the only step of `Stab.opNorm_bad_le` that used the Gaussian law).
   `opNorm_bad_le_subG`: P(‖W_w / √n‖ > 8 √c) ≤ (81 e^(−8))^n, by the law-free net union bound
   `Stab.opNorm_bad_le_of_tail`; `opNorm_tendsto_subG`: this tends to 0 under iid entries (c = 0 is the zero law). -/
import TensorEngine.Proofs.Programs.Univ.Defs
import TensorEngine.Proofs.Programs.Stability.OpNorm

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.Univ

variable {M n : ℕ} {c : NNReal}

instance {ν : Idx M n → Measure ℝ} [∀ e, IsProbabilityMeasure (ν e)] : IsProbabilityMeasure (prodLaw ν) := by
  unfold prodLaw
  infer_instance

lemma subG_mono {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {X : Ω → ℝ} {c' : NNReal}
    (h : c' ≤ c) (hX : HasSubgaussianMGF X c' μ) : HasSubgaussianMGF X c μ := by
  refine ⟨hX.integrable_exp_mul, fun t => (hX.mgf_le t).trans (Real.exp_le_exp.2 ?_)⟩
  have := NNReal.coe_le_coe.2 h
  gcongr

/-- A linear form with Σ a_k² ≤ 1 of independent sub-Gaussian(c) coordinates is sub-Gaussian(c). -/
lemma linear_subG {ν : Idx M n → Measure ℝ} [∀ e, IsProbabilityMeasure (ν e)]
    (hν : ∀ e, HasSubgaussianMGF id c (ν e)) (a : Idx M n → ℝ) (ha : ∑ k, a k ^ 2 ≤ 1) :
    HasSubgaussianMGF (fun Ws => ∑ k, a k * Ws k) c (prodLaw ν) := by
  have hcoord : ∀ k, HasSubgaussianMGF (fun Ws : Idx M n → ℝ => Ws k) c (prodLaw ν) := fun k => by
    refine (HasSubgaussianMGF.of_map (Y := fun Ws : Idx M n → ℝ => Ws k) (X := id)
      (measurable_pi_apply k).aemeasurable ?_ : HasSubgaussianMGF (id ∘ fun Ws : Idx M n → ℝ => Ws k) c (prodLaw ν))
    rw [prodLaw, (measurePreserving_eval ν k).map_eq]
    exact hν k
  have hsum := HasSubgaussianMGF.sum_of_iIndepFun
    (iIndepFun_pi (μ := ν) (X := fun k (x : ℝ) => a k * x) fun k => by fun_prop)
    (s := univ) fun k _ => (hcoord k).const_mul (a k)
  refine subG_mono ?_ hsum
  rw [← NNReal.coe_le_coe, NNReal.coe_sum]
  refine (Finset.sum_le_sum fun i _ => (le_of_eq rfl : _ ≤ a i ^ 2 * c)).trans ?_
  rw [← Finset.sum_mul]
  exact mul_le_of_le_one_left c.2 ha

/-- Tail of the bilinear form uᵀ W_w v of independent sub-Gaussian(c) entries (trivial, bound 1, at c = 0). -/
lemma bilinear_tail_subG {ν : Idx M n → Measure ℝ} [∀ e, IsProbabilityMeasure (ν e)]
    (hν : ∀ e, HasSubgaussianMGF id c (ν e)) (w : Fin M) (u v : Fin n → ℝ)
    (huv : (∑ i, u i ^ 2) * (∑ j, v j ^ 2) ≤ 1) {s : ℝ} (hs : 0 ≤ s) :
    prodLaw ν {Ws | s ≤ ∑ i, ∑ j, u i * Ws (w, i, j) * v j}
      ≤ ENNReal.ofReal (Real.exp (-s ^ 2 / (2 * c))) := by
  classical
  set a : Idx M n → ℝ := fun k => if k.1 = w then u k.2.1 * v k.2.2 else 0 with ha_def
  have hY : ∀ Ws : Idx M n → ℝ, ∑ i, ∑ j, u i * Ws (w, i, j) * v j = ∑ k, a k * Ws k := by
    intro Ws
    rw [Fintype.sum_prod_type]
    simp_rw [Fintype.sum_prod_type]
    simp only [ha_def, ite_mul, zero_mul]
    rw [Finset.sum_eq_single w (fun b _ hb => by simp [hb]) (by simp)]
    simp only [ite_true]
    exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring
  have ha : ∑ k, a k ^ 2 = (∑ i, u i ^ 2) * (∑ j, v j ^ 2) := by
    rw [Fintype.sum_prod_type]
    simp_rw [Fintype.sum_prod_type]
    simp only [ha_def, ite_pow, zero_pow two_ne_zero]
    rw [Finset.sum_eq_single w (fun b _ hb => by simp [hb]) (by simp)]
    simp only [ite_true]
    rw [Finset.sum_mul_sum]
    exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring
  have h := (linear_subG hν a (ha.trans_le huv)).measure_ge_le hs
  simp_rw [hY]
  rw [← ofReal_measureReal]
  exact ENNReal.ofReal_le_ofReal h

/-- With sub-Gaussian parameter 0 every entry vanishes almost surely. -/
lemma ae_zero_of_subG_zero {ν : Idx M n → Measure ℝ} [∀ e, IsProbabilityMeasure (ν e)]
    (hν : ∀ e, HasSubgaussianMGF id 0 (ν e)) : ∀ᵐ Ws ∂prodLaw ν, ∀ e, Ws e = 0 := by
  rw [ae_all_iff]
  intro e
  have h := (linear_subG hν (Pi.single e 1) (by simp [Pi.single_apply])).ae_eq_zero_of_hasSubgaussianMGF_zero
  filter_upwards [h] with Ws hWs
  simpa [Pi.single_apply] using hWs

/-- One matrix of independent sub-Gaussian(c) entries: ‖W_w / √n‖ > 8 √c has probability ≤ (81 e^(−8))^n. -/
theorem opNorm_bad_le_subG {ν : Idx M n → Measure ℝ} [∀ e, IsProbabilityMeasure (ν e)]
    (hν : ∀ e, HasSubgaussianMGF id c (ν e)) (w : Fin M) :
    prodLaw ν {Ws | ¬ Stab.OpNormLe (fun i j => blk Ws w i j / Real.sqrt n) (8 * Real.sqrt c)}
      ≤ ENNReal.ofReal ((81 * Real.exp (-8)) ^ n) := by
  rcases eq_zero_or_pos c with hc | hc
  · subst hc
    refine le_of_eq_of_le (measure_eq_zero_iff_ae_notMem.2 ?_) zero_le
    filter_upwards [ae_zero_of_subG_zero hν] with Ws hWs hbad
    refine hbad fun v => ?_
    simp [blk, hWs]
  have hexp : ∀ s : ℝ, s = 4 * Real.sqrt c * Real.sqrt n → Real.exp (-s ^ 2 / (2 * c)) = Real.exp (-8) ^ n := by
    intro s hs
    rw [← Real.exp_nat_mul, hs, mul_pow, mul_pow, Real.sq_sqrt c.coe_nonneg, Real.sq_sqrt (Nat.cast_nonneg n)]
    congr 1
    field_simp
    ring
  have h := Stab.opNorm_bad_le_of_tail (prodLaw ν) w (t := 4 * Real.sqrt c) (δ := Real.exp (-8) ^ n)
    (by positivity) (by positivity) fun u v huv => by
      rw [← hexp _ rfl]
      exact bilinear_tail_subG hν w u v huv (by positivity)
  rwa [show 2 * (4 * Real.sqrt c) = 8 * Real.sqrt c by ring, ← mul_pow] at h

/-- Iid sub-Gaussian(c) entries: every matrix of the family, scaled by 1/√n, has operator norm ≤ 8 √c with
    probability → 1. -/
theorem opNorm_tendsto_subG {μ : Measure ℝ} [IsProbabilityMeasure μ] (hμ : HasSubgaussianMGF id c μ)
    (w : Fin M) :
    Tendsto (fun n => iidLaw μ M n
      {Ws | ¬ Stab.OpNormLe (fun i j => blk Ws w i j / Real.sqrt n) (8 * Real.sqrt c)}) atTop (𝓝 0) := by
  have hr0 : 0 ≤ 81 * Real.exp (-8) := by positivity
  have hpow : Tendsto (fun n : ℕ => ENNReal.ofReal ((81 * Real.exp (-8)) ^ n)) atTop (𝓝 0) := by
    have := ENNReal.tendsto_ofReal
      (tendsto_pow_atTop_nhds_zero_of_lt_one hr0 Stab.eighty_one_exp_lt_one)
    simpa using this
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hpow (fun _ => zero_le)
    fun n => opNorm_bad_le_subG (ν := fun _ => μ) (fun _ => hμ) w

end TensorEngine.Programs.Univ
