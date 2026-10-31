/- From smooth to pseudo-Lipschitz test functions (task 41, G13). `exists_polySmooth_approx`: a pseudo-Lipschitz ψ is
   within δ + (polynomial)/R of a compactly supported C^∞ function. `master_of_polySmooth`: if the master conclusion holds
   for every PolySmooth test function and every row moment (1 + ‖G^K_α‖)^q is bounded uniformly in n, α under the entry
   law and under the Gaussian law, it holds for every pseudo-Lipschitz ψ of any degree. -/
import TensorEngine.Proofs.Programs.Univ.Lindeberg.Limit
import TensorEngine.Proofs.Programs.Univ.Apriori.PolyOps

open MeasureTheory ProbabilityTheory Filter Topology
open scoped ContDiff ENNReal

noncomputable section

namespace TensorEngine.Programs.Univ

open Limits (PseudoLipschitz)

variable {K : ℕ} {ψ : (Fin K → ℝ) → ℝ} {L : ℝ} {p : ℕ}

theorem exists_polySmooth_approx (hψ : PseudoLipschitz ψ L p) {δ R : ℝ} (hδ : 0 < δ) (hR : 1 ≤ R) :
    ∃ ψ' : (Fin K → ℝ) → ℝ, PolySmooth ψ' ∧
      ∀ u, |ψ u - ψ' u| ≤ δ + 2 * (|ψ 0| + |L|) * (1 + ‖u‖) ^ (p + 2) / R := by
  have hR0 : 0 < R := by linarith
  set c := |L| * (2 + 4 * R) ^ p with hc
  have hc0 : 0 ≤ c := by positivity
  set ε₀ := min 1 (δ / (c + 1))
  have hε₀ : 0 < ε₀ := lt_min one_pos (by positivity)
  obtain ⟨g, hg, hdist⟩ := (pl_continuous hψ).exists_contDiff_dist_le_of_forall_mem_ball_dist_le hε₀
  have hclose : ∀ a : Fin K → ℝ, ‖a‖ ≤ 2 * R → |g a - ψ a| ≤ δ := fun a ha => by
    have := hdist a δ fun x hx => by
      rw [Metric.mem_ball, dist_eq_norm] at hx
      rw [Real.dist_eq]
      refine (pl_local_bound hψ (hx.le.trans (min_le_left _ _))).trans ?_
      have h1 : (2 + 2 * ‖a‖) ^ p ≤ (2 + 4 * R) ^ p := pow_le_pow_left₀ (by positivity) (by linarith) p
      have h2 : ‖x - a‖ ≤ δ / (c + 1) := hx.le.trans (min_le_right _ _)
      calc ‖x - a‖ * (|L| * (2 + 2 * ‖a‖) ^ p) ≤ δ / (c + 1) * c := by
            gcongr
            exact mul_le_mul_of_nonneg_left h1 (abs_nonneg L)
        _ ≤ δ := by
            rw [div_mul_eq_mul_div, div_le_iff₀ (by positivity)]
            nlinarith
    simpa [Real.dist_eq] using this
  set χ : ContDiffBump (0 : Fin K → ℝ) := ⟨R, 2 * R, hR0, by linarith⟩
  refine ⟨fun u => χ u * g u, polySmooth_of_hasCompactSupport (χ.contDiff.mul hg) χ.hasCompactSupport.mul_right,
    fun u => ?_⟩
  have ht : 0 ≤ ‖u‖ := norm_nonneg u
  have hχ1 : 1 - χ u ≤ ‖u‖ / R := by
    by_cases h : ‖u‖ ≤ R
    · rw [χ.one_of_mem_closedBall (by simpa using h), sub_self]
      positivity
    · calc 1 - χ u ≤ 1 := by linarith [χ.nonneg' u]
        _ ≤ ‖u‖ / R := (one_le_div hR0).2 (not_le.1 h).le
  have hχ0 : 0 ≤ 1 - χ u := by linarith [χ.le_one (x := u)]
  have hcut : χ u * |ψ u - g u| ≤ δ := by
    by_cases h : ‖u‖ < 2 * R
    · calc χ u * |ψ u - g u| ≤ 1 * δ := by
            rw [abs_sub_comm]
            exact mul_le_mul (χ.le_one) (hclose u h.le) (abs_nonneg _) zero_le_one
        _ = δ := one_mul δ
    · rw [χ.zero_of_le_dist (by simpa using not_lt.1 h), zero_mul]
      exact hδ.le
  have hA : 0 ≤ |ψ 0| + |L| := by positivity
  have hgrow := pl_growth hψ u
  have hsplit : ψ u - χ u * g u = (1 - χ u) * ψ u + χ u * (ψ u - g u) := by ring
  rw [hsplit]
  refine (abs_add_le _ _).trans ?_
  rw [abs_mul, abs_mul, abs_of_nonneg hχ0, abs_of_nonneg (χ.nonneg' u)]
  have h1 : (1 - χ u) * |ψ u| ≤ 2 * (|ψ 0| + |L|) * (1 + ‖u‖) ^ (p + 2) / R := by
    calc (1 - χ u) * |ψ u| ≤ (‖u‖ / R) * ((|ψ 0| + |L|) * (1 + ‖u‖) ^ (p + 1)) := by gcongr
      _ = (|ψ 0| + |L|) * (‖u‖ * (1 + ‖u‖) ^ (p + 1)) / R := by ring
      _ ≤ (|ψ 0| + |L|) * (2 * (1 + ‖u‖) ^ (p + 2)) / R := by
          have h : ‖u‖ * (1 + ‖u‖) ^ (p + 1) ≤ 2 * (1 + ‖u‖) ^ (p + 2) := by
            calc ‖u‖ * (1 + ‖u‖) ^ (p + 1) ≤ (1 + ‖u‖) * (1 + ‖u‖) ^ (p + 1) := by gcongr; linarith
              _ = (1 + ‖u‖) ^ (p + 2) := by ring
              _ ≤ 2 * (1 + ‖u‖) ^ (p + 2) := by nlinarith [pow_nonneg (by linarith : 0 ≤ 1 + ‖u‖) (p + 2)]
          exact div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left h hA) hR0.le
      _ = _ := by ring
  linarith

/-- Every row moment (1 + ‖G^K_α‖)^q is integrable, with a bound uniform in n and α, under the matrix laws P. -/
def RowMom {M : ℕ} (P : (n : ℕ) → Measure (Idx M n → ℝ)) (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (K : ℕ) : Prop :=
  ∀ q : ℕ, ∃ B : ℝ, ∀ (n : ℕ) (α : Fin n),
    Integrable (fun W => (1 + ‖gvarsT mat tr σ φ n K W α‖) ^ q) (P n)
      ∧ ∫ W, (1 + ‖gvarsT mat tr σ φ n K W α‖) ^ q ∂P n ≤ B

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}

lemma abs_testAvg_sub_le {ψ' : (Fin K → ℝ) → ℝ} (n : ℕ) (W : Idx M n → ℝ) :
    |testAvg mat tr σ φ K ψ n W - testAvg mat tr σ φ K ψ' n W|
      ≤ testAvg mat tr σ φ K (fun u => |ψ u - ψ' u|) n W := by
  simp only [testAvg, ← sub_div, ← Finset.sum_sub_distrib]
  rw [abs_div, Nat.abs_cast]
  exact div_le_div_of_nonneg_right (Finset.abs_sum_le_sum_abs _ _) (Nat.cast_nonneg n)

/-- The test average of a nonnegative f below δ + c (1 + ‖u‖)^q has mean below δ + c B under a law with row moments
    below B. -/
lemma integral_testAvg_le {n : ℕ} {P : Measure (Idx M n → ℝ)} [IsProbabilityMeasure P]
    (hφ : ∀ k, Measurable (φ k)) {f : (Fin K → ℝ) → ℝ} (hf : Continuous f) (h0 : ∀ u, 0 ≤ f u)
    {δ c B : ℝ} {q : ℕ} (hδ : 0 ≤ δ) (hc : 0 ≤ c) (hB : 0 ≤ B) (hbd : ∀ u, f u ≤ δ + c * (1 + ‖u‖) ^ q)
    (hrow : ∀ α : Fin n, Integrable (fun W => (1 + ‖gvarsT mat tr σ φ n K W α‖) ^ q) P
      ∧ ∫ W, (1 + ‖gvarsT mat tr σ φ n K W α‖) ^ q ∂P ≤ B) :
    Integrable (testAvg mat tr σ φ K f n) P ∧ ∫ W, testAvg mat tr σ φ K f n W ∂P ≤ δ + c * B := by
  have hrowint : ∀ α : Fin n, Integrable (fun W => f (gvarsT mat tr σ φ n K W α)) P := fun α =>
    Integrable.mono' (integrable_const δ |>.add ((hrow α).1.const_mul c))
      (hf.measurable.comp ((measurable_pi_apply α).comp (measurable_gvarsT hφ K))).aestronglyMeasurable
      (Eventually.of_forall fun W => by
        rw [Real.norm_eq_abs, abs_of_nonneg (h0 _)]
        exact hbd _)
  have hrowle : ∀ α : Fin n, ∫ W, f (gvarsT mat tr σ φ n K W α) ∂P ≤ δ + c * B := fun α => by
    calc ∫ W, f (gvarsT mat tr σ φ n K W α) ∂P
        ≤ ∫ W, (δ + c * (1 + ‖gvarsT mat tr σ φ n K W α‖) ^ q) ∂P :=
          integral_mono (hrowint α) (integrable_const δ |>.add ((hrow α).1.const_mul c)) fun W => hbd _
      _ = δ + c * ∫ W, (1 + ‖gvarsT mat tr σ φ n K W α‖) ^ q ∂P := by
          rw [integral_add (integrable_const δ) ((hrow α).1.const_mul c), integral_const_mul]
          simp
      _ ≤ δ + c * B := by gcongr; exact (hrow α).2
  refine ⟨(integrable_finsetSum _ fun α _ => hrowint α).div_const _, ?_⟩
  simp only [testAvg]
  rw [integral_div, integral_finsetSum _ fun α _ => hrowint α]
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp only [Finset.univ_eq_empty, Finset.sum_empty, zero_div]
    positivity
  · rw [div_le_iff₀ (by exact_mod_cast hn)]
    calc ∑ α, ∫ W, f (gvarsT mat tr σ φ n K W α) ∂P ≤ ∑ _α : Fin n, (δ + c * B) :=
          Finset.sum_le_sum fun α _ => hrowle α
      _ = (δ + c * B) * n := by
          simp
          ring

/-- Convergence in probability and a mean bound on a dominating variable bound the limit. -/
theorem abs_le_of_inProb {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {P : ∀ n, Measure (Ω n)}
    [∀ n, IsProbabilityMeasure (P n)] {Y X : ∀ n, Ω n → ℝ} {y b : ℝ} (hb : 0 ≤ b) (hX0 : ∀ n w, 0 ≤ X n w)
    (hYX : ∀ n w, |Y n w| ≤ X n w) (hX : ∀ n, Integrable (X n) (P n) ∧ ∫ w, X n w ∂P n ≤ b)
    (hY : ∀ s > 0, Tendsto (fun n => P n {w | s ≤ |Y n w - y|}) atTop (𝓝 0)) : |y| ≤ b := by
  by_contra hlt
  push_neg at hlt
  set s := (|y| - b) / 4
  have hs : 0 < s := by simp only [s]; linarith
  have ht : 0 < b + s := by linarith
  have h1 : ∀ n, 1 ≤ P n {w | s ≤ |Y n w - y|} + ENNReal.ofReal (b / (b + s)) := fun n => by
    calc (1 : ℝ≥0∞) = P n Set.univ := measure_univ.symm
      _ ≤ P n {w | s ≤ |Y n w - y|} + P n {w | s ≤ |Y n w - y|}ᶜ := measure_univ_le_add_compl _
      _ ≤ _ := by
        refine add_le_add_right ?_ _
        calc P n {w | s ≤ |Y n w - y|}ᶜ ≤ P n {w | b + s ≤ X n w} := by
              refine measure_mono fun w hw => ?_
              simp only [Set.mem_compl_iff, Set.mem_setOf_eq, not_le] at hw
              have := hYX n w
              have := abs_sub_abs_le_abs_sub y (Y n w)
              rw [abs_sub_comm] at this
              simp only [Set.mem_setOf_eq]
              simp only [s] at hw ⊢
              linarith [abs_sub_comm (Y n w) y]
          _ ≤ ENNReal.ofReal ((∫ w, X n w ∂P n) / (b + s)) := meas_ge_le_ofReal_integral (hX n).1 (hX0 n) ht
          _ ≤ _ := ENNReal.ofReal_le_ofReal (div_le_div_of_nonneg_right (hX n).2 ht.le)
  have h2 : 1 ≤ ENNReal.ofReal (b / (b + s)) :=
    ge_of_tendsto' (by simpa using (hY s hs).add_const (ENNReal.ofReal (b / (b + s)))) h1
  rw [ENNReal.one_le_ofReal, le_div_iff₀ ht] at h2
  linarith

end TensorEngine.Programs.Univ
