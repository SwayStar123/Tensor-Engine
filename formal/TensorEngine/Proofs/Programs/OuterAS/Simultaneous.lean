import Mathlib.Topology.ContinuousMap.SecondCountableSpace
import Mathlib.Topology.UniformSpace.CompactConvergence
import Mathlib.Algebra.Order.Star.Real
import TensorEngine.Proofs.Programs.Outer.Kernel

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.OuterAS

open Limits (PseudoLipschitz)

/-- Compactness of the sup-norm cube turns compact-open density into a uniform error bound. -/
private lemma exists_close_on_ball {j : ℕ} {s : Set C(Fin j → ℝ, ℝ)} {u : ℕ → s}
    (hu : DenseRange u) (f : s) (R : ℝ) {ε : ℝ} (hε : 0 < ε) :
    ∃ k, ∀ x, ‖x‖ ≤ R → |f.val x - (u k).val x| < ε := by
  let K := Metric.closedBall (0 : Fin j → ℝ) R
  have hval : Tendsto (fun g : s => g.val) (𝓝 f) (𝓝 f.val) :=
    continuous_subtype_val.continuousAt
  -- Uniform approximation on the compact ball defines a neighborhood within the subspace.
  have hunif := ContinuousMap.tendsto_iff_forall_isCompact_tendstoUniformlyOn.mp hval K
    (isCompact_closedBall _ _)
  have hnear : {g : s | ∀ x ∈ K, dist (f.val x) (g.val x) < ε} ∈ 𝓝 f :=
    Metric.tendstoUniformlyOn_iff.mp hunif ε hε
  obtain ⟨k, hk⟩ := hu.mem_nhds hnear
  refine ⟨k, fun x hx => ?_⟩
  have hxK : x ∈ K := by simpa only [K, Metric.mem_closedBall, dist_zero_right] using hx
  simpa only [Real.dist_eq] using hk x hxK

/-- One countable family of pseudo-Lipschitz tests approximates every pseudo-Lipschitz `f` of degree `p` to within
`ε (1 + ‖x‖)^(p + 2)` (a dense sequence in each growth class; the extra power controls the tail). -/
theorem countable_weighted_tests (j : ℕ) :
    ∃ g : ℕ → (Fin j → ℝ) → ℝ, (∀ k, ∃ (A : ℝ) (a : ℕ), PseudoLipschitz (g k) A a) ∧
      ∀ (f : (Fin j → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p →
        ∀ ε > (0 : ℝ), ∃ k, ∀ x, |f x - g k x| ≤ ε * (1 + ‖x‖) ^ (p + 2) := by
  classical
  -- Within each growth bound, the same radius controls the tails of all representatives.
  let s (p M : ℕ) : Set C(Fin j → ℝ, ℝ) := {F | (∃ L : ℝ, PseudoLipschitz F L p) ∧
    ∀ x, |F x| ≤ (M : ℝ) * (1 + ‖x‖) ^ (p + 1)}
  have sequences (p M : ℕ) : ∃ u : ℕ → s p M, DenseRange u := by
    letI : Nonempty (s p M) := by
      refine ⟨⟨⟨fun _ => 0, continuous_const⟩, ⟨0, ?_⟩, ?_⟩⟩
      · intro x y
        change |(0 : ℝ) - 0| ≤ 0 * (1 + ‖x‖ + ‖y‖) ^ p * ‖x - y‖
        simp
      · intro x
        change |(0 : ℝ)| ≤ (M : ℝ) * (1 + ‖x‖) ^ (p + 1)
        rw [abs_zero]
        positivity
    exact TopologicalSpace.exists_dense_seq (s p M)
  choose u hu using sequences
  -- Enumerate the degree, the integer growth bound, and the index in its dense sequence.
  obtain ⟨e, he⟩ := exists_surjective_nat (ℕ × ℕ × ℕ)
  let test (i : ℕ × ℕ × ℕ) : (Fin j → ℝ) → ℝ := (u i.1 i.2.1 i.2.2).val
  refine ⟨fun k => test (e k), ?_, ?_⟩
  · intro k
    obtain ⟨L, hL⟩ := (u (e k).1 (e k).2.1 (e k).2.2).property.1
    exact ⟨L, (e k).1, hL⟩
  intro f L p hf ε hε
  obtain ⟨M, hM⟩ := exists_nat_ge (|f 0| + |L|)
  have hgrowth (x : Fin j → ℝ) : |f x| ≤ (M : ℝ) * (1 + ‖x‖) ^ (p + 1) :=
    (hf.growth x).trans (mul_le_mul_of_nonneg_right hM (by positivity))
  let F : s p M := ⟨⟨f, hf.continuous⟩, ⟨L, hf⟩, hgrowth⟩
  let R : ℝ := 2 * (M : ℝ) / ε
  obtain ⟨i, hi⟩ := exists_close_on_ball (hu p M) F R hε
  obtain ⟨k, hk⟩ := he (p, M, i)
  refine ⟨k, fun x => ?_⟩
  change |f x - test (e k) x| ≤ ε * (1 + ‖x‖) ^ (p + 2)
  rw [hk]
  change |f x - (u p M i).val x| ≤ ε * (1 + ‖x‖) ^ (p + 2)
  by_cases hx : ‖x‖ ≤ R
  · have hw : 1 ≤ (1 + ‖x‖) ^ (p + 2) :=
      one_le_pow₀ (le_add_of_nonneg_right (norm_nonneg x))
    exact (hi x hx).le.trans (le_mul_of_one_le_right hε.le hw)
  -- Outside the ball the extra power pays for both growth bounds.
  · have hr : 2 * (M : ℝ) < ‖x‖ * ε := (div_lt_iff₀ hε).mp (lt_of_not_ge hx)
    have hcoef : 2 * (M : ℝ) ≤ ε * (1 + ‖x‖) := by
      rw [mul_add, mul_one, mul_comm ε ‖x‖]
      linarith only [hr, hε]
    calc
      |f x - (u p M i).val x| ≤ |f x| + |(u p M i).val x| := by
        simpa only [sub_eq_add_neg, abs_neg] using abs_add_le (f x) (-(u p M i).val x)
      _ ≤ (M : ℝ) * (1 + ‖x‖) ^ (p + 1) + M * (1 + ‖x‖) ^ (p + 1) :=
        add_le_add (hgrowth x) ((u p M i).property.2 x)
      _ = (2 * (M : ℝ)) * (1 + ‖x‖) ^ (p + 1) := by ring
      _ ≤ (ε * (1 + ‖x‖)) * (1 + ‖x‖) ^ (p + 1) :=
        mul_le_mul_of_nonneg_right hcoef (by positivity)
      _ = ε * (1 + ‖x‖) ^ (p + 2) := by
        change _ = ε * (1 + ‖x‖) ^ ((p + 1) + 1)
        rw [pow_succ (1 + ‖x‖) (p + 1)]
        ring

/-- Almost sure convergence uses a countable intersection to obtain one event for every PL test. -/
theorem ae_all_pl_tests {S : Type*} [MeasurableSpace S] {μ : Measure S} {j b : ℕ}
    (X : ∀ n : ℕ, S → Fin n → Fin j → ℝ) {Z : (Fin b → ℝ) → Fin j → ℝ} (hZ : Outer.CoordPL Z)
    (h : ∀ (f : (Fin j → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p →
      ∀ᵐ ω ∂μ, Tendsto (fun n => (∑ i, f (X n ω i)) / n) atTop (𝓝 (∫ ξ, f (Z ξ) ∂stdPi b))) :
    ∀ᵐ ω ∂μ, ∀ (f : (Fin j → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p →
      Tendsto (fun n => (∑ i, f (X n ω i)) / n) atTop (𝓝 (∫ ξ, f (Z ξ) ∂stdPi b)) := by
  classical
  let avg (ω : S) (f : (Fin j → ℝ) → ℝ) (n : ℕ) : ℝ := (∑ i, f (X n ω i)) / n
  let mean (f : (Fin j → ℝ) → ℝ) : ℝ := ∫ ξ, f (Z ξ) ∂stdPi b
  let weight (q : ℕ) (x : Fin j → ℝ) : ℝ := (1 + ‖x‖) ^ (q + 1)
  obtain ⟨g, hg, happrox⟩ := countable_weighted_tests j
  choose A a hpl using hg
  have hgAE (k : ℕ) : ∀ᵐ ω ∂μ, Tendsto (avg ω (g k)) atTop (𝓝 (mean (g k))) :=
    h (g k) (A k) (a k) (hpl k)
  have hwAE (q : ℕ) : ∀ᵐ ω ∂μ, Tendsto (avg ω (weight q)) atTop (𝓝 (mean (weight q))) :=
    h (weight q) _ q (Limits.pseudoLipschitz_one_add_norm_pow q)
  -- Intersect the two countable families before choosing an arbitrary test.
  filter_upwards [ae_all_iff.2 hgAE, ae_all_iff.2 hwAE] with ω hωg hωw
  intro f L p hf
  change Tendsto (avg ω f) atTop (𝓝 (mean f))
  apply Metric.tendsto_nhds.2
  intro ε hε
  let M := mean (weight (p + 1))
  have hM : 0 ≤ M := by
    change 0 ≤ ∫ ξ, (1 + ‖Z ξ‖) ^ ((p + 1) + 1) ∂stdPi b
    exact integral_nonneg fun ξ => by positivity
  -- Eventually the empirical and ket weight means sum to at most 2M + 1.
  have hbounded : ∀ᶠ n in atTop, avg ω (weight (p + 1)) n < M + 1 :=
    (hωw (p + 1)).eventually (gt_mem_nhds (show M < M + 1 by linarith))
  let δ := (ε / 2) / (2 * M + 1)
  have hden : 0 < 2 * M + 1 := by linarith
  have hδ : 0 < δ := div_pos (half_pos hε) hden
  have hbudget : δ * (2 * M + 1) = ε / 2 := div_mul_cancel₀ _ hden.ne'
  obtain ⟨k, hk⟩ := happrox f L p hf δ hδ
  -- Average the weighted pointwise error over the finite array.
  have hemp (n : ℕ) : |avg ω f n - avg ω (g k) n| ≤ δ * avg ω (weight (p + 1)) n := by
    simpa only [avg, ← Finset.mul_sum, mul_div_assoc] using
      (abs_avg_sub_le fun i => hk (X n ω i))
  -- Integrate the same error bound against the ket law.
  have hket : |mean f - mean (g k)| ≤ δ * M := by
    change |(∫ ξ, f (Z ξ) ∂stdPi b) - (∫ ξ, g k (Z ξ) ∂stdPi b)| ≤ δ * M
    rw [← integral_sub (StableDeg.integrable_comp_Z hZ hf) (StableDeg.integrable_comp_Z hZ (hpl k))]
    have hwInt : Integrable (fun ξ => δ * weight (p + 1) (Z ξ)) (stdPi b) :=
      (hZ.integrable_pow (p + 2)).const_mul δ
    have hInt := norm_integral_le_of_norm_le (f := fun ξ => f (Z ξ) - g k (Z ξ)) hwInt
      (Eventually.of_forall fun ξ => by
        rw [Real.norm_eq_abs]
        exact hk (Z ξ))
    simpa only [M, mean, Real.norm_eq_abs, integral_const_mul] using hInt
  -- Spend the other half of the tolerance on convergence of the single approximant.
  filter_upwards [Metric.tendsto_nhds.1 (hωg k) (ε / 2) (half_pos hε), hbounded] with n hn hw
  rw [Real.dist_eq] at hn ⊢
  have hEmpBound := (hemp n).trans (mul_le_mul_of_nonneg_left hw.le hδ.le)
  have htri := StableDeg.abs_sub_le_three (avg ω f n) (avg ω (g k) n) (mean (g k)) (mean f)
  rw [abs_sub_comm (mean (g k)) (mean f)] at htri
  calc
    |avg ω f n - mean f| < δ * (M + 1) + ε / 2 + δ * M := by
      linarith only [htri, hEmpBound, hn, hket]
    _ = δ * (2 * M + 1) + ε / 2 := by ring
    _ = ε := by
      rw [hbudget]
      ring

end TensorEngine.Programs.OuterAS
