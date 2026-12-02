/- Proofs of the generated claim statements of area Updates (`TensorEngine/Generated/Updates.lean`, generated
   from `tensor_engine/claims/updates.py`). One `<claim>_identity_holds` (and `<claim>_scaling_holds`
   when the claim has an exponent reading) per claim; `TensorEngine/Axioms/Updates.lean` checks they use no
   `sorry`. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Basic.Real.Sign
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Distributions.Gaussian.HasGaussianLaw.Independence
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Generated.Updates
import TensorEngine.Proofs.AttnCalc2.AdamTwoSided
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.SignStein.SumMoment

open MeasureTheory ProbabilityTheory

namespace TensorEngine

open Ops

/-! ### Aligned update (deterministic) -/

theorem aligned_update_action_scaling_holds : aligned_update_action_scaling := by
  intro N f α ξ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 1; ring

theorem aligned_update_action_identity_holds : aligned_update_action_identity := by
  intro m n k a x i
  rw [linear_apply, Finset.mul_sum, Finset.mul_sum, Finset.sum_mul]
  exact Finset.sum_congr rfl fun j _ => by ring

/-! ### Independent update (CLT) -/

theorem independent_update_action_scaling_holds : independent_update_action_scaling := by
  intro N f α ξ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 1; ring

theorem independent_update_action_identity_holds : independent_update_action_identity := by
  intro Ω _ _ m n k s D X i hD hX hind hDX hmean hvar
  -- E[D_a D_b] = s² δ_ab
  have hcross : ∀ a b, ∫ ω, D i a ω * D i b ω = if a = b then s ^ 2 else 0 := by
    intro a b
    split_ifs with h
    · subst h
      simpa [sq] using hvar a
    · rw [(hind.indepFun h).integral_fun_mul_eq_mul_integral (hD a).aestronglyMeasurable
        (hD b).aestronglyMeasurable, hmean a, zero_mul]
  have hDm : AEMeasurable (fun ω j => D i j ω) := AEMeasurable.of_eval fun j => (hD j).aemeasurable
  have hXm : AEMeasurable (fun ω j => X j ω) := AEMeasurable.of_eval fun j => (hX j).aemeasurable
  -- E[(D_a D_b)(X_a X_b)] = E[D_a D_b] E[X_a X_b], by independence of the row and the input
  have hprod : ∀ a b, ∫ ω, (D i a ω * D i b ω) * (X a ω * X b ω)
      = (∫ ω, D i a ω * D i b ω) * ∫ ω, X a ω * X b ω := by
    intro a b
    exact hDX.integral_fun_comp_mul_comp (f := fun d : Fin n → ℝ => d a * d b)
      (g := fun x : Fin n → ℝ => x a * x b) hDm hXm (by fun_prop) (by fun_prop)
  have hint : ∀ a b, Integrable (fun ω => (D i a ω * D i b ω) * (X a ω * X b ω)) := by
    intro a b
    have h := hDX.comp (φ := fun d : Fin n → ℝ => d a * d b) (ψ := fun x : Fin n → ℝ => x a * x b)
      (by fun_prop) (by fun_prop)
    exact h.integrable_mul ((hD a).integrable_mul (hD b)) ((hX a).integrable_mul (hX b))
  simp only [linear_apply]
  calc ∫ ω, ((∑ j, D i j ω * X j ω) * k) ^ 2
      = ∫ ω, k ^ 2 * ∑ a, ∑ b, (D i a ω * D i b ω) * (X a ω * X b ω) := by
        congr 1; ext ω
        rw [mul_pow, sq (∑ j, D i j ω * X j ω), Finset.sum_mul_sum, mul_comm]
        congr 1
        exact Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => by ring
    _ = k ^ 2 * ∑ a, ∑ b, (∫ ω, D i a ω * D i b ω) * ∫ ω, X a ω * X b ω := by
        rw [integral_const_mul, integral_finsetSum _ fun a _ => integrable_finsetSum _ fun b _ => hint a b]
        congr 1
        refine Finset.sum_congr rfl fun a _ => ?_
        rw [integral_finsetSum _ fun b _ => hint a b]
        exact Finset.sum_congr rfl fun b _ => hprod a b
    _ = k ^ 2 * (s ^ 2 * ∑ j, ∫ ω, (X j ω) ^ 2) := by
        simp only [hcross, ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ite_true,
          Finset.mul_sum, sq]

open Updates

theorem sign_update_coherence_scaling_holds : sign_update_coherence_scaling := by
  have hA : ∀ N f p : ℝ, 0 < N →
      (N ^ ((1 : ℝ) * f + ((-1 : ℝ) / 2) * p)) ^ 2 = (N ^ f) ^ 2 * N ^ (-p) := fun N f p hN => by
    rw [rpow_sq_eq hN, rpow_sq_eq hN, ← Real.rpow_add hN]; congr 1; ring
  have hB : ∀ N f : ℝ, 0 < N → (N ^ (((1 : ℝ) / 2) * f)) ^ 2 = N ^ f := fun N f hN => by
    rw [rpow_sq_eq hN]; congr 1; ring
  refine ⟨fun N f p μ a b hN hf hp hlo hhi => ?_, fun N f p μ a b hN hlo hhi => ?_, fun N f μ s hN hs => ?_⟩
  · rw [hA N f p hN, hB N f hN]
    have ht : 0 < N ^ (-p) := Real.rpow_pos_of_pos hN (-p)
    set n := N ^ f
    set t := N ^ (-p)
    have hn0 : 0 ≤ n := by linarith
    have hS : 0 ≤ n ^ 2 * t + n := by positivity
    have hμ0 : 0 ≤ μ ^ 2 := sq_nonneg μ
    -- H = n + (n² - n) μ² is monotone in μ² (n ≥ 1)
    have hnn : 0 ≤ n ^ 2 - n := by nlinarith
    refine ⟨?_, ?_⟩
    · rcases le_or_gt (min a (1 / 2)) 0 with hs | hs
      · nlinarith [mul_nonpos_of_nonpos_of_nonneg hs hS, mul_nonneg hnn hμ0]
      · -- H - s T ≥ n (1 - s - s t) ≥ n (1 - 2 s) ≥ 0 with s = min a (1/2) ≤ a
        set s := min a (1 / 2)
        have hst : s * t ≤ μ ^ 2 := (mul_le_mul_of_nonneg_right (min_le_left a _) ht.le).trans hlo
        have hs2 : s ≤ 1 / 2 := min_le_right a _
        nlinarith [mul_le_mul_of_nonneg_left hst hnn, mul_nonneg hn0 (mul_nonneg hs.le (sub_nonneg.2 hp)),
          mul_nonneg hn0 (sub_nonneg.2 hs2)]
    · have hnt : 0 ≤ n ^ 2 * t := by positivity
      nlinarith [mul_le_mul_of_nonneg_left hhi hnn, mul_le_mul_of_nonneg_right (le_max_right 1 b) hnt,
        mul_le_mul_of_nonneg_right (le_max_left 1 b) hn0, hμ0.trans hhi, ht]
  · -- the coherent term alone: n² μ² against n² / P_eff
    rw [hA N f p hN]
    constructor
    · calc a * ((N ^ f) ^ 2 * N ^ (-p)) = (N ^ f) ^ 2 * (a * N ^ (-p)) := by ring
        _ ≤ (N ^ f) ^ 2 * μ ^ 2 := mul_le_mul_of_nonneg_left hlo (sq_nonneg _)
    · calc (N ^ f) ^ 2 * μ ^ 2 ≤ (N ^ f) ^ 2 * (b * N ^ (-p)) := mul_le_mul_of_nonneg_left hhi (sq_nonneg _)
        _ = b * ((N ^ f) ^ 2 * N ^ (-p)) := by ring
  · -- the own term alone: n (1 - μ²) against n, informative below for s < 1
    rw [hB N f hN]
    have hn : 0 ≤ N ^ f := (Real.rpow_pos_of_pos hN f).le
    constructor
    · calc (1 - s) * N ^ f = N ^ f * (1 - s) := by ring
        _ ≤ N ^ f * (1 - μ ^ 2) := mul_le_mul_of_nonneg_left (by linarith) hn
    · nlinarith [mul_nonneg hn (sq_nonneg μ)]

theorem sign_update_coherence_identity_holds : sign_update_coherence_identity := by
  refine ⟨fun m n k μ X G i hX hG hind h2 h0 hμ => ?_, fun m n k μ X G i hX hG hμ => ?_,
    fun c v X R hv hXR hX hR => ⟨?_,
    sign_stein_identity c v X R hv hXR hX hR⟩, fun b1 b2 α mα vα hmα0 hvα0 hmα hvα G m v hm0 hv0 hm hv t =>
    AttnCalc2.adam_fixed_direction b1 b2 α mα vα hmα0 hvα0 hmα hvα G m v hm0 hv0 hm hv t,
    fun m n k ρ G x i => ?_⟩
  · -- distribution-free: the response law `SignStein.response_sum` on row i, times k²
    have h := SignStein.response_sum X (G i) μ hX hG hind h2 h0 hμ
    simp only [linear_apply]
    calc ∫ ω, ((∑ j, Real.sign (G i j ω) * X j ω) * k) ^ 2
        = ∫ ω, k ^ 2 * (∑ j, X j ω * Real.sign (G i j ω)) ^ 2 := by
          congr 1; ext ω
          rw [mul_pow, mul_comm]
          congr 2
          exact Finset.sum_congr rfl fun j _ => mul_comm _ _
      _ = k ^ 2 * ((n : ℝ) ^ 2 * μ ^ 2 + n * (1 - μ ^ 2)) := by
          rw [integral_const_mul, h]; ring
  · -- the mean, by linearity: each term is integrable, |x_j sign G_j| ≤ |x_j|
    have hint : ∀ j, Integrable (fun ω => Real.sign (G i j ω) * X j ω) := fun j =>
      (hX j).mono ((measurable_real_sign.comp_aemeasurable (hG j)).aestronglyMeasurable.mul
        (hX j).aestronglyMeasurable) (ae_of_all _ fun ω => by
          simp only [Real.norm_eq_abs, abs_mul]
          exact mul_le_of_le_one_left (abs_nonneg _) (abs_real_sign_le_one _))
    have hμ' : ∀ j, ∫ ω, Real.sign (G i j ω) * X j ω = μ := fun j =>
      (integral_congr_ae (ae_of_all _ fun ω => mul_comm _ _)).trans (hμ j)
    simp only [linear_apply]
    rw [integral_mul_const, integral_finsetSum _ fun j _ => hint j]
    simp only [hμ', Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    ring
  · -- the Gaussian argument c X + R ~ N(0, c² + v) has no atom at 0
    have hv' : (0 : ℝ) < v := lt_of_le_of_ne v.2 (by exact_mod_cast hv.symm)
    have hlaw := hasLaw_sign_argument c v X R hXR hX hR
    have hcoe : ((⟨c ^ 2, sq_nonneg c⟩ + v : NNReal) : ℝ) = c ^ 2 + v := rfl
    have hne : (⟨c ^ 2, sq_nonneg c⟩ + v : NNReal) ≠ 0 := by
      intro h
      have := congrArg (fun x : NNReal => (x : ℝ)) h
      simp only [hcoe, NNReal.coe_zero] at this
      nlinarith [sq_nonneg c]
    have h0 : volume {ω | c * X ω + R ω = 0} = 0 := by
      rw [hlaw.measure_eq (p := fun x => x = 0) (measurableSet_singleton 0)]
      have := nullSingletonClass_gaussianReal (μ := 0) hne
      exact measure_singleton 0
    exact ae_iff.2 (by simpa using h0)
  · -- the update is linear in its entries: ρ sign(G) acts as ρ times sign(G) (round 3)
    simp only [linear_apply, Finset.sum_mul, Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by ring

/-! ### Flat (orthogonalised, Muon) update -/

theorem flat_update_action_scaling_holds : flat_update_action_scaling := by
  intro N o f q p α ξ hN1
  have hN : 0 < N := lt_of_lt_of_le one_pos hN1
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN, ← Real.rpow_sub hN]
  -- N^(-min(q, p)/2) = max(N^(-q/2), N^(-p/2)) for N ≥ 1: the larger term has the smaller rank
  rcases le_total q p with h | h
  · rw [min_eq_left h, max_eq_left (Real.rpow_le_rpow_of_exponent_le hN1 (by linarith))]
    congr 1; ring
  · rw [min_eq_right h, max_eq_right (Real.rpow_le_rpow_of_exponent_le hN1 (by linarith))]
    congr 1; ring

theorem flat_update_action_identity_holds : flat_update_action_identity := by
  intro m n k Q x
  simp only [linear_apply, mul_pow]
  rw [← Finset.sum_mul]
  refine ⟨?_, ?_, ?_⟩
  · intro hQ
    set y : Fin m → ℝ := fun i => ∑ j, Q i j * x j with hy
    -- Σ_j x_j (Qᵀ y)_j = |y|²  and  |Qᵀ y|² = |y|² (rows of Q orthonormal = columns of Qᵀ)
    have h1 : ∑ j, x j * ∑ i, Q i j * y i = ∑ i, y i ^ 2 := by
      simp only [Finset.mul_sum]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [sq, hy]
      simp only [Finset.sum_mul]
      exact Finset.sum_congr rfl fun j _ => by ring
    have h2 : ∑ j, (∑ i, Q i j * y i) ^ 2 = ∑ i, y i ^ 2 :=
      sum_sq_of_orthonormal (fun j i => Q i j) y hQ
    have h3 : ∑ j, (x j - ∑ i, Q i j * y i) ^ 2
        = ∑ j, x j ^ 2 - 2 * ∑ j, x j * ∑ i, Q i j * y i + ∑ j, (∑ i, Q i j * y i) ^ 2 := by
      rw [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun j _ => by ring
    refine ⟨?_, ?_⟩
    · rw [h3, h1, h2]; ring
    · calc ∑ i, ∑ j, Q i j ^ 2 = ∑ i, ∑ j, Q i j * Q i j := by simp [sq]
        _ = m := by simp [hQ]
  · intro hQ
    refine ⟨?_, ?_⟩
    · rw [sum_sq_of_orthonormal Q x hQ]; ring
    · calc ∑ i, ∑ j, Q i j ^ 2 = ∑ j, ∑ i, Q i j * Q i j := by rw [Finset.sum_comm]; simp [sq]
        _ = n := by simp [hQ]
  · -- any rank r: Q = U Vᵀ with orthonormal columns in U and V
    intro r U V hU hV
    rw [← Finset.sum_mul]
    set w : Fin r → ℝ := fun c => ∑ j', V j' c * x j' with hw
    have hy : ∀ i, ∑ j, (∑ c, U i c * V j c) * x j = ∑ c, U i c * w c := fun i => by
      simp only [hw, Finset.mul_sum, Finset.sum_mul]
      rw [Finset.sum_comm]
      exact Finset.sum_congr rfl fun c _ => Finset.sum_congr rfl fun j _ => by ring
    -- Σ_j x_j (V w)_j = |w|²  and  |V w|² = |w|²
    have h1 : ∑ j, x j * ∑ c, V j c * w c = ∑ c, w c ^ 2 := by
      simp only [Finset.mul_sum]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun c _ => ?_
      rw [sq, hw]
      simp only [Finset.sum_mul]
      exact Finset.sum_congr rfl fun j _ => by ring
    have h2 : ∑ j, (∑ c, V j c * w c) ^ 2 = ∑ c, w c ^ 2 := sum_sq_of_orthonormal V w hV
    have h3 : ∑ j, (x j - ∑ c, V j c * w c) ^ 2
        = ∑ j, x j ^ 2 - 2 * ∑ j, x j * ∑ c, V j c * w c + ∑ j, (∑ c, V j c * w c) ^ 2 := by
      rw [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun j _ => by ring
    refine ⟨?_, ?_⟩
    · simp only [hy]
      rw [sum_sq_of_orthonormal U w hU, h3, h1, h2]; ring
    · calc ∑ i, ∑ j, (∑ c, U i c * V j c) ^ 2 = ∑ j, ∑ i, (∑ c, U i c * V j c) ^ 2 := Finset.sum_comm
        _ = ∑ j, ∑ c, V j c ^ 2 := Finset.sum_congr rfl fun j _ => sum_sq_of_orthonormal U (fun c => V j c) hU
        _ = ∑ c, ∑ j, V j c * V j c := by rw [Finset.sum_comm]; simp [sq]
        _ = r := by simp [hV]

/-! ### Newton-Schulz (Muon's `orthogonalise`) -/

namespace Updates

open Matrix

variable {p q r : ℕ}

end Updates

theorem newton_schulz_spectral_identity_holds : newton_schulz_spectral_identity := by
  intro m n r steps eps U s V hU hV
  simp only [div_eq_inv_mul]
  set M := U * Matrix.diagonal s * V.transpose
  have hfrob : ∑ i, ∑ j, (Matrix.of.symm M) i j ^ 2 = ∑ k, s k ^ 2 := svd_frobenius hU hV s
  have hP : (fun t : ℝ => Ops.nsA * t + Ops.nsB * t ^ 3 + Ops.nsC * t ^ 5)
      = fun t : ℝ => 3.4445 * t + -4.7750 * t ^ 3 + 2.0315 * t ^ 5 := rfl
  rw [Ops.orthogonalise_eq, hfrob, Equiv.apply_symm_apply, svd_smul]
  split_ifs with h
  · rw [svd_transpose, nsStepMatrix_iterate_svd hV hU, svd_transpose, hP]
  · rw [nsStepMatrix_iterate_svd hU hV, hP]

namespace Updates

end Updates

theorem newton_schulz_band_identity_holds : newton_schulz_band_identity := by
  unfold newton_schulz_band_identity
  have hP : (fun t : ℝ => 3.4445 * t + -4.7750 * t ^ 3 + 2.0315 * t ^ 5) = nsPoly := rfl
  rw [hP]
  exact ⟨fun k t hk hδ h1 => nsPoly_band hk hδ (by linarith), fun k t h0 h1 => nsPoly_iterate_growth h0 h1 k⟩

end TensorEngine
