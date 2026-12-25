/- Proofs of the generated claim statements of area Updates (`TensorEngine/Generated/Updates.lean`, generated
   from `tensor_engine/claims/updates.py`). One `<claim>_identity_holds` (and `<claim>_scaling_holds`
   when the claim has an exponent reading) per claim; `TensorEngine/Axioms/Updates.lean` checks they use no
   `sorry`. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Basic.Real.Sign
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.MeasureTheory.Integral.Gamma
import Mathlib.Probability.Distributions.Gaussian.HasGaussianLaw.Independence
import Mathlib.Analysis.Real.Pi.Bounds
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Generated.Updates
import TensorEngine.Proofs.AttnCalc2.AdamTwoSided
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.UpdatesBasic
import TensorEngine.Proofs.Gram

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
  intro Ω _ _ m n k s D X i hD hX hiid hind hmean hvar
  have e : ∀ ω, (Ops.linear k (fun i' j => D i' j ω) (fun j => X j ω) i) ^ 2
      = (∑ j, k * (D i j ω * X j ω)) ^ 2 := fun ω => by
    rw [linear_apply, Finset.sum_mul]
    congr 1; exact Finset.sum_congr rfl fun j _ => by ring
  simp_rw [e]
  exact Gram.expand_rows (D i) X k s hind hD hX (fun j j' hjj' =>
    Gram.entry_orth_of_indep_centred (hiid.indepFun hjj') (hD j) (hD j') (hmean j)) hvar

-- helper lemmas of this area (own namespace, so they cannot clash with other areas' helpers)
namespace Updates

section Gaussian

variable {Ω : Type*} [MeasureSpace Ω]

end Gaussian

end Updates

open Updates

theorem sign_update_coherence_scaling_holds : sign_update_coherence_scaling := by
  intro N f p μ hN hp hμ
  have hA : (N ^ ((1 : ℝ) * f + ((-1 : ℝ) / 2) * p)) ^ 2 = (N ^ f) ^ 2 * N ^ (-p) := by
    rw [rpow_sq_eq hN, rpow_sq_eq hN, ← Real.rpow_add hN]; congr 1; ring
  have hB : (N ^ (((1 : ℝ) / 2) * f)) ^ 2 = N ^ f := by
    rw [rpow_sq_eq hN]; congr 1; ring
  rw [hA, hB, hμ]
  have hn : 0 < N ^ f := Real.rpow_pos_of_pos hN f
  have ht : 0 < N ^ (-p) := Real.rpow_pos_of_pos hN (-p)
  set n := N ^ f
  set t := N ^ (-p)
  set q := 2 / Real.pi with hq
  have hq0 : 0 < q := div_pos two_pos Real.pi_pos
  have hq1 : q ≤ 1 := by rw [hq, div_le_one Real.pi_pos]; linarith [Real.pi_gt_three]
  have hq2 : 1 - q ≤ q := by
    rw [hq]; rw [sub_le_iff_le_add, ← two_mul, mul_div_assoc', le_div_iff₀ Real.pi_pos]
    linarith [Real.pi_le_four]
  have hnt : 0 ≤ n ^ 2 * t := by positivity
  constructor
  · nlinarith [mul_nonneg hn.le (sub_nonneg.2 hp), mul_nonneg hnt (sub_nonneg.2 hq2),
      mul_nonneg hn.le (mul_nonneg hq0.le (sub_nonneg.2 hp))]
  · nlinarith [mul_nonneg hnt (sub_nonneg.2 hq1), mul_nonneg hn.le (mul_nonneg hq0.le ht.le)]

theorem sign_update_coherence_identity_holds : sign_update_coherence_identity := by
  refine ⟨?_, fun b1 b2 α mα vα hmα0 hvα0 hmα hvα G m v hm0 hv0 hm hv t =>
    AttnCalc2.adam_fixed_direction b1 b2 α mα vα hmα0 hvα0 hmα hvα G m v hm0 hv0 hm hv t,
    fun m n k ρ G x i => ?_⟩
  swap
  · -- the update is linear in its entries: ρ sign(G) acts as ρ times sign(G) (round 3)
    simp only [linear_apply, Finset.sum_mul, Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by ring
  intro Ω _ _ m n k c v X R i hv hind hXR hX hR
  set μ := Real.sqrt (2 / Real.pi) * c i / Real.sqrt (c i ^ 2 + v) with hμ
  have hv' : (0 : ℝ) < v := lt_of_le_of_ne v.2 (by exact_mod_cast hv.symm)
  have hw : (0 : ℝ) < c i ^ 2 + v := by positivity
  -- μ² = (2/π) c²/(c² + v) ≤ 1
  have hμsq : μ ^ 2 = 2 / Real.pi * (c i ^ 2 / (c i ^ 2 + v)) := by
    rw [hμ, div_pow, mul_pow, Real.sq_sqrt (by positivity), Real.sq_sqrt hw.le]; ring
  have hμ1 : μ ^ 2 ≤ 1 := by
    rw [hμsq]
    have h1 : c i ^ 2 / (c i ^ 2 + v) ≤ 1 := by rw [div_le_one hw]; linarith
    have h2 : 2 / Real.pi ≤ 1 := by rw [div_le_one Real.pi_pos]; linarith [Real.pi_gt_three]
    have h3 : 0 ≤ c i ^ 2 / (c i ^ 2 + v) := by positivity
    nlinarith
  -- the terms y_j = X_j sign(c X_j + R_j)
  set y : Fin n → Ω → ℝ := fun j ω => X j ω * Real.sign (c i * X j ω + R i j ω) with hy
  have hX2 : ∀ j, MemLp (X j) 2 := fun j => memLp_two_of_gaussian (hX j)
  have hymeas : ∀ j, AEStronglyMeasurable (y j) := fun j =>
    (hX2 j).aestronglyMeasurable.mul ((measurable_real_sign.comp_aemeasurable
      (((hX2 j).aemeasurable.const_mul (c i)).add (hR j).aemeasurable)).aestronglyMeasurable)
  have hy2 : ∀ j, MemLp (y j) 2 := fun j => (hX2 j).of_le (hymeas j) (ae_of_all _ fun ω => by
    simp only [hy, Real.norm_eq_abs, abs_mul]
    exact mul_le_of_le_one_right (abs_nonneg _) (abs_real_sign_le_one _))
  have hmean_y : ∀ j, ∫ ω, y j ω = μ := fun j =>
    sign_stein_identity (c i) v (X j) (R i j) hv (hXR j) (hX j) (hR j)
  -- E[y_j²] = E[X_j²] = 1, since c X_j + R_j ≠ 0 almost surely
  have hsq_y : ∀ j, ∫ ω, y j ω ^ 2 = 1 := by
    intro j
    have hlaw := hasLaw_sign_argument (c i) v (X j) (R i j) (hXR j) (hX j) (hR j)
    have hcoe : ((⟨c i ^ 2, sq_nonneg (c i)⟩ + v : NNReal) : ℝ) = c i ^ 2 + v := rfl
    have hne : (⟨c i ^ 2, sq_nonneg (c i)⟩ + v : NNReal) ≠ 0 := by
      intro h
      have := congrArg (fun x : NNReal => (x : ℝ)) h
      simp only [hcoe, NNReal.coe_zero] at this
      linarith
    have h0 : volume {ω | c i * X j ω + R i j ω = 0} = 0 := by
      rw [hlaw.measure_eq (p := fun x => x = 0) (measurableSet_singleton 0)]
      have := nullSingletonClass_gaussianReal (μ := 0) hne
      exact measure_singleton 0
    have hae : ∀ᵐ ω, c i * X j ω + R i j ω ≠ 0 := ae_iff.2 (by simpa using h0)
    calc ∫ ω, y j ω ^ 2 = ∫ ω, X j ω ^ 2 := integral_congr_ae (hae.mono fun ω h => by
          simp only [hy]
          rw [mul_pow, real_sign_sq_of_ne_zero h, mul_one])
      _ = 1 := integral_sq_of_std_gaussian (hX j)
  -- the fluctuations ξ_j = y_j - μ: independent, mean zero, second moment 1 - μ²
  have hξind : iIndepFun (fun j ω => y j ω - μ) := by
    have h := hind.comp (fun _ p => p.1 * Real.sign (c i * p.1 + p.2) - μ) (fun _ =>
      (measurable_fst.mul (measurable_real_sign.comp
        ((measurable_fst.const_mul _).add measurable_snd))).sub_const _)
    exact h
  have hξ2 : ∀ j, MemLp (fun ω => y j ω - μ) 2 := fun j => (hy2 j).sub (memLp_const μ)
  have hξmean : ∀ j, ∫ ω, (y j ω - μ) = 0 := by
    intro j
    rw [integral_sub ((hy2 j).integrable one_le_two) (integrable_const μ), hmean_y j]
    simp
  have hξvar : ∀ j, ∫ ω, (y j ω - μ) ^ 2 = Real.sqrt (1 - μ ^ 2) ^ 2 := by
    intro j
    rw [Real.sq_sqrt (sub_nonneg.2 hμ1)]
    have he : ∀ ω, (y j ω - μ) ^ 2 = (y j ω ^ 2 + (-2 * μ) * y j ω) + μ ^ 2 := fun ω => by ring
    simp_rw [he]
    have hi1 : Integrable (fun ω => y j ω ^ 2) := (hy2 j).integrable_sq
    have hi2 : Integrable (fun ω => -2 * μ * y j ω) := ((hy2 j).integrable one_le_two).const_mul _
    have hi12 : Integrable (fun ω => y j ω ^ 2 + -2 * μ * y j ω) := hi1.add hi2
    rw [integral_add hi12 (integrable_const _), integral_add hi1 hi2, integral_const_mul, hsq_y j,
      hmean_y j]
    simp
    ring
  have hmain := mean_plus_noise_weighted n (fun _ => (1 : ℝ)) μ (Real.sqrt (1 - μ ^ 2))
    (fun j ω => y j ω - μ) hξ2 hξind hξmean hξvar
  simp only [linear_apply]
  calc ∫ ω, ((∑ j, Real.sign (c i * X j ω + R i j ω) * X j ω) * k) ^ 2
      = ∫ ω, k ^ 2 * (∑ j, (fun _ => (1 : ℝ)) j * (μ + (fun j ω => y j ω - μ) j ω)) ^ 2 := by
        congr 1; ext ω
        rw [mul_pow, mul_comm]
        congr 2
        exact Finset.sum_congr rfl fun j _ => by simp only [hy]; ring
    _ = k ^ 2 * ((n : ℝ) ^ 2 * μ ^ 2 + n * (1 - μ ^ 2)) := by
        rw [integral_const_mul, hmain, Real.sq_sqrt (sub_nonneg.2 hμ1)]
        simp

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
  refine ⟨?_, ?_, ?_, ?_⟩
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
  · -- the executed step: Q = U diag(s) Vᵀ with singular values in [lo, hi]
    intro r U V s lo hi hU hV hlo hs hs'
    rw [← Finset.sum_mul]
    set w : Fin r → ℝ := fun c => ∑ j', V j' c * x j' with hw
    have hy : ∀ i, ∑ j, (∑ c, U i c * s c * V j c) * x j = ∑ c, U i c * (s c * w c) := fun i => by
      simp only [hw, Finset.mul_sum, Finset.sum_mul]
      rw [Finset.sum_comm]
      exact Finset.sum_congr rfl fun c _ => Finset.sum_congr rfl fun j _ => by ring
    have h1 : ∑ j, x j * ∑ c, V j c * w c = ∑ c, w c ^ 2 := by
      simp only [Finset.mul_sum]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun c _ => ?_
      rw [sq, hw]
      simp only [Finset.sum_mul]
      exact Finset.sum_congr rfl fun j _ => by ring
    have h2 : ∑ j, (∑ c, V j c * w c) ^ 2 = ∑ c, w c ^ 2 := sum_sq_of_orthonormal V w hV
    have hP : ∑ j, x j ^ 2 - ∑ j, (x j - ∑ c, V j c * w c) ^ 2 = ∑ c, w c ^ 2 := by
      have h3 : ∑ j, (x j - ∑ c, V j c * w c) ^ 2
          = ∑ j, x j ^ 2 - 2 * ∑ j, x j * ∑ c, V j c * w c + ∑ j, (∑ c, V j c * w c) ^ 2 := by
        rw [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
        exact Finset.sum_congr rfl fun j _ => by ring
      rw [h3, h1, h2]; ring
    have hact : ∑ i, (∑ j, (∑ c, U i c * s c * V j c) * x j) ^ 2 = ∑ c, s c ^ 2 * w c ^ 2 := by
      simp only [hy]
      rw [sum_sq_of_orthonormal U (fun c => s c * w c) hU]
      exact Finset.sum_congr rfl fun c _ => by ring
    have hfro : ∑ i, ∑ j, (∑ c, U i c * s c * V j c) ^ 2 = ∑ c, s c ^ 2 := by
      calc ∑ i, ∑ j, (∑ c, U i c * s c * V j c) ^ 2
          = ∑ j, ∑ i, (∑ c, U i c * (s c * V j c)) ^ 2 := by
            rw [Finset.sum_comm]
            simp only [mul_assoc]
        _ = ∑ j, ∑ c, (s c * V j c) ^ 2 :=
            Finset.sum_congr rfl fun j _ => sum_sq_of_orthonormal U (fun c => s c * V j c) hU
        _ = ∑ c, s c ^ 2 * ∑ j, V j c * V j c := by
            rw [Finset.sum_comm]
            refine Finset.sum_congr rfl fun c _ => ?_
            rw [Finset.mul_sum]
            exact Finset.sum_congr rfl fun j _ => by ring
        _ = ∑ c, s c ^ 2 := by simp [hV]
    have hslo : ∀ c, lo ^ 2 ≤ s c ^ 2 := fun c => pow_le_pow_left₀ hlo (hs c) 2
    have hshi : ∀ c, s c ^ 2 ≤ hi ^ 2 := fun c => pow_le_pow_left₀ (hlo.trans (hs c)) (hs' c) 2
    rw [hP, hact, hfro]
    refine ⟨?_, ?_, ?_, ?_⟩
    · rw [mul_comm (k ^ 2), mul_assoc, mul_comm (k ^ 2), ← mul_assoc]
      refine mul_le_mul_of_nonneg_right ?_ (sq_nonneg k)
      rw [Finset.mul_sum]
      exact Finset.sum_le_sum fun c _ => mul_le_mul_of_nonneg_right (hslo c) (sq_nonneg _)
    · rw [mul_comm (k ^ 2), mul_assoc, mul_comm (k ^ 2), ← mul_assoc]
      refine mul_le_mul_of_nonneg_right ?_ (sq_nonneg k)
      rw [Finset.mul_sum]
      exact Finset.sum_le_sum fun c _ => mul_le_mul_of_nonneg_right (hshi c) (sq_nonneg _)
    · calc lo ^ 2 * r = ∑ _c : Fin r, lo ^ 2 := by simp [mul_comm]
        _ ≤ ∑ c, s c ^ 2 := Finset.sum_le_sum fun c _ => hslo c
    · calc ∑ c, s c ^ 2 ≤ ∑ _c : Fin r, hi ^ 2 := Finset.sum_le_sum fun c _ => hshi c
        _ = hi ^ 2 * r := by simp [mul_comm]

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
