/- Proofs of the generated claim statements (`TensorEngine/Generated.lean`).

   The statements are generated from `tensor_engine/claims.py` and quantify over the executable op
   definitions (`TensorEngine/Ops.lean`) at ℝ; this file only proves them, through the bridge lemmas
   of `TensorEngine/OpsReal.lean`. If a claim changes, the generated statement changes and the proof
   below must be re-checked by Lean. -/
import TensorEngine.Generated

open MeasureTheory ProbabilityTheory

namespace TensorEngine

open Ops

/-! ### Exponent readings (real powers of a positive base) -/

private lemma rpow_sq {N : ℝ} (hN : 0 < N) (a : ℝ) : (N ^ a) ^ 2 = N ^ (2 * a) := by
  rw [← Real.rpow_natCast, ← Real.rpow_mul hN.le, mul_comm]
  norm_num

theorem sum_of_mean_plus_noise_scaling_holds : sum_of_mean_plus_noise_scaling := by
  intro N k μ σ hN
  simp only [rpow_sq hN, ← Real.rpow_add hN]
  congr 2 <;> ring

theorem linear_init_forward_scaling_holds : linear_init_forward_scaling := by
  intro N f σ ξ κ hN
  simp only [rpow_sq hN, ← Real.rpow_add hN]
  congr 1; ring

theorem aligned_update_action_scaling_holds : aligned_update_action_scaling := by
  intro N f α ξ hN
  simp only [rpow_sq hN, ← Real.rpow_add hN]
  congr 1; ring

theorem rms_norm_output_scaling_holds : rms_norm_output_scaling := by
  intro N γ hN
  simp only [rpow_sq hN]
  congr 1; ring

theorem rope_rotation_scaling_holds : rope_rotation_scaling := by
  intro N ξ hN
  simp only [rpow_sq hN]
  congr 1; ring

theorem attend_mean_plus_noise_scaling_holds : attend_mean_plus_noise_scaling := by
  intro N k w μ σ hN
  simp only [← Real.rpow_add hN, rpow_sq hN]
  congr 2 <;> ring

/-! ### Second moments of weighted sums of independent terms (Finset form) -/

/-- E[(Σ_j W_j x_j)²] = s² Σ_j x_j² for independent, mean-zero W_j of second moment s². -/
theorem second_moment_weighted {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (n : ℕ) (s : ℝ) (W : Fin n → Ω → ℝ) (x : Fin n → ℝ)
    (hL2 : ∀ j, MemLp (W j) 2) (hind : iIndepFun W) (hmean : ∀ j, ∫ ω, W j ω = 0)
    (hvar : ∀ j, ∫ ω, (W j ω) ^ 2 = s ^ 2) :
    ∫ ω, (∑ j, W j ω * x j) ^ 2 = s ^ 2 * ∑ j, x j ^ 2 := by
  -- Second moments of the entries: E[W_i W_j] = s² if i = j, else E[W_i] E[W_j] = 0.
  have hcross : ∀ i j, ∫ ω, W i ω * W j ω = if i = j then s ^ 2 else 0 := by
    intro i j
    split_ifs with h
    · subst h
      simpa [sq] using hvar i
    · rw [(hind.indepFun h).integral_fun_mul_eq_mul_integral (hL2 i).aestronglyMeasurable
        (hL2 j).aestronglyMeasurable, hmean i, zero_mul]
  have hint : ∀ i j, Integrable (fun ω => W i ω * W j ω) := fun i j =>
    (hL2 i).integrable_mul (hL2 j)
  calc ∫ ω, (∑ j, W j ω * x j) ^ 2
      = ∫ ω, ∑ i, ∑ j, (W i ω * W j ω) * (x i * x j) := by
        congr 1
        ext ω
        rw [sq, Finset.sum_mul_sum]
        refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
        ring
    _ = ∑ i, ∑ j, (∫ ω, W i ω * W j ω) * (x i * x j) := by
        rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => (hint i j).mul_const _]
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [integral_finsetSum _ fun j _ => (hint i j).mul_const _]
        refine Finset.sum_congr rfl fun j _ => ?_
        exact integral_mul_const _ _
    _ = s ^ 2 * ∑ j, x j ^ 2 := by
        simp only [hcross, ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ite_true,
          Finset.mul_sum]
        refine Finset.sum_congr rfl fun j _ => ?_
        ring

/-- E[(Σ_j p_j (m + ξ_j))²] = (Σ p)² m² + (Σ p²) s² for independent, mean-zero ξ_j of second
    moment s² and fixed weights p. -/
theorem mean_plus_noise_weighted {Ω : Type*} [MeasureSpace Ω]
    [IsProbabilityMeasure (volume : Measure Ω)]
    (n : ℕ) (p : Fin n → ℝ) (m s : ℝ) (ξ : Fin n → Ω → ℝ)
    (hL2 : ∀ j, MemLp (ξ j) 2) (hind : iIndepFun ξ) (hmean : ∀ j, ∫ ω, ξ j ω = 0)
    (hvar : ∀ j, ∫ ω, (ξ j ω) ^ 2 = s ^ 2) :
    ∫ ω, (∑ j, p j * (m + ξ j ω)) ^ 2 = (∑ j, p j) ^ 2 * m ^ 2 + (∑ j, p j ^ 2) * s ^ 2 := by
  set X : Ω → ℝ := fun ω => ∑ j, ξ j ω * p j with hX
  have hnoise : ∫ ω, X ω ^ 2 = s ^ 2 * ∑ j, p j ^ 2 :=
    second_moment_weighted n s ξ p hL2 hind hmean hvar
  have hXL2 : MemLp X 2 := memLp_finsetSum _ fun j _ => (hL2 j).mul_const (p j)
  have hXint : Integrable X := hXL2.integrable one_le_two
  have hXmean : ∫ ω, X ω = 0 := by
    rw [hX, integral_finsetSum _ fun j _ => ((hL2 j).integrable one_le_two).mul_const _]
    simp [integral_mul_const, hmean]
  have hexpand : ∀ ω, (∑ j, p j * (m + ξ j ω)) ^ 2
      = ((∑ j, p j) * m) ^ 2 + (2 * (∑ j, p j) * m) * X ω + X ω ^ 2 := by
    intro ω
    have : ∑ j, p j * (m + ξ j ω) = (∑ j, p j) * m + X ω := by
      rw [hX, Finset.sum_mul, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun j _ => by ring
    rw [this]
    ring
  simp_rw [hexpand]
  have hlin : Integrable (fun ω => ((∑ j, p j) * m) ^ 2 + (2 * (∑ j, p j) * m) * X ω) :=
    (integrable_const _).add (hXint.const_mul _)
  rw [integral_add hlin hXL2.integrable_sq, integral_add (integrable_const _) (hXint.const_mul _),
    integral_const, integral_const_mul, hXmean, hnoise]
  simp
  ring

/-! ### Exact identities, about the executable ops -/

theorem aligned_update_action_identity_holds : aligned_update_action_identity := by
  intro m n k a x i
  rw [linear_apply, Finset.mul_sum, Finset.mul_sum, Finset.sum_mul]
  exact Finset.sum_congr rfl fun j _ => by ring

theorem linear_init_forward_identity_holds : linear_init_forward_identity := by
  intro Ω _ _ m n k s W x i hL2 hind hmean hvar
  simp only [linear_apply]
  have h := second_moment_weighted n s (W i) x hL2 hind hmean hvar
  calc ∫ ω, ((∑ j, W i j ω * x j) * k) ^ 2
      = ∫ ω, k ^ 2 * (∑ j, W i j ω * x j) ^ 2 := by
        congr 1; ext ω; ring
    _ = k ^ 2 * (s ^ 2 * ∑ j, x j ^ 2) := by rw [integral_const_mul, h]

theorem sum_of_mean_plus_noise_identity_holds : sum_of_mean_plus_noise_identity := by
  intro Ω _ _ K m s ξ hL2 hind hmean hvar
  have h := mean_plus_noise_weighted K (fun _ => 1) m s ξ hL2 hind hmean hvar
  simp only [one_mul, one_pow, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul, mul_one] at h
  simpa only [sumFin_eq_sum] using h

theorem attend_mean_plus_noise_identity_holds : attend_mean_plus_noise_identity := by
  intro Ω _ _ T p m s ξ hL2 hind hmean hvar
  simpa only [attend_eq] using mean_plus_noise_weighted T p m s ξ hL2 hind hmean hvar

theorem rms_norm_output_identity_holds : rms_norm_output_identity := by
  intro n eps g x heps
  have hms := meanSquare_nonneg n x
  have hpos : 0 ≤ meanSquare n x + eps := by linarith
  have hR : Real.sqrt (meanSquare n x + eps) ^ 2 = meanSquare n x + eps := Real.sq_sqrt hpos
  have hout : meanSquare n (rmsnormGain eps (fun _ => g) x)
      = g ^ 2 * (meanSquare n x / (meanSquare n x + eps)) := by
    have key : ∀ i, (rmsnormGain eps (fun _ => g) x i) ^ 2
        = g ^ 2 / (meanSquare n x + eps) * x i ^ 2 := by
      intro i
      rw [rmsnormGain_apply, mul_pow, div_pow, hR]
      ring
    rw [meanSquare_eq n (rmsnormGain eps (fun _ => g) x), Finset.sum_congr rfl fun i _ => key i,
      ← Finset.mul_sum, mul_div_assoc, ← meanSquare_eq]
    ring
  refine ⟨hout, ?_⟩
  rw [hout]
  exact mul_le_of_le_one_right (sq_nonneg g) (div_le_one_of_le₀ (by linarith) hpos)

theorem rope_rotation_identity_holds : rope_rotation_identity := by
  intro base t h x dx
  refine ⟨?_, fun j => ?_⟩
  · rw [Fin.sum_univ_add, Fin.sum_univ_add, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [rope_left, rope_right]
    have hcs := Real.cos_sq_add_sin_sq (ropeAngle base t h i)
    linear_combination (x (Fin.castAdd h i) ^ 2 + x (Fin.natAdd h i) ^ 2) * hcs
  · refine Fin.addCases (fun i => ?_) (fun i => ?_) j
    · simp only [rope_left]; ring
    · simp only [rope_right]; ring

end TensorEngine
