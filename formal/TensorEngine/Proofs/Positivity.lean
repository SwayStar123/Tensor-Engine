/- Proofs of the generated claim statements of area Positivity (`TensorEngine/Generated/Positivity.lean`, generated
   from `tensor_engine/claims/positivity.py`). One `<claim>_identity_holds` (and `<claim>_scaling_holds`
   when the claim has an exponent reading) per claim; `TensorEngine/Axioms/Positivity.lean` checks they use no
   `sorry`. Helper lemmas: `Proofs/Positivity/{NonCancel,Norm,Attention,Elementwise}.lean` (namespace
   `TensorEngine.Positivity`), built on the exact identities of the Norm, Attention, Elementwise, Sums and Limits
   areas.

   Also here (`EXTRA_THEOREMS`): non-vacuity corollaries of the probabilistic lower bounds, with independent mean-zero
   entries (e.g. Gaussian init) in place of the uncorrelatedness hypotheses. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Generated.Positivity
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.Positivity.NonCancel
import TensorEngine.Proofs.Positivity.Norm
import TensorEngine.Proofs.Positivity.Attention
import TensorEngine.Proofs.Positivity.Elementwise
import TensorEngine.Proofs.Composition.Gaussian

open MeasureTheory ProbabilityTheory

namespace TensorEngine

open Ops

/-! ### Generic non-cancellation -/

theorem noncancel_correlated_identity_holds : noncancel_correlated_identity := by
  intro Ω _ _ X Y ρ hX hY hρ hcorr
  have h := Positivity.correlated_lower X Y ρ hX hY hρ hcorr
  have ha : 0 ≤ ∫ ω, (X ω) ^ 2 := integral_nonneg fun ω => sq_nonneg _
  have hb : 0 ≤ ∫ ω, (Y ω) ^ 2 := integral_nonneg fun ω => sq_nonneg _
  simp only [biasAdd]
  refine ⟨h, fun h1 => ?_, fun h1 => ?_⟩
  · nlinarith [mul_nonneg (sub_nonneg.mpr h1) hb]
  · nlinarith [mul_nonneg (sub_nonneg.mpr h1) ha]

theorem noncancel_correlated_scaling_holds : noncancel_correlated_scaling := by
  intro N α β ρ _ hρ
  simp only [one_mul]
  exact mul_le_mul_of_nonneg_left (max_le (le_add_of_nonneg_right (sq_nonneg _))
    (le_add_of_nonneg_left (sq_nonneg _))) (by linarith)

theorem noncancel_sum_identity_holds : noncancel_sum_identity := by
  intro Ω _ _ K X hX hcorr
  have h := Positivity.sum_lower X hX hcorr
  simp only [sumFin_eq_sum]
  refine ⟨h, fun i => le_trans ?_ h⟩
  exact Finset.single_le_sum (f := fun j => ∫ ω, (X j ω) ^ 2) (fun j _ => integral_nonneg fun ω => sq_nonneg _)
    (Finset.mem_univ i)

theorem noncancel_strict_dominance_identity_holds : noncancel_strict_dominance_identity := by
  intro Ω _ _
  refine ⟨fun X Y hX hY hdom => ?_, fun n x y hdom => ?_⟩
  · simp only [biasAdd]
    exact Positivity.dominance_lower X Y hX hY hdom
  · simp only [biasAdd]
    exact Positivity.dominance_lower_vec x y hdom

theorem noncancel_strict_dominance_scaling_holds : noncancel_strict_dominance_scaling := by
  intro N a b e e' hN ha hb hee hNbig
  simp only [one_mul]
  have hk : 0 < 2 * (e - e') := by linarith
  have hpow : 4 * b / a ≤ N ^ (2 * (e - e')) := by
    have hc : 0 ≤ 4 * b / a := by positivity
    have h1 := Real.rpow_le_rpow (Real.rpow_nonneg hc _) hNbig hk.le
    rwa [← Real.rpow_mul hc, one_div_mul_cancel hk.ne', Real.rpow_one] at h1
  rw [rpow_sq_eq hN, rpow_sq_eq hN]
  have hsplit : N ^ (2 * e) = N ^ (2 * (e - e')) * N ^ (2 * e') := by
    rw [← Real.rpow_add hN]; congr 1; ring
  rw [hsplit]
  have hpos : 0 < N ^ (2 * e') := Real.rpow_pos_of_pos hN _
  rw [div_le_iff₀ ha] at hpow
  nlinarith [mul_le_mul_of_nonneg_right hpow hpos.le]

/-! ### Norms -/

theorem rms_norm_output_lower_identity_holds : rms_norm_output_lower_identity := by
  intro n eps lo g x heps hms hle hlo
  refine ⟨fun hg => Positivity.rms_lower n eps lo g x heps hms hle hlo hg, fun c => ?_⟩
  exact Positivity.rms_lower n eps (c ^ 2) (fun _ => c) x heps hms hle (sq_nonneg c) (fun _ => le_rfl)

theorem rms_norm_output_lower_scaling_holds : rms_norm_output_lower_scaling := by
  intro N γ ξ c eps hN hc heps hξ
  refine ⟨by simp only [one_mul], fun hNle => ?_⟩
  have hk : 0 < -(2 * ξ) := by linarith
  have hce : 0 ≤ c / eps := by positivity
  have h1 := Real.rpow_le_rpow hN.le hNle hk.le
  rw [← Real.rpow_mul hce, one_div_mul_cancel hk.ne', Real.rpow_one, Real.rpow_neg hN.le,
    le_div_iff₀ heps] at h1
  rw [rpow_sq_eq hN]
  have hp : 0 < N ^ (2 * ξ) := Real.rpow_pos_of_pos hN _
  calc eps = (N ^ (2 * ξ))⁻¹ * eps * N ^ (2 * ξ) := by field_simp
    _ ≤ c * N ^ (2 * ξ) := mul_le_mul_of_nonneg_right h1 hp.le

theorem l2_norm_output_lower_identity_holds : l2_norm_output_lower_identity := by
  intro n eps lo g x heps hS hle hlo hg
  exact Positivity.l2_lower n eps lo g x heps hS hle hlo hg

theorem l2_norm_output_lower_scaling_holds : l2_norm_output_lower_scaling := by
  intro N γ f hN
  simp only [rpow_sq_eq hN]
  rw [← Real.rpow_sub hN]
  congr 2; ring

theorem rms_norm_backward_lower_init_identity_holds : rms_norm_backward_lower_init_identity := by
  intro Ω _ _ n eps s x u hn heps hD hL2 horth hvar
  exact Positivity.rms_backward_lower_init n eps s x u hn heps hD hL2 horth hvar

theorem rms_norm_backward_lower_init_scaling_holds : rms_norm_backward_lower_init_scaling := by
  intro N β γ ξ hN
  simp only [rpow_sq_eq hN]
  rw [← Real.rpow_add hN, ← Real.rpow_sub hN]
  congr 2; ring

theorem l2_norm_backward_lower_init_identity_holds : l2_norm_backward_lower_init_identity := by
  intro Ω _ _ n eps s x u hn heps hD hL2 horth hvar
  exact Positivity.l2_backward_lower_init n eps s x u hn heps hD hL2 horth hvar

theorem l2_norm_backward_lower_init_scaling_holds : l2_norm_backward_lower_init_scaling := by
  intro N β γ f ξ hN
  simp only [rpow_sq_eq hN]
  rw [← Real.rpow_add hN, ← Real.rpow_add hN, ← Real.rpow_sub hN]
  congr 2; ring

/-! ### Attention -/

theorem softmax_spread_lower_identity_holds : softmax_spread_lower_identity :=
  ⟨fun _ q s => Positivity.softmax_sum_sq_lower q s,
    fun _ q s B hB k hk => Positivity.softmax_entry_lower q s B hB k hk⟩

theorem softmax_spread_lower_scaling_holds : softmax_spread_lower_scaling := by
  intro N t hN
  rw [← Real.rpow_neg hN.le]
  congr 2; ring

theorem attend_noise_lower_identity_holds : attend_noise_lower_identity := by
  intro Ω _ _ T q sc p m s ξ hL2 horth hmean hvar
  refine ⟨Positivity.attend_noise T p m s ξ hL2 horth hmean hvar, ?_⟩
  have h1 := Positivity.attend_noise T (causalSoftmaxRow q sc) m s ξ hL2 horth hmean hvar
  have h2 := Positivity.softmax_sum_sq_lower q sc
  calc s ^ 2 / (((q : ℕ) : ℝ) + 1) = 1 / (((q : ℕ) : ℝ) + 1) * s ^ 2 := by ring
    _ ≤ (∑ k, causalSoftmaxRow q sc k ^ 2) * s ^ 2 := mul_le_mul_of_nonneg_right h2 (sq_nonneg s)
    _ ≤ _ := h1

theorem attend_noise_lower_scaling_holds : attend_noise_lower_scaling := by
  intro N k w σ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 1; ring

theorem attend_mean_lower_value_independence_identity_holds :
    attend_mean_lower_value_independence_identity := by
  intro Ω _ _ T q sc p m s ξ hL2 horth hmean hvar
  have lower (p' : Fin T → ℝ) :
      (∑ k, p' k) ^ 2 * m ^ 2 ≤ ∫ ω, (attend p' fun k => m + ξ k ω) ^ 2 := by
    rw [attend_mean_plus_noise_identity_holds T p' m s ξ hL2 horth hmean hvar]
    exact le_add_of_nonneg_right (mul_nonneg (Finset.sum_nonneg fun k _ => sq_nonneg _) (sq_nonneg s))
  refine ⟨lower p, ?_⟩
  simpa [causalSoftmaxRow_sum] using lower (causalSoftmaxRow q sc)

theorem attend_mean_lower_value_independence_scaling_holds :
    attend_mean_lower_value_independence_scaling := by
  intro N k w μ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 1
  ring

theorem softmax_backward_lower_init_identity_holds : softmax_backward_lower_init_identity := by
  intro Ω _ _ T q c s v hL2 horth hvar
  have e := Positivity.softmax_backward_init T q c s v hL2 horth hvar
  refine ⟨e, fun hq => ?_⟩
  rw [e]
  have hq' : (1 : ℝ) ≤ ((q : ℕ) : ℝ) := by exact_mod_cast hq
  have hK : (0 : ℝ) < ((q : ℕ) : ℝ) + 1 := by positivity
  rw [div_le_div_iff₀ (by positivity) (by positivity)]
  have h1 : ((q : ℕ) : ℝ) + 1 ≤ 2 * ((q : ℕ) : ℝ) := by linarith
  have h2 : 0 ≤ s ^ 2 * (((q : ℕ) : ℝ) + 1) ^ 2 := by positivity
  nlinarith [mul_le_mul_of_nonneg_right h1 h2]

theorem softmax_backward_lower_init_scaling_holds : softmax_backward_lower_init_scaling := by
  intro N t γ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_sub hN]
  congr 3; ring

theorem contract_self_lower_identity_holds : contract_self_lower_identity := by
  intro Ω _ _ T d factor s x q hL2 hvar
  exact Positivity.contract_self_rms T d factor s x q hL2 hvar

theorem contract_self_lower_scaling_holds : contract_self_lower_scaling := by
  intro N t α β κ hN
  simp only [← Real.rpow_add hN]
  congr 2; ring

/-! ### Elementwise -/

theorem lerp_lower_identity_holds : lerp_lower_identity := by
  intro Ω _ _ X Y w hX hY horth
  exact Positivity.lerp_lower' X Y w hX hY horth

theorem lerp_lower_scaling_holds : lerp_lower_scaling := by
  intro N α β σ hN
  refine ⟨by simp only [one_mul], ?_⟩
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 1; ring

theorem normalized_residual_forward_lower_init_identity_holds :
    normalized_residual_forward_lower_init_identity := by
  intro Ω _ _ n eps c X B hn heps hc hc1 hX hB horth
  have hXi : ∀ i, Integrable (fun ω => X i ω ^ 2) := fun i => (hX i).integrable_sq
  have hBi : ∀ i, Integrable (fun ω => B i ω ^ 2) := fun i => (hB i).integrable_sq
  have hXBi : ∀ i, Integrable (fun ω => X i ω * B i ω) := fun i => (hX i).integrable_mul (hB i)
  have hmix : ∀ i, Integrable (fun ω => (X i ω + c * (B i ω - X i ω)) ^ 2) := fun i => by
    have hm : MemLp (fun ω => X i ω + c * (B i ω - X i ω)) 2 :=
      (hX i).add (((hB i).sub (hX i)).const_mul c)
    exact hm.integrable_sq
  have hcoord : ∀ i, (∫ ω, (X i ω + c * (B i ω - X i ω)) ^ 2) =
      (1 - c) ^ 2 * (∫ ω, (X i ω) ^ 2) + c ^ 2 * (∫ ω, (B i ω) ^ 2) := by
    intro i
    have hfirst : Integrable (fun ω => (1 - c) ^ 2 * X i ω ^ 2) := (hXi i).const_mul _
    have hcross : Integrable (fun ω => 2 * c * (1 - c) * (X i ω * B i ω)) := (hXBi i).const_mul _
    have hlast : Integrable (fun ω => c ^ 2 * B i ω ^ 2) := (hBi i).const_mul _
    rw [show (fun ω => (X i ω + c * (B i ω - X i ω)) ^ 2) = fun ω =>
        (1 - c) ^ 2 * X i ω ^ 2 + 2 * c * (1 - c) * (X i ω * B i ω) + c ^ 2 * B i ω ^ 2
      from funext fun ω => by ring]
    calc
      _ = ∫ ω, (1 - c) ^ 2 * X i ω ^ 2 +
          (2 * c * (1 - c) * (X i ω * B i ω) + c ^ 2 * B i ω ^ 2) := by
            apply integral_congr_ae
            filter_upwards [] with ω
            ring
      _ = (∫ ω, (1 - c) ^ 2 * X i ω ^ 2) +
          (∫ ω, 2 * c * (1 - c) * (X i ω * B i ω) + c ^ 2 * B i ω ^ 2) :=
            integral_add hfirst (hcross.add hlast)
      _ = (∫ ω, (1 - c) ^ 2 * X i ω ^ 2) +
          ((∫ ω, 2 * c * (1 - c) * (X i ω * B i ω)) + (∫ ω, c ^ 2 * B i ω ^ 2)) := by
            rw [integral_add hcross hlast]
      _ = _ := by
        rw [integral_const_mul, integral_const_mul, integral_const_mul, horth]
        ring
  have hexact :
      (∫ ω, meanSquare n (normResidualMix 1 (fun _ => c) (fun i => X i ω) (fun i => B i ω)))
        = ((1 - c) ^ 2 * (∑ i, ∫ ω, (X i ω) ^ 2) + c ^ 2 * (∑ i, ∫ ω, (B i ω) ^ 2)) / n := by
    unfold meanSquare normResidualMix
    simp only [one_mul, sumFin_eq_sum]
    rw [integral_div, integral_finsetSum _ fun i _ => by simpa [pow_two] using hmix i]
    simp_rw [← pow_two, hcoord]
    rw [Finset.sum_add_distrib]
    simp only [← Finset.mul_sum]
    simp only [ofNat_real]
  refine ⟨hexact, ?_, ?_⟩
  · rw [hexact]
    have hnonneg : 0 ≤ ∑ i, ∫ ω, (B i ω) ^ 2 :=
      Finset.sum_nonneg fun i _ => integral_nonneg fun ω => sq_nonneg _
    have hnreal : (0 : ℝ) < n := by exact_mod_cast hn
    rw [div_le_div_iff_of_pos_right hnreal]
    nlinarith [sq_nonneg c]
  · intro ω hmpos hepsmix
    have h := normalized_residual_forward_identity_holds n eps 1 (fun _ => c)
      (fun i => X i ω) (fun i => B i ω) heps
    rw [h.2.1]
    have hden : 0 < meanSquare n (normResidualMix 1 (fun _ => c) (fun i => X i ω) (fun i => B i ω)) + eps := by
      have hm : 0 ≤ meanSquare n (normResidualMix 1 (fun _ => c) (fun i => X i ω) (fun i => B i ω)) :=
        meanSquare_nonneg _ _
      linarith
    rw [le_div_iff₀ hden]
    linarith

theorem normalized_residual_forward_lower_init_scaling_holds :
    normalized_residual_forward_lower_init_scaling := by
  intro N hN
  simp

/-- Non-vacuity: an independent centred two-point branch orthogonal to a nonzero fixed stream. -/
theorem normalized_residual_forward_lower_init_witness :
    let X : Fin 2 → Bool → ℝ := fun i _ => if i = 0 then 1 else 0
    let B : Fin 2 → Bool → ℝ := fun i ω => if i = 1 then if ω then 1 else -1 else 0
    (∀ i, ∑ ω, B i ω = 0) ∧ (∀ i ω, X i ω * B i ω = 0) ∧
      ∀ ω, (0 : ℝ) < meanSquare 2 (normResidualMix 1 (fun _ => (1 / 2 : ℝ))
        (fun i => X i ω) (fun i => B i ω)) := by
  dsimp
  refine ⟨?_, ?_, ?_⟩
  · intro i
    fin_cases i <;> norm_num [Fintype.univ_bool]
  · intro i ω
    fin_cases i <;> fin_cases ω <;> norm_num
  · intro ω
    fin_cases ω <;> norm_num [meanSquare, sumFin_eq_sum, normResidualMix]

theorem slice_backward_lower_init_scaling_holds : slice_backward_lower_init_scaling := by
  intro N γ hN
  simp only [rpow_sq_eq hN]
  congr 2
  ring

theorem slice_backward_lower_init_identity_holds : slice_backward_lower_init_identity := by
  intro Ω _ _ m n σ g s hm hL2 hvar
  unfold meanSquare reindex
  simp only [sumFin_eq_sum, ← pow_two]
  rw [integral_div, integral_finsetSum _ fun i _ => (hL2 i).integrable_sq]
  simp_rw [hvar]
  simp [Nat.cast_ne_zero.mpr (Nat.ne_of_gt hm)]

/-- A non-vacuous Gaussian instance: every retained coordinate is the same standard Gaussian marginal. -/
theorem slice_backward_lower_init_gaussian (m n : ℕ) (σ : Fin m → Fin n) (hm : 0 < m) :
    ∫ z, meanSquare m (reindex σ fun _ => z) ∂(gaussianReal 0 1) = 1 := by
  unfold meanSquare reindex
  simp only [sumFin_eq_sum, ← pow_two]
  rw [integral_div, integral_finsetSum]
  · rw [integral_sq_gaussianReal_zero]
    simp [Nat.cast_ne_zero.mpr (Nat.ne_of_gt hm)]
  · intro i hi
    simpa using (memLp_id_gaussianReal (μ := 0) (v := 1) 2).integrable_sq

theorem offset_lower_identity_holds : offset_lower_identity := by
  intro Ω _ _ X c hX
  exact Positivity.offset_lower' X c hX

theorem offset_lower_scaling_holds : offset_lower_scaling := by
  intro N α β _
  simp only [one_mul]
  exact max_le (le_add_of_nonneg_right (sq_nonneg _)) (le_add_of_nonneg_left (sq_nonneg _))

theorem mul_lower_glu_identity_holds : mul_lower_glu_identity := by
  intro Ω _ _ Ω' _ _ m d k1 k2 s1 s2 W1 W2 u i hL1 hL2 hi1 hi2 hI hm1 hm2 hv1 hv2 hu
  exact Positivity.glu_lower m d k1 k2 s1 s2 W1 W2 u i hL1 hL2 hi1 hi2 hI hm1 hm2 hv1 hv2 hu

theorem mul_lower_glu_scaling_holds : mul_lower_glu_scaling := by
  intro N α β hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 1; ring

theorem gaussian_layer_kurtosis_identity_holds : gaussian_layer_kurtosis_identity := by
  refine ⟨fun m d k a i => ?_, ?_⟩
  · obtain ⟨h4, h2⟩ := Positivity.gaussian_layer_moments m d k a i
    exact ⟨by rw [h4, h2], h2⟩
  · intro Ω' _ _ m d k lo hi x i
    exact Positivity.gaussian_layer_kappa m d k lo hi x i

/-! ### Non-vacuity: independent mean-zero entries (e.g. Gaussian init) satisfy the uncorrelatedness hypotheses -/

/-- `rms_norm_backward_lower_init` with independent, mean-zero gradient coordinates. -/
theorem rms_norm_backward_lower_init_independent {Ω : Type*} [MeasureSpace Ω]
    [IsProbabilityMeasure (volume : Measure Ω)] (n : ℕ) (eps s : ℝ) (x : Fin n → ℝ) (u : Fin n → Ω → ℝ)
    (hn : 0 < n) (heps : 0 ≤ eps) (hD : 0 < meanSquare n x + eps) (hL2 : ∀ j, MemLp (u j) 2)
    (hind : iIndepFun u) (hmean : ∀ j, ∫ ω, u j ω = 0) (hvar : ∀ j, ∫ ω, (u j ω) ^ 2 = s ^ 2) :
    (1 - 1 / (n : ℝ)) * (s ^ 2 / (meanSquare n x + eps))
      ≤ ∫ ω, meanSquare n (rmsnormVjp eps (fun j => u j ω) x) :=
  (Positivity.rms_backward_lower_init n eps s x u hn heps hD hL2
    (uncorrelated_of_iIndepFun u hL2 hind hmean) hvar).2

/-- `l2_norm_backward_lower_init` with independent, mean-zero gradient coordinates. -/
theorem l2_norm_backward_lower_init_independent {Ω : Type*} [MeasureSpace Ω]
    [IsProbabilityMeasure (volume : Measure Ω)] (n : ℕ) (eps s : ℝ) (x : Fin n → ℝ) (u : Fin n → Ω → ℝ)
    (hn : 0 < n) (heps : 0 ≤ eps) (hD : 0 < sumSq n x + eps) (hL2 : ∀ j, MemLp (u j) 2)
    (hind : iIndepFun u) (hmean : ∀ j, ∫ ω, u j ω = 0) (hvar : ∀ j, ∫ ω, (u j ω) ^ 2 = s ^ 2) :
    (1 - 1 / (n : ℝ)) * (s ^ 2 / (sumSq n x + eps))
      ≤ ∫ ω, meanSquare n (l2normVjp eps (fun j => u j ω) x) :=
  (Positivity.l2_backward_lower_init n eps s x u hn heps hD hL2
    (uncorrelated_of_iIndepFun u hL2 hind hmean) hvar).2

/-- `softmax_backward_lower_init` with independent, mean-zero values. -/
theorem softmax_backward_lower_init_independent {Ω : Type*} [MeasureSpace Ω]
    [IsProbabilityMeasure (volume : Measure Ω)] (T : ℕ) (q : Fin T) (c s : ℝ) (v : Fin T → Ω → ℝ)
    (hL2 : ∀ k, MemLp (v k) 2) (hind : iIndepFun v) (hmean : ∀ k, ∫ ω, v k ω = 0)
    (hvar : ∀ k, ∫ ω, (v k ω) ^ 2 = s ^ 2) :
    ∫ ω, ∑ k, (causalSoftmaxBackRow q (fun _ => c) (fun j => v j ω) k) ^ 2
      = ((q : ℕ) : ℝ) * s ^ 2 / (((q : ℕ) : ℝ) + 1) ^ 2 :=
  Positivity.softmax_backward_init T q c s v hL2 (uncorrelated_of_iIndepFun v hL2 hind hmean) hvar

/-- `attend_noise_lower` with independent, mean-zero value noise. -/
theorem attend_noise_lower_independent {Ω : Type*} [MeasureSpace Ω]
    [IsProbabilityMeasure (volume : Measure Ω)] (T : ℕ) (p : Fin T → ℝ) (m s : ℝ) (ξ : Fin T → Ω → ℝ)
    (hL2 : ∀ k, MemLp (ξ k) 2) (hind : iIndepFun ξ) (hmean : ∀ k, ∫ ω, ξ k ω = 0)
    (hvar : ∀ k, ∫ ω, (ξ k ω) ^ 2 = s ^ 2) :
    (∑ k, p k ^ 2) * s ^ 2 ≤ ∫ ω, (attend p fun k => m + ξ k ω) ^ 2 :=
  Positivity.attend_noise T p m s ξ hL2 (uncorrelated_of_iIndepFun ξ hL2 hind hmean) hmean hvar

/-- The common-value lower bound with independent, centred noise, a non-vacuous instance of value independence. -/
theorem attend_mean_lower_value_independence_independent {Ω : Type*} [MeasureSpace Ω]
    [IsProbabilityMeasure (volume : Measure Ω)] (T : ℕ) (q : Fin T) (sc : Fin T → ℝ) (m s : ℝ)
    (ξ : Fin T → Ω → ℝ) (hL2 : ∀ k, MemLp (ξ k) 2) (hind : iIndepFun ξ)
    (hmean : ∀ k, ∫ ω, ξ k ω = 0) (hvar : ∀ k, ∫ ω, (ξ k ω) ^ 2 = s ^ 2) :
    m ^ 2 ≤ ∫ ω, (attend (causalSoftmaxRow q sc) fun k => m + ξ k ω) ^ 2 := by
  have h : attend_mean_lower_value_independence_identity := attend_mean_lower_value_independence_identity_holds
  exact (@h Ω _ _ T q sc (causalSoftmaxRow q sc) m s ξ hL2
    (uncorrelated_of_iIndepFun ξ hL2 hind hmean) hmean hvar).2

/-- Gaussian init of a GLU's two projections: W1, W2 with iid N(0, v1) / N(0, v2) entries (indexed by (i, j)),
    independent of each other (product measure). -/
noncomputable def gluGaussianInit (m d : ℕ) (v1 v2 : NNReal) : Measure ((Fin m × Fin d → ℝ) × (Fin m × Fin d → ℝ)) :=
  (Measure.pi fun _ => gaussianReal 0 v1).prod (Measure.pi fun _ => gaussianReal 0 v2)

instance (m d : ℕ) (v1 v2 : NNReal) : IsProbabilityMeasure (gluGaussianInit m d v1 v2) := by
  unfold gluGaussianInit; infer_instance

/-- Non-vacuity of `mul_lower_glu`: on `gluGaussianInit` all its weight hypotheses hold (s1² = v1, s2² = v2), so for any
    input u independent of the weights with |u|² in L², E[(x y)²] ≥ E[x²] E[y²]. -/
theorem mul_lower_glu_gaussian {Ω' : Type*} [MeasureSpace Ω'] [IsProbabilityMeasure (volume : Measure Ω')]
    (m d : ℕ) (v1 v2 : NNReal) (k1 k2 : ℝ) (u : Ω' → Fin d → ℝ) (i : Fin m)
    (hu : MemLp (fun ω' => ∑ j, u ω' j ^ 2) 2) :
    (∫ ω', ∫ ω, (linear k1 (fun i' j => ω.1 (i', j)) (u ω') i) ^ 2 ∂(gluGaussianInit m d v1 v2))
        * (∫ ω', ∫ ω, (linear k2 (fun i' j => ω.2 (i', j)) (u ω') i) ^ 2 ∂(gluGaussianInit m d v1 v2))
      ≤ ∫ ω', ∫ ω, (mulElem (linear k1 (fun i' j => ω.1 (i', j)) (u ω') i)
          (linear k2 (fun i' j => ω.2 (i', j)) (u ω') i)) ^ 2 ∂(gluGaussianInit m d v1 v2) := by
  set μ := gluGaussianInit m d v1 v2
  have hc1 := coords_of_map_eq_pi (μ := μ) (fun ω : (Fin m × Fin d → ℝ) × (Fin m × Fin d → ℝ) => ω.1) measurable_fst _
    (by rw [show μ = gluGaussianInit m d v1 v2 from rfl, gluGaussianInit, Measure.map_fst_prod, measure_univ, one_smul])
  have hc2 := coords_of_map_eq_pi (μ := μ) (fun ω : (Fin m × Fin d → ℝ) × (Fin m × Fin d → ℝ) => ω.2) measurable_snd _
    (by rw [show μ = gluGaussianInit m d v1 v2 from rfl, gluGaussianInit, Measure.map_snd_prod, measure_univ, one_smul])
  have hinj : Function.Injective (fun j : Fin d => (i, j)) := fun _ _ h => by simpa using h
  have hrow1 : iIndepFun (fun j (ω : (Fin m × Fin d → ℝ) × (Fin m × Fin d → ℝ)) => ω.1 (i, j)) μ :=
    hc1.1.precomp hinj
  have hrow2 : iIndepFun (fun j (ω : (Fin m × Fin d → ℝ) × (Fin m × Fin d → ℝ)) => ω.2 (i, j)) μ :=
    hc2.1.precomp hinj
  have hI : IndepFun (fun (ω : (Fin m × Fin d → ℝ) × (Fin m × Fin d → ℝ)) (j : Fin d) => ω.1 (i, j))
      (fun ω (j : Fin d) => ω.2 (i, j)) μ := by
    have hX : Measurable (fun (a : Fin m × Fin d → ℝ) (j : Fin d) => a (i, j)) := by fun_prop
    exact indepFun_prod (μ := Measure.pi fun _ => gaussianReal 0 v1) (ν := Measure.pi fun _ => gaussianReal 0 v2) hX hX
  let ms : MeasureSpace ((Fin m × Fin d → ℝ) × (Fin m × Fin d → ℝ)) := ⟨μ⟩
  have hprob : @IsProbabilityMeasure ((Fin m × Fin d → ℝ) × (Fin m × Fin d → ℝ)) _
      (@volume ((Fin m × Fin d → ℝ) × (Fin m × Fin d → ℝ)) ms) := (inferInstance : IsProbabilityMeasure μ)
  have G1 := @gaussian_row_hypotheses ((Fin m × Fin d → ℝ) × (Fin m × Fin d → ℝ)) ms hprob d v1 0
    (fun j ω => ω.1 (i, j)) (fun _ => 0) (fun j => hc1.2 (i, j)) hrow1
  have G2 := @gaussian_row_hypotheses ((Fin m × Fin d → ℝ) × (Fin m × Fin d → ℝ)) ms hprob d v2 0
    (fun j ω => ω.2 (i, j)) (fun _ => 0) (fun j => hc2.2 (i, j)) hrow2
  have key := @Positivity.glu_lower ((Fin m × Fin d → ℝ) × (Fin m × Fin d → ℝ)) ms hprob Ω' _ _ m d k1 k2
    (Real.sqrt v1) (Real.sqrt v2) (fun i' j ω => ω.1 (i', j)) (fun i' j ω => ω.2 (i', j)) u i G1.1 G2.1 hrow1 hrow2
    hI G1.2.1 G2.2.1 (fun j => by rw [Real.sq_sqrt v1.coe_nonneg]; exact G1.2.2.1 j)
    (fun j => by rw [Real.sq_sqrt v2.coe_nonneg]; exact G2.2.2.1 j) hu
  exact key.2

end TensorEngine
