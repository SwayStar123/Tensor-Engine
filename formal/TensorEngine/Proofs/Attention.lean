/- Proofs of the generated claim statements of area Attention (`TensorEngine/Generated/Attention.lean`, generated
   from `tensor_engine/claims/attention.py`). One `<claim>_identity_holds` (and `<claim>_scaling_holds`
   when the claim has an exponent reading) per claim; `TensorEngine/Axioms/Attention.lean` checks they use no
   `sorry`.

   Also here: the backward maps of `Ops/Attention.lean` are the adjoints of their forward ops' derivatives
   (`contract_vjp`, `causalSoftmax_vjp`, `attend_vjp`: the derivative of t ↦ <dOut, op(x + t dx)> at 0 is
   <backward(dOut), dx>), and the softmax map is the row's Jacobian-vector product
   (`causalSoftmaxRow_hasDerivAt`). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.Chebyshev
import TensorEngine.Generated.Attention
import TensorEngine.Proofs.AttentionBasic
import TensorEngine.Proofs.AttnCalc.Softmax
import TensorEngine.Proofs.AttnCalc2.SelfContract
import TensorEngine.Proofs.AttnCond.Gaussian
import TensorEngine.Proofs.AttnCond.Norm
import TensorEngine.Proofs.AttnCond.Rope
import TensorEngine.Proofs.Common

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine

open Ops

/-! ### Claims -/

theorem rope_rotation_scaling_holds : rope_rotation_scaling := by
  intro N ξ hN
  simp only [rpow_sq_eq hN]
  congr 1; ring

theorem rope_rotation_identity_holds : rope_rotation_identity := by
  intro h freq scale inverse t x dx
  refine ⟨?_, fun j => ?_⟩
  · rw [Fin.sum_univ_add, Fin.sum_univ_add, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [ropeFreq_left, ropeFreq_right]
    have hcs := Real.cos_sq_add_sin_sq (ropeTurn freq scale inverse t i)
    linear_combination (x (Fin.castAdd h i) ^ 2 + x (Fin.natAdd h i) ^ 2) * hcs
  · refine Fin.addCases (fun i => ?_) (fun i => ?_) j
    · simp only [ropeFreq_left]; ring
    · simp only [ropeFreq_right]; ring

theorem attend_mean_plus_noise_scaling_holds : attend_mean_plus_noise_scaling := by
  intro N k w μ σ hN
  simp only [← Real.rpow_add hN, rpow_sq_eq hN]
  congr 2 <;> ring

theorem attend_mean_plus_noise_identity_holds : attend_mean_plus_noise_identity := by
  intro Ω _ _ T p m s ξ hξ horth hmean hvar
  have e : ∀ ω, Ops.attend p (fun k => m + ξ k ω) = ∑ k, p k * (m + ξ k ω) := fun ω => by
    simp [Ops.attend_eq]
  simp_rw [e]
  rw [Gram.expand_mean_noise p (fun _ => m) ξ hξ horth hmean]
  simp only [hvar]
  rw [← Finset.sum_mul, ← Finset.sum_mul]; ring

/-- The round-1 statement (independent values) as a corollary. -/
theorem attend_mean_plus_noise_independent {Ω : Type*} [MeasureSpace Ω]
    [IsProbabilityMeasure (volume : Measure Ω)] (T : ℕ) (p : Fin T → ℝ) (m s : ℝ) (ξ : Fin T → Ω → ℝ)
    (hL2 : ∀ k, MemLp (ξ k) 2) (hind : iIndepFun ξ) (hmean : ∀ k, ∫ ω, ξ k ω = 0)
    (hvar : ∀ k, ∫ ω, (ξ k ω) ^ 2 = s ^ 2) :
    ∫ ω, (Ops.attend p fun k => m + ξ k ω) ^ 2 = (∑ k, p k) ^ 2 * m ^ 2 + (∑ k, p k ^ 2) * s ^ 2 :=
  attend_mean_plus_noise_identity_holds T p m s ξ hL2 (uncorrelated_of_iIndepFun ξ hL2 hind hmean) hmean hvar

theorem contract_init_forward_scaling_holds : contract_init_forward_scaling := by
  intro N t α β κ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 1; ring

/-- The claim, conditionally on the input (the proof is `AttnCond.contract_init_forward_conditional`). -/
theorem contract_init_forward_identity_holds : contract_init_forward_identity := by
  intro X P Q _ _ _ μX μP μQ _ _ _ Tq Tk d factor sa sb A B q k hAm hBm hA2 hB2 hiso htr hint
  exact AttnCond.contract_init_forward_conditional μX μP μQ Tq Tk d factor sa sb A B q k hAm hBm hA2 hB2 hiso htr hint

theorem contract_self_diagonal_scaling_holds : contract_self_diagonal_scaling := by
  intro N t α β κ hN
  simp only [← Real.rpow_add hN]
  congr 1; ring

theorem contract_self_diagonal_identity_holds : contract_self_diagonal_identity := by
  intro Ω _ _ T d factor s x q hint hvar
  have hint' : ∀ c, Integrable (fun ω => x q c ω * x q c ω) := fun c => by simpa [sq] using hint c
  have hvar' : ∀ c, ∫ ω, x q c ω * x q c ω = s ^ 2 := fun c => by simpa [sq] using hvar c
  exact ⟨contract_coherent_mean factor (s ^ 2) x x q q hint' hvar',
    fun κ hint4 h4 hcross => AttnCalc2.self_contract_second_moment T d factor s κ x q hint4 h4 hcross,
    fun hf ω k => AttnCalc2.self_contract_cauchy_schwarz factor hf (fun q' c => x q' c ω) q k⟩

theorem contract_coherent_score_scaling_holds : contract_coherent_score_scaling := by
  intro N t α β κ cl ch ρ M hN ⟨hcl, hρ, hM⟩
  have he : N ^ (1 * α + 1 * β + 1 * t + 1 * κ) = N ^ κ * (N ^ t * (N ^ α * N ^ β)) := by
    simp only [one_mul, Real.rpow_add hN]
    ring
  have hk := Real.rpow_pos_of_pos hN κ
  have ht := Real.rpow_pos_of_pos hN t
  have hab := mul_pos (Real.rpow_pos_of_pos hN α) (Real.rpow_pos_of_pos hN β)
  rw [he]
  constructor
  · rw [← mul_pow]
    refine pow_le_pow_left₀ (by positivity) ?_ 2
    calc cl * (N ^ κ * (N ^ t * (N ^ α * N ^ β))) = N ^ κ * (N ^ t * (cl * (N ^ α * N ^ β))) := by ring
      _ ≤ N ^ κ * (N ^ t * ρ) := by gcongr
  · calc (N ^ κ) ^ 2 * ((N ^ t) ^ 2 * M) ≤ (N ^ κ) ^ 2 * ((N ^ t) ^ 2 * (ch * (N ^ α * N ^ β) ^ 2)) := by gcongr
      _ = ch * (N ^ κ * (N ^ t * (N ^ α * N ^ β))) ^ 2 := by ring

theorem contract_coherent_score_identity_holds : contract_coherent_score_identity := by
  intro Ω _ _ d factor ρ M a b hab hcorr
  have hmean := contract_coherent_mean factor ρ a b 0 0 hab hcorr
  refine ⟨hmean, fun hL2 => ?_, fun hint2 hM => ?_, fun R S hSS horth => ?_⟩
  · -- (E S)² ≤ E S²: the variance is nonnegative
    have hv := ProbabilityTheory.variance_eq_sub hL2
    have h0 := ProbabilityTheory.variance_nonneg
      (fun ω => Ops.contract factor (fun i c => a i c ω) (fun j c => b j c ω) 0 0) volume
    rw [hv] at h0
    simp only [Pi.pow_apply] at h0
    rw [← hmean]
    linarith
  · -- S² ≤ factor² d Σ_c (a_c b_c)² pointwise (Cauchy-Schwarz over the coordinates), then integrate
    have hpt : ∀ ω, (Ops.contract factor (fun i c => a i c ω) (fun j c => b j c ω) 0 0) ^ 2
        ≤ factor ^ 2 * ((d : ℝ) * ∑ c, (a 0 c ω * b 0 c ω) ^ 2) := fun ω => by
      rw [contract_apply, mul_pow, mul_comm]
      gcongr
      simpa using sq_sum_le_card_mul_sum_sq (s := Finset.univ) (f := fun c => a 0 c ω * b 0 c ω)
    have hsum : Integrable (fun ω => ∑ c, (a 0 c ω * b 0 c ω) ^ 2) := integrable_finsetSum _ fun c _ => hint2 c
    have hdom : Integrable (fun ω => factor ^ 2 * ((d : ℝ) * ∑ c, (a 0 c ω * b 0 c ω) ^ 2)) :=
      (hsum.const_mul _).const_mul _
    have hS : AEStronglyMeasurable
        (fun ω => (Ops.contract factor (fun i c => a i c ω) (fun j c => b j c ω) 0 0) ^ 2) volume := by
      have hsum : AEStronglyMeasurable (fun ω => ∑ c, a 0 c ω * b 0 c ω) volume := by
        have := Finset.aestronglyMeasurable_sum Finset.univ fun c _ => (hab c).aestronglyMeasurable
        convert this using 1
        funext ω
        simp [Finset.sum_apply]
      simp only [contract_apply]
      exact (hsum.mul_const _).pow 2
    have hSi : Integrable
        (fun ω => (Ops.contract factor (fun i c => a i c ω) (fun j c => b j c ω) 0 0) ^ 2) :=
      hdom.mono' hS (Filter.Eventually.of_forall fun ω => by
        rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
        exact hpt ω)
    refine (integral_mono hSi hdom hpt).trans ?_
    rw [integral_const_mul, integral_const_mul, integral_finsetSum _ fun c _ => hint2 c]
    have hb : ∑ c : Fin d, ∫ ω, (a 0 c ω * b 0 c ω) ^ 2 ≤ ∑ _c : Fin d, M := Finset.sum_le_sum fun c _ => hM c
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at hb
    have hd : (0 : ℝ) ≤ d := Nat.cast_nonneg d
    have hf : 0 ≤ factor ^ 2 := sq_nonneg _
    calc factor ^ 2 * ((d : ℝ) * ∑ c, ∫ ω, (a 0 c ω * b 0 c ω) ^ 2)
        ≤ factor ^ 2 * ((d : ℝ) * (d * M)) := by gcongr
      _ = factor ^ 2 * ((d : ℝ) ^ 2 * M) := by ring
  · -- uncorrelated slices add in mean square
    have e : ∀ ω, (∑ r, S r ω) ^ 2 = ∑ r, ∑ r', S r ω * S r' ω := fun ω => by
      rw [sq, Finset.sum_mul_sum]
    simp_rw [e]
    rw [integral_finsetSum _ fun r _ => integrable_finsetSum _ fun r' _ => hSS r r']
    refine Finset.sum_congr rfl fun r _ => ?_
    rw [integral_finsetSum _ fun r' _ => hSS r r', Finset.sum_eq_single r
      (fun r' _ hr' => horth r r' (Ne.symm hr')) (fun h => absurd (Finset.mem_univ r) h)]
    simp only [sq]

theorem contract_backward_keys_scaling_holds : contract_backward_keys_scaling := by
  intro N t γ κ μ σ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN, mul_add]
  congr 2 <;> ring

theorem contract_backward_keys_identity_holds : contract_backward_keys_identity := by
  intro Ω _ _ Tq Tk d factor s dS μ ξ q c hξ horth hmean hvar
  have e : ∀ ω, Ops.contractBackA factor dS (fun k c' => μ k c' + ξ k c' ω) q c
      = ∑ k, (factor * dS q k) * (μ k c + ξ k c ω) := fun ω => by
    simp only [contractBackA_apply]; exact Finset.sum_congr rfl fun k _ => by ring
  simp_rw [e]
  obtain ⟨h1, -⟩ := Gram.mean_noise_moment (fun k => factor * dS q k) (fun k => μ k c) (fun k ω => ξ k c ω) s
    hξ horth hmean hvar
  refine ⟨?_, by simpa using Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun k => dS q k) (fun k => μ k c)⟩
  have a : ∑ k, factor * dS q k * μ k c = factor * ∑ k, dS q k * μ k c := by
    rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun k _ => by ring
  have b : ∑ k, (factor * dS q k) ^ 2 = factor ^ 2 * ∑ k, dS q k ^ 2 := by
    rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun k _ => by ring
  rw [h1, a, b]; ring

theorem contract_backward_queries_scaling_holds : contract_backward_queries_scaling := by
  intro N t γ κ μ σ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN, mul_add]
  congr 2 <;> ring

theorem contract_backward_queries_identity_holds : contract_backward_queries_identity := by
  intro Ω _ _ Tq Tk d factor s dS μ ξ k c hξ horth hmean hvar
  have e : ∀ ω, Ops.contractBackB factor dS (fun q c' => μ q c' + ξ q c' ω) k c
      = ∑ q, (factor * dS q k) * (μ q c + ξ q c ω) := fun ω => by
    simp only [contractBackB_apply]; exact Finset.sum_congr rfl fun q _ => by ring
  simp_rw [e]
  obtain ⟨h1, -⟩ := Gram.mean_noise_moment (fun q => factor * dS q k) (fun q => μ q c) (fun q ω => ξ q c ω) s
    hξ horth hmean hvar
  refine ⟨?_, by simpa using Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun q => dS q k) (fun q => μ q c)⟩
  have a : ∑ q, factor * dS q k * μ q c = factor * ∑ q, dS q k * μ q c := by
    rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun q _ => by ring
  have b : ∑ q, (factor * dS q k) ^ 2 = factor ^ 2 * ∑ q, dS q k ^ 2 := by
    rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun q _ => by ring
  rw [h1, a, b]; ring

theorem softmax_uniform_init_scaling_holds : softmax_uniform_init_scaling := by
  intro N t hN
  rw [← Real.rpow_neg hN.le]
  congr 1; ring

theorem softmax_uniform_init_identity_holds : softmax_uniform_init_identity := by
  refine ⟨fun T q c k => causalSoftmaxRow_const q c k, fun T q s k => ⟨causalSoftmaxRow_nonneg q s k, ?_⟩,
    fun T q s M hM k hk => causalSoftmaxRow_spread q s M hM k hk⟩
  calc causalSoftmaxRow q s k ≤ ∑ j, causalSoftmaxRow q s j :=
        Finset.single_le_sum (f := fun j => causalSoftmaxRow q s j) (fun j _ => causalSoftmaxRow_nonneg q s j)
          (Finset.mem_univ k)
    _ = 1 := causalSoftmaxRow_sum q s

theorem softmax_derivative_scaling_holds : softmax_derivative_scaling := by
  intro N t γ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_sub hN]
  congr 1; ring

theorem softmax_derivative_identity_holds : softmax_derivative_identity := by
  refine ⟨fun T q s dP => ?_, fun T q c dP => ?_, fun T q s dP pmax hmax => ?_,
    fun T q s dP pmin h0 hmin => ?_, fun T q s dP M hM => ?_,
    -- any scores (round 3, `Proofs/AttnCalc/Softmax.lean`)
    fun T q s dP => AttnCalc.softmax_back_sq_exact q s dP,
    fun T q s dP => AttnCalc.softmax_back_quarter q s dP,
    fun T q s dP k0 => AttnCalc.softmax_back_saturated q s dP k0,
    fun T q s dP k0 htop => AttnCalc.softmax_back_top q s dP k0 htop,
    fun T q s k0 hk0 => AttnCalc.softmax_back_single q s k0 hk0,
    fun T q s dP c hs hm => AttnCalc.softmax_back_attain q s dP c hs hm⟩
  · -- every row sums to zero: Σ_k P_k (dP_k - D) = D - D Σ_k P_k = 0
    simp only [causalSoftmaxBackRow_apply, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul,
      causalSoftmaxRow_sum, one_mul]
    rw [sub_eq_zero]
    exact Finset.sum_congr rfl fun k _ => mul_comm _ _
  · set K : ℝ := ((q : ℕ) : ℝ) + 1 with hK
    have hKpos : 0 < K := by positivity
    set S := ∑ j, (if j ≤ q then dP j else 0) with hS
    set Q := ∑ k, (if k ≤ q then dP k ^ 2 else 0) with hQ
    have hD : ∑ j, dP j * causalSoftmaxRow q (fun _ => c) j = S / K := by
      simp only [causalSoftmaxRow_const, hS, Finset.sum_div]
      exact Finset.sum_congr rfl fun j _ => by split_ifs <;> ring
    have hback : ∀ k, causalSoftmaxBackRow q (fun _ => c) dP k
        = if k ≤ q then (dP k - S / K) / K else 0 := by
      intro k
      rw [causalSoftmaxBackRow_apply, hD, causalSoftmaxRow_const]
      split_ifs <;> ring
    have hsq : ∑ k, causalSoftmaxBackRow q (fun _ => c) dP k ^ 2 = (Q - S ^ 2 / K) / K ^ 2 := by
      simp only [hback]
      have hpt : ∀ k, (if k ≤ q then (dP k - S / K) / K else 0) ^ 2
          = ((if k ≤ q then dP k ^ 2 else 0) - 2 * (S / K) * (if k ≤ q then dP k else 0)
              + (S / K) ^ 2 * (if k ≤ q then (1 : ℝ) else 0)) / K ^ 2 := by
        intro k
        split_ifs
        · ring_nf
        · simp
      simp only [hpt]
      rw [← Finset.sum_div, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
        ← Finset.mul_sum, sum_ite_le_one q, ← hS, ← hQ, ← hK]
      field_simp
      ring
    refine ⟨hback, hsq, ?_⟩
    rw [hsq]
    apply div_le_div_of_nonneg_right _ (by positivity)
    exact sub_le_self _ (by positivity)
  · exact causalSoftmaxBackRow_sq_le q s dP pmax hmax
  · exact causalSoftmaxBackRow_sq_ge q s dP pmin h0 hmin
  · -- bounded score range: pmax = e^{2M}/K, pmin = e^{-2M}/K
    have hsp := causalSoftmaxRow_spread q s M hM
    have e4 : Real.exp (4 * M) / (((q : ℕ) : ℝ) + 1) ^ 2
        = (Real.exp (2 * M) / (((q : ℕ) : ℝ) + 1)) ^ 2 := by
      rw [div_pow, sq (Real.exp (2 * M)), ← Real.exp_add]; ring_nf
    have e4' : Real.exp (-(4 * M)) / (((q : ℕ) : ℝ) + 1) ^ 2
        = (Real.exp (-(2 * M)) / (((q : ℕ) : ℝ) + 1)) ^ 2 := by
      rw [div_pow, sq (Real.exp (-(2 * M))), ← Real.exp_add]; ring_nf
    refine ⟨?_, ?_⟩
    · rw [e4]; exact causalSoftmaxBackRow_sq_le q s dP _ fun k hk => (hsp k hk).2
    · rw [e4']; exact causalSoftmaxBackRow_sq_ge q s dP _ (by positivity) fun k hk => (hsp k hk).1

theorem attend_backward_values_scaling_holds : attend_backward_values_scaling := by
  intro N t w μ σ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 2 <;> ring

theorem attend_backward_values_identity_holds : attend_backward_values_identity := by
  intro Ω _ _ Tq Tk d s p μ ξ k c hξ horth hmean hvar
  have e : ∀ ω, Ops.attendBackV p (fun q c' => μ q c' + ξ q c' ω) k c
      = ∑ q, p q k * (μ q c + ξ q c ω) := fun ω => by
    rw [Ops.attendBackV_apply]; exact Finset.sum_congr rfl fun q _ => mul_comm _ _
  simp_rw [e]
  exact Gram.mean_noise_moment (fun q => p q k) (fun q => μ q c) (fun q ω => ξ q c ω) s
    hξ horth hmean hvar

theorem attend_backward_probs_scaling_holds : attend_backward_probs_scaling := by
  intro N t γ μ σ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 2 <;> ring

theorem attend_backward_probs_identity_holds : attend_backward_probs_identity := by
  intro Ω _ _ Tq Tk d s g μ ξ q k hξ horth hmean hvar
  have e : ∀ ω, Ops.attendBackP g (fun k' c => μ k' c + ξ k' c ω) q k
      = ∑ c, g q c * (μ k c + ξ k c ω) := fun ω => by simp
  simp_rw [e]
  exact Gram.mean_noise_moment (fun c => g q c) (fun c => μ k c) (fun c ω => ξ k c ω) s
    hξ horth hmean hvar

/-! ### The round-1 (independent) statements, as corollaries of the uncorrelated ones -/

theorem contract_backward_keys_independent {Ω : Type*} [MeasureSpace Ω]
    [IsProbabilityMeasure (volume : Measure Ω)]
    (Tq Tk d : ℕ) (factor s : ℝ) (dS : Fin Tq → Fin Tk → ℝ) (μ : Fin Tk → Fin d → ℝ)
    (ξ : Fin Tk → Fin d → Ω → ℝ) (q : Fin Tq) (c : Fin d)
    (hL2 : ∀ k, MemLp (ξ k c) 2) (hind : iIndepFun (fun k => ξ k c)) (hmean : ∀ k, ∫ ω, ξ k c ω = 0)
    (hvar : ∀ k, ∫ ω, (ξ k c ω) ^ 2 = s ^ 2) :
    ∫ ω, (Ops.contractBackA factor dS (fun k c' => μ k c' + ξ k c' ω) q c) ^ 2
        = factor ^ 2 * ((∑ k, dS q k * μ k c) ^ 2 + (∑ k, dS q k ^ 2) * s ^ 2) ∧
      (∑ k, dS q k * μ k c) ^ 2 ≤ (∑ k, dS q k ^ 2) * ∑ k, μ k c ^ 2 :=
  contract_backward_keys_identity_holds Tq Tk d factor s dS μ ξ q c hL2
    (uncorrelated_of_iIndepFun (fun k => ξ k c) hL2 hind hmean) hmean hvar

theorem contract_backward_queries_independent {Ω : Type*} [MeasureSpace Ω]
    [IsProbabilityMeasure (volume : Measure Ω)]
    (Tq Tk d : ℕ) (factor s : ℝ) (dS : Fin Tq → Fin Tk → ℝ) (μ : Fin Tq → Fin d → ℝ)
    (ξ : Fin Tq → Fin d → Ω → ℝ) (k : Fin Tk) (c : Fin d)
    (hL2 : ∀ q, MemLp (ξ q c) 2) (hind : iIndepFun (fun q => ξ q c)) (hmean : ∀ q, ∫ ω, ξ q c ω = 0)
    (hvar : ∀ q, ∫ ω, (ξ q c ω) ^ 2 = s ^ 2) :
    ∫ ω, (Ops.contractBackB factor dS (fun q c' => μ q c' + ξ q c' ω) k c) ^ 2
        = factor ^ 2 * ((∑ q, dS q k * μ q c) ^ 2 + (∑ q, dS q k ^ 2) * s ^ 2) ∧
      (∑ q, dS q k * μ q c) ^ 2 ≤ (∑ q, dS q k ^ 2) * ∑ q, μ q c ^ 2 :=
  contract_backward_queries_identity_holds Tq Tk d factor s dS μ ξ k c hL2
    (uncorrelated_of_iIndepFun (fun q => ξ q c) hL2 hind hmean) hmean hvar

theorem attend_backward_values_independent {Ω : Type*} [MeasureSpace Ω]
    [IsProbabilityMeasure (volume : Measure Ω)]
    (Tq Tk d : ℕ) (s : ℝ) (p : Fin Tq → Fin Tk → ℝ) (μ : Fin Tq → Fin d → ℝ)
    (ξ : Fin Tq → Fin d → Ω → ℝ) (k : Fin Tk) (c : Fin d)
    (hL2 : ∀ q, MemLp (ξ q c) 2) (hind : iIndepFun (fun q => ξ q c)) (hmean : ∀ q, ∫ ω, ξ q c ω = 0)
    (hvar : ∀ q, ∫ ω, (ξ q c ω) ^ 2 = s ^ 2) :
    ∫ ω, (Ops.attendBackV p (fun q c' => μ q c' + ξ q c' ω) k c) ^ 2
        = (∑ q, p q k * μ q c) ^ 2 + (∑ q, p q k ^ 2) * s ^ 2 ∧
      (∑ q, p q k * μ q c) ^ 2 ≤ (∑ q, p q k ^ 2) * ∑ q, μ q c ^ 2 :=
  attend_backward_values_identity_holds Tq Tk d s p μ ξ k c hL2
    (uncorrelated_of_iIndepFun (fun q => ξ q c) hL2 hind hmean) hmean hvar

theorem attend_backward_probs_independent {Ω : Type*} [MeasureSpace Ω]
    [IsProbabilityMeasure (volume : Measure Ω)]
    (Tq Tk d : ℕ) (s : ℝ) (g : Fin Tq → Fin d → ℝ) (μ : Fin Tk → Fin d → ℝ)
    (ξ : Fin Tk → Fin d → Ω → ℝ) (q : Fin Tq) (k : Fin Tk)
    (hL2 : ∀ c, MemLp (ξ k c) 2) (hind : iIndepFun (ξ k)) (hmean : ∀ c, ∫ ω, ξ k c ω = 0)
    (hvar : ∀ c, ∫ ω, (ξ k c ω) ^ 2 = s ^ 2) :
    ∫ ω, (Ops.attendBackP g (fun k' c => μ k' c + ξ k' c ω) q k) ^ 2
        = (∑ c, g q c * μ k c) ^ 2 + (∑ c, g q c ^ 2) * s ^ 2 ∧
      (∑ c, g q c * μ k c) ^ 2 ≤ (∑ c, g q c ^ 2) * ∑ c, μ k c ^ 2 :=
  attend_backward_probs_identity_holds Tq Tk d s g μ ξ q k hL2
    (uncorrelated_of_iIndepFun (ξ k) hL2 hind hmean) hmean hvar

end TensorEngine
