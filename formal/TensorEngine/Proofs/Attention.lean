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
import TensorEngine.Generated.Attention
import TensorEngine.Proofs.AttentionBasic
import TensorEngine.Proofs.AttnCalc.Softmax
import TensorEngine.Proofs.AttnCalc2.SelfContract
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.AttnCond.Gaussian
import TensorEngine.Proofs.AttnCond.Norm
import TensorEngine.Proofs.AttnCond.Rope

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine

open Ops

/-! ### Claims -/

theorem rope_rotation_scaling_holds : rope_rotation_scaling := by
  intro N ξ hN
  simp only [rpow_sq_eq hN]
  congr 1; ring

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

theorem attend_mean_plus_noise_scaling_holds : attend_mean_plus_noise_scaling := by
  intro N k w μ σ hN
  simp only [← Real.rpow_add hN, rpow_sq_eq hN]
  congr 2 <;> ring

theorem attend_mean_plus_noise_identity_holds : attend_mean_plus_noise_identity := by
  intro Ω _ _ T p m s ξ hL2 horth hmean hvar
  have h := weighted_mean_plus_noise_uncorr p (fun _ => m) s ξ hL2 horth hmean hvar
  rw [← Finset.sum_mul, mul_pow] at h
  simpa only [attend_eq] using h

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
  refine ⟨contract_coherent_mean factor (s ^ 2) x x q q hint' hvar', ?_,
    fun κ hint4 h4 hcross => AttnCalc2.self_contract_second_moment T d factor s κ x q hint4 h4 hcross,
    fun hf ω k => AttnCalc2.self_contract_cauchy_schwarz factor hf (fun q' c => x q' c ω) q k⟩
  intro Tq Tk a b q' k ρ hab hcorr
  have hmean := contract_coherent_mean factor ρ a b q' k hab hcorr
  refine ⟨hmean, fun hL2 => ?_⟩
  -- (E S)² ≤ E S²: the variance is nonnegative
  have hv := ProbabilityTheory.variance_eq_sub hL2
  have h0 := ProbabilityTheory.variance_nonneg
    (fun ω => Ops.contract factor (fun i c => a i c ω) (fun j c => b j c ω) q' k) volume
  rw [hv] at h0
  simp only [Pi.pow_apply] at h0
  rw [← hmean]
  linarith

/-- Cauchy-Schwarz for a sum supported on `V`, its equality case, and the entrywise bound. -/
private theorem sq_sum_support {ι : Type*} [Fintype ι] (V : Finset ι) (f g : ι → ℝ) (hf : ∀ i ∉ V, f i = 0) :
    (∑ i, f i * g i) ^ 2 ≤ (∑ i ∈ V, f i ^ 2) * ∑ i ∈ V, g i ^ 2 ∧
    ((∀ i ∈ V, g i = f i) → (∑ i, f i * g i) ^ 2 = (∑ i ∈ V, f i ^ 2) * ∑ i ∈ V, g i ^ 2) ∧
    ∀ (K : ℕ) (G B : ℝ), V.card ≤ K → (∀ i ∈ V, f i ^ 2 ≤ G ^ 2) → (∀ i ∈ V, g i ^ 2 ≤ B ^ 2) →
      (∑ i, f i * g i) ^ 2 ≤ ((K : ℝ) * G ^ 2) * ((K : ℝ) * B ^ 2) := by
  have hs : ∑ i, f i * g i = ∑ i ∈ V, f i * g i :=
    (Finset.sum_subset (Finset.subset_univ V) fun i _ hi => by simp [hf i hi]).symm
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq V f g
  have hsq : ∀ (h : ι → ℝ) (K : ℕ) (M : ℝ), V.card ≤ K → (∀ i ∈ V, h i ^ 2 ≤ M ^ 2) →
      ∑ i ∈ V, h i ^ 2 ≤ (K : ℝ) * M ^ 2 := fun h K M hK hM =>
    calc ∑ i ∈ V, h i ^ 2 ≤ V.card • M ^ 2 := Finset.sum_le_card_nsmul _ _ _ hM
      _ = (V.card : ℝ) * M ^ 2 := nsmul_eq_mul _ _
      _ ≤ (K : ℝ) * M ^ 2 := mul_le_mul_of_nonneg_right (Nat.cast_le.2 hK) (sq_nonneg M)
  refine ⟨hs ▸ hcs, fun h => ?_, fun K G B hK hG hB => ?_⟩
  · have e1 : ∑ i ∈ V, f i * g i = ∑ i ∈ V, f i ^ 2 :=
      Finset.sum_congr rfl fun i hi => by rw [h i hi, sq]
    have e2 : ∑ i ∈ V, g i ^ 2 = ∑ i ∈ V, f i ^ 2 := Finset.sum_congr rfl fun i hi => by rw [h i hi]
    rw [hs, e1, e2, sq]
  · rw [hs]
    exact hcs.trans (mul_le_mul (hsq f K G hK hG) (hsq g K B hK hB)
      (Finset.sum_nonneg fun i _ => sq_nonneg _) (mul_nonneg (Nat.cast_nonneg K) (sq_nonneg G)))

theorem contract_backward_keys_scaling_holds : contract_backward_keys_scaling := by
  intro N t γ κ μ σ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN, mul_add]
  congr 2 <;> ring

theorem contract_backward_keys_identity_holds : contract_backward_keys_identity := by
  intro Ω _ _ Tq Tk d factor s dS μ ξ q c hL2 horth hmean hvar
  refine ⟨?_, Finset.sum_mul_sq_le_sq_mul_sq _ _ _⟩
  have h : ∫ ω, (∑ k, dS q k * factor * (μ k c + ξ k c ω)) ^ 2
      = (∑ k, dS q k * factor * μ k c) ^ 2 + (∑ k, (dS q k * factor) ^ 2) * s ^ 2 :=
    weighted_mean_plus_noise_uncorr (fun k => dS q k * factor) (fun k => μ k c) s (fun k => ξ k c)
      hL2 horth hmean hvar
  have e1 : ∑ k, dS q k * factor * μ k c = (∑ k, dS q k * μ k c) * factor := by
    rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun k _ => by ring
  have e2 : ∑ k, (dS q k * factor) ^ 2 = (∑ k, dS q k ^ 2) * factor ^ 2 := by
    rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun k _ => by ring
  simp only [contractBackA_apply]
  rw [h, e1, e2]
  ring

theorem contract_backward_queries_scaling_holds : contract_backward_queries_scaling := by
  intro N t γ κ μ σ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN, mul_add]
  congr 2 <;> ring

theorem contract_backward_queries_identity_holds : contract_backward_queries_identity := by
  intro Ω _ _ Tq Tk d factor s dS μ ξ k c hL2 horth hmean hvar
  refine ⟨?_, Finset.sum_mul_sq_le_sq_mul_sq _ _ _⟩
  have h : ∫ ω, (∑ q, dS q k * factor * (μ q c + ξ q c ω)) ^ 2
      = (∑ q, dS q k * factor * μ q c) ^ 2 + (∑ q, (dS q k * factor) ^ 2) * s ^ 2 :=
    weighted_mean_plus_noise_uncorr (fun q => dS q k * factor) (fun q => μ q c) s (fun q => ξ q c)
      hL2 horth hmean hvar
  have e1 : ∑ q, dS q k * factor * μ q c = (∑ q, dS q k * μ q c) * factor := by
    rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun q _ => by ring
  have e2 : ∑ q, (dS q k * factor) ^ 2 = (∑ q, dS q k ^ 2) * factor ^ 2 := by
    rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun q _ => by ring
  simp only [contractBackB_apply]
  rw [h, e1, e2]
  ring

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
  intro Ω _ _ Tq Tk d s p μ ξ k c hL2 horth hmean hvar
  refine ⟨?_, Finset.sum_mul_sq_le_sq_mul_sq _ _ _⟩
  have hcomm : ∀ ω, ∑ q, (μ q c + ξ q c ω) * p q k = ∑ q, p q k * (μ q c + ξ q c ω) :=
    fun ω => Finset.sum_congr rfl fun q _ => mul_comm _ _
  simp only [attendBackV_apply, hcomm]
  exact weighted_mean_plus_noise_uncorr (fun q => p q k) (fun q => μ q c) s (fun q => ξ q c) hL2 horth hmean hvar

theorem attend_backward_probs_scaling_holds : attend_backward_probs_scaling := by
  intro N t γ μ σ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 2 <;> ring

theorem attend_backward_probs_identity_holds : attend_backward_probs_identity := by
  intro Ω _ _ Tq Tk d s g μ ξ q k hL2 horth hmean hvar
  refine ⟨?_, Finset.sum_mul_sq_le_sq_mul_sq _ _ _⟩
  simp only [attendBackP_apply]
  exact weighted_mean_plus_noise_uncorr (fun c => g q c) (fun c => μ k c) s (ξ k) hL2 horth hmean hvar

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

theorem contract_backward_keys_aligned_scaling_holds : contract_backward_keys_aligned_scaling := by
  intro N t γ κ μ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 2; ring

theorem contract_backward_keys_aligned_identity_holds : contract_backward_keys_aligned_identity := by
  refine ⟨fun Tq Tk d factor dS b q c V hV => ?_, fun T s dP q k hk => ?_⟩
  · have e : contractBackA factor dS b q c = factor * ∑ k, dS q k * b k c := by
      rw [contractBackA_apply, Finset.mul_sum]; exact Finset.sum_congr rfl fun k _ => by ring
    obtain ⟨h1, h2, h3⟩ := sq_sum_support V (fun k => dS q k) (fun k => b k c) hV
    rw [e, mul_pow]
    refine ⟨?_, fun h => ?_, fun K G B hK hG hB => ?_⟩
    · exact mul_le_mul_of_nonneg_left h1 (sq_nonneg _)
    · rw [h2 h]
    · exact mul_le_mul_of_nonneg_left (h3 K G B hK hG hB) (sq_nonneg _)
  · show causalSoftmaxBackRow q (s q) (dP q) k = 0
    rw [causalSoftmaxBackRow_apply, causalSoftmaxRow_masked q _ k hk, zero_mul]

theorem contract_backward_queries_aligned_scaling_holds : contract_backward_queries_aligned_scaling := by
  intro N t γ κ μ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 2; ring

theorem contract_backward_queries_aligned_identity_holds : contract_backward_queries_aligned_identity := by
  intro Tq Tk d factor dS a k c V hV
  have e : contractBackB factor dS a k c = factor * ∑ q, dS q k * a q c := by
    rw [contractBackB_apply, Finset.mul_sum]; exact Finset.sum_congr rfl fun q _ => by ring
  obtain ⟨h1, h2, h3⟩ := sq_sum_support V (fun q => dS q k) (fun q => a q c) hV
  rw [e, mul_pow]
  refine ⟨?_, fun h => ?_, fun K G B hK hG hB => ?_⟩
  · exact mul_le_mul_of_nonneg_left h1 (sq_nonneg _)
  · rw [h2 h]
  · exact mul_le_mul_of_nonneg_left (h3 K G B hK hG hB) (sq_nonneg _)

theorem attend_backward_values_aligned_scaling_holds : attend_backward_values_aligned_scaling := by
  intro N t w γ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 2; ring

theorem attend_backward_values_aligned_identity_holds : attend_backward_values_aligned_identity := by
  refine ⟨fun Tq Tk d p g k c V hV => ?_, fun T s q k hk => causalSoftmaxRow_masked q s k hk⟩
  have e : attendBackV p g k c = ∑ q, p q k * g q c :=
    (attendBackV_apply p g k c).trans (Finset.sum_congr rfl fun q _ => mul_comm _ _)
  rw [e]
  exact sq_sum_support V (fun q => p q k) (fun q => g q c) hV

theorem attend_backward_probs_aligned_scaling_holds : attend_backward_probs_aligned_scaling := by
  intro N t γ μ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 2; ring

theorem attend_backward_probs_aligned_identity_holds : attend_backward_probs_aligned_identity := by
  intro Tq Tk d g v q k
  obtain ⟨h1, h2, h3⟩ := sq_sum_support Finset.univ (fun c => g q c) (fun c => v k c) fun _ h => absurd (Finset.mem_univ _) h
  rw [attendBackP_apply]
  exact ⟨h1, fun h => h2 fun c _ => h c, fun G B hG hB => h3 d G B (by simp) (fun c _ => hG c) (fun c _ => hB c)⟩

end TensorEngine
