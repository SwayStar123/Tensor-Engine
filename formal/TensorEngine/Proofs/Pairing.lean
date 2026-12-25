/- Proofs of the generated claim statements of area Pairing (`TensorEngine/Generated/Pairing.lean`, generated
   from `tensor_engine/claims/pairing.py`). One `<claim>_identity_holds` per claim (no claim of this area has an
   exponent reading); `TensorEngine/Axioms/Pairing.lean` checks they use no `sorry`. Helper lemmas live in
   `TensorEngine/Proofs/Pairing/Lemmas.lean` (namespace `TensorEngine.Pairing`). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Basic.Real.Sign
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Generated.Pairing
import TensorEngine.Proofs.Pairing.Lemmas
import TensorEngine.Proofs.Pairing.Readout
import TensorEngine.Proofs.Pairing.SteadyState
import TensorEngine.Proofs.L2Basics
import TensorEngine.Proofs.Updates

open MeasureTheory ProbabilityTheory

namespace TensorEngine

open Ops Matrix Pairing

/-! ### One linear op: the first-order change of the loss is -<G, D> -/

theorem first_step_descent_identity_holds : first_step_descent_identity := by
  intro P m n k η W D x δ
  have hlin : ∀ (e : ℝ) q i, Ops.linear k (fun i' j => W i' j - e * D i' j) (x q) i
      = Ops.linear k W (x q) i - e * Ops.linear k D (x q) i := by
    intro e q i
    simp only [linear_apply]
    have : ∑ j, (W i j - e * D i j) * x q j = ∑ j, W i j * x q j - e * ∑ j, D i j * x q j := by
      rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun j _ => by ring
    rw [this]
    ring
  have hpair : ∑ q, ∑ i, δ q i * Ops.linear k D (x q) i = ∑ i, ∑ j, (k * ∑ q, δ q i * x q j) * D i j := by
    simp only [linear_apply]
    calc ∑ q, ∑ i, δ q i * ((∑ j, D i j * x q j) * k)
        = ∑ q, ∑ i, ∑ j, δ q i * x q j * k * D i j := by
          refine Finset.sum_congr rfl fun q _ => Finset.sum_congr rfl fun i _ => ?_
          rw [Finset.sum_mul, Finset.mul_sum]
          exact Finset.sum_congr rfl fun j _ => by ring
      _ = ∑ i, ∑ j, ∑ q, δ q i * x q j * k * D i j := by
          rw [Finset.sum_comm]
          exact Finset.sum_congr rfl fun i _ => Finset.sum_comm
      _ = ∑ i, ∑ j, (k * ∑ q, δ q i * x q j) * D i j := by
          refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
          rw [Finset.mul_sum, Finset.sum_mul]
          exact Finset.sum_congr rfl fun q _ => by ring
  refine ⟨hlin η, by simpa using hpair, ?_⟩
  intro ℓ ℓ' hℓ hrep
  set y0 : Fin P → Fin m → ℝ := fun q => Ops.linear k W (x q) with hy0
  set c : Fin P → Fin m → ℝ := fun q i => -Ops.linear k D (x q) i with hc
  have hpath : (fun e : ℝ => fun q => Ops.linear k (fun i j => W i j - e * D i j) (x q))
      = fun e : ℝ => y0 + e • c := by
    funext e q i
    rw [hlin e q i]
    simp [hy0, hc]
    ring
  have hγ : HasDerivAt (fun e : ℝ => y0 + e • c) c 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).smul_const c).const_add y0
  have hℓ0 : HasFDerivAt ℓ ℓ' ((fun e : ℝ => y0 + e • c) 0) := by simpa using hℓ
  have hcomp := hℓ0.comp_hasDerivAt (0 : ℝ) hγ
  have hval : ℓ' c = -(∑ i, ∑ j, Ops.linearWeightVjp k δ x i j * D i j) := by
    simp only [Ops.linearWeightVjp_apply]
    rw [hrep, ← hpair, ← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun q _ => ?_
    rw [← Finset.sum_neg_distrib]
    exact Finset.sum_congr rfl fun i _ => by simp [hc]
  rw [hval] at hcomp
  show HasDerivAt (fun e : ℝ => ℓ ((fun e : ℝ => fun q => Ops.linear k (fun i j => W i j - e * D i j) (x q)) e)) _ 0
  rw [hpath]
  exact hcomp

/-! ### SGD -/

theorem sgd_pairing_identity_holds : sgd_pairing_identity := by
  intro m n b G M h0 hrec
  have hM1 : ∀ i j, M 1 i j = G 0 i j := by
    intro i j
    rw [hrec 0 i j, h0 i j]
    ring
  have hsq : ∑ i, ∑ j, G 0 i j * M 1 i j = ∑ i, ∑ j, G 0 i j ^ 2 := by
    simp only [hM1, sq]
  refine ⟨hsq, fun hG => hsq ▸ dsum_sq_pos hG, fun hb t => ?_⟩
  simp only [hrec, hb, zero_mul, zero_add, sq]

theorem gain_sgd_step_identity_holds : gain_sgd_step_identity := by
  intro Ω _ _ n k η d v g δ x change
  have hchange : ∀ ω i, change ω i = -(η * k ^ 2 * δ i ω * x i ω ^ 2) := by
    intro ω i
    simp only [change, Ops.gainMul, Ops.gainVjpW_eq, Fin.sum_univ_one]
    ring
  refine ⟨hchange, fun hind hδ hx2 hd hv0 hv => ?_⟩
  have hc : 0 ≤ η ^ 2 * k ^ 4 := by positivity
  have hcoord : ∀ i, η ^ 2 * k ^ 4 * d * v ^ 2 ≤ ∫ ω, (change ω i) ^ 2 := by
    intro i
    have hpt : ∀ ω, (change ω i) ^ 2 = η ^ 2 * k ^ 4 * ((δ i ω) ^ 2 * (x i ω ^ 2) ^ 2) := fun ω => by
      rw [hchange]
      ring
    have hind' : IndepFun (fun ω => (δ i ω) ^ 2) (fun ω => (x i ω ^ 2) ^ 2) :=
      (hind i).comp (φ := fun t : ℝ => t ^ 2) (ψ := fun t : ℝ => (t ^ 2) ^ 2) (by fun_prop) (by fun_prop)
    have hprod := hind'.integral_fun_mul_eq_mul_integral ((hδ i).aestronglyMeasurable.pow 2)
      ((hx2 i).aestronglyMeasurable.pow 2)
    have hjensen := L2.sq_integral_le (hx2 i)
    have hD : 0 ≤ ∫ ω, (δ i ω) ^ 2 := integral_nonneg fun ω => sq_nonneg _
    have hvv : v ^ 2 ≤ (∫ ω, (x i ω) ^ 2) ^ 2 := pow_le_pow_left₀ hv0 (hv i) 2
    have hdv : d * v ^ 2 ≤ (∫ ω, (δ i ω) ^ 2) * ∫ ω, (x i ω ^ 2) ^ 2 :=
      (mul_le_mul_of_nonneg_right (hd i) (sq_nonneg v)).trans
        (mul_le_mul_of_nonneg_left (hvv.trans hjensen) hD)
    simp_rw [hpt]
    rw [integral_const_mul, hprod, mul_assoc (η ^ 2 * k ^ 4)]
    exact mul_le_mul_of_nonneg_left hdv hc
  calc η ^ 2 * k ^ 4 * d * v ^ 2 * n = ∑ _i : Fin n, η ^ 2 * k ^ 4 * d * v ^ 2 := by
        simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        ring
    _ ≤ _ := Finset.sum_le_sum fun i _ => hcoord i

/-- Non-vacuity: on two independent fair coins, δ = ±1 and x ∈ {0, 2} (both nonconstant) are independent with
E δ² = 1, E x² = 2 and E x⁴ = 8 > 4 = (E x²)², so with η = k = 1, d = 1, v = 2 the claimed bound 4 is strict below
the change's second moment E (δ x²)² = 8. -/
theorem gain_sgd_step_witness :
    let μ : Measure (Fin 2) := (2 : ENNReal)⁻¹ • Measure.count
    let δ : Fin 2 × Fin 2 → ℝ := fun z => if z.1 = 0 then 1 else -1
    let x : Fin 2 × Fin 2 → ℝ := fun z => if z.2 = 0 then 0 else 2
    IndepFun δ x (μ.prod μ) ∧ (∫ z, (δ z) ^ 2 ∂(μ.prod μ)) = 1 ∧ (∫ z, (x z) ^ 2 ∂(μ.prod μ)) = 2 ∧
      (∫ z, (x z ^ 2) ^ 2 ∂(μ.prod μ)) = 8 ∧ (∫ z, (δ z * x z ^ 2) ^ 2 ∂(μ.prod μ)) = 8 := by
  intro μ δ x
  have : IsProbabilityMeasure μ := by
    constructor
    simp [μ, Measure.smul_apply, Measure.count_apply_finite]
    exact ENNReal.inv_mul_cancel (by norm_num) (by norm_num)
  have hδ : ∫ a, (if a = (0 : Fin 2) then (1 : ℝ) else -1) ^ 2 ∂μ = 1 := by
    simp [μ]
  have hx2 : ∫ b, (if b = (0 : Fin 2) then (0 : ℝ) else 2) ^ 2 ∂μ = 2 := by
    simp [μ, Fin.sum_univ_two]
    norm_num
  have hx4 : ∫ b, ((if b = (0 : Fin 2) then (0 : ℝ) else 2) ^ 2) ^ 2 ∂μ = 8 := by
    simp [μ, Fin.sum_univ_two]
    norm_num
  refine ⟨indepFun_prod (X := fun a : Fin 2 => if a = 0 then (1 : ℝ) else -1)
    (Y := fun b : Fin 2 => if b = 0 then (0 : ℝ) else 2) Measurable.of_discrete Measurable.of_discrete, ?_, ?_, ?_, ?_⟩
  · have h := integral_fun_fst (μ := μ) (ν := μ) fun a : Fin 2 => (if a = 0 then (1 : ℝ) else -1) ^ 2
    simp only [probReal_univ, one_smul] at h
    exact h.trans hδ
  · have h := integral_fun_snd (μ := μ) (ν := μ) fun b : Fin 2 => (if b = 0 then (0 : ℝ) else 2) ^ 2
    simp only [probReal_univ, one_smul] at h
    exact h.trans hx2
  · have h := integral_fun_snd (μ := μ) (ν := μ) fun b : Fin 2 => ((if b = 0 then (0 : ℝ) else 2) ^ 2) ^ 2
    simp only [probReal_univ, one_smul] at h
    exact h.trans hx4
  · have h := integral_prod_mul (μ := μ) (ν := μ) (fun a : Fin 2 => (if a = 0 then (1 : ℝ) else -1) ^ 2)
      (fun b : Fin 2 => ((if b = 0 then (0 : ℝ) else 2) ^ 2) ^ 2)
    rw [hδ, hx4] at h
    simp only [δ, x, mul_pow]
    rw [h]
    norm_num

/-! ### Sign descent / Lion -/

theorem sign_pairing_identity_holds : sign_pairing_identity := by
  intro m n b1 G Mo hb1 hcase
  have harg : ∀ i j, Real.sign (Mo i j * b1 + G i j * (1 - b1)) = Real.sign (G i j) := by
    intro i j
    have h0 : Mo i j * b1 = 0 := by
      rcases hcase with h | h
      · simp [h]
      · simp [h]
    rw [h0, zero_add]
    exact real_sign_mul_pos (by linarith)
  refine ⟨?_, l1_sq_ge G, fun hG => ?_⟩
  · simp only [harg, mul_real_sign']
  · obtain ⟨i, j, hij⟩ := exists_ne_of_ne_zero hG
    exact dsum_pos (fun i j => abs_nonneg _) ⟨i, j, abs_pos.2 hij⟩

/-! ### Adam -/

theorem adam_first_step_pairing_identity_holds : adam_first_step_pairing_identity := by
  intro m n b1 b2 ε hb1 hb1' hb2 hb2' hε G M V U hM0 hV0 hM hV hU
  have h1 : (1 : ℝ) - b1 ≠ 0 := by linarith
  have h2 : (1 : ℝ) - b2 ≠ 0 := by linarith
  have hU1 : ∀ i j, U 1 i j = G 0 i j / (|G 0 i j| + ε) := by
    intro i j
    rw [hU 1 i j, hM 0 i j, hV 0 i j, hM0, hV0, pow_one, pow_one, mul_zero, zero_add, mul_zero, zero_add,
      mul_div_cancel_left₀ _ h1, mul_div_cancel_left₀ _ h2, Real.sqrt_sq_eq_abs]
  have hpair : ∀ i j, G 0 i j * U 1 i j = G 0 i j * (G 0 i j / (|G 0 i j| + ε)) := fun i j => by rw [hU1]
  refine ⟨hU1, ?_, ?_, ?_, ?_, ?_⟩
  · simp only [hpair]
    exact Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => damped_pair_nonneg _ hε
  · intro hG
    obtain ⟨i, j, hij⟩ := exists_ne_of_ne_zero hG
    simp only [hpair]
    exact dsum_pos (fun i j => damped_pair_nonneg _ hε) ⟨i, j, damped_pair_pos hij hε⟩
  · simp only [hpair]
    set S := ∑ i, ∑ j, |G 0 i j|
    set Z := ∑ i, ∑ j, if G 0 i j = 0 then (0 : ℝ) else 1
    have hP : 0 ≤ ∑ i, ∑ j, G 0 i j * (G 0 i j / (|G 0 i j| + ε)) :=
      Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => damped_pair_nonneg _ hε
    have key : ∀ l, 2 * l * S - l ^ 2 * (S + Z * ε) ≤ ∑ i, ∑ j, G 0 i j * (G 0 i j / (|G 0 i j| + ε)) := by
      intro l
      calc 2 * l * S - l ^ 2 * (S + Z * ε)
          = ∑ i, ∑ j, (2 * l * |G 0 i j| - l ^ 2 * (|G 0 i j| + (if G 0 i j = 0 then (0 : ℝ) else 1) * ε)) := by
            simp only [S, Z, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_mul]
        _ ≤ _ := Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => damped_pair_tangent _ l hε
    have hS : 0 ≤ S := Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => abs_nonneg _
    have hZ : 0 ≤ Z := Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => by split_ifs <;> norm_num
    rcases (add_nonneg hS (mul_nonneg hZ hε)).eq_or_lt with hD | hD
    · rw [← hD, div_zero]
      exact hP
    · calc S ^ 2 / (S + Z * ε) = 2 * (S / (S + Z * ε)) * S - (S / (S + Z * ε)) ^ 2 * (S + Z * ε) := by
            field_simp
            ring
        _ ≤ _ := key _
  · intro i j hG hεg
    rw [hU1]
    exact damped_pair_half hG hε hεg
  · intro hb0 t i j
    have hVnn : ∀ t i j, 0 ≤ V t i j := by
      intro t
      induction t with
      | zero => intro i j; rw [hV0]
      | succ t ih =>
        intro i j
        rw [hV]
        have := ih i j
        have : 0 ≤ 1 - b2 := by linarith
        positivity
    have hUt : U (t + 1) i j = G t i j / (Real.sqrt (V (t + 1) i j / (1 - b2 ^ (t + 1))) + ε) := by
      rw [hU, hM, hb0]
      simp
    have hden : 0 ≤ Real.sqrt (V (t + 1) i j / (1 - b2 ^ (t + 1))) + ε := by positivity
    rw [hUt]
    refine ⟨?_, fun hg => ?_⟩
    · rw [← mul_div_assoc]
      exact div_nonneg (mul_self_nonneg _) hden
    · rw [← mul_div_assoc]
      refine div_pos (mul_self_pos.2 hg) ?_
      have hpow : b2 ^ (t + 1) < 1 := pow_lt_one₀ hb2 hb2' (Nat.succ_ne_zero t)
      have hVpos : 0 < V (t + 1) i j := by
        rw [hV]
        have := hVnn t i j
        have : 0 < (1 - b2) * G t i j ^ 2 := mul_pos (by linarith) (by positivity)
        nlinarith
      have : 0 < Real.sqrt (V (t + 1) i j / (1 - b2 ^ (t + 1))) :=
        Real.sqrt_pos.2 (div_pos hVpos (by linarith))
      linarith

/-! ### Momentum: no pairing at step 2 -/

theorem momentum_late_step_no_pairing_identity_holds : momentum_late_step_no_pairing_identity := by
  refine ⟨?_, ?_, ?_⟩
  · intro b hb
    refine ⟨fun t => if t = 0 then 1 else -(b / 2), ?_⟩
    intro M h0 hrec
    have hM1 : M 1 = 1 := by rw [hrec 0, h0]; simp
    have hM2 : M 2 = b / 2 := by rw [hrec 1, hM1]; simp; ring
    simp only [hM2, one_ne_zero, ite_false]
    nlinarith
  · intro b1 b2 ε hb1 hb1' hb2 hb2' hε
    refine ⟨fun t => if t = 0 then 1 else -(b1 / 2), ?_⟩
    intro M V hM0 hV0 hM hV
    have hM1 : M 1 = 1 - b1 := by rw [hM 0, hM0]; simp
    have hM2 : M 2 = (1 - b1) * b1 / 2 := by rw [hM 1, hM1]; simp; ring
    have hV1 : V 1 = 1 - b2 := by rw [hV 0, hV0]; simp
    have hV2 : V 2 = b2 * (1 - b2) + (1 - b2) * (b1 / 2) ^ 2 := by rw [hV 1, hV1]; simp
    have hM2pos : 0 < M 2 := by
      rw [hM2]
      have : 0 < 1 - b1 := by linarith
      exact div_pos (mul_pos this hb1) two_pos
    have hV2pos : 0 < V 2 := by
      rw [hV2]
      have : 0 < 1 - b2 := by linarith
      exact add_pos_of_pos_of_nonneg (mul_pos hb2 this) (mul_nonneg this.le (sq_nonneg _))
    have hb1sq : 0 < 1 - b1 ^ 2 := by nlinarith
    have hb2sq : 0 < 1 - b2 ^ 2 := by nlinarith
    have hden : 0 < Real.sqrt (V 2 / (1 - b2 ^ 2)) + ε := by
      have := Real.sqrt_pos.2 (div_pos hV2pos hb2sq)
      linarith
    have hu : 0 < (M 2 / (1 - b1 ^ 2)) / (Real.sqrt (V 2 / (1 - b2 ^ 2)) + ε) :=
      div_pos (div_pos hM2pos hb1sq) hden
    simp only [one_ne_zero, ite_false]
    exact mul_neg_of_neg_of_pos (by linarith) hu
  · intro b1 b2 hb1 hb1' hb2 hb2'
    refine ⟨fun t => if t = 0 then 1 else -(b1 * (1 - b2) / 2), ?_⟩
    intro M h0 hrec
    have hM1 : M 1 = 1 - b2 := by rw [hrec 0, h0]; simp
    have harg : 0 < M 1 * b1 + (fun t : ℕ => if t = 0 then (1 : ℝ) else -(b1 * (1 - b2) / 2)) 1 * (1 - b1) := by
      rw [hM1]
      simp only [one_ne_zero, ite_false]
      have : 0 < 1 - b2 := by linarith
      nlinarith [mul_pos hb1 this, mul_pos (mul_pos hb1 this) hb1]
    rw [Real.sign_of_pos harg]
    simp only [one_ne_zero, ite_false, mul_one]
    have : 0 < 1 - b2 := by linarith
    have := mul_pos hb1 this
    linarith

/-! ### Momentum in steady state: stationary gradients pair -/

theorem momentum_steady_state_pairing_identity_holds : momentum_steady_state_pairing_identity :=
  ⟨fun b c G m hb0 hb1 hst hm t => ema_steady_state b c G m hb0 hb1 hst hm t,
    fun μ d b c G m hb0 hb1 hst hm t => ema_steady_state_L2 μ d b c G m hb0 hb1 hst hm t,
    fun b hb0 hb1 => ema_steady_state_alternating b hb0 hb1⟩

/-! ### A readout's first-order coherent action is the upstream descent pairing -/

theorem readout_pairing_identity_holds : readout_pairing_identity :=
  ⟨fun B n o k W x Dx ℓ ℓ' g V G L' hx hℓ hg hL hG =>
      ⟨fun dV => readout_pairing_direction k W x Dx ℓ ℓ' g V G L' hx hℓ hg hL hG dV,
        fun η T => readout_pairing_step k W x Dx ℓ ℓ' g V G L' hx hℓ hg hL hG η T⟩,
    readout_pairing_witness⟩

/-! ### Muon -/

theorem orthogonal_pairing_identity_holds : orthogonal_pairing_identity := by
  intro m n r steps eps U s V hU hV hs heps G hG
  subst hG
  set c : ℝ := Real.sqrt (∑ k', s k' ^ 2) + eps with hc
  have hc0 : 0 ≤ c := by positivity
  have hsc : ∀ k, s k ≤ c := fun k => (le_sqrt_sum_sq s k).trans (le_add_of_nonneg_right heps)
  set d : Fin r → ℝ := fun k => Updates.nsPoly^[steps] (s k / c) with hd
  have ht : ∀ k, 0 ≤ s k / c ∧ s k / c ≤ 121 / 100 := fun k =>
    ⟨div_nonneg (hs k) hc0, (div_le_one_of_le₀ (hsc k) hc0).trans (by norm_num)⟩
  have hO : ∀ i j, Ops.orthogonalise steps eps (Matrix.of.symm (U * Matrix.diagonal s * V.transpose)) i j
      = (U * Matrix.diagonal d * V.transpose) i j := by
    intro i j
    have h := newton_schulz_spectral_identity_holds m n r steps eps U s V hU hV
    exact congrFun (congrFun h i) j
  have hpairO : ∑ i, ∑ j, (U * Matrix.diagonal s * V.transpose) i j
      * Ops.orthogonalise steps eps (Matrix.of.symm (U * Matrix.diagonal s * V.transpose)) i j
      = ∑ k, s k * d k := by
    simp only [hO]
    exact frob_inner_svd hU hV s d
  have hterm : ∀ k, s k * min ((321 / 100) ^ steps * (s k / c)) (17 / 25) ≤ s k * d k := fun k =>
    mul_le_mul_of_nonneg_left (Updates.nsPoly_iterate_growth (ht k).1 (ht k).2 steps).1 (hs k)
  have hterm0 : ∀ k, 0 ≤ s k * d k := fun k =>
    le_trans (mul_nonneg (hs k) (le_min (mul_nonneg (by positivity) (ht k).1) (by norm_num))) (hterm k)
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · have h1 : U * V.transpose = U * Matrix.diagonal (fun _ : Fin r => (1 : ℝ)) * V.transpose := by
      rw [Matrix.diagonal_one, Matrix.mul_one]
    rw [h1, frob_inner_svd hU hV s]
    simp
  · rw [Updates.svd_frobenius hU hV s]
    exact sqrt_sum_sq_le_sum s hs
  · rw [hpairO]
    exact Finset.sum_nonneg fun k _ => hterm0 k
  · intro hG
    obtain ⟨k, hk⟩ : ∃ k, s k ≠ 0 := by
      by_contra hcon
      push Not at hcon
      apply hG
      have : s = 0 := funext hcon
      simp [this]
    have hkpos : 0 < s k := lt_of_le_of_ne (hs k) (Ne.symm hk)
    have hcpos : 0 < c := lt_of_lt_of_le hkpos (hsc k)
    rw [hpairO]
    refine Finset.sum_pos' (fun k _ => hterm0 k) ⟨k, Finset.mem_univ _, lt_of_lt_of_le ?_ (hterm k)⟩
    exact mul_pos hkpos (lt_min (mul_pos (by positivity) (div_pos hkpos hcpos)) (by norm_num))
  · intro h5 hband
    rw [hpairO, Finset.mul_sum]
    refine Finset.sum_le_sum fun k _ => ?_
    rcases hband k with h0 | hδ
    · rw [h0]; simp
    · rcases (hs k).lt_or_eq with hkpos | h0
      · have hcpos : 0 < c := lt_of_lt_of_le hkpos (hsc k)
        have hδt : ((1 : ℝ) / 500) ≤ s k / c := by rw [le_div_iff₀ hcpos]; linarith
        have hband' := newton_schulz_band_identity_holds.1 steps (s k / c) h5 hδt
          (div_le_one_of_le₀ (hsc k) hc0)
        rw [mul_comm]
        exact mul_le_mul_of_nonneg_left hband'.1 (hs k)
      · rw [← h0]; simp

/-! ### Shampoo -/

theorem kronecker_pairing_identity_holds : kronecker_pairing_identity := by
  intro m n G
  have hA : ∀ (A : Matrix (Fin m) (Fin m) ℝ) (B : Matrix (Fin n) (Fin n) ℝ), A.PosDef → B.PosDef → G ≠ 0 →
      0 < ∑ i, ∑ j, G i j * (A * G * B) i j := fun A B hA hB hG => posDef_pairing hA hB hG
  refine ⟨hA, fun ε eL eR hε hG => hA _ _ (cfc_damped_root_posDef _ hε eL) ?_ hG⟩
  have h := cfc_damped_root_posDef G.transpose hε eR
  rwa [Matrix.transpose_transpose] at h

/-! ### SOAP -/

theorem rotated_pairing_identity_holds : rotated_pairing_identity := by
  intro m n QL QR hL hR G
  set R := QL.transpose * G * QR with hRdef
  have hinner : ∀ D : Matrix (Fin m) (Fin n) ℝ,
      ∑ i, ∑ j, G i j * (QL * Matrix.of (fun k l => R k l / D k l) * QR.transpose) i j
        = ∑ k, ∑ l, R k l ^ 2 / D k l := by
    intro D
    rw [frob_conj]
    refine Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun l _ => ?_
    simp only [Matrix.of_apply, hRdef]
    ring
  have hRne : G ≠ 0 → R ≠ 0 := by
    intro hG hR0
    apply hG
    have hL' : QL * QL.transpose = 1 := mul_eq_one_comm.mp hL
    have hR' : QR * QR.transpose = 1 := mul_eq_one_comm.mp hR
    calc G = QL * R * QR.transpose := by
            rw [hRdef, ← Matrix.mul_assoc, ← Matrix.mul_assoc, hL', Matrix.one_mul, Matrix.mul_assoc, hR',
              Matrix.mul_one]
      _ = 0 := by rw [hR0, Matrix.mul_zero, Matrix.zero_mul]
  have hgen : ∀ D : Matrix (Fin m) (Fin n) ℝ, (∀ k l, 0 ≤ D k l) →
      ∑ i, ∑ j, G i j * (QL * Matrix.of (fun k l => R k l / D k l) * QR.transpose) i j
          = ∑ k, ∑ l, R k l ^ 2 / D k l ∧
      0 ≤ ∑ i, ∑ j, G i j * (QL * Matrix.of (fun k l => R k l / D k l) * QR.transpose) i j ∧
      (G ≠ 0 → (∀ k l, R k l ≠ 0 → 0 < D k l) →
        0 < ∑ i, ∑ j, G i j * (QL * Matrix.of (fun k l => R k l / D k l) * QR.transpose) i j) := by
    intro D hD
    refine ⟨hinner D, ?_, fun hG hpos => ?_⟩
    · rw [hinner]
      exact Finset.sum_nonneg fun k _ => Finset.sum_nonneg fun l _ => div_nonneg (sq_nonneg _) (hD k l)
    · rw [hinner]
      obtain ⟨k, l, hkl⟩ := exists_ne_of_ne_zero (hRne hG)
      exact dsum_pos (fun k l => div_nonneg (sq_nonneg _) (hD k l))
        ⟨k, l, div_pos (by positivity) (hpos k l hkl)⟩
  refine ⟨hgen, fun ε hε => ⟨?_, fun hG => ?_⟩⟩
  · have hD : ∀ k l, 0 ≤ Real.sqrt (R k l ^ 2) + ε := fun k l => by positivity
    rw [(hgen _ hD).1]
    have hRG : ∑ i, ∑ j, R i j ^ 2 = ∑ i, ∑ j, G i j ^ 2 := by
      rw [hRdef]; exact frob_sq_conj hL hR G
    calc Real.sqrt (∑ i, ∑ j, G i j ^ 2) - m * n * ε
        ≤ ∑ k, ∑ l, |R k l| - m * n * ε := by
          rw [← hRG]
          have := sqrt_dsum_sq_le R
          linarith
      _ = ∑ k : Fin m, ∑ l : Fin n, (|R k l| - ε) := by
          simp only [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
          ring
      _ ≤ ∑ k, ∑ l, R k l ^ 2 / (Real.sqrt (R k l ^ 2) + ε) := by
          refine Finset.sum_le_sum fun k _ => Finset.sum_le_sum fun l _ => ?_
          have := damped_pair_ge (R k l) hε
          rw [Real.sqrt_sq_eq_abs, sq, ← mul_div_assoc] at *
          exact this
  · have hD : ∀ k l, 0 ≤ Real.sqrt (R k l ^ 2) + ε := fun k l => by positivity
    refine (hgen _ hD).2.2 hG fun k l hkl => ?_
    rw [Real.sqrt_sq_eq_abs]
    have := abs_pos.2 hkl
    linarith

/-! ### Grafting -/

theorem grafted_pairing_identity_holds : grafted_pairing_identity := by
  intro m n G A B ε hε
  set c := Real.sqrt (∑ i', ∑ j', A i' j' ^ 2) / (Real.sqrt (∑ i', ∑ j', B i' j' ^ 2) + ε) with hc
  have hlin : ∑ i, ∑ j, G i j * (c * B i j) = c * ∑ i, ∑ j, G i j * B i j := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by ring
  refine ⟨hlin, fun hA hB => ?_⟩
  have hApos : 0 < Real.sqrt (∑ i', ∑ j', A i' j' ^ 2) := Real.sqrt_pos.2 (dsum_sq_pos hA)
  have hBpos : 0 < Real.sqrt (∑ i', ∑ j', B i' j' ^ 2) := Real.sqrt_pos.2 (dsum_sq_pos hB)
  have hcpos : 0 < c := div_pos hApos (by linarith)
  rw [hlin]
  exact ⟨fun h => pos_of_mul_pos_right h hcpos.le, fun h => mul_pos hcpos h⟩

/-! ### The zero-init deadlock -/

theorem zero_gradient_fixed_point_identity_holds : zero_gradient_fixed_point_identity := by
  refine ⟨fun m n steps eps => orthogonalise_zero steps eps, ?_⟩
  intro h n m k1 k2 φ φ' x δ S1 S2 _ _ step1 step2 η wd W1 G1 W2 G2 s1 s2 hφ hs1 hs2 hW1 hW2 hs10 hs20 hG2 hG1
    hrec1 hrec2
  have hlin0 : ∀ {p q : ℕ} (k : ℝ) (y : Fin q → ℝ), Ops.linear k (0 : Fin p → Fin q → ℝ) y = 0 := by
    intro p q k y; funext i; simp
  have hlinT0 : ∀ {p q : ℕ} (k : ℝ) (y : Fin p → ℝ), Ops.linearT k (0 : Fin p → Fin q → ℝ) y = 0 := by
    intro p q k y; funext j; simp
  have hstate : ∀ t, W1 t = 0 ∧ W2 t = 0 ∧ s1 t = 0 ∧ s2 t = 0 := by
    intro t
    induction t with
    | zero => exact ⟨hW1, hW2, hs10, hs20⟩
    | succ t ih =>
      obtain ⟨h1, h2, h3, h4⟩ := ih
      have hg1 : G1 t = 0 := by
        funext j l; rw [hG1, h2, hlinT0]; simp
      have hg2 : G2 t = 0 := by
        funext i j; rw [hG2, h1, hlin0]; simp [hφ]
      obtain ⟨hr1, hr2⟩ := hrec1 t
      obtain ⟨hr3, hr4⟩ := hrec2 t
      rw [hg1, h3, hs1] at hr1 hr2
      rw [hg2, h4, hs2] at hr3 hr4
      refine ⟨?_, ?_, hr1, hr3⟩
      · rw [hr2, h1]; funext j l; simp
      · rw [hr4, h2]; funext i j; simp
  intro t
  obtain ⟨h1, h2, h3, h4⟩ := hstate t
  refine ⟨h1, h2, h3, h4, ?_, ?_, ?_⟩
  · funext j l; rw [hG1, h2, hlinT0]; simp
  · funext i j; rw [hG2, h1, hlin0]; simp [hφ]
  · rw [h1, hlinT0]

/-! ### The batch gradient's second moment -/

theorem batch_gradient_iid_identity_holds : batch_gradient_iid_identity := by
  intro Ω _ _ P m n δ x μ s hind hL2 hmean hsq
  have hentry : ∀ i j, ∫ ω, (∑ p, δ p i ω * x p j ω) ^ 2
      = (P : ℝ) * s i j + (P : ℝ) * ((P : ℝ) - 1) * μ i j ^ 2 :=
    fun i j => pairwise_sum_sq (fun p ω => δ p i ω * x p j ω) (μ i j) (s i j)
      (fun p q hpq => indep_products (hind p q hpq) i j) (fun p => hL2 p i j) (fun p => hmean p i j)
      (fun p => hsq p i j)
  have hint : ∀ i j, Integrable (fun ω => (∑ p, δ p i ω * x p j ω) ^ 2) := fun i j =>
    (memLp_finsetSum _ fun p _ => hL2 p i j).integrable_sq
  rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => hint i j]
  simp_rw [integral_finsetSum _ fun j _ => hint _ j, hentry, Finset.sum_add_distrib, ← Finset.mul_sum]

/-! ### Sphere steps: pairing with the tangent gradient -/


theorem sphere_step_pairing_identity_holds : sphere_step_pairing_identity := by
  intro m n W u G PG hS hPG
  set S0 := ∑ i', ∑ j', W i' j' ^ 2 with hS0
  set g := ∑ i', ∑ j', G i' j' * W i' j' with hg
  have htan : ∑ i, ∑ j, PG i j * W i j = 0 := by
    calc ∑ i, ∑ j, PG i j * W i j = ∑ i, ∑ j, (1 * (G i j * W i j) - g / S0 * W i j ^ 2) := by
          refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
          rw [hPG]; ring
      _ = 0 := by
          rw [dsum_smul_sub]
          simp only [one_mul, ← Finset.mul_sum, ← hg, ← hS0]
          field_simp
          ring
  have hsgd : ∑ i, ∑ j, PG i j * G i j = ∑ i, ∑ j, PG i j ^ 2 := by
    have : ∑ i, ∑ j, PG i j ^ 2 = ∑ i, ∑ j, (1 * (PG i j * G i j) - g / S0 * (PG i j * W i j)) :=
      Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by rw [sq]; nth_rw 2 [hPG]; ring
    rw [this, dsum_smul_sub]
    simp only [one_mul, ← Finset.mul_sum, htan]
    ring
  refine ⟨?_, htan, hsgd, fun hPG0 => hsgd ▸ dsum_sq_pos hPG0⟩
  intro ℓ ℓ' hℓ hrep
  set a := ∑ i', ∑ j', W i' j' * u i' j' with ha
  have hγ : HasDerivAt (fun e : ℝ => fun i j => Real.sqrt S0
        / Real.sqrt (∑ i', ∑ j', (W i' j' - e * u i' j') ^ 2) * (W i j - e * u i j))
      (fun i j => a / S0 * W i j - u i j) 0 :=
    hasDerivAt_pi.2 fun i => hasDerivAt_pi.2 fun j => retract_hasDerivAt W u hS i j
  have h0 : (fun i j => Real.sqrt S0 / Real.sqrt (∑ i', ∑ j', (W i' j' - (0 : ℝ) * u i' j') ^ 2)
      * (W i j - 0 * u i j)) = W := by
    funext i j
    have hρ : Real.sqrt S0 ≠ 0 := (Real.sqrt_pos.2 hS).ne'
    simp only [zero_mul, sub_zero, ← hS0]
    field_simp
  have hℓ0 : HasFDerivAt ℓ ℓ' ((fun e : ℝ => fun i j => Real.sqrt S0
      / Real.sqrt (∑ i', ∑ j', (W i' j' - e * u i' j') ^ 2) * (W i j - e * u i j)) 0) := by
    simpa only [h0] using hℓ
  have hcomp := hℓ0.comp_hasDerivAt (0 : ℝ) hγ
  have hval : ℓ' (fun i j => a / S0 * W i j - u i j) = -(∑ i, ∑ j, PG i j * u i j) := by
    rw [hrep]
    have e1 : ∑ i, ∑ j, G i j * (a / S0 * W i j - u i j)
        = ∑ i, ∑ j, (a / S0 * (G i j * W i j) - G i j * u i j) :=
      Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
    have e2 : ∑ i, ∑ j, PG i j * u i j = ∑ i, ∑ j, (1 * (G i j * u i j) - g / S0 * (W i j * u i j)) :=
      Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by rw [hPG]; ring
    rw [e1, e2, dsum_smul_sub, dsum_smul_sub, ← hg]
    simp only [one_mul, ← Finset.mul_sum, ← ha]
    ring
  rw [hval] at hcomp
  exact hcomp

theorem sphere_step_no_pairing_identity_holds : sphere_step_no_pairing_identity := by
  intro W G PG hW hG hPG
  subst hW hG
  have hPGeq : PG = !![4 / 25, 0; 0, -(8 / 25)] := by
    ext i j
    rw [hPG]
    fin_cases i <;> fin_cases j <;> simp [Fin.sum_univ_two] <;> norm_num
  subst hPGeq
  refine ⟨rfl, ?_, ?_, ?_, ?_, ?_⟩
  · simp [Fin.sum_univ_two]; norm_num
  · simp [Fin.sum_univ_two]
    rw [Real.sign_of_pos (by norm_num : (0 : ℝ) < 10)]
    norm_num
  · intro ε hε hε8
    simp [Fin.sum_univ_two]
    have h1 : (0 : ℝ) < 1 + ε := by linarith
    have h2 : (0 : ℝ) < 10⁻¹ + ε := by linarith
    rw [show 4 / 25 * (1 + ε)⁻¹ = 4 / 25 / (1 + ε) by ring,
      show 8 / 25 * (10⁻¹ / (10⁻¹ + ε)) = 8 / 250 / (10⁻¹ + ε) by ring, div_lt_div_iff₀ h1 h2]
    nlinarith
  · simp [Fin.sum_univ_two, Matrix.one_apply]; norm_num
  · intro steps eps h5 heps heps1
    set s : Fin 2 → ℝ := ![1, 1 / 10] with hs
    have hGd : (!![1, 0; 0, 1 / 10] : Matrix (Fin 2) (Fin 2) ℝ)
        = (1 : Matrix (Fin 2) (Fin 2) ℝ) * Matrix.diagonal s * (1 : Matrix (Fin 2) (Fin 2) ℝ).transpose := by
      ext i j
      fin_cases i <;> fin_cases j <;> simp [hs]
    have hspec := newton_schulz_spectral_identity_holds 2 2 2 steps eps 1 s 1 (by simp) (by simp)
    rw [← hGd, Matrix.one_mul, Matrix.transpose_one, Matrix.mul_one] at hspec
    have hO : ∀ i j, Ops.orthogonalise steps eps (Matrix.of.symm (!![1, 0; 0, 1 / 10] : Matrix (Fin 2) (Fin 2) ℝ)) i j
        = Matrix.diagonal (fun k => (fun t : ℝ => 3.4445 * t + -4.7750 * t ^ 3 + 2.0315 * t ^ 5)^[steps]
            (s k / (Real.sqrt (∑ k', s k' ^ 2) + eps))) i j :=
      fun i j => congrFun (congrFun hspec i) j
    have hsum : ∑ k', s k' ^ 2 = 101 / 100 := by simp [hs, Fin.sum_univ_two]; norm_num
    have hsq1 : 1 ≤ Real.sqrt (∑ k', s k' ^ 2) := by
      rw [hsum, show (1 : ℝ) = Real.sqrt 1 from Real.sqrt_one.symm]
      exact Real.sqrt_le_sqrt (by norm_num)
    have hsq2 : Real.sqrt (∑ k', s k' ^ 2) ≤ 101 / 100 := by
      rw [hsum, Real.sqrt_le_left (by norm_num)]
      norm_num
    have hs0 : s 0 = 1 := by simp [hs]
    have hs1 : s 1 = 1 / 10 := by simp [hs]
    have hcpos : 0 < Real.sqrt (∑ k', s k' ^ 2) + eps := by linarith
    have hb0 := newton_schulz_band_identity_holds.1 steps (s 0 / (Real.sqrt (∑ k', s k' ^ 2) + eps)) h5
      (by rw [le_div_iff₀ hcpos, hs0]; linarith) (by rw [div_le_one hcpos, hs0]; linarith)
    have hb1 := newton_schulz_band_identity_holds.1 steps (s 1 / (Real.sqrt (∑ k', s k' ^ 2) + eps)) h5
      (by rw [le_div_iff₀ hcpos, hs1]; linarith) (by rw [div_le_one hcpos, hs1]; linarith)
    simp only [hO]
    generalize hD : (fun k => (fun t : ℝ => 3.4445 * t + -4.7750 * t ^ 3 + 2.0315 * t ^ 5)^[steps]
      (s k / (Real.sqrt (∑ k', s k' ^ 2) + eps))) = D
    have hD0 : D 0 ≤ 121 / 100 := by rw [← hD]; exact hb0.2
    have hD1 : 17 / 25 ≤ D 1 := by rw [← hD]; exact hb1.1
    simp [Fin.sum_univ_two, Matrix.diagonal_apply]
    linarith

end TensorEngine
