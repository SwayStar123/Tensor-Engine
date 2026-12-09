/- P444 §4 item 5 (A Thm 1.1(1), Thm 1.5; B Thm T1.A1(1), T1.B1): Lipschitz programs (degree 0) with transposes and
   moment feedback and a Lipschitz test. At `p = pf = 0` the clipped surrogate's Lipschitz constant `H (1 + U)^e / √ν`
   has `e = 0`, so the unclipped average composed with the spectral projection is `H / √ν`-Lipschitz; Gaussian
   concentration gives `exp (-a ν ε²)` around its mean, the operator tail `exp (-2ν)` covers the projection, and
   `feedback_balanced_mean_bias` anchors the mean at the moving limit. -/
import TensorEngine.Proofs.Poincare.Concentration
import TensorEngine.Proofs.VardimRate.BalancedTracking
import TensorEngine.Proofs.VardimRate.StretchedWitness

open MeasureTheory Filter
open scoped NNReal ENNReal Topology

noncomputable section

namespace TensorEngine.VardimRate

open VardimReal ProgramsModes

variable {C : Type} [DecidableEq C] (S : Spec C) {T : ℕ} {L R : ℝ}

omit [DecidableEq C] in
/-- Gaussian concentration on the raw weight space of a profile. -/
theorem gaussian_seed_concentration (n : C → ℕ) {F : (WIdx S n → ℝ) → ℝ} {D u : ℝ} (hD : 0 < D) (hu : 0 ≤ u)
    (hF : ∀ W W', |F W - F W'| ≤ D * Real.sqrt (∑ i, (W i - W' i) ^ 2)) :
    law S n {W | u ≤ |F W - ∫ W', F W' ∂law S n|} ≤
      ENNReal.ofReal (2 * Real.exp (-(2 * u ^ 2 / (Real.pi ^ 2 * D ^ 2)))) := by
  let e := MeasurableEquiv.toLp 2 (WIdx S n → ℝ)
  let μ := ProbabilityTheory.stdGaussian (EuclideanSpace ℝ (WIdx S n))
  let G : EuclideanSpace ℝ (WIdx S n) → ℝ := F ∘ e.symm
  have hμ : (law S n).map e = μ := map_law_toLp S
  -- In Euclidean coordinates the raw seed distance gives a global Lipschitz bound.
  have hG : LipschitzWith (NNReal.mk D hD.le) G := by
    have hOn : LipschitzOnWith (NNReal.mk D hD.le) G Set.univ :=
      lipschitzOnWith_ofLp S (A := Set.univ) (f := F) hD.le (fun W _ W' _ => hF W W')
    exact lipschitzOnWith_univ.mp hOn
  let m := ∫ x, G x ∂μ
  have hm : m = ∫ W, F W ∂law S n := by
    simp only [m, ← hμ, integral_map_equiv, G, Function.comp_apply, e.symm_apply_apply]
  have hmeas : law S n {W | u ≤ |F W - ∫ W', F W' ∂law S n|} = μ {x | u ≤ |G x - m|} := by
    simp only [hm, ← hμ, e.map_apply, Set.preimage_ofPred_eq, G, Function.comp_apply, e.symm_apply_apply]
  have hK : (0 : ℝ≥0) < NNReal.mk D hD.le := NNReal.coe_pos.1 hD
  rw [hmeas]
  exact Poincare.lipschitzWith_tail (E := EuclideanSpace ℝ (WIdx S n)) (f := G) (K := NNReal.mk D hD.le)
    hG hK hu

omit [DecidableEq C] in
/-- A degree-zero jointly pseudo-Lipschitz feedback program is jointly `ℓ¹`-Lipschitz with the same constant. -/
private lemma feedbackPL_zero_toLip (P : FeedbackPLProgram S T L 0) :
    FeedbackLipProgram S T L L where
  L_nonneg := P.L_nonneg
  Lm_nonneg := P.L_nonneg
  input_lip k hk μ μ' u u' := by
    have h := P.input_pl k hk (Fin.append μ u) (Fin.append μ' u')
    simp only [Fin.append_left, Fin.append_right, pow_zero, mul_one] at h
    have hs : ‖(Fin.append μ u : Fin (k + k) → ℝ) - Fin.append μ' u'‖ ≤
        ∑ b, |μ b - μ' b| + ∑ j, |u j - u' j| := by
      simpa only [Pi.sub_apply, sum_abs_append_sub] using
        Limits.pi_norm_le_sum_abs ((Fin.append μ u : Fin (k + k) → ℝ) - Fin.append μ' u')
    calc
      |S.σ k * S.φ k μ u - S.σ k * S.φ k μ' u'| ≤
          L * ‖(Fin.append μ u : Fin (k + k) → ℝ) - Fin.append μ' u'‖ := h
      _ ≤ L * (∑ b, |μ b - μ' b| + ∑ j, |u j - u' j|) := mul_le_mul_of_nonneg_left hs P.L_nonneg
      _ = L * ∑ b, |μ b - μ' b| + L * ∑ j, |u j - u' j| := mul_add _ _ _
  moment_lip b hb μ μ' u u' := by
    have h := P.moment_pl b hb (Fin.append μ u) (Fin.append μ' u')
    simp only [Fin.append_left, Fin.append_right, pow_zero, mul_one] at h
    have hs : ‖(Fin.append μ u : Fin (b + b) → ℝ) - Fin.append μ' u'‖ ≤
        ∑ a, |μ a - μ' a| + ∑ j, |u j - u' j| := by
      simpa only [Pi.sub_apply, sum_abs_append_sub] using
        Limits.pi_norm_le_sum_abs ((Fin.append μ u : Fin (b + b) → ℝ) - Fin.append μ' u')
    exact h.trans (mul_le_mul_of_nonneg_left hs P.L_nonneg)

omit [DecidableEq C] in
/-- A globally `D`-Lipschitz function of the raw Gaussian seed is square-integrable with variance at most `D²`. -/
private lemma gaussian_seed_lipschitz_L2 (n : C → ℕ) {F : (WIdx S n → ℝ) → ℝ} {D : ℝ} (hD : 0 ≤ D)
    (hF : ∀ W W', |F W - F W'| ≤ D * Real.sqrt (∑ i, (W i - W' i) ^ 2)) :
    MemLp F 2 (law S n) ∧ ∫ W, (F W - ∫ W', F W' ∂law S n) ^ 2 ∂law S n ≤ D ^ 2 := by
  let e := MeasurableEquiv.toLp 2 (WIdx S n → ℝ)
  let μ := ProbabilityTheory.stdGaussian (EuclideanSpace ℝ (WIdx S n))
  let G : EuclideanSpace ℝ (WIdx S n) → ℝ := F ∘ e.symm
  have hμ : (law S n).map e = μ := map_law_toLp S
  have hG : LipschitzWith (NNReal.mk D hD) G :=
    lipschitzOnWith_univ.mp (lipschitzOnWith_ofLp S (A := Set.univ) (f := F) hD (fun W _ W' _ => hF W W'))
  have hm : ∫ x, G x ∂μ = ∫ W, F W ∂law S n := by
    simp only [← hμ, integral_map_equiv, G, Function.comp_apply, e.symm_apply_apply]
  -- Transport square-integrability from `stdGaussian` along `e`.
  have hGsq : Integrable (fun x => G x ^ 2) μ := by
    simpa only [sub_zero, sq_abs] using Poincare.integrable_abs_pow (E := EuclideanSpace ℝ (WIdx S n)) hG 0 2
  have hFsq : Integrable (fun W => F W ^ 2) (law S n) := by
    rw [← hμ] at hGsq
    have hcomp : (fun x => G x ^ 2) ∘ e = fun W => F W ^ 2 := by
      funext W
      simp only [Function.comp_apply, G, e.symm_apply_apply]
    rw [← hcomp]
    exact (integrable_map_equiv e (fun x => G x ^ 2)).mp hGsq
  have hFm : Measurable F := by
    have hcomp : F = G ∘ e := funext fun W => by
      simp only [Function.comp_apply, G, e.symm_apply_apply]
    rw [hcomp]
    exact hG.continuous.measurable.comp e.measurable
  refine ⟨(memLp_two_iff_integrable_sq hFm.aestronglyMeasurable).2 hFsq, ?_⟩
  -- Transport the Gaussian Poincaré inequality at `r = 1`.
  have hvar := Poincare.integral_centered_pow_le_of_lipschitzWith (E := EuclideanSpace ℝ (WIdx S n))
    (f := G) (K := NNReal.mk D hD) hG 1 le_rfl
  simp only [Nat.cast_one, mul_one, one_mul, NNReal.coe_mk] at hvar
  have heq : (∫ W, (F W - ∫ W', F W' ∂law S n) ^ 2 ∂law S n) =
      ∫ x, (G x - ∫ y, G y ∂μ) ^ 2 ∂μ := by
    simp only [← hm, ← hμ, integral_map_equiv, G, Function.comp_apply, e.symm_apply_apply]
  rw [heq]
  exact hvar

/-- Two means agreeing on `G` with small complement differ by `O(√(μ.real Gᶜ))` via `E A²` and `Var F`. -/
private lemma abs_mean_sub_le_of_eqOn_var {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    [IsProbabilityMeasure μ] {A F : Ω → ℝ} {G : Set Ω} {V H : ℝ}
    (hG : MeasurableSet G) (heq : Set.EqOn F A G) (hA : MemLp A 2 μ) (hF : MemLp F 2 μ)
    (hAV : ∫ x, A x ^ 2 ∂μ ≤ V) (hFH : ∫ x, (F x - ∫ y, F y ∂μ) ^ 2 ∂μ ≤ H ^ 2)
    (hH : 0 ≤ H) (hp : μ.real Gᶜ ≤ 1 / 2) :
    |(∫ x, A x ∂μ) - ∫ x, F x ∂μ| ≤ (4 * Real.sqrt V + 2 * H) * Real.sqrt (μ.real Gᶜ) := by
  let a := ∫ x, A x ∂μ
  let m := ∫ x, F x ∂μ
  let p := μ.real Gᶜ
  have hiA : Integrable A μ := hA.integrable (by norm_num)
  have hiF : Integrable F μ := hF.integrable (by norm_num)
  have hFm : MemLp (fun x => F x - m) 2 μ := hF.sub (memLp_const m)
  have hp0 : 0 ≤ p := measureReal_nonneg
  have hp' : p ≤ 1 / 2 := hp
  -- Cancel the common integral on `G`, then center `F` on `Gᶜ`.
  have hsplit : a - m = (∫ x in Gᶜ, A x ∂μ) - (∫ x in Gᶜ, (F x - m) ∂μ) - m * p := by
    have h1 : a - m = (∫ x in Gᶜ, A x ∂μ) - ∫ x in Gᶜ, F x ∂μ := by
      dsimp only [a, m]
      rw [← integral_add_compl hG hiA, ← integral_add_compl hG hiF,
        setIntegral_congr_fun (μ := μ) hG heq, add_sub_add_left_eq_sub]
    have h2 : (∫ x in Gᶜ, (F x - m) ∂μ) = (∫ x in Gᶜ, F x ∂μ) - m * p := by
      rw [integral_sub hiF.integrableOn (integrable_const m).integrableOn, setIntegral_const, smul_eq_mul,
        mul_comm]
    linarith
  have hA_compl : |∫ x in Gᶜ, A x ∂μ| ≤ Real.sqrt V * Real.sqrt p := by
    have hcs := BlockDepthTwo.integral_abs_indicator_le hA hG.compl
    rw [integral_indicator hG.compl] at hcs
    exact abs_integral_le_integral_abs.trans
      (hcs.trans (mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt hAV) (Real.sqrt_nonneg _)))
  have hF_compl : |∫ x in Gᶜ, (F x - m) ∂μ| ≤ H * Real.sqrt p := by
    have hcs := BlockDepthTwo.integral_abs_indicator_le hFm hG.compl
    rw [integral_indicator hG.compl] at hcs
    exact abs_integral_le_integral_abs.trans
      (hcs.trans ((mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt hFH) (Real.sqrt_nonneg _)).trans_eq
        (by rw [Real.sqrt_sq hH])))
  have ha : |a| ≤ Real.sqrt V := by
    have hcs := BlockDepthTwo.integral_abs_indicator_le hA MeasurableSet.univ
    simp only [Set.indicator_of_mem (Set.mem_univ _), probReal_univ, Real.sqrt_one, mul_one] at hcs
    exact abs_integral_le_integral_abs.trans (hcs.trans (Real.sqrt_le_sqrt hAV))
  have hp_sqrt : p ≤ Real.sqrt p := by
    rw [← Real.sqrt_sq hp0]
    exact Real.sqrt_le_sqrt (by nlinarith [hp0, hp'])
  have hm : |m| ≤ |a| + |a - m| := by
    have h : m = a - (a - m) := by ring
    rw [h]
    exact abs_sub a (a - m)
  have htri : |a - m| ≤ |∫ x in Gᶜ, A x ∂μ| + |∫ x in Gᶜ, (F x - m) ∂μ| + |m| * p := by
    rw [hsplit]
    calc
      |(∫ x in Gᶜ, A x ∂μ) - (∫ x in Gᶜ, (F x - m) ∂μ) - m * p|
          ≤ |(∫ x in Gᶜ, A x ∂μ) - (∫ x in Gᶜ, (F x - m) ∂μ)| + |m * p| := abs_sub _ _
      _ ≤ |∫ x in Gᶜ, A x ∂μ| + |∫ x in Gᶜ, (F x - m) ∂μ| + |m * p| :=
          add_le_add (abs_sub _ _) le_rfl
      _ = |∫ x in Gᶜ, A x ∂μ| + |∫ x in Gᶜ, (F x - m) ∂μ| + |m| * p := by
          rw [abs_mul, abs_of_nonneg hp0]
  have hmp : |m| * p ≤ (1 / 2) * |a - m| + Real.sqrt V * Real.sqrt p := by
    calc
      |m| * p ≤ (|a| + |a - m|) * p := mul_le_mul_of_nonneg_right hm hp0
      _ = |a - m| * p + |a| * p := by ring
      _ ≤ |a - m| * (1 / 2) + Real.sqrt V * Real.sqrt p :=
          add_le_add (mul_le_mul_of_nonneg_left hp' (abs_nonneg _))
            (mul_le_mul ha hp_sqrt hp0 (Real.sqrt_nonneg _))
      _ = (1 / 2) * |a - m| + Real.sqrt V * Real.sqrt p := by ring
  linarith

variable [Fintype C] [Nonempty C] {f : (Fin (T + T) → ℝ) → ℝ} {Lf : ℝ}

/-- For a Lipschitz program the average composed with the spectral projection is `H / √ν`-Lipschitz throughout a
    balanced box. -/
theorem projectedAverage_lipschitz (P : FeedbackPLProgram S T L 0) (hf : Limits.PseudoLipschitz f Lf 0) (c : C) :
    ∃ H : ℝ, 0 < H ∧ ∀ (N : C → ℕ) (ν : ℝ), Balanced N R ν → ∀ W W',
      |classAverage S T c N f (projectedWeights S N R W) - classAverage S T c N f (projectedWeights S N R W')| ≤
        H / Real.sqrt ν * Real.sqrt (∑ x, (W x - W' x) ^ 2) := by
  let B := ∑ j ∈ Finset.range T, (|S.σ j * S.φ j 0 0| + |S.ψ j 0 0|)
  let J := Kstar R ((S.M : ℝ) + 1)
  let A (k : Fin T) := lipD R B (Real.sqrt R * L) J k
  have hB0 : 0 ≤ B := Finset.sum_nonneg fun j _ => add_nonneg (abs_nonneg _) (abs_nonneg _)
  have hJ : 0 ≤ J := Kstar_nonneg R ((S.M : ℝ) + 1)
  have hL := P.L_nonneg
  have hA0 (k : Fin T) : 0 ≤ A k := by
    unfold A lipD
    positivity
  let H₀ := |Lf| * ∑ k : Fin T, A k
  have hH₀ : 0 ≤ H₀ := mul_nonneg (abs_nonneg Lf) (Finset.sum_nonneg fun k _ => hA0 k)
  refine ⟨H₀ + 1, by linarith, fun N ν hB W W' => ?_⟩
  let V := projectedWeights S N R W
  let V' := projectedWeights S N R W'
  have hV : V ∈ operatorEvent S N J := projectedWeights_mem S N R W
  have hV' : V' ∈ operatorEvent S N J := projectedWeights_mem S N R W'
  have hν : 0 < Real.sqrt ν := Real.sqrt_pos.mpr (zero_lt_one.trans_le hB.one_le)
  have hPlip : FeedbackLipProgram S T L L := feedbackPL_zero_toLip S P
  -- The degree-zero test is globally `ℓ¹`-Lipschitz on the joint `(moments, history)` row.
  let F (a v : Fin T → ℝ) := f (Fin.append a v)
  have hF (a a' v v' : Fin T → ℝ) :
      |F a v - F a' v'| ≤ |Lf| * (∑ b, |a b - a' b| + ∑ j, |v j - v' j|) := by
    have h := hf.abs_const (Fin.append a v) (Fin.append a' v')
    simp only [pow_zero, mul_one] at h
    have hs : ‖(Fin.append a v : Fin (T + T) → ℝ) - Fin.append a' v'‖ ≤
        ∑ b, |a b - a' b| + ∑ j, |v j - v' j| := by
      simpa only [Pi.sub_apply, sum_abs_append_sub] using
        Limits.pi_norm_le_sum_abs ((Fin.append a v : Fin (T + T) → ℝ) - Fin.append a' v')
    exact h.trans (mul_le_mul_of_nonneg_left hs (abs_nonneg Lf))
  let μ (X : WIdx S N → ℝ) (b : Fin T) := outMoment S N X b
  let u (X : WIdx S N → ℝ) (i : Fin (N c)) := history S c (execute S N X T) i
  have havg := abs_rowMap_avg_sub_le (f := F) (hB.pos c) (abs_nonneg Lf) hF (μ V) (μ V') (u V) (u V')
  let d := Real.sqrt (∑ x, (W x - W' x) ^ 2)
  have hd : 0 ≤ d := Real.sqrt_nonneg _
  have hmax : max L (Real.sqrt R * L) = Real.sqrt R * L :=
    max_eq_right (le_mul_of_one_le_left hL (Real.one_le_sqrt.mpr hB.R_one_le))
  -- Each instruction's moment and normalized history gap is `A k * d / √ν` via `outVec_outMoment_sub_le`.
  have hgap (k : Fin T) : |μ V k - μ V' k| +
      ‖(WithLp.toLp 2 fun i => u V i k - u V' i k : Vec (N c))‖ / Real.sqrt (N c) ≤
      A k * (d / Real.sqrt ν) := by
    have he := outVec_outMoment_sub_le S hPlip (bias_le S T) hB hJ hV hV' k.isLt
    rw [hmax] at he
    have hdist : Real.sqrt (∑ x, (V x - V' x) ^ 2) ≤ d := projectedWeights_dist_le S N R W W'
    have hv := (div_le_div_of_nonneg_right (norm_history_execute_sub_le S (N := N) V V' c k)
      (Real.sqrt_nonneg (N c))).trans (div_le_div_of_nonneg_left (norm_nonneg _) hν
        (Real.sqrt_le_sqrt (hB.lower c)))
    calc
      |μ V k - μ V' k| + ‖(WithLp.toLp 2 fun i => u V i k - u V' i k : Vec (N c))‖ / Real.sqrt (N c)
          ≤ |μ V k - μ V' k| + ‖outVec S N V k - outVec S N V' k‖ / Real.sqrt ν :=
            add_le_add le_rfl hv
      _ ≤ A k * d / Real.sqrt ν := by
            apply (le_div_iff₀ hν).2
            rw [add_mul, div_mul_cancel₀ _ hν.ne', add_comm, mul_comm |μ V k - μ V' k| (Real.sqrt ν)]
            exact he.trans (mul_le_mul_of_nonneg_left hdist (hA0 k))
      _ = A k * (d / Real.sqrt ν) := by ring
  refine havg.trans ?_
  rw [← Finset.sum_add_distrib]
  calc
    |Lf| * ∑ k : Fin T, (|μ V k - μ V' k| +
        ‖(WithLp.toLp 2 fun i => u V i k - u V' i k : Vec (N c))‖ / Real.sqrt (N c))
        ≤ |Lf| * ∑ k : Fin T, A k * (d / Real.sqrt ν) :=
          mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun k _ => hgap k) (abs_nonneg Lf)
    _ = H₀ / Real.sqrt ν * d := by
          rw [← Finset.sum_mul]
          dsimp only [H₀]
          ring
    _ ≤ (H₀ + 1) / Real.sqrt ν * d := by
          gcongr
          linarith

/-- P444 §4 item 5, Lipschitz programs with transposes and feedback and a Lipschitz test: on a balanced box the
    deviation from the moving limit has probability `K exp (-a ν min(ε², 1))` for `ν ≥ N₀(ε)`, `a` and `K`
    independent of `ε`. -/
theorem vardim_lipschitz_balanced_rate (P : FeedbackPLProgram S T L 0) (hf : Limits.PseudoLipschitz f Lf 0)
    (hR : 1 ≤ R) (c : C) :
    ∃ a > (0 : ℝ), ∃ K : ℝ, 0 ≤ K ∧ ∀ ε, 0 < ε → ∃ N₀ : ℕ, ∀ n : C → ℕ,
      Balanced n R (minDim n) → N₀ ≤ minDim n →
      law S n {W | ε ≤ |classAverage S T c n f W - S.classRowLimit T (minimumRatios n) c f|} ≤
        ENNReal.ofReal (K * Real.exp (-(a * minDim n * min (ε ^ 2) 1))) := by
  obtain ⟨H, hH, hLip⟩ := projectedAverage_lipschitz S (R := R) P hf c
  obtain ⟨V, hV⟩ := classAverage_moment_bound c P R hf 0 1
  let c' : ℝ := 1 / (2 * Real.pi ^ 2 * H ^ 2)
  have hc' : 0 < c' := by
    have hpi : 0 < Real.pi := Real.pi_pos
    dsimp only [c']
    positivity
  let a : ℝ := min 2 c'
  have ha : 0 < a := lt_min zero_lt_two hc'
  refine ⟨a, ha, 5 / 2, by norm_num, fun ε hε => ?_⟩
  obtain ⟨N₁, hbias⟩ := feedback_balanced_mean_bias S P hf hR c (show 0 < ε / 4 by linarith)
  let M : ℝ := 4 * Real.sqrt V + 2 * H
  have hM : 0 ≤ M := by
    dsimp only [M]
    positivity
  obtain ⟨N₂, hN₂⟩ := exists_nat_gt (4 * M / ε)
  refine ⟨max N₁ N₂, fun n hbal hN => ?_⟩
  let ν : ℝ := minDim n
  have hν1 : 1 ≤ ν := hbal.one_le
  have hν : 0 < ν := zero_lt_one.trans_le hν1
  have hN1 : N₁ ≤ minDim n := (le_max_left N₁ N₂).trans hN
  have hN2 : (N₂ : ℝ) ≤ ν := by exact_mod_cast (le_max_right N₁ N₂).trans hN
  let A : (WIdx S n → ℝ) → ℝ := classAverage S T c n f
  let F : (WIdx S n → ℝ) → ℝ := fun W => classAverage S T c n f (projectedWeights S n R W)
  let ℓ : ℝ := S.classRowLimit T (minimumRatios n) c f
  let G : Set (WIdx S n → ℝ) := operatorEvent S n (Kstar R ((S.M : ℝ) + 1))
  have hGm : MeasurableSet G := measurableSet_operatorEvent S n _
  have heq : Set.EqOn F A G := fun W hW => by
    dsimp only [F, A]
    rw [projectedWeights_eq S n hW]
  -- Bound the complement of the operator event by `(1 / 2) exp (-2 ν)`.
  have hG : law S n Gᶜ ≤ ENNReal.ofReal (1 / 2 * Real.exp (-(2 * ν))) :=
    operatorEvent_compl_Kstar S n hbal (J := (S.M : ℝ) + 1)
      (le_add_of_nonneg_right zero_le_one) (le_add_of_nonneg_left (Nat.cast_nonneg _))
  have hmass : (law S n).real Gᶜ ≤ 1 / 2 * Real.exp (-(2 * ν)) :=
    ENNReal.toReal_le_of_le_ofReal (by positivity) hG
  have hmass_half : (law S n).real Gᶜ ≤ 1 / 2 := by
    have hexp1 : Real.exp (-(2 * ν)) ≤ 1 := Real.exp_le_one_iff.2 (by linarith)
    linarith
  -- Anchor `∫ F` within `ε / 2` of the moving limit `ℓ`.
  have hAc : Continuous A := continuous_classAverage c (fun _ h => P.continuous_input h)
    (fun _ h => P.continuous_moment h) n hf.continuous
  obtain ⟨hAi, hAV⟩ := hV n ν hbal
  simp only [sub_zero, one_add_one_eq_two, sq_abs] at hAi hAV
  have hA2 : MemLp A 2 (law S n) := (memLp_two_iff_integrable_sq hAc.aestronglyMeasurable).2 hAi
  have hDpos : 0 < H / Real.sqrt ν := div_pos hH (Real.sqrt_pos.2 hν)
  have hDle : H / Real.sqrt ν ≤ H := div_le_self hH.le (Real.one_le_sqrt.2 hν1)
  obtain ⟨hF2, hFvar⟩ := gaussian_seed_lipschitz_L2 S n hDpos.le (hLip n ν hbal)
  have hFvar' : ∫ W, (F W - ∫ W', F W' ∂law S n) ^ 2 ∂law S n ≤ H ^ 2 :=
    hFvar.trans (pow_le_pow_left₀ hDpos.le hDle 2)
  have hsqrt_p : Real.sqrt ((law S n).real Gᶜ) ≤ Real.exp (-ν) := by
    have h1 : (law S n).real Gᶜ ≤ Real.exp (-(2 * ν)) := by
      linarith [Real.exp_pos (-(2 * ν))]
    calc
      Real.sqrt ((law S n).real Gᶜ) ≤ Real.sqrt (Real.exp (-(2 * ν))) := Real.sqrt_le_sqrt h1
      _ = Real.sqrt (Real.exp (-ν) ^ 2) := by
            rw [sq, ← Real.exp_add]
            congr 2
            ring
      _ = Real.exp (-ν) := Real.sqrt_sq (Real.exp_nonneg _)
  have hexp_inv : Real.exp (-ν) ≤ ν⁻¹ := by
    rw [Real.exp_neg]
    exact inv_anti₀ hν (by linarith [Real.add_one_le_exp ν])
  have hmean_gap : |(∫ W, A W ∂law S n) - ∫ W, F W ∂law S n| < ε / 4 := by
    have hcmp := abs_mean_sub_le_of_eqOn_var hGm heq hA2 hF2 hAV hFvar' hH.le hmass_half
    have hMν : M * ν⁻¹ < ε / 4 := by
      rw [← div_eq_mul_inv, div_lt_iff₀ hν, show ε / 4 * ν = ν * ε / 4 by ring]
      have hgt : 4 * M < ν * ε := (div_lt_iff₀ hε).1 (hN₂.trans_le hN2)
      linarith
    calc
      |(∫ W, A W ∂law S n) - ∫ W, F W ∂law S n|
          ≤ M * Real.sqrt ((law S n).real Gᶜ) := hcmp
      _ ≤ M * Real.exp (-ν) := mul_le_mul_of_nonneg_left hsqrt_p hM
      _ ≤ M * ν⁻¹ := mul_le_mul_of_nonneg_left hexp_inv hM
      _ < ε / 4 := hMν
  have hbias_n : |(∫ W, A W ∂law S n) - ℓ| < ε / 4 := hbias n hbal hN1
  have hcenter : |(∫ W, F W ∂law S n) - ℓ| < ε / 2 := by
    have htri := abs_sub_le (∫ W, F W ∂law S n) (∫ W, A W ∂law S n) ℓ
    rw [abs_sub_comm (∫ W, F W ∂law S n) (∫ W, A W ∂law S n)] at htri
    linarith
  -- Split the deviation into the operator complement and the Gaussian tail of `F`.
  have hsub : {W | ε ≤ |A W - ℓ|} ⊆ Gᶜ ∪ {W | ε / 2 ≤ |F W - ∫ W', F W' ∂law S n|} := by
    intro W hW
    by_cases hg : W ∈ G
    · right
      change ε ≤ |A W - ℓ| at hW
      change ε / 2 ≤ |F W - ∫ W', F W' ∂law S n|
      rw [heq hg]
      linarith [abs_sub_le (A W) (∫ W', F W' ∂law S n) ℓ]
    · exact Or.inl hg
  have htail := gaussian_seed_concentration S n hDpos (by linarith : 0 ≤ ε / 2) (hLip n ν hbal)
  have hexp_eq : 2 * (ε / 2) ^ 2 / (Real.pi ^ 2 * (H / Real.sqrt ν) ^ 2) = c' * ν * ε ^ 2 := by
    have hpi : 0 < Real.pi := Real.pi_pos
    have hden1 : Real.pi ^ 2 * (H / Real.sqrt ν) ^ 2 ≠ 0 :=
      (by positivity : 0 < Real.pi ^ 2 * (H / Real.sqrt ν) ^ 2).ne'
    have hden2 : 2 * Real.pi ^ 2 * H ^ 2 ≠ 0 := (by positivity : 0 < 2 * Real.pi ^ 2 * H ^ 2).ne'
    dsimp only [c']
    rw [div_eq_iff hden1, div_pow H (Real.sqrt ν), Real.sq_sqrt hν.le, one_div, div_eq_mul_inv (H ^ 2) ν]
    calc
      2 * (ε / 2) ^ 2 = (2 * Real.pi ^ 2 * H ^ 2)⁻¹ * (2 * Real.pi ^ 2 * H ^ 2) *
          (ν * ν⁻¹) * (ε ^ 2 / 2) := by
        rw [inv_mul_cancel₀ hden2, mul_inv_cancel₀ hν.ne']
        ring
      _ = (2 * Real.pi ^ 2 * H ^ 2)⁻¹ * ν * ε ^ 2 * (Real.pi ^ 2 * (H ^ 2 * ν⁻¹)) := by ring
  rw [hexp_eq] at htail
  have h1 : Real.exp (-(2 * ν)) ≤ Real.exp (-(a * ν * min (ε ^ 2) 1)) := by
    refine Real.exp_le_exp.2 (neg_le_neg ?_)
    calc
      a * ν * min (ε ^ 2) 1 ≤ a * ν * 1 :=
        mul_le_mul_of_nonneg_left (min_le_right _ _) (mul_nonneg ha.le hν.le)
      _ = a * ν := mul_one _
      _ ≤ 2 * ν := mul_le_mul_of_nonneg_right (min_le_left _ _) hν.le
  have h2 : Real.exp (-(c' * ν * ε ^ 2)) ≤ Real.exp (-(a * ν * min (ε ^ 2) 1)) := by
    refine Real.exp_le_exp.2 (neg_le_neg ?_)
    calc
      a * ν * min (ε ^ 2) 1 ≤ a * ν * ε ^ 2 :=
        mul_le_mul_of_nonneg_left (min_le_left _ _) (mul_nonneg ha.le hν.le)
      _ ≤ c' * ν * ε ^ 2 :=
        mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (min_le_right _ _) hν.le) (sq_nonneg ε)
  refine (measure_mono hsub).trans ((measure_union_le _ _).trans ((add_le_add hG htail).trans ?_))
  rw [← ENNReal.ofReal_add (by positivity) (by positivity)]
  apply ENNReal.ofReal_le_ofReal
  calc
    1 / 2 * Real.exp (-(2 * ν)) + 2 * Real.exp (-(c' * ν * ε ^ 2))
        ≤ 1 / 2 * Real.exp (-(a * ν * min (ε ^ 2) 1)) +
            2 * Real.exp (-(a * ν * min (ε ^ 2) 1)) :=
          add_le_add (mul_le_mul_of_nonneg_left h1 (by norm_num))
            (mul_le_mul_of_nonneg_left h2 (by norm_num))
    _ = 5 / 2 * Real.exp (-(a * ν * min (ε ^ 2) 1)) := by ring

omit [DecidableEq C] [Fintype C] [Nonempty C] in
private lemma sum_onesSpec_entries (c₀ : C) (n : C → ℕ) (g : WIdx (onesSpec c₀) n → ℝ) :
    (∑ a, g a) = ∑ i : Fin (n c₀), ∑ j : Fin (n c₀), g ⟨0, i, j⟩ := by
  let entry : (Σ _ : Fin 1, Fin (n c₀) × Fin (n c₀)) → ℝ := g
  change (∑ a, entry a) = ∑ i : Fin (n c₀), ∑ j : Fin (n c₀), entry ⟨0, i, j⟩
  rw [Fintype.sum_sigma, Fin.sum_univ_one, Fintype.sum_prod_type]

omit [Fintype C] [Nonempty C] in
/-- Each entry of `onesSpec`'s single matrix enters the class average with the same coefficient. -/
private lemma onesSpec_average_eq_sum (c₀ : C) (n : C → ℕ) (W : WIdx (onesSpec c₀) n → ℝ) :
    empiricalAverage (onesSpec c₀) n (execute (onesSpec c₀) n W 1) c₀ (fun u => u 0) =
      ∑ a, W a * (factor (onesSpec c₀) n 0 / (n c₀ : ℝ)) := by
  rw [← Finset.sum_mul, sum_onesSpec_entries c₀ n W]
  have hrow (i : Fin (n c₀)) :
      history (onesSpec c₀) c₀ (execute (onesSpec c₀) n W 1) i 0 =
        (∑ j : Fin (n c₀), W ⟨0, i, j⟩) * factor (onesSpec c₀) n 0 := by
    have hout : (onesSpec c₀).outputClass ((0 : Fin 1) : ℕ) = c₀ := rfl
    have htr : (onesSpec c₀).tr 0 = false := rfl
    have hmat : (onesSpec c₀).mat 0 = 0 := rfl
    have hσ : (onesSpec c₀).σ 0 = 1 := rfl
    have hφ : ∀ μ u, (onesSpec c₀).φ 0 μ u = 1 := fun _ _ => rfl
    unfold history
    rw [if_pos hout]
    change execute (onesSpec c₀) n W 1 (Fin.last 0) i = _
    rw [execute, Fin.snoc_last]
    simp only [next, htr, Bool.false_eq_true, if_false, hmat, matrix, input, hσ, hφ]
    rw [Programs.eg_of_lt _ i]
    simp only [Ops.linear_apply, mul_one]
  unfold empiricalAverage
  simp_rw [hrow]
  rw [← Finset.sum_mul, mul_div_assoc]

omit [Fintype C] [Nonempty C] in
/-- The linear average of `onesSpec c₀` has exact law `N(0, 1 / n c₀)`. -/
private lemma onesSpec_average_law (c₀ : C) (n : C → ℕ) (hn : 0 < n c₀) :
    MeasurePreserving (fun W => empiricalAverage (onesSpec c₀) n (execute (onesSpec c₀) n W 1) c₀ (fun u => u 0))
      (law (onesSpec c₀) n) (ProbabilityTheory.gaussianReal 0 ((n c₀ : ℝ)⁻¹).toNNReal) := by
  let coeff : ℝ := factor (onesSpec c₀) n 0 / (n c₀ : ℝ)
  have havg : (fun W => empiricalAverage (onesSpec c₀) n (execute (onesSpec c₀) n W 1) c₀ (fun u => u 0)) =
      fun W => ∑ a, W a * coeff := funext (onesSpec_average_eq_sum c₀ n)
  have hc : coeff ^ 2 = (1 / (n c₀ : ℝ)) / (n c₀ : ℝ) ^ 2 := by
    change ((1 / Real.sqrt (n c₀)) / (n c₀ : ℝ)) ^ 2 = _
    rw [div_pow, div_pow, one_pow, Real.sq_sqrt (Nat.cast_nonneg _)]
  have hnc : (n c₀ : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  have hvar : (∑ _ : WIdx (onesSpec c₀) n, coeff ^ 2) = (n c₀ : ℝ)⁻¹ := by
    calc
      (∑ _ : WIdx (onesSpec c₀) n, coeff ^ 2) = (n c₀ : ℝ) * ((n c₀ : ℝ) * coeff ^ 2) := by
        rw [sum_onesSpec_entries c₀ n (fun _ => coeff ^ 2)]
        simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      _ = (n c₀ : ℝ) / (n c₀ : ℝ) ^ 2 := by
        rw [hc, ← mul_div_assoc (n c₀ : ℝ), mul_one_div_cancel hnc, ← mul_div_assoc, mul_one]
      _ = (n c₀ : ℝ)⁻¹ := by
        rw [pow_two, div_self_mul_self']
  rw [havg, ← hvar]
  exact ⟨by fun_prop, Programs.Stab.map_sum_gaussian (fun _ : WIdx (onesSpec c₀) n => coeff)⟩

omit [DecidableEq C] [Fintype C] [Nonempty C] in
/-- `onesSpec c₀` is a forward moment-free Lipschitz program of horizon `1`. -/
private lemma onesSpec_pl (c₀ : C) : PLProgram (onesSpec c₀) 1 0 0 ∧ (onesSpec c₀).Forward 1 := by
  refine ⟨⟨le_rfl, fun _ _ _ _ _ => rfl, fun k _ u u' => ?_⟩, fun _ _ => rfl⟩
  simp only [onesSpec, sub_self, abs_zero, zero_mul, le_rfl]

omit [Fintype C] [Nonempty C] in
/-- While `n c₀ ≤ M`, `onesSpec c₀` deviates by at least `1` with probability bounded away from zero. -/
private lemma onesSpec_bounded_lower (c₀ : C) {M : ℕ} (hM : 1 ≤ M) :
    ∃ δ > (0 : ℝ), ∀ n : C → ℕ, 0 < n c₀ → n c₀ ≤ M →
      ENNReal.ofReal δ ≤ law (onesSpec c₀) n {W | 1 ≤
        |empiricalAverage (onesSpec c₀) n (execute (onesSpec c₀) n W 1) c₀ (fun u => u 0) -
          (onesSpec c₀).realLimit (T := 1) (fun _ => 1) c₀ (fun u => u 0)|} := by
  let δ : ℝ := 2 * Real.exp (-(3 : ℝ) / 2) / Real.sqrt (2 * Real.pi) *
    Real.exp (-(Real.sqrt M) ^ 2 / 2) / Real.sqrt M
  have hM1 : (1 : ℝ) ≤ M := by exact_mod_cast hM
  have hδ : 0 < δ := by
    have hpi : 0 < Real.pi := Real.pi_pos
    have hM0 : (0 : ℝ) < M := zero_lt_one.trans_le hM1
    dsimp only [δ]
    positivity
  refine ⟨δ, hδ, fun n hn hle => ?_⟩
  have hlim : (onesSpec c₀).realLimit (T := 1) (fun _ => 1) c₀ (fun u => u 0) = 0 :=
    first_output_realLimit_coord (onesSpec c₀) (fun _ => 1)
  rw [hlim]
  simp only [sub_zero]
  let d : ℝ := n c₀
  have hd1 : 1 ≤ d := by exact_mod_cast hn
  have hd0 : 0 < d := zero_lt_one.trans_le hd1
  have hdM : d ≤ M := by exact_mod_cast hle
  let B : Set ℝ := {x | 1 ≤ |x|}
  have hB : MeasurableSet B := measurableSet_le measurable_const measurable_id.abs
  have hscale : (NNReal.sqrt (d⁻¹).toNNReal : ℝ) = (Real.sqrt d)⁻¹ := by
    rw [Real.coe_sqrt, Real.coe_toNNReal _ (inv_nonneg.mpr hd0.le), Real.sqrt_inv]
  calc
    ENNReal.ofReal δ ≤ ProbabilityTheory.gaussianReal 0 1 {z : ℝ | Real.sqrt M ≤ |z|} :=
      stdGaussian_abs_tail_lower (Real.sqrt M) (Real.one_le_sqrt.mpr hM1)
    _ ≤ ProbabilityTheory.gaussianReal 0 (d⁻¹).toNNReal B := by
      rw [Limits.gaussianReal_eq_map_sqrt (d⁻¹).toNNReal, Measure.map_apply (measurable_const_mul _) hB]
      refine measure_mono fun z hz => ?_
      change 1 ≤ |(NNReal.sqrt (d⁻¹).toNNReal : ℝ) * z|
      rw [hscale, abs_mul, abs_of_nonneg (inv_nonneg.mpr (Real.sqrt_nonneg d)),
        one_le_inv_mul₀ (Real.sqrt_pos.mpr hd0)]
      exact (Real.sqrt_le_sqrt hdM).trans hz
    _ = _ := ((onesSpec_average_law c₀ n hn).measure_preimage hB.nullMeasurableSet).symm

omit [Fintype C] [Nonempty C] in
/-- For every `a > 0`, `onesSpec c₀` deviates by `√a` with mass at least `exp (-a n c₀)` for large `n c₀`. -/
private lemma onesSpec_tail_lower (c₀ : C) {a : ℝ} (ha : 0 < a) :
    ∃ ε > (0 : ℝ), ∃ N : ℕ, ∀ n : C → ℕ, 0 < n c₀ → N ≤ n c₀ →
      ENNReal.ofReal (Real.exp (-(a * n c₀))) ≤ law (onesSpec c₀) n {W | ε ≤
        |empiricalAverage (onesSpec c₀) n (execute (onesSpec c₀) n W 1) c₀ (fun u => u 0) -
          (onesSpec c₀).realLimit (T := 1) (fun _ => 1) c₀ (fun u => u 0)|} := by
  let ε : ℝ := Real.sqrt a
  have hε : 0 < ε := Real.sqrt_pos.2 ha
  have hε2 : ε ^ 2 = a := Real.sq_sqrt ha.le
  let cG : ℝ := 2 * Real.exp (-(3 : ℝ) / 2) / Real.sqrt (2 * Real.pi)
  have hcG : 0 < cG := by
    have hpi : 0 < Real.pi := Real.pi_pos
    dsimp only [cG]
    positivity
  obtain ⟨N, hN⟩ := exists_nat_ge (max (1 / a) ((2 / (cG * ε)) ^ 2))
  refine ⟨ε, hε, N, fun n hn hNn => ?_⟩
  have hlim : (onesSpec c₀).realLimit (T := 1) (fun _ => 1) c₀ (fun u => u 0) = 0 :=
    first_output_realLimit_coord (onesSpec c₀) (fun _ => 1)
  rw [hlim]
  simp only [sub_zero]
  let d : ℝ := n c₀
  have hd0 : 0 < d := by exact_mod_cast hn
  have hNd : (N : ℝ) ≤ d := by exact_mod_cast hNn
  have hd1 : 1 / a ≤ d := (le_max_left _ _).trans (hN.trans hNd)
  have hd2 : (2 / (cG * ε)) ^ 2 ≤ d := (le_max_right _ _).trans (hN.trans hNd)
  let t : ℝ := ε * Real.sqrt d
  have ht_sq : t ^ 2 = a * d := by
    dsimp only [t]
    rw [mul_pow, hε2, Real.sq_sqrt hd0.le]
  have ht1 : 1 ≤ t := by
    have h1 : 1 ≤ a * d := by
      rw [mul_comm]
      exact (div_le_iff₀ ha).1 hd1
    rw [← Real.sqrt_sq (by positivity : 0 ≤ t), ht_sq]
    exact Real.one_le_sqrt.2 h1
  have ht0 : 0 < t := zero_lt_one.trans_le ht1
  -- Compare `exp (-a d)` against the Mills-ratio bound `cG * exp (-t² / 2) / t`.
  have hmills_le : Real.exp (-(a * d)) ≤ cG * Real.exp (-t ^ 2 / 2) / t := by
    have hsqrt_d : 2 / (cG * ε) ≤ Real.sqrt d := by
      rw [← Real.sqrt_sq (by positivity : 0 ≤ 2 / (cG * ε))]
      exact Real.sqrt_le_sqrt hd2
    have ht_le : t ≤ cG * (a * d / 2) := by
      have h1 : 2 ≤ Real.sqrt d * (cG * ε) := (div_le_iff₀ (mul_pos hcG hε)).1 hsqrt_d
      have h2 : 2 * t ≤ cG * (a * d) := by
        have hmul := mul_le_mul_of_nonneg_right h1 ht0.le
        calc
          2 * t = 2 * (ε * Real.sqrt d) := rfl
          _ ≤ Real.sqrt d * (cG * ε) * (ε * Real.sqrt d) := hmul
          _ = cG * (ε ^ 2 * Real.sqrt d ^ 2) := by ring
          _ = cG * (a * d) := by rw [hε2, Real.sq_sqrt hd0.le]
      rw [show cG * (a * d / 2) = cG * (a * d) / 2 by ring]
      linarith
    have hexp_half : a * d / 2 ≤ Real.exp (a * d / 2) := by
      linarith [Real.add_one_le_exp (a * d / 2)]
    have htd : t ≤ cG * Real.exp (a * d / 2) :=
      ht_le.trans (mul_le_mul_of_nonneg_left hexp_half hcG.le)
    rw [le_div_iff₀ ht0]
    calc
      Real.exp (-(a * d)) * t ≤ Real.exp (-(a * d)) * (cG * Real.exp (a * d / 2)) :=
        mul_le_mul_of_nonneg_left htd (Real.exp_nonneg _)
      _ = cG * (Real.exp (-(a * d)) * Real.exp (a * d / 2)) := by ring
      _ = cG * Real.exp (-(a * d) + a * d / 2) := by rw [← Real.exp_add]
      _ = cG * Real.exp (-t ^ 2 / 2) := by
            rw [ht_sq]
            congr 2
            ring
  let B : Set ℝ := {x | ε ≤ |x|}
  have hB : MeasurableSet B := measurableSet_le measurable_const measurable_id.abs
  have hscale : (NNReal.sqrt (d⁻¹).toNNReal : ℝ) = (Real.sqrt d)⁻¹ := by
    rw [Real.coe_sqrt, Real.coe_toNNReal _ (inv_nonneg.mpr hd0.le), Real.sqrt_inv]
  calc
    ENNReal.ofReal (Real.exp (-(a * d))) ≤ ENNReal.ofReal (cG * Real.exp (-t ^ 2 / 2) / t) :=
      ENNReal.ofReal_le_ofReal hmills_le
    _ ≤ ProbabilityTheory.gaussianReal 0 1 {z : ℝ | t ≤ |z|} :=
      stdGaussian_abs_tail_lower t ht1
    _ ≤ ProbabilityTheory.gaussianReal 0 (d⁻¹).toNNReal B := by
      rw [Limits.gaussianReal_eq_map_sqrt (d⁻¹).toNNReal, Measure.map_apply (measurable_const_mul _) hB]
      refine measure_mono fun z hz => ?_
      change ε ≤ |(NNReal.sqrt (d⁻¹).toNNReal : ℝ) * z|
      rw [hscale, abs_mul, abs_of_nonneg (inv_nonneg.mpr (Real.sqrt_nonneg d)), inv_mul_eq_div,
        le_div_iff₀ (Real.sqrt_pos.mpr hd0)]
      exact hz
    _ = _ := ((onesSpec_average_law c₀ n hn).measure_preimage hB.nullMeasurableSet).symm

/-- P444 §4 item 5, the iff (A Thm 1.5, B Thm T1.B1): on a ratio schedule, every Lipschitz program with transposes
    and feedback, under every Lipschitz test and every coupling, converges a.s. to its class-row limit at `ρ` iff
    `Σ exp (-a w) < ∞` for every `a > 0`. Necessity is W1 (`g = A 1`, test `x`) under the product coupling. -/
theorem vardim_lipschitz_stretched_iff {ρ : C → ℝ} (hρ : ∀ c, 0 < ρ c) (n : ℕ → C → ℕ) {w : ℕ → ℝ}
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / w m) atTop (𝓝 (ρ c))) :
    (∀ a > (0 : ℝ), Summable fun m => Real.exp (-(a * w m))) ↔
      ∀ (S : Spec C) (T : ℕ) (L : ℝ), FeedbackPLProgram S T L 0 →
        ∀ (f : (Fin (T + T) → ℝ) → ℝ) (Lf : ℝ), Limits.PseudoLipschitz f Lf 0 → ∀ (c : C)
        {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ m, Ω → WIdx S (n m) → ℝ),
        (∀ m, Measurable (W m)) → (∀ m, μ.map (W m) = law S (n m)) →
        ∀ᵐ ω ∂μ, Tendsto (fun m => classAverage S T c (n m) f (W m ω)) atTop (𝓝 (S.classRowLimit T ρ c f)) := by
  constructor
  · intro hw S T L P f Lf hf c Ω _ μ W hW hlaw
    refine ProgramsAS.ae_tendsto_of_summable (μ := fun m => law S (n m))
      (X := fun m w => classAverage S T c (n m) f w) (fun ε hε => ?_) μ W hW hlaw
    obtain ⟨R, κ, hκ, hev⟩ := eventually_balanced_minDim hρ hn
    have hR : 1 ≤ R := by
      obtain ⟨_, hm⟩ := hev.exists
      exact hm.1.R_one_le
    obtain ⟨a, ha, K, hK, hrate⟩ := vardim_lipschitz_balanced_rate S (R := R) P hf hR c
    obtain ⟨N₀, hN₀⟩ := hrate (ε / 2) (half_pos hε)
    -- Summability of `exp (-w)` forces `w → ∞`, hence eventually `N₀ ≤ minDim (n m)`.
    have hzero : Tendsto (fun m => Real.exp (-(1 * w m))) atTop (𝓝 0) :=
      (hw 1 zero_lt_one).tendsto_atTop_zero
    have hlarge_ev : ∀ᶠ m in atTop, Real.exp (-(1 * w m)) < Real.exp (-((N₀ : ℝ) / κ)) :=
      hzero.eventually (gt_mem_nhds (Real.exp_pos _))
    let c₀ : ℝ := a * κ * min ((ε / 2) ^ 2) 1
    have hc₀ : 0 < c₀ := by
      have hmin : 0 < min ((ε / 2) ^ 2) 1 := lt_min (sq_pos_of_pos (half_pos hε)) zero_lt_one
      dsimp only [c₀]
      positivity
    have htail : ∀ᶠ m in atTop,
        law S (n m) {W | ε ≤ |classAverage S T c (n m) f W - S.classRowLimit T ρ c f|} ≤
          ENNReal.ofReal (K * Real.exp (-(c₀ * w m))) := by
      filter_upwards [hev, hlarge_ev,
        (classRowLimit_minimumRatios_tendsto S P hf c hρ n hn).eventually
          (Metric.ball_mem_nhds _ (half_pos hε))] with m ⟨hbal, _, hκw⟩ hbig hmove
      rw [Real.dist_eq] at hmove
      have hN : N₀ ≤ minDim (n m) := by
        have hlt : -(1 * w m) < -((N₀ : ℝ) / κ) := Real.exp_lt_exp.1 hbig
        have hdiv : (N₀ : ℝ) / κ < w m := by linarith
        have hmul : (N₀ : ℝ) < κ * w m := by
          rw [mul_comm]
          exact (div_lt_iff₀ hκ).1 hdiv
        exact Nat.cast_le.1 (hmul.le.trans hκw)
      have hsub : {W | ε ≤ |classAverage S T c (n m) f W - S.classRowLimit T ρ c f|} ⊆
          {W | ε / 2 ≤ |classAverage S T c (n m) f W - S.classRowLimit T (minimumRatios (n m)) c f|} := by
        intro W hW
        change ε ≤ |_ - _| at hW
        change ε / 2 ≤ |_ - _|
        linarith [abs_sub_le (classAverage S T c (n m) f W)
          (S.classRowLimit T (minimumRatios (n m)) c f) (S.classRowLimit T ρ c f)]
      refine (measure_mono hsub).trans ((hN₀ (n m) hbal hN).trans (ENNReal.ofReal_le_ofReal ?_))
      refine mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 (neg_le_neg ?_)) hK
      have hmin0 : 0 ≤ min ((ε / 2) ^ 2) 1 := le_min (sq_nonneg _) zero_le_one
      calc
        c₀ * w m = a * (κ * w m) * min ((ε / 2) ^ 2) 1 := by
          dsimp only [c₀]
          ring
        _ ≤ a * minDim (n m) * min ((ε / 2) ^ 2) 1 :=
          mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hκw ha.le) hmin0
    exact tsum_ne_top_of_eventually_le (fun _ => measure_ne_top _ _) htail
      ((hw c₀ hc₀).mul_left K).tsum_ofReal_ne_top
  · intro hconv a ha
    let c₀ : C := Classical.arbitrary C
    let S : Spec C := onesSpec c₀
    let f : (Fin (1 + 1) → ℝ) → ℝ := fun v => v (Fin.natAdd 1 0)
    let ℓ₀ : ℝ := S.realLimit (T := 1) (fun _ => 1) c₀ (fun u => u 0)
    obtain ⟨hP_pl, hfwd⟩ := onesSpec_pl c₀
    have hP : FeedbackPLProgram S 1 0 0 := hP_pl.dropMoments
    have hf : Limits.PseudoLipschitz f 1 0 := fun u u' => by
      simpa only [f, pow_zero, mul_one, one_mul, Real.norm_eq_abs, Pi.sub_apply] using
        norm_le_pi_norm (u - u') (Fin.natAdd 1 0)
    -- Apply the hypothesis to `onesSpec c₀` under the independent product coupling.
    let Ω : Type := ∀ m, WIdx S (n m) → ℝ
    let μ : Measure Ω := Measure.infinitePi fun m => law S (n m)
    have hprod := hconv S 1 0 hP f 1 hf c₀ μ (fun m ω => ω m)
      (fun m => measurable_pi_apply m) (fun m => Measure.infinitePi_map_eval (fun m => law S (n m)) m)
    have hmeas (m : ℕ) : Measurable (classAverage S 1 c₀ (n m) f) :=
      (continuous_classAverage c₀ (fun _ h => hP.continuous_input h) (fun _ h => hP.continuous_moment h)
        (n m) hf.continuous).measurable
    have hcomp_raw := (ProgramsAS.ae_tendsto_product_iff hmeas).1 hprod
    -- Identify the class average and limit with the moment-free forward observable of `onesSpec c₀`.
    have havg (N : C → ℕ) (W : WIdx S N → ℝ) :
        classAverage S 1 c₀ N f W = empiricalAverage S N (execute S N W 1) c₀ (fun u => u 0) :=
      PLProgram.classAverage_dropMoments S hP_pl (ψ := fun u : Fin 1 → ℝ => u 0) N c₀ W
    have hlim : S.classRowLimit 1 ρ c₀ f = ℓ₀ :=
      (PLProgram.classRowLimit_dropMoments S hP_pl (ψ := fun u : Fin 1 → ℝ => u 0) ρ c₀).trans
        (Forward.realLimit_eq_one S hfwd hρ c₀ (fun u => u 0))
    have hcomplete (ε : ℝ) (hε : 0 < ε) :
        (∑' m, law S (n m) {W | ε ≤
          |empiricalAverage S (n m) (execute S (n m) W 1) c₀ (fun u => u 0) - ℓ₀|}) ≠ ∞ := by
      simpa only [havg, hlim] using hcomp_raw ε hε
    -- Mills ratio gives `exp (-a' n c₀)` for `n c₀ ≥ N`, while bounded `n c₀` is ruled out by `hcomplete 1`.
    let a' : ℝ := a / (2 * ρ c₀)
    have ha' : 0 < a' := div_pos ha (mul_pos zero_lt_two (hρ c₀))
    obtain ⟨ε, hε, N, hlower⟩ := onesSpec_tail_lower c₀ ha'
    obtain ⟨δ, hδ, hbdd⟩ := onesSpec_bounded_lower c₀ (M := max 1 N) (le_max_left 1 N)
    have hzero1 : Tendsto (fun m => (law S (n m)
        {W | 1 ≤ |empiricalAverage S (n m) (execute S (n m) W 1) c₀ (fun u => u 0) - ℓ₀|}).toReal)
        atTop (𝓝 0) :=
      (ENNReal.summable_toReal (hcomplete 1 zero_lt_one)).tendsto_atTop_zero
    obtain ⟨_, _, -, hev⟩ := eventually_balanced_minDim hρ hn
    have hle_ev : ∀ᶠ m in atTop,
        Real.exp (-(a * w m)) ≤ (law S (n m)
          {W | ε ≤ |empiricalAverage S (n m) (execute S (n m) W 1) c₀ (fun u => u 0) - ℓ₀|}).toReal := by
      filter_upwards [hev, (hn c₀).eventually (gt_mem_nhds (show ρ c₀ < 2 * ρ c₀ by linarith [hρ c₀])),
        hzero1.eventually (gt_mem_nhds hδ)] with m ⟨hbal, hwm, _⟩ hratio hsmall
      have hpos : ∀ c, 0 < n m c := hbal.pos
      have hgtM : max 1 N < n m c₀ := by
        by_contra! hleM
        have h1 : δ ≤ (law S (n m)
            {W | 1 ≤ |empiricalAverage S (n m) (execute S (n m) W 1) c₀ (fun u => u 0) - ℓ₀|}).toReal :=
          (ENNReal.ofReal_le_iff_le_toReal (measure_ne_top _ _)).1 (hbdd (n m) (hpos c₀) hleM)
        linarith
      have hNm : N ≤ n m c₀ := (le_max_right 1 N).trans hgtM.le
      have hnc : (n m c₀ : ℝ) ≤ 2 * ρ c₀ * w m := ((div_lt_iff₀ hwm).1 hratio).le
      have hexp : Real.exp (-(a * w m)) ≤ Real.exp (-(a' * (n m c₀ : ℝ))) := by
        refine Real.exp_le_exp.2 (neg_le_neg ?_)
        calc
          a' * (n m c₀ : ℝ) ≤ a' * (2 * ρ c₀ * w m) := mul_le_mul_of_nonneg_left hnc ha'.le
          _ = a * w m := by
            dsimp only [a']
            rw [← mul_assoc, div_mul_cancel₀ a (mul_ne_zero zero_lt_two.ne' (hρ c₀).ne')]
      exact (ENNReal.ofReal_le_iff_le_toReal (measure_ne_top _ _)).1
        ((ENNReal.ofReal_le_ofReal hexp).trans (hlower (n m) (hpos c₀) hNm))
    obtain ⟨M₀, hM₀⟩ := eventually_atTop.1 hle_ev
    refine (summable_nat_add_iff M₀).1 (Summable.of_nonneg_of_le (fun _ => (Real.exp_pos _).le)
      (fun m => hM₀ (m + M₀) (Nat.le_add_left M₀ m)) ?_)
    exact (summable_nat_add_iff M₀).2 (ENNReal.summable_toReal (hcomplete ε hε))

end TensorEngine.VardimRate
