/- O(1/n) mean-square rates for the MLP at init (`Limits.pre`, `Limits.law` of `Limits/Defs.lean`): one layer
   given the previous layers (exact, through the product structure of the weight law), then the induction over
   depth for the mean square of each layer's input, and the two consequences for the pre-activations (their
   mean square, and averages of Lipschitz test functions). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Limits.MLP
import TensorEngine.Proofs.Rates.Gaussian

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Rates

open Limits

/-- **One layer, conditionally on the previous ones.** For an input a(ω) produced by any probability space and a
    fresh m × d Gaussian weight matrix (the product measure), the mean-square error of the average of ψ over the
    layer's outputs is at most the average over ω of its exact value given ω (`pi_avg_sq_dev`: the outputs are iid
    N(0, V(ω)), V = σ² ms(a)). No measurability of a is needed (Tonelli's inequality). -/
lemma layer_mse {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) {d n : ℕ} (hn : 0 < n)
    (a : Ω → Fin d → ℝ) (σ : ℝ) {ψ : ℝ → ℝ} (hψm : Measurable ψ)
    (hψ2 : ∀ v : NNReal, MemLp ψ 2 (gaussianReal 0 v)) (c : ℝ) :
    ∫⁻ z, ENNReal.ofReal (((∑ i, ψ (Ops.linear (σ / Real.sqrt d) z.2 (a z.1) i)) / n - c) ^ 2)
        ∂(μ.prod (weightLaw n d))
      ≤ ∫⁻ ω, ENNReal.ofReal (Var[ψ; gaussianReal 0 (σ ^ 2 * Ops.meanSquare d (a ω)).toNNReal] / n
          + (gaussAvg ψ (σ ^ 2 * Ops.meanSquare d (a ω)).toNNReal - c) ^ 2) ∂μ := by
  refine (lintegral_prod_le _).trans (lintegral_mono fun ω => le_of_eq ?_)
  have hlaw := map_linear_gaussian (m := n) (σ / Real.sqrt d) (a ω)
  rw [factor_sq_sum] at hlaw
  have hf : Measurable fun W : Fin n → Fin d → ℝ => Ops.linear (σ / Real.sqrt d) W (a ω) := by
    rw [measurable_pi_iff]
    intro i
    simp only [Ops.linear_apply]
    exact Measurable.mul_const (Finset.measurable_sum _ fun j _ =>
      ((measurable_pi_apply j).comp (measurable_pi_apply i)).mul_const _) _
  have hg : Measurable fun y : Fin n → ℝ => ENNReal.ofReal (((∑ i, ψ (y i)) / n - c) ^ 2) :=
    ENNReal.measurable_ofReal.comp ((((Finset.measurable_sum _ fun i _ =>
      hψm.comp (measurable_pi_apply i)).div_const _).sub_const _).pow_const 2)
  have h := lintegral_map (μ := weightLaw n d) hg hf
  rw [hlaw, pi_avg_sq_dev _ (hψ2 _) hn c] at h
  exact h.symm

/-- Integrating a pointwise affine bound: if F ≤ α + β X with α, β, X ≥ 0 and E X ≤ B, then E F ≤ α + β B. -/
lemma lintegral_affine_le {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (F X : Ω → ℝ) {α β B : ℝ} (hα : 0 ≤ α) (hβ : 0 ≤ β) (hB : 0 ≤ B) (hX : ∀ ω, 0 ≤ X ω)
    (hF : ∀ ω, F ω ≤ α + β * X ω) (hXB : ∫⁻ ω, ENNReal.ofReal (X ω) ∂μ ≤ ENNReal.ofReal B) :
    ∫⁻ ω, ENNReal.ofReal (F ω) ∂μ ≤ ENNReal.ofReal (α + β * B) := by
  calc ∫⁻ ω, ENNReal.ofReal (F ω) ∂μ
      ≤ ∫⁻ ω, (ENNReal.ofReal α + ENNReal.ofReal β * ENNReal.ofReal (X ω)) ∂μ := by
        refine lintegral_mono fun ω => ?_
        rw [← ENNReal.ofReal_mul hβ, ← ENNReal.ofReal_add hα (mul_nonneg hβ (hX ω))]
        exact ENNReal.ofReal_le_ofReal (hF ω)
    _ = ENNReal.ofReal α + ENNReal.ofReal β * ∫⁻ ω, ENNReal.ofReal (X ω) ∂μ := by
        rw [lintegral_add_left measurable_const, lintegral_const, measure_univ, mul_one,
          lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
    _ ≤ ENNReal.ofReal α + ENNReal.ofReal β * ENNReal.ofReal B := by gcongr
    _ = ENNReal.ofReal (α + β * B) := by
        rw [← ENNReal.ofReal_mul hβ, ← ENNReal.ofReal_add hα (mul_nonneg hβ hB)]

/-! ### Depth -/

lemma gainSq_nonneg (L a q : ℝ) : 0 ≤ gainSq L a q := sq_nonneg _

lemma postConst_nonneg (σ : ℝ) (φ : ℝ → ℝ) {L : ℝ} (hL : 0 ≤ L) (q0 : ℝ) (n : ℕ) :
    ∀ l, 0 ≤ postConst σ φ L q0 n l
  | 0 => le_rfl
  | l + 1 => by
      have ih := postConst_nonneg σ φ hL q0 n l
      have hK := gainSq_nonneg L |φ 0| (kernel σ φ q0 l)
      simp only [postConst]
      positivity

/-- The constants decrease in n: C_l(n) ≤ C_l(1) for n ≥ 1 (so C_l(1) is an n-independent constant). -/
lemma postConst_le_one (σ : ℝ) (φ : ℝ → ℝ) {L : ℝ} (hL : 0 ≤ L) (q0 : ℝ) {n : ℕ} (hn : 0 < n) :
    ∀ l, postConst σ φ L q0 n l ≤ postConst σ φ L q0 1 l
  | 0 => le_rfl
  | l + 1 => by
      have ih := postConst_le_one σ φ hL q0 hn l
      have h0 := postConst_nonneg σ φ hL q0 n l
      have hK := gainSq_nonneg L |φ 0| (kernel σ φ q0 l)
      have hn1 : (1 : ℝ) ≤ n := by exact_mod_cast hn
      have h48 : 48 * L ^ 4 / n ≤ 48 * L ^ 4 / ((1 : ℕ) : ℝ) := by
        rw [Nat.cast_one, div_one]
        exact div_le_self (by positivity) hn1
      simp only [postConst]
      gcongr

/-- The constants decrease in n: C_l(m) ≤ C_l(n) for 0 < n ≤ m (0 ≤ L). -/
lemma postConst_antitone (σ : ℝ) (φ : ℝ → ℝ) {L : ℝ} (hL : 0 ≤ L) (q0 : ℝ) {n m : ℕ} (hn : 0 < n)
    (hnm : n ≤ m) : ∀ l, postConst σ φ L q0 m l ≤ postConst σ φ L q0 n l
  | 0 => le_rfl
  | l + 1 => by
      have ih := postConst_antitone σ φ hL q0 hn hnm l
      have h0 := postConst_nonneg σ φ hL q0 m l
      have hK := gainSq_nonneg L |φ 0| (kernel σ φ q0 l)
      have hnpos : (0 : ℝ) < n := by exact_mod_cast hn
      have hnm' : (n : ℝ) ≤ m := by exact_mod_cast hnm
      have h48 : 48 * L ^ 4 / m ≤ 48 * L ^ 4 / n := div_le_div_of_nonneg_left (by positivity) hnpos hnm'
      simp only [postConst]
      gcongr

/-- E φ(√v Z)² > 0 for every v when φ is continuous (here: Lipschitz) and φ 0 ≠ 0. -/
lemma gaussAvg_sq_pos {φ : ℝ → ℝ} {L : ℝ} (hφ : ∀ y y', |φ y - φ y'| ≤ L * |y - y'|) (h0 : φ 0 ≠ 0)
    (v : NNReal) : 0 < gaussAvg (fun z => φ z ^ 2) v := by
  have hc := lip_continuous hφ
  have hi : Integrable (fun z => φ z ^ 2) (gaussianReal 0 v) := (memLp_lip hφ v).integrable_sq
  rw [gaussAvg, integral_pos_iff_support_of_nonneg (fun z => sq_nonneg _) hi]
  have hU : IsOpen (Function.support fun z => φ z ^ 2) := (hc.pow 2).isOpen_support
  have h0U : (0 : ℝ) ∈ Function.support fun z => φ z ^ 2 := by
    simp only [Function.mem_support]
    exact pow_ne_zero 2 h0
  by_cases hv : v = 0
  · subst hv
    rw [gaussianReal_zero_var, Measure.dirac_apply' _ hU.measurableSet, Set.indicator_of_mem h0U]
    simp
  · have hvol : 0 < volume (Function.support fun z => φ z ^ 2) := hU.measure_pos volume ⟨0, h0U⟩
    exact pos_iff_ne_zero.mpr fun h => hvol.ne' (gaussianReal_absolutelyContinuous' 0 hv h)

/-- The degenerate case q_l = 0 with φ 0 ≠ 0: either the limit P_l of the input's mean square is > 0 (l ≥ 1),
    or the input is the fixed x (l = 0) and its mean square IS P_0. -/
lemma post_degenerate (d0 : ℕ) (x : Fin d0 → ℝ) (σ : ℝ) {n : ℕ} {φ : ℝ → ℝ} {L : ℝ}
    (hφ : ∀ y y', |φ y - φ y'| ≤ L * |y - y'|) (h0 : φ 0 ≠ 0) :
    ∀ (l : ℕ) (ω : Space d0 n l), 0 < postKernel σ φ (Ops.meanSquare d0 x) l
      ∨ Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x l ω) = postKernel σ φ (Ops.meanSquare d0 x) l
  | 0, _ => Or.inr rfl
  | _ + 1, _ => Or.inl (gaussAvg_sq_pos hφ h0 _)

/-- **The mean square of each layer's input concentrates at rate 1/n.** For the MLP of `Limits/Defs.lean`
    (iid N(0, 1) weights, executed factor σ/√fan_in, fixed input x, width n ≥ 1) and φ L-Lipschitz (no condition
    on q: the degenerate case q_l = 0 with φ 0 ≠ 0 is handled by `post_degenerate`):
    E (ms(a^l) − P_l)² ≤ C_l / n, a^l the input of layer l + 1, P_l = `postKernel` (q_l = σ² P_l). -/
theorem post_mse (d0 : ℕ) (x : Fin d0 → ℝ) (σ : ℝ) {φ : ℝ → ℝ} {L : ℝ}
    (hφ : ∀ y y', |φ y - φ y'| ≤ L * |y - y'|)
    {n : ℕ} (hn : 0 < n) :
    ∀ l, ∫⁻ ω, ENNReal.ofReal ((Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x l ω)
        - postKernel σ φ (Ops.meanSquare d0 x) l) ^ 2) ∂(law d0 n l)
      ≤ ENNReal.ofReal (postConst σ φ L (Ops.meanSquare d0 x) n l / n)
  | 0 => by
      have h0 : ∀ ω : Space d0 n 0, (Ops.meanSquare (fanIn d0 n 0) (post d0 n σ φ x 0 ω)
          - postKernel σ φ (Ops.meanSquare d0 x) 0) ^ 2 = 0 := fun ω => by
        simp only [post, postKernel, fanIn, sub_self]
        ring
      simp only [h0, ENNReal.ofReal_zero, lintegral_zero]
      exact zero_le
  | l + 1 => by
      have ih := post_mse d0 x σ hφ hn l
      have hL := lip_nonneg hφ
      have hc := lip_continuous hφ
      set q0 := Ops.meanSquare d0 x with hq0
      have hq00 : 0 ≤ q0 := Ops.meanSquare_nonneg d0 x
      set P := postKernel σ φ q0 l with hP
      set q := kernel σ φ q0 l with hqdef
      have hqP : q = σ ^ 2 * P := kernel_eq_postKernel σ φ q0 l
      have hq0' : 0 ≤ q := kernel_nonneg σ φ hq00 l
      set C := postConst σ φ L q0 n l with hC
      have hC0 : 0 ≤ C := postConst_nonneg σ φ hL q0 n l
      set K := gainSq L |φ 0| q with hK
      have hK0 : 0 ≤ K := gainSq_nonneg _ _ _
      set a := |φ 0| with ha
      have hn1 : (1 : ℝ) ≤ n := by exact_mod_cast hn
      have hnpos : (0 : ℝ) < n := by positivity
      -- the layer: ms(a^(l+1)) is the average of φ² over layer l + 1's outputs
      have hstep := layer_mse (law d0 n l) hn (post d0 n σ φ x l) σ (ψ := fun y => φ y ^ 2)
        (hc.measurable.pow_const 2) (fun v => memLp_two_of_growth (hc.measurable.pow_const 2)
          (growth_sq (lip_growth' hφ)) v) (postKernel σ φ q0 (l + 1))
      have hlhs : ∫⁻ ω, ENNReal.ofReal ((Ops.meanSquare (fanIn d0 n (l + 1)) (post d0 n σ φ x (l + 1) ω)
            - postKernel σ φ q0 (l + 1)) ^ 2) ∂(law d0 n (l + 1))
          = ∫⁻ z, ENNReal.ofReal (((∑ i, (fun y => φ y ^ 2) (Ops.linear (σ / Real.sqrt (fanIn d0 n l)) z.2
              (post d0 n σ φ x l z.1) i)) / n - postKernel σ φ q0 (l + 1)) ^ 2)
            ∂((law d0 n l).prod (weightLaw n (fanIn d0 n l))) := by
        have hfun : ∀ z : Space d0 n (l + 1), Ops.meanSquare (fanIn d0 n (l + 1)) (post d0 n σ φ x (l + 1) z)
            = (∑ i, (fun y => φ y ^ 2) (Ops.linear (σ / Real.sqrt (fanIn d0 n l)) z.2
              (post d0 n σ φ x l z.1) i)) / n := by
          intro z
          rw [Ops.meanSquare_eq]
          rfl
        simp_rw [hfun]
        rfl
      rw [hlhs]
      refine hstep.trans ?_
      -- the pointwise bound, affine in X = (ms(a^l) − P)²
      have hbound : ∀ ω, Var[fun y => φ y ^ 2; gaussianReal 0
            (σ ^ 2 * Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x l ω)).toNNReal] / n
          + (gaussAvg (fun y => φ y ^ 2) (σ ^ 2 * Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x l ω)).toNNReal
              - postKernel σ φ q0 (l + 1)) ^ 2
          ≤ (8 * a ^ 4 + 48 * L ^ 4 * q ^ 2) / n + (48 * L ^ 4 * σ ^ 4 / n + K * σ ^ 4)
              * (Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x l ω) - P) ^ 2 := by
        intro ω
        set r := Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x l ω)
        have hr : 0 ≤ r := Ops.meanSquare_nonneg _ _
        set V : NNReal := (σ ^ 2 * r).toNNReal
        have hV : (V : ℝ) = σ ^ 2 * r := Real.coe_toNNReal _ (mul_nonneg (sq_nonneg _) hr)
        have hQ : ((q.toNNReal : NNReal) : ℝ) = q := Real.coe_toNNReal _ hq0'
        have hVq : (V : ℝ) - q = σ ^ 2 * (r - P) := by rw [hV, hqP]; ring
        -- the conditional variance
        have hvar : Var[fun y => φ y ^ 2; gaussianReal 0 V] ≤ 8 * (a ^ 4 + 3 * L ^ 4 * (V : ℝ) ^ 2) := by
          refine (variance_le_expectation_sq (hc.measurable.pow_const 2).aestronglyMeasurable).trans ?_
          refine le_of_eq_of_le ?_ (fourth_le hφ V)
          congr 1
          funext y
          simp only [Pi.pow_apply]
          ring
        have hV2 : (V : ℝ) ^ 2 ≤ 2 * q ^ 2 + 2 * (σ ^ 4 * (r - P) ^ 2) := by
          have : (V : ℝ) ^ 2 ≤ 2 * q ^ 2 + 2 * ((V : ℝ) - q) ^ 2 := by nlinarith [sq_nonneg ((V : ℝ) - 2 * q)]
          rw [hVq] at this
          nlinarith
        -- the conditional mean
        have hmean : (gaussAvg (fun y => φ y ^ 2) V - postKernel σ φ q0 (l + 1)) ^ 2
            ≤ K * (σ ^ 4 * (r - P) ^ 2) := by
          have hP1 : postKernel σ φ q0 (l + 1) = gaussAvg (fun y => φ y ^ 2) q.toNNReal := rfl
          rw [hP1]
          by_cases hcase : φ 0 = 0 ∨ 0 < q
          · have h := gauss_sq_lip hφ V q.toNNReal (by rw [hQ]; exact hcase)
            rw [hQ, hVq] at h
            refine h.trans_eq ?_
            ring
          · -- φ 0 ≠ 0 and q = 0: then V = q (degenerate, `post_degenerate`), so the left side is 0
            rw [not_or, not_lt] at hcase
            have hq00 : q = 0 := le_antisymm hcase.2 hq0'
            have hVeq : (V : ℝ) = q := by
              rcases post_degenerate d0 x σ hφ hcase.1 l ω with hpos | heq
              · have hσ : σ ^ 2 = 0 := by
                  rw [hqP] at hq00
                  rcases mul_eq_zero.mp hq00 with h | h
                  · exact h
                  · exact absurd h hpos.ne'
                rw [hV, hσ, hq00, zero_mul]
              · rw [hV, hqP]
                exact congrArg (σ ^ 2 * ·) heq
            have hVQ : V = q.toNNReal := NNReal.coe_injective (hVeq.trans hQ.symm)
            rw [hVQ, sub_self, zero_pow two_ne_zero]
            positivity
        have hv1 : Var[fun y => φ y ^ 2; gaussianReal 0 V] / n
            ≤ 8 * (a ^ 4 + 3 * L ^ 4 * (2 * q ^ 2 + 2 * (σ ^ 4 * (r - P) ^ 2))) / n := by
          refine div_le_div_of_nonneg_right (hvar.trans ?_) hnpos.le
          gcongr
        have heq : 8 * (a ^ 4 + 3 * L ^ 4 * (2 * q ^ 2 + 2 * (σ ^ 4 * (r - P) ^ 2))) / n
            + K * (σ ^ 4 * (r - P) ^ 2)
            = (8 * a ^ 4 + 48 * L ^ 4 * q ^ 2) / n + (48 * L ^ 4 * σ ^ 4 / n + K * σ ^ 4) * (r - P) ^ 2 := by
          field_simp
          ring
        linarith
      refine (lintegral_affine_le (law d0 n l) _ _ (by positivity) (by positivity)
        (div_nonneg hC0 hnpos.le) (fun ω => sq_nonneg _) hbound ih).trans ?_
      refine ENNReal.ofReal_le_ofReal ?_
      -- 1/n² ≤ 1/n
      have hpc : postConst σ φ L q0 n (l + 1)
          = 8 * a ^ 4 + 48 * L ^ 4 * q ^ 2 + (48 * L ^ 4 / n + K) * σ ^ 4 * C := rfl
      rw [hpc]
      field_simp
      ring_nf
      exact le_rfl

/-- **Mean square of the pre-activations, rate 1/n.** E (ms(h^(l+1)) − q_l)² ≤ (4 q_l² + 5 σ⁴ C_l) / n. -/
theorem pre_ms_mse (d0 : ℕ) (x : Fin d0 → ℝ) (σ : ℝ) {φ : ℝ → ℝ} {L : ℝ}
    (hφ : ∀ y y', |φ y - φ y'| ≤ L * |y - y'|)
    {n : ℕ} (hn : 0 < n) (l : ℕ) :
    ∫⁻ z, ENNReal.ofReal ((Ops.meanSquare n (pre d0 n σ φ x l z) - kernel σ φ (Ops.meanSquare d0 x) l) ^ 2)
        ∂(law d0 n (l + 1))
      ≤ ENNReal.ofReal (msConst σ φ L (Ops.meanSquare d0 x) n l / n) := by
  have ih := post_mse d0 x σ hφ hn l
  have hL := lip_nonneg hφ
  set q0 := Ops.meanSquare d0 x with hq0
  have hq00 : 0 ≤ q0 := Ops.meanSquare_nonneg d0 x
  set P := postKernel σ φ q0 l with hP
  set q := kernel σ φ q0 l with hqdef
  have hqP : q = σ ^ 2 * P := kernel_eq_postKernel σ φ q0 l
  have hq0' : 0 ≤ q := kernel_nonneg σ φ hq00 l
  set C := postConst σ φ L q0 n l with hC
  have hC0 : 0 ≤ C := postConst_nonneg σ φ hL q0 n l
  have hn1 : (1 : ℝ) ≤ n := by exact_mod_cast hn
  have hnpos : (0 : ℝ) < n := by positivity
  have hstep := layer_mse (law d0 n l) hn (post d0 n σ φ x l) σ (ψ := fun y => y ^ 2) (by fun_prop)
    (fun v => memLp_two_of_growth (f := fun y : ℝ => y ^ 2) (by fun_prop) (C := 1) (p := 2)
      (fun y => by rw [abs_pow, one_mul]; linarith [sq_nonneg |y|]) v) q
  have hlhs : ∫⁻ z, ENNReal.ofReal ((Ops.meanSquare n (pre d0 n σ φ x l z) - q) ^ 2) ∂(law d0 n (l + 1))
      = ∫⁻ z, ENNReal.ofReal (((∑ i, (fun y : ℝ => y ^ 2) (Ops.linear (σ / Real.sqrt (fanIn d0 n l)) z.2
          (post d0 n σ φ x l z.1) i)) / n - q) ^ 2) ∂((law d0 n l).prod (weightLaw n (fanIn d0 n l))) := by
    have hfun : ∀ z : Space d0 n (l + 1), Ops.meanSquare n (pre d0 n σ φ x l z)
        = (∑ i, (fun y : ℝ => y ^ 2) (Ops.linear (σ / Real.sqrt (fanIn d0 n l)) z.2
          (post d0 n σ φ x l z.1) i)) / n := by
      intro z
      rw [Ops.meanSquare_eq]
      rfl
    simp_rw [hfun]
    rfl
  rw [hlhs]
  refine hstep.trans ?_
  have hbound : ∀ ω, Var[fun y : ℝ => y ^ 2; gaussianReal 0
        (σ ^ 2 * Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x l ω)).toNNReal] / n
      + (gaussAvg (fun y : ℝ => y ^ 2) (σ ^ 2 * Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x l ω)).toNNReal
          - q) ^ 2
      ≤ 4 * q ^ 2 / n + (4 * σ ^ 4 / n + σ ^ 4)
          * (Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x l ω) - P) ^ 2 := by
    intro ω
    set r := Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x l ω)
    have hr : 0 ≤ r := Ops.meanSquare_nonneg _ _
    set V : NNReal := (σ ^ 2 * r).toNNReal
    have hV : (V : ℝ) = σ ^ 2 * r := Real.coe_toNNReal _ (mul_nonneg (sq_nonneg _) hr)
    have hVq : (V : ℝ) - q = σ ^ 2 * (r - P) := by rw [hV, hqP]; ring
    rw [variance_sq_gaussianReal, gaussAvg_sq]
    have hV2 : (V : ℝ) ^ 2 ≤ 2 * q ^ 2 + 2 * (σ ^ 4 * (r - P) ^ 2) := by
      have : (V : ℝ) ^ 2 ≤ 2 * q ^ 2 + 2 * ((V : ℝ) - q) ^ 2 := by nlinarith [sq_nonneg ((V : ℝ) - 2 * q)]
      rw [hVq] at this
      nlinarith
    have h1 : 2 * (V : ℝ) ^ 2 / n ≤ 2 * (2 * q ^ 2 + 2 * (σ ^ 4 * (r - P) ^ 2)) / n :=
      div_le_div_of_nonneg_right (by linarith) hnpos.le
    have h2 : ((V : ℝ) - q) ^ 2 = σ ^ 4 * (r - P) ^ 2 := by rw [hVq]; ring
    have heq : 2 * (2 * q ^ 2 + 2 * (σ ^ 4 * (r - P) ^ 2)) / n + σ ^ 4 * (r - P) ^ 2
        = 4 * q ^ 2 / n + (4 * σ ^ 4 / n + σ ^ 4) * (r - P) ^ 2 := by
      field_simp
      ring
    linarith
  refine (lintegral_affine_le (law d0 n l) _ _ (by positivity) (by positivity)
    (div_nonneg hC0 hnpos.le) (fun ω => sq_nonneg _) hbound ih).trans ?_
  refine ENNReal.ofReal_le_ofReal ?_
  have hms : msConst σ φ L q0 n l = 4 * q ^ 2 + (4 / n + 1) * σ ^ 4 * C := rfl
  rw [hms]
  field_simp
  ring_nf
  exact le_rfl

/-- **Lipschitz test functions of the pre-activations, rate 1/n** (q_l > 0):
    E ((1/n) Σ ψ(h^(l+1)_i) − E ψ(√q_l Z))² ≤ Lψ² (3 q_l/2 + 3 σ⁴ C_l / (2 q_l)) / n. -/
theorem pre_test_mse_pos (d0 : ℕ) (x : Fin d0 → ℝ) (σ : ℝ) {φ : ℝ → ℝ} {L : ℝ}
    (hφ : ∀ y y', |φ y - φ y'| ≤ L * |y - y'|)
    {n : ℕ} (hn : 0 < n) (l : ℕ)
    (hql : 0 < kernel σ φ (Ops.meanSquare d0 x) l) {ψ : ℝ → ℝ} {Lψ : ℝ}
    (hψ : ∀ y y', |ψ y - ψ y'| ≤ Lψ * |y - y'|) :
    ∫⁻ z, ENNReal.ofReal (((∑ i, ψ (pre d0 n σ φ x l z i)) / n
        - gaussAvg ψ (kernel σ φ (Ops.meanSquare d0 x) l).toNNReal) ^ 2) ∂(law d0 n (l + 1))
      ≤ ENNReal.ofReal (testConst σ φ L Lψ (Ops.meanSquare d0 x) n l / n) := by
  have ih := post_mse d0 x σ hφ hn l
  have hL := lip_nonneg hφ
  have hLψ := lip_nonneg hψ
  set q0 := Ops.meanSquare d0 x with hq0
  have hq00 : 0 ≤ q0 := Ops.meanSquare_nonneg d0 x
  set P := postKernel σ φ q0 l with hP
  set q := kernel σ φ q0 l with hqdef
  have hqP : q = σ ^ 2 * P := kernel_eq_postKernel σ φ q0 l
  set C := postConst σ φ L q0 n l with hC
  have hC0 : 0 ≤ C := postConst_nonneg σ φ hL q0 n l
  have hn1 : (1 : ℝ) ≤ n := by exact_mod_cast hn
  have hnpos : (0 : ℝ) < n := by positivity
  have hQ : ((q.toNNReal : NNReal) : ℝ) = q := Real.coe_toNNReal _ hql.le
  have hstep := layer_mse (law d0 n l) hn (post d0 n σ φ x l) σ (lip_continuous hψ).measurable
    (memLp_lip hψ) (gaussAvg ψ q.toNNReal)
  have hlhs : ∫⁻ z, ENNReal.ofReal (((∑ i, ψ (pre d0 n σ φ x l z i)) / n - gaussAvg ψ q.toNNReal) ^ 2)
        ∂(law d0 n (l + 1))
      = ∫⁻ z, ENNReal.ofReal (((∑ i, ψ (Ops.linear (σ / Real.sqrt (fanIn d0 n l)) z.2
          (post d0 n σ φ x l z.1) i)) / n - gaussAvg ψ q.toNNReal) ^ 2)
          ∂((law d0 n l).prod (weightLaw n (fanIn d0 n l))) := rfl
  rw [hlhs]
  refine hstep.trans ?_
  have hbound : ∀ ω, Var[ψ; gaussianReal 0
        (σ ^ 2 * Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x l ω)).toNNReal] / n
      + (gaussAvg ψ (σ ^ 2 * Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x l ω)).toNNReal
          - gaussAvg ψ q.toNNReal) ^ 2
      ≤ Lψ ^ 2 * (3 * q / 2) / n + (Lψ ^ 2 * σ ^ 4 / (2 * q) / n + Lψ ^ 2 * σ ^ 4 / q)
          * (Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x l ω) - P) ^ 2 := by
    intro ω
    set r := Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x l ω)
    have hr : 0 ≤ r := Ops.meanSquare_nonneg _ _
    set V : NNReal := (σ ^ 2 * r).toNNReal
    have hV : (V : ℝ) = σ ^ 2 * r := Real.coe_toNNReal _ (mul_nonneg (sq_nonneg _) hr)
    have hVq : (V : ℝ) - q = σ ^ 2 * (r - P) := by rw [hV, hqP]; ring
    have h2 : ((V : ℝ) - q) ^ 2 = σ ^ 4 * (r - P) ^ 2 := by rw [hVq]; ring
    have hvar := var_lip_le hψ V
    have hmean := gauss_lip_sq hψ V q.toNNReal (by rw [hQ]; exact hql)
    rw [hQ, h2] at hmean
    -- V ≤ 3q/2 + (V − q)²/(2q)
    have hVle : (V : ℝ) ≤ 3 * q / 2 + σ ^ 4 * (r - P) ^ 2 / (2 * q) := by
      have : (V : ℝ) ≤ 3 * q / 2 + ((V : ℝ) - q) ^ 2 / (2 * q) := by
        rw [← sub_nonneg]
        have : 3 * q / 2 + ((V : ℝ) - q) ^ 2 / (2 * q) - V = ((V : ℝ) - 2 * q) ^ 2 / (2 * q) := by
          field_simp
          ring
        rw [this]
        positivity
      rwa [h2] at this
    have h1 : Var[ψ; gaussianReal 0 V] / n ≤ Lψ ^ 2 * (3 * q / 2 + σ ^ 4 * (r - P) ^ 2 / (2 * q)) / n := by
      refine div_le_div_of_nonneg_right (hvar.trans ?_) hnpos.le
      exact mul_le_mul_of_nonneg_left hVle (sq_nonneg _)
    have heq : Lψ ^ 2 * (3 * q / 2 + σ ^ 4 * (r - P) ^ 2 / (2 * q)) / n + Lψ ^ 2 * (σ ^ 4 * (r - P) ^ 2) / q
        = Lψ ^ 2 * (3 * q / 2) / n + (Lψ ^ 2 * σ ^ 4 / (2 * q) / n + Lψ ^ 2 * σ ^ 4 / q) * (r - P) ^ 2 := by
      field_simp
      ring
    linarith
  refine (lintegral_affine_le (law d0 n l) _ _ (by positivity) (by positivity)
    (div_nonneg hC0 hnpos.le) (fun ω => sq_nonneg _) hbound ih).trans ?_
  refine ENNReal.ofReal_le_ofReal ?_
  have hq0ne : q ≠ 0 := hql.ne'
  have htc : testConst σ φ L Lψ q0 n l
      = Lψ ^ 2 * (3 * q / 2 + (1 / (2 * n) + 1) * σ ^ 4 * C / q) := rfl
  rw [htc]
  field_simp
  ring_nf
  exact le_rfl

/-! ### The degenerate case q_l = 0: the pre-activations vanish identically -/

/-- If E φ(√v Z)² = 0 with v ≠ 0, then φ ≡ 0 (φ continuous; N(0, v) charges every open set). -/
lemma eq_zero_of_gaussAvg_sq {φ : ℝ → ℝ} {L : ℝ} (hφ : ∀ y y', |φ y - φ y'| ≤ L * |y - y'|) {v : NNReal}
    (hv : v ≠ 0) (hG : gaussAvg (fun z => φ z ^ 2) v = 0) (y : ℝ) : φ y = 0 := by
  have hc := lip_continuous hφ
  have hi : Integrable (fun z => φ z ^ 2) (gaussianReal 0 v) := (memLp_lip hφ v).integrable_sq
  have hiff := integral_pos_iff_support_of_nonneg (fun z => sq_nonneg (φ z)) hi
  rw [← gaussAvg, hG, lt_self_iff_false, false_iff, not_lt, nonpos_iff_eq_zero] at hiff
  have hvol := gaussianReal_absolutelyContinuous' 0 hv hiff
  by_contra hy
  exact (hc.pow 2).isOpen_support.measure_ne_zero volume ⟨y, pow_ne_zero 2 hy⟩ hvol

lemma linear_zero_input {m d : ℕ} (k : ℝ) (W : Fin m → Fin d → ℝ) : Ops.linear k W (fun _ => 0) = 0 := by
  funext i
  simp [Ops.linear_apply]

lemma linear_zero_factor {m d : ℕ} (W : Fin m → Fin d → ℝ) (a : Fin d → ℝ) : Ops.linear 0 W a = 0 := by
  funext i
  simp [Ops.linear_apply]

/-- **q_l = 0 forces h^(l+1) = 0 everywhere** (for every width and every weight draw): either σ = 0, or the input
    is 0, or φ vanishes on the support of the previous layer's limit. -/
lemma pre_eq_zero (d0 : ℕ) (x : Fin d0 → ℝ) (σ : ℝ) {n : ℕ} {φ : ℝ → ℝ} {L : ℝ}
    (hφ : ∀ y y', |φ y - φ y'| ≤ L * |y - y'|) :
    ∀ l, kernel σ φ (Ops.meanSquare d0 x) l = 0 → ∀ z, pre d0 n σ φ x l z = 0
  | 0, h0, z => by
      have h : σ ^ 2 * Ops.meanSquare d0 x = 0 := h0
      show Ops.linear (σ / Real.sqrt d0) z.2 x = 0
      rcases mul_eq_zero.mp h with hσ | hx
      · rw [pow_eq_zero_iff two_ne_zero |>.mp hσ, zero_div]
        exact linear_zero_factor _ _
      · have hs : ∑ j, x j ^ 2 = 0 := by
          rw [Ops.meanSquare_eq] at hx
          rcases div_eq_zero_iff.mp hx with h | h
          · exact h
          · have : d0 = 0 := by exact_mod_cast h
            subst this
            simp
        have hx0 : x = fun _ => 0 := by
          funext j
          exact pow_eq_zero_iff two_ne_zero |>.mp
            ((Finset.sum_eq_zero_iff_of_nonneg (fun j _ => sq_nonneg (x j))).mp hs j (Finset.mem_univ _))
        rw [hx0]
        exact linear_zero_input _ _
  | l + 1, h0, z => by
      have h : σ ^ 2 * gaussAvg (fun y => φ y ^ 2) (kernel σ φ (Ops.meanSquare d0 x) l).toNNReal = 0 := h0
      show Ops.linear (σ / Real.sqrt (fanIn d0 n (l + 1))) z.2 (post d0 n σ φ x (l + 1) z.1) = 0
      rcases mul_eq_zero.mp h with hσ | hG
      · rw [pow_eq_zero_iff two_ne_zero |>.mp hσ, zero_div]
        exact linear_zero_factor _ _
      · have hφ0 : φ 0 = 0 := by
          by_contra h0
          exact (gaussAvg_sq_pos hφ h0 _).ne' hG
        have hpost : post d0 n σ φ x (l + 1) z.1 = fun _ => 0 := by
          funext i
          show φ (pre d0 n σ φ x l z.1 i) = 0
          by_cases hQ : (kernel σ φ (Ops.meanSquare d0 x) l).toNNReal = 0
          · have hk : kernel σ φ (Ops.meanSquare d0 x) l = 0 :=
              le_antisymm (Real.toNNReal_eq_zero.mp hQ)
                (kernel_nonneg σ φ (Ops.meanSquare_nonneg d0 x) l)
            rw [pre_eq_zero d0 x σ hφ l hk z.1]
            exact hφ0
          · exact eq_zero_of_gaussAvg_sq hφ hQ hG _
        rw [hpost]
        exact linear_zero_input _ _

/-- **Lipschitz test functions of the pre-activations, rate 1/n, every q_l ≥ 0.** As `pre_test_mse_pos`; when
    q_l = 0 the pre-activations are identically 0 (`pre_eq_zero`) and the error is exactly 0. -/
theorem pre_test_mse (d0 : ℕ) (x : Fin d0 → ℝ) (σ : ℝ) {φ : ℝ → ℝ} {L : ℝ}
    (hφ : ∀ y y', |φ y - φ y'| ≤ L * |y - y'|) {n : ℕ} (hn : 0 < n) (l : ℕ) {ψ : ℝ → ℝ} {Lψ : ℝ}
    (hψ : ∀ y y', |ψ y - ψ y'| ≤ Lψ * |y - y'|) :
    ∫⁻ z, ENNReal.ofReal (((∑ i, ψ (pre d0 n σ φ x l z i)) / n
        - gaussAvg ψ (kernel σ φ (Ops.meanSquare d0 x) l).toNNReal) ^ 2) ∂(law d0 n (l + 1))
      ≤ ENNReal.ofReal (testConst σ φ L Lψ (Ops.meanSquare d0 x) n l / n) := by
  rcases (kernel_nonneg σ φ (Ops.meanSquare_nonneg d0 x) l).lt_or_eq with hpos | hzero
  · exact pre_test_mse_pos d0 x σ hφ hn l hpos hψ
  · have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
    have h0 : ∀ z, (((∑ i, ψ (pre d0 n σ φ x l z i)) / n
        - gaussAvg ψ (kernel σ φ (Ops.meanSquare d0 x) l).toNNReal) ^ 2) = 0 := by
      intro z
      rw [pre_eq_zero d0 x σ hφ l hzero.symm z, ← hzero, Real.toNNReal_zero, gaussAvg, gaussianReal_zero_var,
        integral_dirac]
      simp only [Pi.zero_apply, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      field_simp
      ring
    simp only [h0, ENNReal.ofReal_zero, lintegral_zero]
    exact zero_le

end TensorEngine.Rates
