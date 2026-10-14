/- O(1/n) rates for the cross-input kernel of the MLP at init (`Limits.pre`, `Limits.law`): two fixed inputs x, x'
   through the SAME weights. The induction over depth tracks the squared distance of the empirical Gram data of
   the layer inputs (ms a, ⟨a, a'⟩, ms a') to its limit; each step is `entry_bound` (φ bounded and Lipschitz, the
   limit covariance non-degenerate). Consequences for the pre-activations: the cross term ⟨h, h'⟩_n
   (`pair_cross_mse`) and Lipschitz test functions of the pair (`pair_test_mse`), with their L¹ forms. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Rates.L1
import TensorEngine.Proofs.Rates.PairLayer

open MeasureTheory ProbabilityTheory Filter Topology Matrix

noncomputable section

namespace TensorEngine.Rates

open Limits

/-- The limit of the Gram data (ms a^l, ⟨a^l, a'^l⟩, ms a'^l) of the inputs of layer l + 1 (Σ_l = σ² P_l). -/
def postKernel2 (σ : ℝ) (φ : ℝ → ℝ) {d0 : ℕ} (x x' : Fin d0 → ℝ) : ℕ → Cov2
  | 0 => ⟨Ops.meanSquare d0 x, meanProd d0 x x', Ops.meanSquare d0 x'⟩
  | l + 1 => ⟨gauss2 (fun y => φ y.1 ^ 2) (kernel2 σ φ x x' l), gauss2 (fun y => φ y.1 * φ y.2) (kernel2 σ φ x x' l),
      gauss2 (fun y => φ y.2 ^ 2) (kernel2 σ φ x x' l)⟩

lemma kernel2_eq (σ : ℝ) (φ : ℝ → ℝ) {d0 : ℕ} (x x' : Fin d0 → ℝ) (l : ℕ) :
    kernel2 σ φ x x' l = ⟨σ ^ 2 * (postKernel2 σ φ x x' l).a, σ ^ 2 * (postKernel2 σ φ x x' l).c,
      σ ^ 2 * (postKernel2 σ φ x x' l).b⟩ := by
  cases l <;> rfl

/-- The empirical Gram data of the inputs of layer l + 1. -/
def empGram (d0 n : ℕ) (σ : ℝ) (φ : ℝ → ℝ) (x x' : Fin d0 → ℝ) (l : ℕ) (ω : Space d0 n l) : Cov2 :=
  ⟨Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x l ω),
    meanProd (fanIn d0 n l) (post d0 n σ φ x l ω) (post d0 n σ φ x' l ω),
    Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x' l ω)⟩

lemma covDist_nonneg (V S : Cov2) : 0 ≤ covDist V S := by unfold covDist; positivity

lemma fanIn_ge_two {d0 n : ℕ} (hd0 : 2 ≤ d0) (hn : 2 ≤ n) (l : ℕ) : 2 ≤ fanIn d0 n l := by
  cases l
  · exact hd0
  · exact hn

/-- The Gram data of the scaled layer inputs is σ² times the empirical Gram data. -/
lemma gram_emp (d0 n : ℕ) (σ : ℝ) (φ : ℝ → ℝ) (x x' : Fin d0 → ℝ) (l : ℕ) (ω : Space d0 n l) :
    gram ((σ / Real.sqrt (fanIn d0 n l)) • post d0 n σ φ x l ω) ((σ / Real.sqrt (fanIn d0 n l)) • post d0 n σ φ x' l ω)
      = ⟨σ ^ 2 * (empGram d0 n σ φ x x' l ω).a, σ ^ 2 * (empGram d0 n σ φ x x' l ω).c,
          σ ^ 2 * (empGram d0 n σ φ x x' l ω).b⟩ :=
  gram_scaled σ _ _

lemma covDist_scaled (σ : ℝ) (R P : Cov2) :
    covDist ⟨σ ^ 2 * R.a, σ ^ 2 * R.c, σ ^ 2 * R.b⟩ ⟨σ ^ 2 * P.a, σ ^ 2 * P.c, σ ^ 2 * P.b⟩
      = σ ^ 4 * covDist R P := by
  unfold covDist
  ring

/-- The entry test functions are bounded by B² and 2BL-Lipschitz (φ bounded by B, L-Lipschitz). -/
lemma entry_lip {φ : ℝ → ℝ} {L B : ℝ} (hφ : ∀ y y', |φ y - φ y'| ≤ L * |y - y'|) (hB : ∀ y, |φ y| ≤ B) :
    PairLip (fun y => φ y.1 ^ 2) (2 * B * L) ∧ PairLip (fun y => φ y.1 * φ y.2) (2 * B * L) ∧
      PairLip (fun y => φ y.2 ^ 2) (2 * B * L) := by
  have hL := lip_nonneg hφ
  have hB0 : 0 ≤ B := (abs_nonneg _).trans (hB 0)
  have sq_lip : ∀ s t : ℝ, |φ s ^ 2 - φ t ^ 2| ≤ 2 * B * L * |s - t| := by
    intro s t
    rw [show φ s ^ 2 - φ t ^ 2 = (φ s - φ t) * (φ s + φ t) by ring, abs_mul]
    have h1 := hφ s t
    have h2 : |φ s + φ t| ≤ 2 * B := by
      have := abs_add_le (φ s) (φ t)
      linarith [hB s, hB t]
    calc |φ s - φ t| * |φ s + φ t| ≤ (L * |s - t|) * (2 * B) :=
          mul_le_mul h1 h2 (abs_nonneg _) (by positivity)
      _ = 2 * B * L * |s - t| := by ring
  refine ⟨fun y y' => ?_, fun y y' => ?_, fun y y' => ?_⟩
  · refine (sq_lip _ _).trans ?_
    have := abs_nonneg (y.2 - y'.2)
    have : 0 ≤ 2 * B * L := by positivity
    nlinarith
  · rw [show φ y.1 * φ y.2 - φ y'.1 * φ y'.2 = (φ y.1 - φ y'.1) * φ y.2 + φ y'.1 * (φ y.2 - φ y'.2) by ring]
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul, abs_mul]
    have h1 := mul_le_mul (hφ y.1 y'.1) (hB y.2) (abs_nonneg _) (by positivity)
    have h2 := mul_le_mul (hB y'.1) (hφ y.2 y'.2) (abs_nonneg _) hB0
    have h3 : 0 ≤ B * L * (|y.1 - y'.1| + |y.2 - y'.2|) := by positivity
    nlinarith
  · refine (sq_lip _ _).trans ?_
    have := abs_nonneg (y.1 - y'.1)
    have : 0 ≤ 2 * B * L := by positivity
    nlinarith

lemma entry_bdd {φ : ℝ → ℝ} {B : ℝ} (hB : ∀ y, |φ y| ≤ B) :
    (∀ y : ℝ × ℝ, |φ y.1 ^ 2| ≤ B ^ 2) ∧ (∀ y : ℝ × ℝ, |φ y.1 * φ y.2| ≤ B ^ 2) ∧
      (∀ y : ℝ × ℝ, |φ y.2 ^ 2| ≤ B ^ 2) := by
  have hB0 : 0 ≤ B := (abs_nonneg _).trans (hB 0)
  refine ⟨fun y => ?_, fun y => ?_, fun y => ?_⟩
  · rw [abs_pow]; exact pow_le_pow_left₀ (abs_nonneg _) (hB _) 2
  · rw [abs_mul, sq]; exact mul_le_mul (hB _) (hB _) (abs_nonneg _) hB0
  · rw [abs_pow]; exact pow_le_pow_left₀ (abs_nonneg _) (hB _) 2

/-- The next layer's empirical Gram data as row averages. -/
lemma empGram_succ (d0 n : ℕ) (σ : ℝ) (φ : ℝ → ℝ) (x x' : Fin d0 → ℝ) (l : ℕ) (ω : Space d0 n l)
    (W : Fin n → Fin (fanIn d0 n l) → ℝ) :
    empGram d0 n σ φ x x' (l + 1) (ω, W)
      = ⟨(∑ i, (fun y : ℝ × ℝ => φ y.1 ^ 2) (W i ⬝ᵥ ((σ / Real.sqrt (fanIn d0 n l)) • post d0 n σ φ x l ω),
            W i ⬝ᵥ ((σ / Real.sqrt (fanIn d0 n l)) • post d0 n σ φ x' l ω))) / n,
         (∑ i, (fun y : ℝ × ℝ => φ y.1 * φ y.2) (W i ⬝ᵥ ((σ / Real.sqrt (fanIn d0 n l)) • post d0 n σ φ x l ω),
            W i ⬝ᵥ ((σ / Real.sqrt (fanIn d0 n l)) • post d0 n σ φ x' l ω))) / n,
         (∑ i, (fun y : ℝ × ℝ => φ y.2 ^ 2) (W i ⬝ᵥ ((σ / Real.sqrt (fanIn d0 n l)) • post d0 n σ φ x l ω),
            W i ⬝ᵥ ((σ / Real.sqrt (fanIn d0 n l)) • post d0 n σ φ x' l ω))) / n⟩ := by
  simp only [empGram, Ops.meanSquare_eq, meanProd]
  have e : ∀ (a : Space d0 n l → Fin (fanIn d0 n l) → ℝ) (i : Fin n),
      Ops.linear (σ / Real.sqrt (fanIn d0 n l)) W (a ω) i
        = W i ⬝ᵥ ((σ / Real.sqrt (fanIn d0 n l)) • a ω) := fun a i => linear_row _ _ _ _
  show Cov2.mk ((∑ j, (φ (Ops.linear _ W (post d0 n σ φ x l ω) j)) ^ 2) / n)
      ((∑ j, φ (Ops.linear _ W (post d0 n σ φ x l ω) j) * φ (Ops.linear _ W (post d0 n σ φ x' l ω) j)) / n)
      ((∑ j, (φ (Ops.linear _ W (post d0 n σ φ x' l ω) j)) ^ 2) / n) = _
  simp only [e]

lemma kernel2_a_nonneg (σ : ℝ) (φ : ℝ → ℝ) {d0 : ℕ} (x x' : Fin d0 → ℝ) : ∀ l, 0 ≤ (kernel2 σ φ x x' l).a
  | 0 => mul_nonneg (sq_nonneg _) (Ops.meanSquare_nonneg _ _)
  | _ + 1 => mul_nonneg (sq_nonneg _) (integral_nonneg fun _ => sq_nonneg _)

lemma cholGain_nonneg (S : Cov2) (ha : 0 ≤ S.a) : 0 ≤ cholGain S := by
  unfold cholGain
  have : 0 ≤ 1 / S.a := by positivity
  positivity

lemma pairConst_nonneg (σ : ℝ) (φ : ℝ → ℝ) (B L : ℝ) {d0 : ℕ} (x x' : Fin d0 → ℝ) :
    ∀ l, 0 ≤ pairConst σ φ B L x x' l
  | 0 => le_rfl
  | l + 1 => by
      have ih := pairConst_nonneg σ φ B L x x' l
      have hK := cholGain_nonneg _ (kernel2_a_nonneg σ φ x x' l)
      simp only [pairConst]
      positivity

/-- The per-draw bound of one step: E_W covDist(next empirical Gram, its limit) ≤ 3B⁴/n + 36 B² L² K σ⁴ X. -/
lemma step_inner (d0 : ℕ) (x x' : Fin d0 → ℝ) (σ : ℝ) {φ : ℝ → ℝ} {L B : ℝ}
    (hφ : ∀ y y', |φ y - φ y'| ≤ L * |y - y'|) (hB : ∀ y, |φ y| ≤ B) (hd0 : 2 ≤ d0) {n : ℕ} (hn : 2 ≤ n)
    (l : ℕ) (hSa : 0 < (kernel2 σ φ x x' l).a)
    (hSd : 0 < (kernel2 σ φ x x' l).b - (kernel2 σ φ x x' l).c ^ 2 / (kernel2 σ φ x x' l).a) (ω : Space d0 n l) :
    ∫⁻ W, ENNReal.ofReal (covDist (empGram d0 n σ φ x x' (l + 1) (ω, W)) (postKernel2 σ φ x x' (l + 1)))
        ∂(weightLaw n (fanIn d0 n l))
      ≤ ENNReal.ofReal (3 * B ^ 4 / n + 36 * B ^ 2 * L ^ 2 * cholGain (kernel2 σ φ x x' l) * σ ^ 4
          * covDist (empGram d0 n σ φ x x' l ω) (postKernel2 σ φ x x' l)) := by
  have hd := fanIn_ge_two hd0 hn l
  have hn0 : 0 < n := by omega
  set k := σ / Real.sqrt (fanIn d0 n l)
  set u := k • post d0 n σ φ x l ω
  set u' := k • post d0 n σ φ x' l ω
  set S := kernel2 σ φ x x' l
  obtain ⟨l11, l12, l22⟩ := entry_lip hφ hB
  obtain ⟨b11, b12, b22⟩ := entry_bdd hB
  have hK0 := cholGain_nonneg S hSa.le
  have hcd0 := covDist_nonneg (gram u u') S
  have hB0 : 0 ≤ B := (abs_nonneg _).trans (hB 0)
  have hG : covDist (gram u u') S = σ ^ 4 * covDist (empGram d0 n σ φ x x' l ω) (postKernel2 σ φ x x' l) := by
    rw [gram_emp, show S = _ from kernel2_eq σ φ x x' l, covDist_scaled]
  set F11 : (Fin n → Fin (fanIn d0 n l) → ℝ) → ENNReal := fun W =>
    ENNReal.ofReal (((∑ i, (fun y : ℝ × ℝ => φ y.1 ^ 2) (W i ⬝ᵥ u, W i ⬝ᵥ u')) / n
      - gauss2 (fun y => φ y.1 ^ 2) S) ^ 2)
  set F12 : (Fin n → Fin (fanIn d0 n l) → ℝ) → ENNReal := fun W =>
    ENNReal.ofReal (((∑ i, (fun y : ℝ × ℝ => φ y.1 * φ y.2) (W i ⬝ᵥ u, W i ⬝ᵥ u')) / n
      - gauss2 (fun y => φ y.1 * φ y.2) S) ^ 2)
  set F22 : (Fin n → Fin (fanIn d0 n l) → ℝ) → ENNReal := fun W =>
    ENNReal.ofReal (((∑ i, (fun y : ℝ × ℝ => φ y.2 ^ 2) (W i ⬝ᵥ u, W i ⬝ᵥ u')) / n
      - gauss2 (fun y => φ y.2 ^ 2) S) ^ 2)
  have hpt : ∀ W, ENNReal.ofReal (covDist (empGram d0 n σ φ x x' (l + 1) (ω, W)) (postKernel2 σ φ x x' (l + 1)))
      = F11 W + F12 W + F22 W := by
    intro W
    rw [empGram_succ]
    simp only [covDist, F11, F12, F22, postKernel2]
    rw [ENNReal.ofReal_add (by positivity) (by positivity), ENNReal.ofReal_add (by positivity) (by positivity)]
  have m11 : Measurable F11 := measurable_pairAvg (m := n) _ l11.continuous u u' _
  have m12 : Measurable F12 := measurable_pairAvg (m := n) _ l12.continuous u u' _
  have e11 : ∫⁻ W, F11 W ∂(weightLaw n (fanIn d0 n l)) ≤ _ := entry_bound hd hn0 u u' l11 b11 S hSa hSd
  have e12 : ∫⁻ W, F12 W ∂(weightLaw n (fanIn d0 n l)) ≤ _ := entry_bound hd hn0 u u' l12 b12 S hSa hSd
  have e22 : ∫⁻ W, F22 W ∂(weightLaw n (fanIn d0 n l)) ≤ _ := entry_bound hd hn0 u u' l22 b22 S hSa hSd
  rw [show (fun W => ENNReal.ofReal (covDist (empGram d0 n σ φ x x' (l + 1) (ω, W))
      (postKernel2 σ φ x x' (l + 1)))) = fun W => F11 W + F12 W + F22 W from funext hpt]
  rw [lintegral_add_left (f := fun W => F11 W + F12 W) (by exact m11.add m12), lintegral_add_left m11]
  refine (add_le_add (add_le_add e11 e12) e22).trans ?_
  rw [← ENNReal.ofReal_add (by have := covDist_nonneg (gram u u') S; positivity)
      (by have := covDist_nonneg (gram u u') S; positivity),
    ← ENNReal.ofReal_add (by have := covDist_nonneg (gram u u') S; positivity)
      (by have := covDist_nonneg (gram u u') S; positivity)]
  refine ENNReal.ofReal_le_ofReal (le_of_eq ?_)
  rw [hG]
  ring

/-- **Induction over depth for the pair.** E covDist(empirical Gram of layer l's inputs, its limit) ≤ C_l / n. -/
theorem post_pair_mse (d0 : ℕ) (x x' : Fin d0 → ℝ) (σ : ℝ) {φ : ℝ → ℝ} {L B : ℝ}
    (hφ : ∀ y y', |φ y - φ y'| ≤ L * |y - y'|) (hB : ∀ y, |φ y| ≤ B) (hd0 : 2 ≤ d0) {n : ℕ} (hn : 2 ≤ n) :
    ∀ l, (∀ k < l, 0 < (kernel2 σ φ x x' k).a
        ∧ 0 < (kernel2 σ φ x x' k).b - (kernel2 σ φ x x' k).c ^ 2 / (kernel2 σ φ x x' k).a) →
      ∫⁻ ω, ENNReal.ofReal (covDist (empGram d0 n σ φ x x' l ω) (postKernel2 σ φ x x' l)) ∂(law d0 n l)
        ≤ ENNReal.ofReal (pairConst σ φ B L x x' l / n)
  | 0, _ => by
      have h0 : ∀ ω : Space d0 n 0, covDist (empGram d0 n σ φ x x' 0 ω) (postKernel2 σ φ x x' 0) = 0 := by
        intro ω
        simp only [covDist, empGram, postKernel2, post, fanIn, sub_self]
        ring
      simp only [h0, ENNReal.ofReal_zero, lintegral_zero]
      exact zero_le
  | l + 1, hS => by
      have ih := post_pair_mse d0 x x' σ hφ hB hd0 hn l fun k hk => hS k (Nat.lt_succ_of_lt hk)
      obtain ⟨hSa, hSd⟩ := hS l (Nat.lt_succ_self l)
      have hL := lip_nonneg hφ
      have hn0 : 0 < n := by omega
      have hnpos : (0 : ℝ) < n := by exact_mod_cast hn0
      have hK0 := cholGain_nonneg _ hSa.le
      have hC0 := pairConst_nonneg σ φ B L x x' l
      refine (lintegral_prod_le _).trans ?_
      refine (lintegral_mono fun ω => step_inner d0 x x' σ hφ hB hd0 hn l hSa hSd ω).trans ?_
      refine (lintegral_affine_le (law d0 n l) _ _ (by positivity) (by positivity) (div_nonneg hC0 hnpos.le)
        (fun ω => covDist_nonneg _ _) (fun ω => le_refl _) ih).trans (le_of_eq ?_)
      congr 1
      simp only [pairConst]
      field_simp

/-- **Cross term of the pre-activations, rate 1/n:** E(⟨h^(l+1)(x), h^(l+1)(x')⟩_n − Σ_l.c)² ≤ crossConst / n. -/
theorem pair_cross_mse (d0 : ℕ) (x x' : Fin d0 → ℝ) (σ : ℝ) {φ : ℝ → ℝ} {L B : ℝ}
    (hφ : ∀ y y', |φ y - φ y'| ≤ L * |y - y'|) (hB : ∀ y, |φ y| ≤ B) (hd0 : 2 ≤ d0) {n : ℕ} (hn : 2 ≤ n)
    (l : ℕ) (hS : ∀ k < l, 0 < (kernel2 σ φ x x' k).a
        ∧ 0 < (kernel2 σ φ x x' k).b - (kernel2 σ φ x x' k).c ^ 2 / (kernel2 σ φ x x' k).a) :
    ∫⁻ z, ENNReal.ofReal ((meanProd n (pre d0 n σ φ x l z) (pre d0 n σ φ x' l z) - (kernel2 σ φ x x' l).c) ^ 2)
        ∂(law d0 n (l + 1))
      ≤ ENNReal.ofReal (crossConst σ φ B L x x' n l / n) := by
  have ih := post_pair_mse d0 x x' σ hφ hB hd0 hn l hS
  have hn0 : 0 < n := by omega
  have hnpos : (0 : ℝ) < n := by exact_mod_cast hn0
  have hC0 := pairConst_nonneg σ φ B L x x' l
  set S := kernel2 σ φ x x' l
  set P := postKernel2 σ φ x x' l
  have hSP : S = ⟨σ ^ 2 * P.a, σ ^ 2 * P.c, σ ^ 2 * P.b⟩ := kernel2_eq σ φ x x' l
  refine (lintegral_prod_le _).trans ?_
  have hbound : ∀ ω, ∫⁻ W, ENNReal.ofReal ((meanProd n (pre d0 n σ φ x l (ω, W)) (pre d0 n σ φ x' l (ω, W))
        - S.c) ^ 2) ∂(weightLaw n (fanIn d0 n l))
      ≤ ENNReal.ofReal (8 * (S.a ^ 2 + S.b ^ 2) / n + (8 * σ ^ 4 / n + 2 * σ ^ 4)
          * covDist (empGram d0 n σ φ x x' l ω) P) := by
    intro ω
    refine (cross_bound hn0 σ (post d0 n σ φ x l ω) (post d0 n σ φ x' l ω) S.c).trans ?_
    refine ENNReal.ofReal_le_ofReal ?_
    set R := empGram d0 n σ φ x x' l ω
    have hRa : Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x l ω) = R.a := rfl
    have hRb : Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x' l ω) = R.b := rfl
    have hRc : meanProd (fanIn d0 n l) (post d0 n σ φ x l ω) (post d0 n σ φ x' l ω) = R.c := rfl
    rw [hRa, hRb, hRc]
    have hSa : S.a = σ ^ 2 * P.a := by rw [hSP]
    have hSb : S.b = σ ^ 2 * P.b := by rw [hSP]
    have hSc : S.c = σ ^ 2 * P.c := by rw [hSP]
    have hX : covDist R P = (R.a - P.a) ^ 2 + (R.c - P.c) ^ 2 + (R.b - P.b) ^ 2 := rfl
    have hXa : σ ^ 4 * (R.a - P.a) ^ 2 + σ ^ 4 * (R.b - P.b) ^ 2 ≤ σ ^ 4 * covDist R P := by
      rw [hX]; nlinarith [sq_nonneg (R.c - P.c), pow_two_nonneg σ, pow_nonneg (sq_nonneg σ) 2]
    have hXc : σ ^ 4 * (R.c - P.c) ^ 2 ≤ σ ^ 4 * covDist R P := by
      rw [hX]; nlinarith [sq_nonneg (R.a - P.a), sq_nonneg (R.b - P.b), pow_nonneg (sq_nonneg σ) 2]
    have h1 : (σ ^ 2 * R.a + σ ^ 2 * R.b) ^ 2 ≤ 4 * (S.a ^ 2 + S.b ^ 2) + 4 * σ ^ 4 * covDist R P := by
      have ea : σ ^ 2 * R.a = S.a + σ ^ 2 * (R.a - P.a) := by rw [hSa]; ring
      have eb : σ ^ 2 * R.b = S.b + σ ^ 2 * (R.b - P.b) := by rw [hSb]; ring
      rw [ea, eb]
      have q1 : (σ ^ 2 * (R.a - P.a)) ^ 2 = σ ^ 4 * (R.a - P.a) ^ 2 := by ring
      have q2 : (σ ^ 2 * (R.b - P.b)) ^ 2 = σ ^ 4 * (R.b - P.b) ^ 2 := by ring
      nlinarith [sq_nonneg (S.a + σ ^ 2 * (R.a - P.a) - (S.b + σ ^ 2 * (R.b - P.b))),
        sq_nonneg (S.a - σ ^ 2 * (R.a - P.a)), sq_nonneg (S.b - σ ^ 2 * (R.b - P.b))]
    have h2 : (σ ^ 2 * R.c - S.c) ^ 2 = σ ^ 4 * (R.c - P.c) ^ 2 := by rw [hSc]; ring
    rw [h2]
    have h3 : 2 * (σ ^ 2 * R.a + σ ^ 2 * R.b) ^ 2 / n ≤ 2 * (4 * (S.a ^ 2 + S.b ^ 2) + 4 * σ ^ 4 * covDist R P) / n :=
      div_le_div_of_nonneg_right (by linarith) hnpos.le
    have e : 2 * (4 * (S.a ^ 2 + S.b ^ 2) + 4 * σ ^ 4 * covDist R P) / n + 2 * (σ ^ 4 * covDist R P)
        = 8 * (S.a ^ 2 + S.b ^ 2) / n + (8 * σ ^ 4 / n + 2 * σ ^ 4) * covDist R P := by
      field_simp
      ring
    linarith
  refine (lintegral_mono hbound).trans ?_
  refine (lintegral_affine_le (law d0 n l) _ _ (by positivity) (by positivity) (div_nonneg hC0 hnpos.le)
    (fun ω => covDist_nonneg _ _) (fun ω => le_refl _) ih).trans (le_of_eq ?_)
  congr 1
  simp only [crossConst]
  field_simp
  ring

/-- **Lipschitz test functions of the pair, rate 1/n** (Σ_l non-degenerate at every depth ≤ l):
    E((1/n) Σ_i ψ(h_i, h'_i) − E ψ(U, U'))² ≤ pairTestConst / n, (U, U') ~ N(0, Σ_l). -/
theorem pair_test_mse (d0 : ℕ) (x x' : Fin d0 → ℝ) (σ : ℝ) {φ : ℝ → ℝ} {L B : ℝ}
    (hφ : ∀ y y', |φ y - φ y'| ≤ L * |y - y'|) (hB : ∀ y, |φ y| ≤ B) (hd0 : 2 ≤ d0) {n : ℕ} (hn : 2 ≤ n)
    (l : ℕ) (hS : ∀ k ≤ l, 0 < (kernel2 σ φ x x' k).a
        ∧ 0 < (kernel2 σ φ x x' k).b - (kernel2 σ φ x x' k).c ^ 2 / (kernel2 σ φ x x' k).a)
    {ψ : ℝ × ℝ → ℝ} {Lψ : ℝ} (hψ : PairLip ψ Lψ) :
    ∫⁻ z, ENNReal.ofReal (((∑ i, ψ (pre d0 n σ φ x l z i, pre d0 n σ φ x' l z i)) / n
        - gauss2 ψ (kernel2 σ φ x x' l)) ^ 2) ∂(law d0 n (l + 1))
      ≤ ENNReal.ofReal (pairTestConst σ φ B L Lψ x x' n l / n) := by
  have ih := post_pair_mse d0 x x' σ hφ hB hd0 hn l fun k hk => hS k hk.le
  obtain ⟨hSa, hSd⟩ := hS l le_rfl
  have hn0 : 0 < n := by omega
  have hnpos : (0 : ℝ) < n := by exact_mod_cast hn0
  have hC0 := pairConst_nonneg σ φ B L x x' l
  have hLψ := hψ.nonneg
  set S := kernel2 σ φ x x' l
  set P := postKernel2 σ φ x x' l
  set K := cholGain S
  have hK0 : 0 ≤ K := cholGain_nonneg _ hSa.le
  have hcS : 0 ≤ S.c ^ 2 / S.a := by positivity
  have hSb : 0 < S.b := by linarith
  have hd := fanIn_ge_two hd0 hn l
  refine (lintegral_prod_le _).trans ?_
  have hbound : ∀ ω, ∫⁻ W, ENNReal.ofReal (((∑ i, ψ (pre d0 n σ φ x l (ω, W) i, pre d0 n σ φ x' l (ω, W) i)) / n
        - gauss2 ψ S) ^ 2) ∂(weightLaw n (fanIn d0 n l))
      ≤ ENNReal.ofReal (6 * Lψ ^ 2 * (S.a + S.b) / n
          + (2 * Lψ ^ 2 * σ ^ 4 * (1 / S.a + 1 / S.b) / n + 3 * Lψ ^ 2 * K * σ ^ 4)
            * covDist (empGram d0 n σ φ x x' l ω) P) := by
    intro ω
    set k := σ / Real.sqrt (fanIn d0 n l)
    have hrow : ∀ W : Fin n → Fin (fanIn d0 n l) → ℝ, ∀ i,
        (pre d0 n σ φ x l (ω, W) i, pre d0 n σ φ x' l (ω, W) i)
          = (W i ⬝ᵥ (k • post d0 n σ φ x l ω), W i ⬝ᵥ (k • post d0 n σ φ x' l ω)) := by
      intro W i
      exact Prod.ext (linear_row _ _ _ _) (linear_row _ _ _ _)
    simp_rw [hrow]
    refine (test_bound hd hn0 _ _ hψ S hSa hSd).trans ?_
    refine ENNReal.ofReal_le_ofReal ?_
    set R := empGram d0 n σ φ x x' l ω
    set G := gram (k • post d0 n σ φ x l ω) (k • post d0 n σ φ x' l ω)
    have hGR : G = ⟨σ ^ 2 * R.a, σ ^ 2 * R.c, σ ^ 2 * R.b⟩ := gram_emp d0 n σ φ x x' l ω
    have hSP : S = ⟨σ ^ 2 * P.a, σ ^ 2 * P.c, σ ^ 2 * P.b⟩ := kernel2_eq σ φ x x' l
    have hcd : covDist G S = σ ^ 4 * covDist R P := by rw [hGR, hSP, covDist_scaled]
    have hX : covDist R P = (R.a - P.a) ^ 2 + (R.c - P.c) ^ 2 + (R.b - P.b) ^ 2 := rfl
    have hσ4 : 0 ≤ σ ^ 4 := by positivity
    have hda : (G.a - S.a) ^ 2 ≤ σ ^ 4 * covDist R P := by
      rw [hGR, hSP, hX]
      show (σ ^ 2 * R.a - σ ^ 2 * P.a) ^ 2 ≤ _
      nlinarith [mul_nonneg hσ4 (sq_nonneg (R.c - P.c)), mul_nonneg hσ4 (sq_nonneg (R.b - P.b))]
    have hdb : (G.b - S.b) ^ 2 ≤ σ ^ 4 * covDist R P := by
      rw [hGR, hSP, hX]
      show (σ ^ 2 * R.b - σ ^ 2 * P.b) ^ 2 ≤ _
      nlinarith [mul_nonneg hσ4 (sq_nonneg (R.c - P.c)), mul_nonneg hσ4 (sq_nonneg (R.a - P.a))]
    -- AM-GM: G.a ≤ 3 S.a/2 + (G.a − S.a)²/(2 S.a)
    have amgm : ∀ g s : ℝ, 0 < s → g ≤ 3 * s / 2 + (g - s) ^ 2 / (2 * s) := by
      intro g s hs
      rw [← sub_nonneg]
      have : 3 * s / 2 + (g - s) ^ 2 / (2 * s) - g = (g - 2 * s) ^ 2 / (2 * s) := by field_simp; ring
      rw [this]
      positivity
    have ha := amgm G.a S.a hSa
    have hb := amgm G.b S.b hSb
    have hGsum : G.a + G.b ≤ 3 * (S.a + S.b) / 2 + σ ^ 4 * covDist R P * (1 / S.a + 1 / S.b) / 2 := by
      have h1 : (G.a - S.a) ^ 2 / (2 * S.a) ≤ σ ^ 4 * covDist R P / (2 * S.a) :=
        div_le_div_of_nonneg_right hda (by positivity)
      have h2 : (G.b - S.b) ^ 2 / (2 * S.b) ≤ σ ^ 4 * covDist R P / (2 * S.b) :=
        div_le_div_of_nonneg_right hdb (by positivity)
      have e : σ ^ 4 * covDist R P / (2 * S.a) + σ ^ 4 * covDist R P / (2 * S.b)
          = σ ^ 4 * covDist R P * (1 / S.a + 1 / S.b) / 2 := by field_simp
      linarith
    have h4 : 4 * Lψ ^ 2 * (G.a + G.b) / n
        ≤ 4 * Lψ ^ 2 * (3 * (S.a + S.b) / 2 + σ ^ 4 * covDist R P * (1 / S.a + 1 / S.b) / 2) / n :=
      div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hGsum (by positivity)) hnpos.le
    rw [hcd]
    have e : 4 * Lψ ^ 2 * (3 * (S.a + S.b) / 2 + σ ^ 4 * covDist R P * (1 / S.a + 1 / S.b) / 2) / n
        + 3 * Lψ ^ 2 * K * (σ ^ 4 * covDist R P)
        = 6 * Lψ ^ 2 * (S.a + S.b) / n
          + (2 * Lψ ^ 2 * σ ^ 4 * (1 / S.a + 1 / S.b) / n + 3 * Lψ ^ 2 * K * σ ^ 4) * covDist R P := by
      field_simp
      ring
    linarith
  refine (lintegral_mono hbound).trans ?_
  refine (lintegral_affine_le (law d0 n l) _ _ (by positivity) (by positivity) (div_nonneg hC0 hnpos.le)
    (fun ω => covDist_nonneg _ _) (fun ω => le_refl _) ih).trans (le_of_eq ?_)
  congr 1
  rw [show pairTestConst σ φ B L Lψ x x' n l = Lψ ^ 2 * (6 * (S.a + S.b)
    + (2 / (n * S.a) + 2 / (n * S.b) + 3 * K) * σ ^ 4 * pairConst σ φ B L x x' l) from rfl]
  have ha0 : S.a ≠ 0 := hSa.ne'
  have hb0 : S.b ≠ 0 := hSb.ne'
  field_simp


/-- A non-degenerate Σ_0 forces d0 ≥ 2 (in dimension ≤ 1 two inputs are collinear). -/
lemma two_le_of_nondeg (σ : ℝ) (φ : ℝ → ℝ) {d0 : ℕ} (x x' : Fin d0 → ℝ) (ha : 0 < (kernel2 σ φ x x' 0).a)
    (hd : 0 < (kernel2 σ φ x x' 0).b - (kernel2 σ φ x x' 0).c ^ 2 / (kernel2 σ φ x x' 0).a) : 2 ≤ d0 := by
  by_contra h
  rw [not_le] at h
  interval_cases d0
  · simp [kernel2, Ops.meanSquare_eq] at ha
  · simp only [kernel2, Ops.meanSquare_eq, meanProd, Fin.sum_univ_one, Nat.cast_one, div_one] at ha hd
    have hne : σ ^ 2 * x 0 ^ 2 ≠ 0 := ha.ne'
    have hx : x 0 ≠ 0 := fun h0 => hne (by rw [h0]; ring)
    have hσ : σ ≠ 0 := fun h0 => hne (by rw [h0]; ring)
    have : σ ^ 2 * x' 0 ^ 2 - (σ ^ 2 * (x 0 * x' 0)) ^ 2 / (σ ^ 2 * x 0 ^ 2) = 0 := by
      field_simp
      ring
    linarith

/-! ### The L¹ forms and the moments of `gauss2` -/

theorem pair_cross_l1 (d0 : ℕ) (x x' : Fin d0 → ℝ) (σ : ℝ) {φ : ℝ → ℝ} {L B : ℝ}
    (hφ : ∀ y y', |φ y - φ y'| ≤ L * |y - y'|) (hB : ∀ y, |φ y| ≤ B) (hd0 : 2 ≤ d0) {n : ℕ} (hn : 2 ≤ n)
    (l : ℕ) (hS : ∀ k < l, 0 < (kernel2 σ φ x x' k).a
        ∧ 0 < (kernel2 σ φ x x' k).b - (kernel2 σ φ x x' k).c ^ 2 / (kernel2 σ φ x x' k).a) :
    ∫⁻ z, ENNReal.ofReal |meanProd n (pre d0 n σ φ x l z) (pre d0 n σ φ x' l z) - (kernel2 σ φ x x' l).c|
        ∂(law d0 n (l + 1))
      ≤ ENNReal.ofReal (Real.sqrt (crossConst σ φ B L x x' n l / n)) := by
  have hC0 := pairConst_nonneg σ φ B L x x' l
  have hB' : 0 ≤ crossConst σ φ B L x x' n l / n := by unfold crossConst; positivity
  exact lintegral_abs_le_sqrt _ _ hB' (pair_cross_mse d0 x x' σ hφ hB hd0 hn l hS)

theorem pair_test_l1 (d0 : ℕ) (x x' : Fin d0 → ℝ) (σ : ℝ) {φ : ℝ → ℝ} {L B : ℝ}
    (hφ : ∀ y y', |φ y - φ y'| ≤ L * |y - y'|) (hB : ∀ y, |φ y| ≤ B) (hd0 : 2 ≤ d0) {n : ℕ} (hn : 2 ≤ n)
    (l : ℕ) (hS : ∀ k ≤ l, 0 < (kernel2 σ φ x x' k).a
        ∧ 0 < (kernel2 σ φ x x' k).b - (kernel2 σ φ x x' k).c ^ 2 / (kernel2 σ φ x x' k).a)
    {ψ : ℝ × ℝ → ℝ} {Lψ : ℝ} (hψ : PairLip ψ Lψ) :
    ∫⁻ z, ENNReal.ofReal |(∑ i, ψ (pre d0 n σ φ x l z i, pre d0 n σ φ x' l z i)) / n
        - gauss2 ψ (kernel2 σ φ x x' l)| ∂(law d0 n (l + 1))
      ≤ ENNReal.ofReal (Real.sqrt (pairTestConst σ φ B L Lψ x x' n l / n)) := by
  have hC0 := pairConst_nonneg σ φ B L x x' l
  obtain ⟨hSa, hSd⟩ := hS l le_rfl
  have hcS : 0 ≤ (kernel2 σ φ x x' l).c ^ 2 / (kernel2 σ φ x x' l).a := by positivity
  have hSb : 0 < (kernel2 σ φ x x' l).b := by linarith
  have hK := cholGain_nonneg _ hSa.le
  have hB' : 0 ≤ pairTestConst σ φ B L Lψ x x' n l / n := by unfold pairTestConst; positivity
  exact lintegral_abs_le_sqrt _ _ hB' (pair_test_mse d0 x x' σ hφ hB hd0 hn l hS hψ)

/-- `gauss2` is the centred Gaussian pair with covariance S (a > 0, b ≥ c²/a): E U² = a, E U U' = c,
    E U'² = b. -/
theorem gauss2_moments (S : Cov2) (ha : 0 < S.a) (hd : 0 ≤ S.b - S.c ^ 2 / S.a) :
    gauss2 (fun y => y.1 ^ 2) S = S.a ∧ gauss2 (fun y => y.1 * y.2) S = S.c ∧
      gauss2 (fun y => y.2 ^ 2) S = S.b := by
  have h01 : ∫ z, z 0 * z 1 ∂std2 = 0 := by
    have h := integral_fintype_prod_eq_pow (ι := Fin 2) (fun t : ℝ => t) (μ := gaussianReal 0 1)
    simp only [Fin.prod_univ_two] at h
    rw [show ∫ z, z 0 * z 1 ∂std2 = _ from h, integral_id_gaussianReal]
    norm_num
  have hi01 : Integrable (fun z : Fin 2 → ℝ => z 0 * z 1) std2 :=
    (memLp_coord2 0).integrable_mul (memLp_coord2 1)
  have hsa : Real.sqrt S.a ^ 2 = S.a := Real.sq_sqrt ha.le
  have hsa0 : Real.sqrt S.a ≠ 0 := (Real.sqrt_pos.mpr ha).ne'
  set α := S.c / Real.sqrt S.a
  set β := Real.sqrt (S.b - S.c ^ 2 / S.a)
  have hβ : β ^ 2 = S.b - S.c ^ 2 / S.a := Real.sq_sqrt hd
  have hα : α ^ 2 = S.c ^ 2 / S.a := by simp only [α, div_pow, hsa]
  refine ⟨?_, ?_, ?_⟩
  · simp only [gauss2, chol_fst]
    simp_rw [mul_pow, hsa]
    rw [integral_const_mul, integral_coord_sq, mul_one]
  · change ∫ z, Real.sqrt S.a * z 0 * (α * z 0 + β * z 1) ∂std2 = S.c
    have e : ∀ z : Fin 2 → ℝ, Real.sqrt S.a * z 0 * (α * z 0 + β * z 1)
        = (Real.sqrt S.a * α) * z 0 ^ 2 + (Real.sqrt S.a * β) * (z 0 * z 1) := fun z => by ring
    simp_rw [e]
    rw [integral_add ((integrable_coord_sq 0).const_mul _) (hi01.const_mul _), integral_const_mul,
      integral_const_mul, integral_coord_sq, h01]
    simp only [α, mul_zero, add_zero]
    field_simp
  · change ∫ z, (α * z 0 + β * z 1) ^ 2 ∂std2 = S.b
    have e : ∀ z : Fin 2 → ℝ, (α * z 0 + β * z 1) ^ 2
        = α ^ 2 * z 0 ^ 2 + (2 * α * β * (z 0 * z 1) + β ^ 2 * z 1 ^ 2) := fun z => by ring
    simp_rw [e]
    rw [integral_add (f := fun z : Fin 2 → ℝ => α ^ 2 * z 0 ^ 2)
        (g := fun z : Fin 2 → ℝ => 2 * α * β * (z 0 * z 1) + β ^ 2 * z 1 ^ 2) ((integrable_coord_sq 0).const_mul _)
        ((hi01.const_mul _).add ((integrable_coord_sq 1).const_mul _)),
      integral_add (f := fun z : Fin 2 → ℝ => 2 * α * β * (z 0 * z 1))
        (g := fun z : Fin 2 → ℝ => β ^ 2 * z 1 ^ 2) (hi01.const_mul _) ((integrable_coord_sq 1).const_mul _),
      integral_const_mul,
      integral_const_mul, integral_const_mul, integral_coord_sq, integral_coord_sq, h01, hα, hβ]
    ring

end TensorEngine.Rates
