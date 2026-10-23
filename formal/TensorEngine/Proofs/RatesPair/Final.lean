/- Consequences for the pre-activations h^(l+1)(x_a) of K inputs through the same weights: the entries
   ⟨h_a, h_b⟩_n of their Gram matrix (`cross_mse`, by polarization through the one-input layer
   `Rates.cross_bound`) and the average of an ℓ¹-Lipschitz test function of the K pre-activations of one unit
   (`test_mse`, `layer_entry` with B = 0). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Rates.L1
import TensorEngine.Proofs.RatesPair.Depth

open MeasureTheory ProbabilityTheory Matrix
open scoped MatrixOrder

noncomputable section

namespace TensorEngine.RatesPair

open Limits

variable {K : ℕ}

lemma meanProd_self (d : ℕ) (u : Fin d → ℝ) : Rates.meanProd d u u = Ops.meanSquare d u := by
  simp only [Rates.meanProd, Ops.meanSquare_eq, sq]

lemma entry_sq_le_fro2 (A : Mat K) (a b : Fin K) : A a b ^ 2 ≤ fro2 A := by
  unfold fro2
  calc A a b ^ 2 ≤ ∑ b', A a b' ^ 2 :=
        Finset.single_le_sum (f := fun b' => A a b' ^ 2) (fun _ _ => sq_nonneg _) (Finset.mem_univ b)
    _ ≤ ∑ a', ∑ b', A a' b' ^ 2 :=
        Finset.single_le_sum (f := fun a' => ∑ b', A a' b' ^ 2)
          (fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _) (Finset.mem_univ a)

/-- **The Gram matrix of the pre-activations, entry (a, b), rate 1/n.** -/
theorem cross_mse (d0 : ℕ) (hK : 0 < K) (x : Fin K → Fin d0 → ℝ) (σ : ℝ) {φ : ℝ → ℝ} {L : ℝ}
    (hφ : ∀ y y', |φ y - φ y'| ≤ L * |y - y'|) (lam : ℕ → ℝ) {n : ℕ} (hn : 0 < n) (l : ℕ)
    (hS : ∀ k < l, KPD σ φ x lam k) (a b : Fin K) :
    ∫⁻ z, ENNReal.ofReal ((Rates.meanProd n (pre d0 n σ φ (x a) l z) (pre d0 n σ φ (x b) l z)
        - kernelK σ φ x l a b) ^ 2) ∂(law d0 n (l + 1))
      ≤ ENNReal.ofReal (crossConst σ φ L x lam n l a b / n) := by
  have ih := gram_mse d0 hK x σ hφ lam hn l hS
  have hL := Rates.lip_nonneg hφ
  have hnpos : (0 : ℝ) < n := by exact_mod_cast hn
  have hC0 := gramConst_nonneg σ φ hL x hK lam (n := n) l hS
  refine (lintegral_prod_le _).trans ?_
  set S := kernelK σ φ x l with hSdef
  have hSP : ∀ i j, S i j = σ ^ 2 * postKernelK σ φ x l i j := fun i j => rfl
  have hbound : ∀ ω : Space d0 n l, ∫⁻ W, ENNReal.ofReal
        ((Rates.meanProd n (pre d0 n σ φ (x a) l (ω, W)) (pre d0 n σ φ (x b) l (ω, W)) - S a b) ^ 2)
        ∂(weightLaw n (fanIn d0 n l))
      ≤ ENNReal.ofReal (8 * (S a a ^ 2 + S b b ^ 2) / n + (16 * σ ^ 4 / n + 2 * σ ^ 4)
          * fro2 (empG d0 n σ φ x l ω - postKernelK σ φ x l)) := by
    intro ω
    refine (Rates.cross_bound hn σ (post d0 n σ φ (x a) l ω) (post d0 n σ φ (x b) l ω) (S a b)).trans ?_
    refine ENNReal.ofReal_le_ofReal ?_
    set R := empG d0 n σ φ x l ω with hR
    set P := postKernelK σ φ x l with hP
    set D := fro2 (R - P) with hD
    have hRaa : Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ (x a) l ω) = R a a := by
      rw [← meanProd_self]; rfl
    have hRbb : Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ (x b) l ω) = R b b := by
      rw [← meanProd_self]; rfl
    have hRab : Rates.meanProd (fanIn d0 n l) (post d0 n σ φ (x a) l ω) (post d0 n σ φ (x b) l ω)
        = R a b := rfl
    rw [hRaa, hRbb, hRab]
    have ea := entry_sq_le_fro2 (R - P) a a
    have eb := entry_sq_le_fro2 (R - P) b b
    have eab := entry_sq_le_fro2 (R - P) a b
    simp only [Matrix.sub_apply] at ea eb eab
    rw [hSP a a, hSP b b, hSP a b]
    set pa := R a a - P a a with hpa
    set pb := R b b - P b b with hpb
    set pab := R a b - P a b with hpab
    have e1 : σ ^ 2 * R a a + σ ^ 2 * R b b
        = σ ^ 2 * P a a + σ ^ 2 * P b b + σ ^ 2 * (pa + pb) := by rw [hpa, hpb]; ring
    have e2 : σ ^ 2 * R a b - σ ^ 2 * P a b = σ ^ 2 * pab := by rw [hpab]; ring
    rw [e1, e2]
    have h1 : (σ ^ 2 * P a a + σ ^ 2 * P b b + σ ^ 2 * (pa + pb)) ^ 2
        ≤ 4 * ((σ ^ 2 * P a a) ^ 2 + (σ ^ 2 * P b b) ^ 2) + 8 * σ ^ 4 * D := by
      have s1 : (σ ^ 2 * P a a + σ ^ 2 * P b b + σ ^ 2 * (pa + pb)) ^ 2
          ≤ 2 * (σ ^ 2 * P a a + σ ^ 2 * P b b) ^ 2 + 2 * (σ ^ 2 * (pa + pb)) ^ 2 := by
        nlinarith [sq_nonneg (σ ^ 2 * P a a + σ ^ 2 * P b b - σ ^ 2 * (pa + pb))]
      have s2 : (σ ^ 2 * P a a + σ ^ 2 * P b b) ^ 2 ≤ 2 * ((σ ^ 2 * P a a) ^ 2 + (σ ^ 2 * P b b) ^ 2) := by
        nlinarith [sq_nonneg (σ ^ 2 * P a a - σ ^ 2 * P b b)]
      have s3 : (σ ^ 2 * (pa + pb)) ^ 2 ≤ 4 * σ ^ 4 * D := by
        have : (pa + pb) ^ 2 ≤ 2 * (pa ^ 2 + pb ^ 2) := by nlinarith [sq_nonneg (pa - pb)]
        have h4 : 0 ≤ σ ^ 4 := by positivity
        calc (σ ^ 2 * (pa + pb)) ^ 2 = σ ^ 4 * (pa + pb) ^ 2 := by ring
          _ ≤ σ ^ 4 * (2 * (pa ^ 2 + pb ^ 2)) := mul_le_mul_of_nonneg_left this h4
          _ ≤ σ ^ 4 * (2 * (D + D)) := by gcongr
          _ = 4 * σ ^ 4 * D := by ring
      nlinarith
    have h2 : (σ ^ 2 * pab) ^ 2 ≤ σ ^ 4 * D := by
      calc (σ ^ 2 * pab) ^ 2 = σ ^ 4 * pab ^ 2 := by ring
        _ ≤ σ ^ 4 * D := mul_le_mul_of_nonneg_left eab (by positivity)
    have h3 : 2 * (σ ^ 2 * P a a + σ ^ 2 * P b b + σ ^ 2 * (pa + pb)) ^ 2 / n
        ≤ 2 * (4 * ((σ ^ 2 * P a a) ^ 2 + (σ ^ 2 * P b b) ^ 2) + 8 * σ ^ 4 * D) / n :=
      div_le_div_of_nonneg_right (by linarith) hnpos.le
    have e3 : 2 * (4 * ((σ ^ 2 * P a a) ^ 2 + (σ ^ 2 * P b b) ^ 2) + 8 * σ ^ 4 * D) / n
        + 2 * (σ ^ 4 * D)
        = 8 * ((σ ^ 2 * P a a) ^ 2 + (σ ^ 2 * P b b) ^ 2) / n + (16 * σ ^ 4 / n + 2 * σ ^ 4) * D := by
      field_simp
      ring
    show 2 * (σ ^ 2 * P a a + σ ^ 2 * P b b + σ ^ 2 * (pa + pb)) ^ 2 / n + 2 * (σ ^ 2 * pab) ^ 2
      ≤ 8 * ((σ ^ 2 * P a a) ^ 2 + (σ ^ 2 * P b b) ^ 2) / n + (16 * σ ^ 4 / n + 2 * σ ^ 4) * D
    linarith
  refine (lintegral_mono fun ω => hbound ω).trans ?_
  refine (Rates.lintegral_affine_le (law d0 n l) _
    (fun ω => fro2 (empG d0 n σ φ x l ω - postKernelK σ φ x l))
    (α := 8 * (S a a ^ 2 + S b b ^ 2) / n) (β := 16 * σ ^ 4 / n + 2 * σ ^ 4)
    (B := gramConst σ φ L x lam n l / n) (by positivity) (by positivity) (div_nonneg hC0 hnpos.le)
    (fun ω => fro2_nonneg _) (fun ω => le_refl _) ih).trans (le_of_eq ?_)
  congr 1
  have hn0 : (n : ℝ) ≠ 0 := hnpos.ne'
  simp only [crossConst]
  rw [hSdef]
  field_simp

/-- An ℓ¹-Lipschitz function has a nonnegative constant (K > 0). -/
lemma lip_l1_nonneg (hK : 0 < K) {Ψ : (Fin K → ℝ) → ℝ} {LΨ : ℝ}
    (hΨ : ∀ y y' : Fin K → ℝ, |Ψ y - Ψ y'| ≤ LΨ * ∑ a, |y a - y' a|) : 0 ≤ LΨ := by
  have h := (abs_nonneg _).trans (hΨ (fun _ => 1) 0)
  simp only [Pi.zero_apply, sub_zero, abs_one, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul, mul_one] at h
  have hK' : (0 : ℝ) < K := by exact_mod_cast hK
  by_contra hneg
  push Not at hneg
  nlinarith

/-- ℓ¹-Lipschitz functions are continuous. -/
lemma lip_l1_continuous (hK : 0 < K) {Ψ : (Fin K → ℝ) → ℝ} {LΨ : ℝ}
    (hΨ : ∀ y y' : Fin K → ℝ, |Ψ y - Ψ y'| ≤ LΨ * ∑ a, |y a - y' a|) : Continuous Ψ := by
  have hL := lip_l1_nonneg hK hΨ
  have hK' : (0 : ℝ) < K := by exact_mod_cast hK
  refine (LipschitzWith.of_dist_le_mul (K := (K * LΨ).toNNReal) fun y y' => ?_).continuous
  rw [Real.dist_eq, Real.coe_toNNReal _ (by positivity)]
  refine (hΨ y y').trans ?_
  have h1 : ∑ a, |y a - y' a| ≤ K * dist y y' := by
    calc ∑ a, |y a - y' a| ≤ ∑ _a : Fin K, dist y y' :=
          Finset.sum_le_sum fun a _ => by
            rw [← Real.dist_eq]
            exact dist_le_pi_dist y y' a
      _ = K * dist y y' := by simp
  calc LΨ * ∑ a, |y a - y' a| ≤ LΨ * (K * dist y y') := mul_le_mul_of_nonneg_left h1 hL
    _ = K * LΨ * dist y y' := by ring

/-- **ℓ¹-Lipschitz test functions of the K pre-activations of one unit, rate 1/n** (Σ_k positive definite for
    k ≤ l): E((1/n) Σ_i Ψ(h_i^(1), ..., h_i^(K)) − E Ψ(Y))² ≤ testConst / n, Y ~ N(0, Σ_l). -/
theorem test_mse (d0 : ℕ) (hK : 0 < K) (x : Fin K → Fin d0 → ℝ) (σ : ℝ) {φ : ℝ → ℝ} {L : ℝ}
    (hφ : ∀ y y', |φ y - φ y'| ≤ L * |y - y'|) (lam : ℕ → ℝ) {n : ℕ} (hn : 0 < n) (l : ℕ)
    (hS : ∀ k ≤ l, KPD σ φ x lam k) {Ψ : (Fin K → ℝ) → ℝ} {LΨ : ℝ}
    (hΨ : ∀ y y' : Fin K → ℝ, |Ψ y - Ψ y'| ≤ LΨ * ∑ a, |y a - y' a|) :
    ∫⁻ z, ENNReal.ofReal (((∑ i, Ψ (fun a => pre d0 n σ φ (x a) l z i)) / n
        - gaussK (kernelK σ φ x l) Ψ) ^ 2) ∂(law d0 n (l + 1))
      ≤ ENNReal.ofReal (testConst σ φ L LΨ x lam n l / n) := by
  have hS' : ∀ k < l, KPD σ φ x lam k := fun k hk => hS k hk.le
  have ih := gram_mse d0 hK x σ hφ lam hn l hS'
  obtain ⟨hlam, hq⟩ := hS l le_rfl
  have hSpsd := kernelK_psd (hS l le_rfl)
  have hL := Rates.lip_nonneg hφ
  have hLΨ := lip_l1_nonneg hK hΨ
  have hnpos : (0 : ℝ) < n := by exact_mod_cast hn
  have hC0 := gramConst_nonneg σ φ hL x hK lam (n := n) l hS'
  have htS := trK_pos hK hlam hq
  have hpl : PL1 Ψ LΨ 0 := fun y y' => by simpa [l1, Pi.sub_apply] using hΨ y y'
  have hcont := lip_l1_continuous hK hΨ
  set S := kernelK σ φ x l with hSdef
  set tS := trK S with htSdef
  refine (lintegral_prod_le _).trans ?_
  have hbound : ∀ ω : Space d0 n l, ∫⁻ W, ENNReal.ofReal
        (((∑ i, Ψ (fun a => pre d0 n σ φ (x a) l (ω, W) i)) / n - gaussK S Ψ) ^ 2)
        ∂(weightLaw n (fanIn d0 n l))
      ≤ ENNReal.ofReal ((varC0 LΨ 0 K tS + varC1 LΨ 0 K tS
            * (σ ^ 4 * fro2 (empG d0 n σ φ x l ω - postKernelK σ φ x l))) / n
          + meanC LΨ 0 K tS (lam l) * (σ ^ 4 * fro2 (empG d0 n σ φ x l ω - postKernelK σ φ x l))) := by
    intro ω
    set u : Fin K → Fin (fanIn d0 n l) → ℝ :=
      fun c => (σ / Real.sqrt (fanIn d0 n l)) • post d0 n σ φ (x c) l ω with hu
    have hδ : fro2 (gramM u - S) = σ ^ 4 * fro2 (empG d0 n σ φ x l ω - postKernelK σ φ x l) := by
      have h1 : gramM u = σ ^ 2 • empG d0 n σ φ x l ω := gramM_scaled σ _
      have h2 : S = σ ^ 2 • postKernelK σ φ x l := rfl
      rw [h1, h2, ← smul_sub, fro2_smul]
      ring
    have h := layer_entry (n := n) hn hK u hLΨ le_rfl hpl hcont hSpsd hlam hq
    rw [hδ] at h
    have e : ∀ W : Fin n → Fin (fanIn d0 n l) → ℝ,
        (∑ i, Ψ (fun a => pre d0 n σ φ (x a) l (ω, W) i)) = ∑ i, Ψ (fun a => W i ⬝ᵥ u a) := by
      intro W
      refine Finset.sum_congr rfl fun i _ => ?_
      congr 1
      funext a
      exact Rates.linear_row _ _ _ _
    simp_rw [e]
    exact h
  refine (lintegral_mono fun ω => hbound ω).trans ?_
  have h0 := varC0_nonneg (K := K) LΨ 0 htS.le
  have h1 := varC1_nonneg (K := K) LΨ 0 htS
  have h2 := meanC_nonneg (K := K) _ _ tS hLΨ le_rfl hlam
  refine (Rates.lintegral_affine_le (law d0 n l) _
    (fun ω => fro2 (empG d0 n σ φ x l ω - postKernelK σ φ x l))
    (α := varC0 LΨ 0 K tS / n) (β := (varC1 LΨ 0 K tS / n + meanC LΨ 0 K tS (lam l)) * σ ^ 4)
    (B := gramConst σ φ L x lam n l / n) (by positivity) (by positivity) (div_nonneg hC0 hnpos.le)
    (fun ω => fro2_nonneg _) (fun ω => le_of_eq (by ring)) ih).trans (le_of_eq ?_)
  congr 1
  have hn0 : (n : ℝ) ≠ 0 := hnpos.ne'
  have htS0 : tS ≠ 0 := htS.ne'
  have hlam0 : lam l ≠ 0 := hlam.ne'
  simp only [testConst, varC0, varC1, meanC, ← hSdef, ← htSdef]
  field_simp
  ring

/-! ### L¹ forms (Jensen, `Rates.lintegral_abs_le_sqrt`) -/

theorem cross_l1 (d0 : ℕ) (hK : 0 < K) (x : Fin K → Fin d0 → ℝ) (σ : ℝ) {φ : ℝ → ℝ} {L : ℝ}
    (hφ : ∀ y y', |φ y - φ y'| ≤ L * |y - y'|) (lam : ℕ → ℝ) {n : ℕ} (hn : 0 < n) (l : ℕ)
    (hS : ∀ k < l, KPD σ φ x lam k) (a b : Fin K) :
    ∫⁻ z, ENNReal.ofReal |Rates.meanProd n (pre d0 n σ φ (x a) l z) (pre d0 n σ φ (x b) l z)
        - kernelK σ φ x l a b| ∂(law d0 n (l + 1))
      ≤ ENNReal.ofReal (Real.sqrt (crossConst σ φ L x lam n l a b / n)) := by
  have hL := Rates.lip_nonneg hφ
  have hnpos : (0 : ℝ) < n := by exact_mod_cast hn
  have hC0 := gramConst_nonneg σ φ hL x hK lam (n := n) l hS
  have hB : 0 ≤ crossConst σ φ L x lam n l a b / n := by
    unfold crossConst
    positivity
  exact Rates.lintegral_abs_le_sqrt _ _ hB (cross_mse d0 hK x σ hφ lam hn l hS a b)

theorem test_l1 (d0 : ℕ) (hK : 0 < K) (x : Fin K → Fin d0 → ℝ) (σ : ℝ) {φ : ℝ → ℝ} {L : ℝ}
    (hφ : ∀ y y', |φ y - φ y'| ≤ L * |y - y'|) (lam : ℕ → ℝ) {n : ℕ} (hn : 0 < n) (l : ℕ)
    (hS : ∀ k ≤ l, KPD σ φ x lam k) {Ψ : (Fin K → ℝ) → ℝ} {LΨ : ℝ}
    (hΨ : ∀ y y' : Fin K → ℝ, |Ψ y - Ψ y'| ≤ LΨ * ∑ a, |y a - y' a|) :
    ∫⁻ z, ENNReal.ofReal |(∑ i, Ψ (fun a => pre d0 n σ φ (x a) l z i)) / n
        - gaussK (kernelK σ φ x l) Ψ| ∂(law d0 n (l + 1))
      ≤ ENNReal.ofReal (Real.sqrt (testConst σ φ L LΨ x lam n l / n)) := by
  have hS' : ∀ k < l, KPD σ φ x lam k := fun k hk => hS k hk.le
  have hL := Rates.lip_nonneg hφ
  have hnpos : (0 : ℝ) < n := by exact_mod_cast hn
  have hC0 := gramConst_nonneg σ φ hL x hK lam (n := n) l hS'
  obtain ⟨hlam, hq⟩ := hS l le_rfl
  have htS := trK_pos hK hlam hq
  have hB : 0 ≤ testConst σ φ L LΨ x lam n l / n := by
    unfold testConst
    positivity
  exact Rates.lintegral_abs_le_sqrt _ _ hB (test_mse d0 hK x σ hφ lam hn l hS hΨ)

end TensorEngine.RatesPair
