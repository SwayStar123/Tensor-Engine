/- A rate for one μP SGD step of the one-hidden-layer network of `Programs.Training` (the quantitative form of
   `Training.outAfter_limit`) lemmas: for φ Lipschitz, φ' measurable and bounded, ℓ' bounded and Lipschitz, the output
   after the step satisfies E|f' − f̊'| <= C / √n at every width n >= 1, with an explicit constant (`trainConst`).
   Proof: f' = (1/n) Σ_i Ψ(χ, E_i) (`outAfter_mup`, `stepMap_eq_affine`), χ = ℓ'(f) with f = (1/n) Σ_i v_i φ(h_i)
   centred, so |χ − χ̊| <= Lℓ |f|; the global Lipschitz bound of Ψ in χ on |χ| <= Mℓ (`affine_bound_glob`) and
   the Gaussian envelope (1 + ‖r‖)² give |f' − (1/n) Σ_i Ψ(χ̊, E_i)| <= Lℓ |f| · C_K (1/n) Σ_i (1 + ‖E_i‖)²,
   and E f² <= E X²/n, E ((1/n) Σ (1 + ‖E_i‖)²)² <= 2 E (1 + ‖r‖)⁴ (second moments only: this is why the rate is
   stated in L¹, O(n^-1/2), not in mean square). The rows are iid, so no Gaussian conditioning is needed. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.PLRows
import TensorEngine.Proofs.Rates.Gaussian
import TensorEngine.Proofs.RatesPair.TrainDefs

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.RatesPair

open TensorEngine.Programs TensorEngine.Programs.Training

variable {d : ℕ}

/-! ### The iid average around its mean, rows in any space -/

/-- E((1/m) Σ ψ(y_i) − c)² = Var ψ/m + (E ψ − c)² under the product of m copies of ν (lower integral). -/
lemma pi_avg_sq_dev_gen {X : Type*} [MeasurableSpace X] (ν : Measure X) [IsProbabilityMeasure ν] {ψ : X → ℝ}
    (hψ : MemLp ψ 2 ν) {m : ℕ} (hm : 0 < m) (c : ℝ) :
    ∫⁻ y, ENNReal.ofReal (((∑ i, ψ (y i)) / m - c) ^ 2) ∂(Measure.pi fun _ : Fin m => ν)
      = ENNReal.ofReal (Var[ψ; ν] / m + (∫ x, ψ x ∂ν - c) ^ 2) := by
  obtain ⟨hL2, hmean, hvar⟩ := Limits.pi_avg ν hψ hm
  set P := Measure.pi fun _ : Fin m => ν
  set Y : (Fin m → X) → ℝ := fun y => (∑ i, ψ (y i)) / m with hYdef
  have hXc : MemLp (fun y => Y y - c) 2 P := hL2.sub (memLp_const c)
  rw [← ofReal_integral_eq_lintegral_ofReal hXc.integrable_sq (Filter.Eventually.of_forall fun y => sq_nonneg _)]
  congr 1
  have hX1 : Integrable Y P := hL2.integrable one_le_two
  have hX2 : Integrable (fun y => Y y ^ 2) P := hL2.integrable_sq
  have hE2 : ∫ y, Y y ^ 2 ∂P = Var[Y; P] + (∫ y, Y y ∂P) ^ 2 := by
    rw [variance_eq_sub hL2]
    simp only [Pi.pow_apply]
    ring
  have hexp : (fun y => (Y y - c) ^ 2) = fun y => (Y y ^ 2 - (2 * c) * Y y) + c ^ 2 := by
    funext y
    ring
  rw [hexp, integral_add (f := fun y => Y y ^ 2 - (2 * c) * Y y) (g := fun _ => c ^ 2)
      (hX2.sub (hX1.const_mul _)) (integrable_const _),
    integral_sub (f := fun y => Y y ^ 2) (g := fun y => (2 * c) * Y y) hX2 (hX1.const_mul _),
    integral_const_mul, integral_const, hE2]
  have hmean' : ∫ y, Y y ∂P = ∫ x, ψ x ∂ν := hmean
  have hvar' : Var[Y; P] = Var[ψ; ν] / m := hvar
  rw [hmean', hvar']
  simp only [probReal_univ, smul_eq_mul, one_mul]
  ring

/-- Rows of the iid array: E((1/n) Σ g(E_i) − E g)² <= E g² / n. -/
lemma iid_dev {k n : ℕ} (hn : 0 < n) {g : (Fin k → ℝ) → ℝ} (hg : MemLp g 2 (stdPi k)) :
    ∫⁻ E, ENNReal.ofReal (((∑ i, g (E i)) / n - ∫ r, g r ∂(stdPi k)) ^ 2) ∂(Limits.weightLaw n k)
      ≤ ENNReal.ofReal ((∫ r, g r ^ 2 ∂(stdPi k)) / n) := by
  rw [weightLaw_eq_pi, pi_avg_sq_dev_gen (stdPi k) hg hn]
  refine ENNReal.ofReal_le_ofReal ?_
  rw [sub_self, zero_pow two_ne_zero, add_zero]
  have hnpos : (0 : ℝ) < n := by exact_mod_cast hn
  refine div_le_div_of_nonneg_right ?_ hnpos.le
  refine (variance_le_expectation_sq hg.aestronglyMeasurable).trans (le_of_eq ?_)
  rfl

/-- The second moment of the average of a nonnegative L² function:
    E((1/n) Σ G(E_i))² <= E G² (1/n + 1) (Var G / n + (E G)², (E G)² <= E G²). -/
lemma iid_second_moment {k n : ℕ} (hn : 0 < n) {G : (Fin k → ℝ) → ℝ} (hG : MemLp G 2 (stdPi k)) :
    ∫⁻ E, ENNReal.ofReal (((∑ i, G (E i)) / n) ^ 2) ∂(Limits.weightLaw n k)
      ≤ ENNReal.ofReal (2 * ∫ r, G r ^ 2 ∂(stdPi k)) := by
  rw [weightLaw_eq_pi]
  have h := pi_avg_sq_dev_gen (stdPi k) hG hn 0
  simp only [sub_zero] at h
  rw [h]
  refine ENNReal.ofReal_le_ofReal ?_
  have hnn : (1 : ℝ) ≤ n := by exact_mod_cast hn
  have hv : Var[G; stdPi k] ≤ ∫ r, G r ^ 2 ∂(stdPi k) :=
    (variance_le_expectation_sq hG.aestronglyMeasurable).trans (le_of_eq rfl)
  have hm : (∫ x, G x ∂(stdPi k)) ^ 2 ≤ ∫ r, G r ^ 2 ∂(stdPi k) := by
    have := variance_eq_sub hG
    have h0 := variance_nonneg G (stdPi k)
    simp only [Pi.pow_apply] at this
    nlinarith
  have hq : 0 ≤ ∫ r, G r ^ 2 ∂(stdPi k) := integral_nonneg fun _ => sq_nonneg _
  have : Var[G; stdPi k] / n ≤ ∫ r, G r ^ 2 ∂(stdPi k) := by
    rw [div_le_iff₀ (by positivity)]
    nlinarith
  linarith

/-! ### The global Lipschitz bound of Ψ(θ) = (a − θ b) φ(e − θ g) on |θ| <= B -/

lemma affine_bound_glob {φ : ℝ → ℝ} {Lφ : ℝ} (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) {B : ℝ} (hB : 0 ≤ B)
    (a b e g θ θs : ℝ) (h1 : |θ| ≤ B) (h2 : |θs| ≤ B) :
    |(a - θ * b) * φ (e - θ * g) - (a - θs * b) * φ (e - θs * g)|
      ≤ |θ - θs| * ((|a| + B * |b|) * Lφ * |g| + |b| * (|φ 0| + Lφ * (|e| + B * |g|))) := by
  have hL := Rates.lip_nonneg hφ
  have e1 : (a - θ * b) * φ (e - θ * g) - (a - θs * b) * φ (e - θs * g)
      = (a - θ * b) * (φ (e - θ * g) - φ (e - θs * g)) + (θs - θ) * b * φ (e - θs * g) := by ring
  have t1 : |a - θ * b| ≤ |a| + B * |b| := by
    calc |a - θ * b| ≤ |a| + |θ * b| := abs_sub _ _
      _ = |a| + |θ| * |b| := by rw [abs_mul]
      _ ≤ |a| + B * |b| := by gcongr
  have t2 : |φ (e - θ * g) - φ (e - θs * g)| ≤ Lφ * (|θ - θs| * |g|) := by
    refine (hφ _ _).trans (le_of_eq ?_)
    rw [show e - θ * g - (e - θs * g) = -((θ - θs) * g) by ring, abs_neg, abs_mul]
  have t3 : |φ (e - θs * g)| ≤ |φ 0| + Lφ * (|e| + B * |g|) := by
    refine (Rates.lip_growth hφ _).trans ?_
    gcongr
    calc |e - θs * g| ≤ |e| + |θs * g| := abs_sub _ _
      _ = |e| + |θs| * |g| := by rw [abs_mul]
      _ ≤ |e| + B * |g| := by gcongr
  rw [e1]
  calc |(a - θ * b) * (φ (e - θ * g) - φ (e - θs * g)) + (θs - θ) * b * φ (e - θs * g)|
      ≤ |a - θ * b| * |φ (e - θ * g) - φ (e - θs * g)| + |θ - θs| * |b| * |φ (e - θs * g)| := by
        refine (abs_add_le _ _).trans (le_of_eq ?_)
        rw [abs_mul, abs_mul, abs_mul, abs_sub_comm θs θ]
    _ ≤ (|a| + B * |b|) * (Lφ * (|θ - θs| * |g|))
        + |θ - θs| * |b| * (|φ 0| + Lφ * (|e| + B * |g|)) := by gcongr
    _ = _ := by ring

/-! ### The linear growth of the four row functions and the quadratic envelopes -/

lemma growD_ge_one {φ : ℝ → ℝ} {Lφ M η : ℝ} (hL : 0 ≤ Lφ) (hM : 0 ≤ M) (ξ ξ' : Fin d → ℝ) :
    1 ≤ growD φ Lφ M η ξ ξ' := by
  unfold growD
  have := inA_nonneg ξ
  have := inA_nonneg ξ'
  have : 0 ≤ |η| * (|φ 0| + Lφ * inA ξ) := by positivity
  have : 0 ≤ |η| * |gram ξ ξ'| * M := by positivity
  linarith

lemma growth4 {φ φ' : ℝ → ℝ} {Lφ M : ℝ} (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|)
    (hM : ∀ x, |φ' x| ≤ M) (η : ℝ) (ξ ξ' : Fin d → ℝ) (r : Fin (d + 1) → ℝ) :
    |vrow r| ≤ growD φ Lφ M η ξ ξ' * (1 + ‖r‖) ∧
    |η * φ (hrow ξ r)| ≤ growD φ Lφ M η ξ ξ' * (1 + ‖r‖) ∧
    |hrow ξ' r| ≤ growD φ Lφ M η ξ ξ' * (1 + ‖r‖) ∧
    |η * gram ξ ξ' * (vrow r * φ' (hrow ξ r))| ≤ growD φ Lφ M η ξ ξ' * (1 + ‖r‖) := by
  have hL := Rates.lip_nonneg hφ
  have hM0 : 0 ≤ M := (abs_nonneg _).trans (hM 0)
  have hA := inA_nonneg ξ
  have hA' := inA_nonneg ξ'
  set D := growD φ Lφ M η ξ ξ' with hD
  have hc1 : 0 ≤ |η| * (|φ 0| + Lφ * inA ξ) := by positivity
  have hc2 : 0 ≤ |η| * |gram ξ ξ'| * M := by positivity
  have hle : ∀ (c x : ℝ), 0 ≤ c → c ≤ D → x ≤ c * (1 + ‖r‖) → x ≤ D * (1 + ‖r‖) :=
    fun c x _ hcD hx => hx.trans (mul_le_mul_of_nonneg_right hcD (by positivity))
  have hs1 : 1 ≤ 1 + ‖r‖ := by linarith [norm_nonneg r]
  have hs : ‖r‖ ≤ 1 + ‖r‖ := le_one_add_norm r
  refine ⟨?_, ?_, ?_, ?_⟩
  · exact hle 1 _ zero_le_one (by rw [hD]; unfold growD; linarith) (by linarith [abs_vrow_le r])
  · refine hle (|η| * (|φ 0| + Lφ * inA ξ)) _ hc1 (by rw [hD]; unfold growD; linarith) ?_
    have h2 : |φ (hrow ξ r)| ≤ |φ 0| + Lφ * (inA ξ * ‖r‖) :=
      (Rates.lip_growth hφ (hrow ξ r)).trans (by gcongr; exact abs_hrow_le ξ r)
    rw [abs_mul]
    calc |η| * |φ (hrow ξ r)| ≤ |η| * (|φ 0| + Lφ * (inA ξ * ‖r‖)) := by gcongr
      _ ≤ |η| * (|φ 0| * (1 + ‖r‖) + Lφ * (inA ξ * (1 + ‖r‖))) := by
          gcongr
          nlinarith [abs_nonneg (φ 0)]
      _ = |η| * (|φ 0| + Lφ * inA ξ) * (1 + ‖r‖) := by ring
  · exact hle (inA ξ') _ hA' (by rw [hD]; unfold growD; linarith)
      ((abs_hrow_le ξ' r).trans (mul_le_mul_of_nonneg_left hs hA'))
  · refine hle (|η| * |gram ξ ξ'| * M) _ hc2 (by rw [hD]; unfold growD; linarith) ?_
    simp only [abs_mul]
    calc |η| * |gram ξ ξ'| * (|vrow r| * |φ' (hrow ξ r)|) ≤ |η| * |gram ξ ξ'| * ((1 + ‖r‖) * M) := by
          gcongr
          · exact (abs_vrow_le r).trans hs
          · exact hM _
      _ = |η| * |gram ξ ξ'| * M * (1 + ‖r‖) := by ring


/-- The quadratic envelope G(r) = (1 + ‖r‖)² is square integrable under N(0, I). -/
lemma memLp_env (k : ℕ) : MemLp (fun r : Fin k → ℝ => (1 + ‖r‖) ^ 2) 2 (stdPi k) :=
  memLp_two_of_pl (Limits.pseudoLipschitz_one_add_norm_pow (k := k) 1)

/-- A function bounded by C (1 + ‖r‖)² (C >= 0) has ∫ f² <= C² mom4 (given f ∈ L²). -/
lemma integral_sq_le_env {f : (Fin (d + 1) → ℝ) → ℝ} (hf : MemLp f 2 (stdPi (d + 1))) {C : ℝ} (hC : 0 ≤ C)
    (hb : ∀ r, |f r| ≤ C * (1 + ‖r‖) ^ 2) : ∫ r, f r ^ 2 ∂(stdPi (d + 1)) ≤ C ^ 2 * mom4 d := by
  have hG := (memLp_env (d + 1)).integrable_sq
  have hi : Integrable (fun r => (C * (1 + ‖r‖) ^ 2) ^ 2) (stdPi (d + 1)) := by
    have := hG.const_mul (C ^ 2)
    refine this.congr (Filter.Eventually.of_forall fun r => ?_)
    simp only
    ring
  calc ∫ r, f r ^ 2 ∂(stdPi (d + 1)) ≤ ∫ r, (C * (1 + ‖r‖) ^ 2) ^ 2 ∂(stdPi (d + 1)) := by
        refine integral_mono hf.integrable_sq hi fun r => ?_
        rw [← sq_abs (f r)]
        exact pow_le_pow_left₀ (abs_nonneg _) (hb r) 2
    _ = C ^ 2 * mom4 d := by
        unfold mom4
        rw [← integral_const_mul]
        refine integral_congr_ae (Filter.Eventually.of_forall fun r => ?_)
        simp only
        ring

/-! ### The pointwise bounds -/

section bounds

variable {φ φ' : ℝ → ℝ} {Lφ M : ℝ}

/-- The Lipschitz envelope of Ψ in χ is at most CK (1 + ‖r‖)². -/
lemma env_le (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) (hM : ∀ x, |φ' x| ≤ M) {B : ℝ} (hB : 0 ≤ B) (η : ℝ)
    (ξ ξ' : Fin d → ℝ) (r : Fin (d + 1) → ℝ) :
    (|vrow r| + B * |η * φ (hrow ξ r)|) * Lφ * |η * gram ξ ξ' * (vrow r * φ' (hrow ξ r))|
      + |η * φ (hrow ξ r)| * (|φ 0| + Lφ * (|hrow ξ' r| + B * |η * gram ξ ξ' * (vrow r * φ' (hrow ξ r))|))
      ≤ (2 * (1 + B) * growD φ Lφ M η ξ ξ' ^ 2 * Lφ + growD φ Lφ M η ξ ξ' * |φ 0|) * (1 + ‖r‖) ^ 2 := by
  have hL := Rates.lip_nonneg hφ
  obtain ⟨ha, hb, he, hg⟩ := growth4 hφ hM η ξ ξ' r
  set D := growD φ Lφ M η ξ ξ'
  set s := 1 + ‖r‖ with hs
  have hs1 : 1 ≤ s := by rw [hs]; linarith [norm_nonneg r]
  have hD : 0 ≤ D := le_trans zero_le_one (growD_ge_one hL (le_trans (abs_nonneg _) (hM 0)) ξ ξ')
  calc (|vrow r| + B * |η * φ (hrow ξ r)|) * Lφ * |η * gram ξ ξ' * (vrow r * φ' (hrow ξ r))|
        + |η * φ (hrow ξ r)| * (|φ 0| + Lφ * (|hrow ξ' r| + B * |η * gram ξ ξ' * (vrow r * φ' (hrow ξ r))|))
      ≤ (D * s + B * (D * s)) * Lφ * (D * s) + (D * s) * (|φ 0| + Lφ * (D * s + B * (D * s))) := by
        gcongr
    _ = 2 * (1 + B) * D ^ 2 * Lφ * s ^ 2 + D * |φ 0| * s := by ring
    _ ≤ 2 * (1 + B) * D ^ 2 * Lφ * s ^ 2 + D * |φ 0| * s ^ 2 := by
        have : s ≤ s ^ 2 := by nlinarith
        gcongr
    _ = (2 * (1 + B) * D ^ 2 * Lφ + D * |φ 0|) * s ^ 2 := by ring

/-- Ψ(θ) at |θ| <= B is at most CΨ (1 + ‖r‖)². -/
lemma psi_le (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) (hM : ∀ x, |φ' x| ≤ M) {B : ℝ} (hB : 0 ≤ B) {θ : ℝ}
    (hθ : |θ| ≤ B) (η : ℝ) (ξ ξ' : Fin d → ℝ) (r : Fin (d + 1) → ℝ) :
    |(vrow r - θ * (η * φ (hrow ξ r)))
        * φ (hrow ξ' r - θ * (η * gram ξ ξ' * (vrow r * φ' (hrow ξ r))))|
      ≤ ((1 + B) * growD φ Lφ M η ξ ξ' * |φ 0| + (1 + B) ^ 2 * growD φ Lφ M η ξ ξ' ^ 2 * Lφ)
          * (1 + ‖r‖) ^ 2 := by
  have hL := Rates.lip_nonneg hφ
  obtain ⟨ha, hb, he, hg⟩ := growth4 hφ hM η ξ ξ' r
  set D := growD φ Lφ M η ξ ξ'
  set s := 1 + ‖r‖ with hs
  have hs1 : 1 ≤ s := by rw [hs]; linarith [norm_nonneg r]
  have hD : 0 ≤ D := le_trans zero_le_one (growD_ge_one hL (le_trans (abs_nonneg _) (hM 0)) ξ ξ')
  have t1 : |vrow r - θ * (η * φ (hrow ξ r))| ≤ (1 + B) * (D * s) := by
    calc |vrow r - θ * (η * φ (hrow ξ r))| ≤ |vrow r| + |θ| * |η * φ (hrow ξ r)| := by
          refine (abs_sub _ _).trans (le_of_eq ?_)
          rw [abs_mul]
      _ ≤ D * s + B * (D * s) := by gcongr
      _ = (1 + B) * (D * s) := by ring
  have t2 : |φ (hrow ξ' r - θ * (η * gram ξ ξ' * (vrow r * φ' (hrow ξ r))))|
      ≤ |φ 0| + Lφ * ((1 + B) * (D * s)) := by
    refine (Rates.lip_growth hφ _).trans ?_
    gcongr
    calc |hrow ξ' r - θ * (η * gram ξ ξ' * (vrow r * φ' (hrow ξ r)))|
        ≤ |hrow ξ' r| + |θ| * |η * gram ξ ξ' * (vrow r * φ' (hrow ξ r))| := by
          refine (abs_sub _ _).trans (le_of_eq ?_)
          rw [abs_mul]
      _ ≤ D * s + B * (D * s) := by gcongr
      _ = (1 + B) * (D * s) := by ring
  rw [abs_mul]
  calc |vrow r - θ * (η * φ (hrow ξ r))|
        * |φ (hrow ξ' r - θ * (η * gram ξ ξ' * (vrow r * φ' (hrow ξ r))))|
      ≤ (1 + B) * (D * s) * (|φ 0| + Lφ * ((1 + B) * (D * s))) := by gcongr
    _ = (1 + B) * D * |φ 0| * s + (1 + B) ^ 2 * D ^ 2 * Lφ * s ^ 2 := by ring
    _ ≤ (1 + B) * D * |φ 0| * s ^ 2 + (1 + B) ^ 2 * D ^ 2 * Lφ * s ^ 2 := by
        have : s ≤ s ^ 2 := by nlinarith
        gcongr
    _ = _ := by ring

/-- X(r) = v φ(h) is at most CX (1 + ‖r‖)². -/
lemma X_le (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) (ξ : Fin d → ℝ) (r : Fin (d + 1) → ℝ) :
    |vrow r * φ (hrow ξ r)| ≤ (|φ 0| + Lφ * inA ξ) * (1 + ‖r‖) ^ 2 := by
  have hL := Rates.lip_nonneg hφ
  have h1 := abs_vrow_le r
  have h2 : |φ (hrow ξ r)| ≤ |φ 0| + Lφ * (inA ξ * ‖r‖) :=
    (Rates.lip_growth hφ (hrow ξ r)).trans (by gcongr; exact abs_hrow_le ξ r)
  have hs : ‖r‖ ≤ 1 + ‖r‖ := le_one_add_norm r
  have hs1 : 1 ≤ 1 + ‖r‖ := by linarith [norm_nonneg r]
  have hA := inA_nonneg ξ
  have h3 : |φ (hrow ξ r)| ≤ |φ 0| + Lφ * (inA ξ * (1 + ‖r‖)) := h2.trans (by gcongr)
  rw [abs_mul]
  calc |vrow r| * |φ (hrow ξ r)| ≤ (1 + ‖r‖) * (|φ 0| + Lφ * (inA ξ * (1 + ‖r‖))) :=
        mul_le_mul (h1.trans hs) h3 (abs_nonneg _) (by positivity)
    _ = (1 + ‖r‖) * |φ 0| + Lφ * inA ξ * (1 + ‖r‖) ^ 2 := by ring
    _ ≤ (1 + ‖r‖) ^ 2 * |φ 0| + Lφ * inA ξ * (1 + ‖r‖) ^ 2 := by
        gcongr
        nlinarith
    _ = (|φ 0| + Lφ * inA ξ) * (1 + ‖r‖) ^ 2 := by ring

end bounds



end TensorEngine.RatesPair
