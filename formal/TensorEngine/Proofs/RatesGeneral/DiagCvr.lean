/- The pivot of a last use as a row root-mean-square: `diag_cvr`, the tail constants `rDiag` of
   √((1/n) Σ_i R(θ̂, e_i)²) around √E R(θ*, ξ)², for R `QPL` at θ*, the limit pivot being 0 or ≥ lam (verifies
   `rDiag`). The ℓ² triangle inequality removes the n^-1/4 that a square root of an n^-1/2 quantity costs. -/
import Mathlib.Algebra.Order.Chebyshev
import TensorEngine.Proofs.RatesGeneral.Gauss
import TensorEngine.Proofs.RatesGeneral.Tail
import TensorEngine.Proofs.Programs.General.X.MlpStep

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.RatesGen

open Programs (stdPi)

/-! ### Minkowski in ℓ² of the rows -/

lemma sqrt_sum_sq_le {n : ℕ} (a b : Fin n → ℝ) :
    Real.sqrt (∑ i, a i ^ 2) ≤ Real.sqrt (∑ i, b i ^ 2) + Real.sqrt (∑ i, (a i - b i) ^ 2) := by
  have hcs := Real.sum_mul_le_sqrt_mul_sqrt univ b (fun i => a i - b i)
  have hb : 0 ≤ ∑ i, b i ^ 2 := sum_nonneg fun i _ => sq_nonneg _
  have hd : 0 ≤ ∑ i, (a i - b i) ^ 2 := sum_nonneg fun i _ => sq_nonneg _
  refine Real.sqrt_le_iff.2 ⟨by positivity, ?_⟩
  have e : ∑ i, a i ^ 2 = ∑ i, b i ^ 2 + ∑ i, (a i - b i) ^ 2 + 2 * ∑ i, b i * (a i - b i) := by
    rw [mul_sum, ← sum_add_distrib, ← sum_add_distrib]
    exact sum_congr rfl fun i _ => by ring
  rw [e, add_sq, Real.sq_sqrt hb, Real.sq_sqrt hd]
  nlinarith

/-- |√((1/n) Σ a_i²) − √((1/n) Σ b_i²)| ≤ √((1/n) Σ (a_i − b_i)²). -/
lemma abs_sqrt_avg_sq_sub_le {n : ℕ} (hn : 0 < n) (a b : Fin n → ℝ) :
    |Real.sqrt ((∑ i, a i ^ 2) / n) - Real.sqrt ((∑ i, b i ^ 2) / n)|
      ≤ Real.sqrt ((∑ i, (a i - b i) ^ 2) / n) := by
  have hs : 0 < Real.sqrt n := Real.sqrt_pos.2 (by exact_mod_cast hn)
  have key : ∀ a b : Fin n → ℝ, Real.sqrt ((∑ i, a i ^ 2) / n)
      ≤ Real.sqrt ((∑ i, b i ^ 2) / n) + Real.sqrt ((∑ i, (a i - b i) ^ 2) / n) := fun a b => by
    rw [Real.sqrt_div (sum_nonneg fun i _ => sq_nonneg _), Real.sqrt_div (sum_nonneg fun i _ => sq_nonneg _),
      Real.sqrt_div (sum_nonneg fun i _ => sq_nonneg _), ← add_div]
    exact div_le_div_of_nonneg_right (sqrt_sum_sq_le a b) hs.le
  have h2 := key b a
  have e : ∑ i, (b i - a i) ^ 2 = ∑ i, (a i - b i) ^ 2 := sum_congr rfl fun i _ => by ring
  rw [e] at h2
  exact abs_sub_le_iff.2 ⟨by linarith [key a b], by linarith⟩

/-! ### Chebyshev for row averages (as in `Gauss.lean`, where these helpers are private) -/

section Cheb

variable {m : ℕ}

private lemma integrable_of_bound' {f : (Fin m → ℝ) → ℝ} (hf : Continuous f) {C : ℝ} {g : ℕ}
    (h : ∀ e, |f e| ≤ C * (1 + ‖e‖) ^ g) : Integrable f (stdPi m) :=
  Integrable.mono' ((integrable_one_add_norm_pow m g).const_mul C) hf.aestronglyMeasurable
    (Filter.Eventually.of_forall fun e => by rw [Real.norm_eq_abs]; exact h e)

private lemma integral_le_of_bound' {f : (Fin m → ℝ) → ℝ} (hf : Continuous f) {C : ℝ} (hC : 0 ≤ C) {g : ℕ}
    (h : ∀ e, |f e| ≤ C * (1 + ‖e‖) ^ g) : ∫ e, f e ∂(stdPi m) ≤ C * gm m g :=
  calc ∫ e, f e ∂(stdPi m) ≤ ∫ e, C * (1 + ‖e‖) ^ g ∂(stdPi m) :=
        integral_mono (integrable_of_bound' hf h) ((integrable_one_add_norm_pow m g).const_mul C)
          fun e => (le_abs_self _).trans (h e)
    _ = C * ∫ e, (1 + ‖e‖) ^ g ∂(stdPi m) := integral_const_mul _ _
    _ ≤ C * gm m g := mul_le_mul_of_nonneg_left (integral_one_add_norm_pow_le m g) hC

/-- Chebyshev for the row average of a polynomially bounded continuous f. -/
private lemma cheb_tail' {f : (Fin m → ℝ) → ℝ} (hf : Continuous f) {C : ℝ} {g : ℕ}
    (h : ∀ e, |f e| ≤ C * (1 + ‖e‖) ^ g) {n : ℕ} (hn : 0 < n) {ε : ℝ} (hε : 0 < ε) :
    Limits.weightLaw n m {E | ε ≤ |(∑ i, f (E i)) / n - ∫ e, f e ∂(stdPi m)|}
      ≤ ENNReal.ofReal (C ^ 2 * gm m (2 * g) / (n * ε ^ 2)) := by
  have hsq : ∀ e, |f e ^ 2| ≤ C ^ 2 * (1 + ‖e‖) ^ (2 * g) := fun e => by
    rw [abs_pow, mul_comm 2 g, pow_mul, ← mul_pow]
    exact pow_le_pow_left₀ (abs_nonneg _) (h e) 2
  have hmem : MemLp f 2 (stdPi m) :=
    (memLp_two_iff_integrable_sq hf.aestronglyMeasurable).2 (integrable_of_bound' (hf.pow 2) hsq)
  refine (Programs.lln_pi_gen (stdPi m) hmem hn hε).trans (ENNReal.ofReal_le_ofReal ?_)
  gcongr
  exact (variance_le_expectation_sq hf.aestronglyMeasurable).trans
    (integral_le_of_bound' (hf.pow 2) (sq_nonneg C) hsq)

end Cheb

/-- A continuous f with E f² = 0 under the standard Gaussian vanishes identically (the Gaussian charges open sets). -/
lemma eq_zero_of_integral_sq {m : ℕ} {f : (Fin m → ℝ) → ℝ} (hf : Continuous f) {C : ℝ} {g : ℕ}
    (h : ∀ e, |f e| ≤ C * (1 + ‖e‖) ^ g) (h0 : ∫ ξ, f ξ ^ 2 ∂(stdPi m) = 0) : ∀ e, f e = 0 := by
  have hsq : ∀ e, |f e ^ 2| ≤ C ^ 2 * (1 + ‖e‖) ^ (2 * g) := fun e => by
    rw [abs_pow, mul_comm 2 g, pow_mul, ← mul_pow]
    exact pow_le_pow_left₀ (abs_nonneg _) (h e) 2
  have := Programs.GenX.isOpenPosMeasure_stdPi m
  have hae : (fun ξ => f ξ ^ 2) =ᵐ[stdPi m] 0 :=
    (integral_eq_zero_iff_of_nonneg (fun ξ => sq_nonneg _) (integrable_of_bound' (hf.pow 2) hsq)).1 h0
  have hz : f ^ 2 = 0 := (Continuous.ae_eq_iff_eq (stdPi m) (hf.pow 2) continuous_zero).1 hae
  exact fun e => pow_eq_zero_iff two_ne_zero |>.1 (congrFun hz e)

/-! ### The pivot -/

/-- A `QPL` function is pseudo-Lipschitz in the row at θ₀ itself. -/
lemma QPL.pl_at {Θ' : Type*} [SeminormedAddCommGroup Θ'] {m : ℕ} {R : Θ' → (Fin m → ℝ) → ℝ} {θ₀ : Θ'} {c : QC}
    (hR : QPL R θ₀ c) : Limits.PseudoLipschitz (R θ₀) c.L c.p := fun e e' => by
  simpa using hR.2 θ₀ θ₀ e e' (by simp) (by simp)

section Diag

variable {m : ℕ} {Θ' : Type*} [SeminormedAddCommGroup Θ']

/-- **The pivot of a last use.** For R `QPL` at θ₀ with E R(θ₀, ξ)² = L*², L* = 0 or L* ≥ lam, and ‖θ̂ − θ₀‖ → 0 with
    tail constants R0: √((1/n) Σ_i R(θ̂, e_i)²) → L* with tail constants `rDiag` (rows e_i iid N(0, I_m)). -/
theorem diag_cvr {R : Θ' → (Fin m → ℝ) → ℝ} {θ₀ : Θ'} {c : QC} (hR : QPL R θ₀ c)
    (θ : ∀ n, (Fin n → Fin m → ℝ) → Θ') {R0 : RC} (hR0 : 0 ≤ R0.A ∧ 0 ≤ R0.B)
    (hθ : CvR (fun n => Limits.weightLaw n m) (fun n E => ‖θ n E - θ₀‖) 0 R0) {lam Ls : ℝ} (hlam : 0 < lam)
    (hL0 : 0 ≤ Ls) (hL : ∫ ξ, R θ₀ ξ ^ 2 ∂(stdPi m) = Ls ^ 2) (hpiv0 : Ls = 0 ∨ lam ≤ Ls) :
    CvR (fun n => Limits.weightLaw n m) (fun n E => Real.sqrt ((∑ i, R (θ n E) (E i) ^ 2) / n)) Ls
      (rDiag m c R0 lam) := by
  intro n hn t ht
  have hcont : Continuous (R θ₀) := hR.pl_at.continuous
  obtain ⟨hgr, hlip⟩ := hR
  have hL0c : 0 ≤ c.L := by simpa using (abs_nonneg _).trans (hgr θ₀ 0 (by simp))
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hgr0 : ∀ e, |R θ₀ e| ≤ c.L * (1 + ‖e‖) ^ c.g := fun e => by simpa using hgr θ₀ e (by simp)
  -- the squared modulus (1 + 2 ‖e‖)^(2p) and its mean
  set B2 : (Fin m → ℝ) → ℝ := fun e => (1 + 2 * ‖e‖) ^ (2 * c.p) with hB2
  have hB2c : Continuous B2 := by fun_prop
  have hB2b : ∀ e, |B2 e| ≤ 4 ^ c.p * (1 + ‖e‖) ^ (2 * c.p) := fun e => by
    rw [abs_of_nonneg (by positivity), show (4 : ℝ) ^ c.p = 2 ^ (2 * c.p) by rw [pow_mul]; norm_num,
      ← mul_pow]
    show (1 + 2 * ‖e‖) ^ (2 * c.p) ≤ _
    gcongr
    linarith [norm_nonneg e]
  have hmB := integral_le_of_bound' hB2c (by positivity) hB2b
  have hgp := gm_nonneg m (2 * c.p)
  have hg4 := gm_nonneg m (4 * c.g)
  have hg4p := gm_nonneg m (4 * c.p)
  obtain ⟨hRA, hRB⟩ := hR0
  set M : ℝ := 4 ^ c.p * gm m (2 * c.p) + 1 with hM
  have hM0 : 0 ≤ M := by positivity
  set κ : ℝ := c.L * Real.sqrt M with hκ
  have hκ0 : 0 ≤ κ := by positivity
  have hκ2 : κ ^ 2 = c.L ^ 2 * M := by rw [hκ, mul_pow, Real.sq_sqrt hM0]
  set mB := ∫ e, B2 e ∂(stdPi m)
  set μ := Limits.weightLaw n m
  set Q : (Fin n → Fin m → ℝ) → ℝ := fun E => Real.sqrt ((∑ i, R (θ n E) (E i) ^ 2) / n) with hQ
  set Q0 : (Fin n → Fin m → ℝ) → ℝ := fun E => Real.sqrt ((∑ i, R θ₀ (E i) ^ 2) / n) with hQ0
  -- the four bad events
  set S1 : Set (Fin n → Fin m → ℝ) := {E | 1 ≤ ‖θ n E - θ₀‖} with hS1
  set S2 : Set (Fin n → Fin m → ℝ) := {E | 1 ≤ |(∑ i, B2 (E i)) / n - mB|} with hS2
  set S3 : Set (Fin n → Fin m → ℝ) := {E | t / 2 ≤ |Q0 E - Ls|} with hS3
  set S4 : Set (Fin n → Fin m → ℝ) := {E | t / 2 ≤ κ * ‖θ n E - θ₀‖} with hS4
  have h1 : μ S1 ≤ ENNReal.ofReal (R0.A / (n * 1 ^ 2) + R0.B / n) := by
    refine le_trans (measure_mono fun E hE => ?_) (hθ n hn 1 one_pos)
    have hE' : 1 ≤ ‖θ n E - θ₀‖ := hE
    show 1 ≤ |‖θ n E - θ₀‖ - 0|
    simpa using hE'
  have h2 : μ S2 ≤ ENNReal.ofReal ((4 ^ c.p) ^ 2 * gm m (2 * (2 * c.p)) / (n * 1 ^ 2)) :=
    cheb_tail' hB2c hB2b hn one_pos
  have h3 : μ S3 ≤ ENNReal.ofReal (4 * c.L ^ 4 * gm m (4 * c.g) / lam ^ 2 / (n * t ^ 2)) := by
    rcases hpiv0 with h0 | hlm
    · have hz : ∀ e, R θ₀ e = 0 := eq_zero_of_integral_sq hcont hgr0 (by rw [hL, h0]; ring)
      have : S3 = ∅ := by
        ext E
        simp only [hS3, hQ0, hz, Set.mem_ofPred_eq, Set.mem_empty_iff_false, iff_false, not_le, h0]
        simp [ht]
      rw [this, measure_empty]
      exact bot_le
    · have hq : ∀ E : Fin n → Fin m → ℝ, t / 2 ≤ |Q0 E - Ls| →
          t * lam / 2 ≤ |(∑ i, R θ₀ (E i) ^ 2) / n - ∫ e, R θ₀ e ^ 2 ∂(stdPi m)| := fun E hE => by
        have hLpos : 0 < Ls := hlam.trans_le hlm
        have h := abs_sqrt_sub_mul_le (a := (∑ i, R θ₀ (E i) ^ 2) / n) (c := Ls ^ 2) (by positivity)
        rw [Real.sqrt_sq hL0, ← hL] at h
        have : t / 2 * Ls ≤ |Q0 E - Ls| * Ls := mul_le_mul_of_nonneg_right hE hL0
        have h' : t / 2 * Ls ≤ |(∑ i, R θ₀ (E i) ^ 2) / n - ∫ e, R θ₀ e ^ 2 ∂(stdPi m)| := this.trans h
        nlinarith
      have hb := cheb_tail' (f := fun e => R θ₀ e ^ 2) (hcont.pow 2) (C := c.L ^ 2) (g := 2 * c.g)
        (fun e => by
          rw [abs_pow, mul_comm 2 c.g, pow_mul, ← mul_pow]
          exact pow_le_pow_left₀ (abs_nonneg _) (hgr0 e) 2) hn (by positivity : 0 < t * lam / 2)
      refine (measure_mono fun E hE => hq E hE).trans (hb.trans (ENNReal.ofReal_le_ofReal (le_of_eq ?_)))
      rw [show 2 * (2 * c.g) = 4 * c.g by ring]
      field_simp
      ring
  have h4 : μ S4 ≤ ENNReal.ofReal (4 * κ ^ 2 * R0.A / (n * t ^ 2) + R0.B / n) := by
    rcases hκ0.eq_or_lt with hz | hpos
    · have : S4 = ∅ := by
        ext E
        simp only [hS4, Set.mem_ofPred_eq, Set.mem_empty_iff_false, iff_false, not_le, ← hz, zero_mul]
        linarith
      rw [this, measure_empty]
      exact bot_le
    · have hs : 0 < t / (2 * κ) := by positivity
      refine le_trans (le_trans (measure_mono fun E hE => ?_) (hθ n hn _ hs))
        (ENNReal.ofReal_le_ofReal (le_of_eq ?_))
      · have hE' : t / 2 ≤ κ * ‖θ n E - θ₀‖ := hE
        show t / (2 * κ) ≤ |‖θ n E - θ₀‖ - 0|
        rw [sub_zero, abs_norm, div_le_iff₀ (by positivity)]
        linarith
      · field_simp
        ring
  -- the bad events cover the tail
  have hsub : {E : Fin n → Fin m → ℝ | t ≤ |Q E - Ls|} ⊆ S1 ∪ S2 ∪ S3 ∪ S4 := by
    intro E hE
    by_contra hcon
    simp only [Set.mem_union, not_or, hS1, hS2, hS3, hS4, Set.mem_ofPred_eq, not_le] at hcon hE
    obtain ⟨⟨⟨hd1, hd2⟩, hd3⟩, hd4⟩ := hcon
    have hBavg : (∑ i, B2 (E i)) / n ≤ M := by
      linarith [(abs_lt.1 hd2).2]
    have hpt : ∀ e, (R (θ n E) e - R θ₀ e) ^ 2 ≤ (c.L * ‖θ n E - θ₀‖) ^ 2 * B2 e := fun e => by
      have h := hlip (θ n E) θ₀ e e hd1.le (by simp)
      simp only [sub_self, norm_zero, add_zero] at h
      have h' : |R (θ n E) e - R θ₀ e| ≤ c.L * ‖θ n E - θ₀‖ * (1 + 2 * ‖e‖) ^ c.p := h.trans (le_of_eq (by ring))
      calc (R (θ n E) e - R θ₀ e) ^ 2 = |R (θ n E) e - R θ₀ e| ^ 2 := (sq_abs _).symm
        _ ≤ (c.L * ‖θ n E - θ₀‖ * (1 + 2 * ‖e‖) ^ c.p) ^ 2 := pow_le_pow_left₀ (abs_nonneg _) h' 2
        _ = _ := by rw [mul_pow, ← pow_mul, mul_comm c.p 2]
    have havg : (∑ i, (R (θ n E) (E i) - R θ₀ (E i)) ^ 2) / n ≤ (c.L * ‖θ n E - θ₀‖) ^ 2 * M := by
      calc _ ≤ (∑ i, (c.L * ‖θ n E - θ₀‖) ^ 2 * B2 (E i)) / n :=
            div_le_div_of_nonneg_right (sum_le_sum fun i _ => hpt (E i)) hn'.le
        _ = (c.L * ‖θ n E - θ₀‖) ^ 2 * ((∑ i, B2 (E i)) / n) := by rw [← mul_sum, mul_div_assoc]
        _ ≤ _ := mul_le_mul_of_nonneg_left hBavg (by positivity)
    have hmk := abs_sqrt_avg_sq_sub_le hn (fun i => R (θ n E) (E i)) (fun i => R θ₀ (E i))
    have hroot : Real.sqrt ((∑ i, (R (θ n E) (E i) - R θ₀ (E i)) ^ 2) / n) ≤ κ * ‖θ n E - θ₀‖ := by
      refine (Real.sqrt_le_sqrt havg).trans ?_
      rw [show (c.L * ‖θ n E - θ₀‖) ^ 2 * M = (κ * ‖θ n E - θ₀‖) ^ 2 by rw [mul_pow κ, hκ2]; ring,
        Real.sqrt_sq (by positivity)]
    have := abs_sub_le (Q E) (Q0 E) Ls
    linarith
  have hu : μ (S1 ∪ S2 ∪ S3 ∪ S4) ≤ μ S1 + μ S2 + μ S3 + μ S4 := by
    refine (measure_union_le _ _).trans ?_
    gcongr
    refine (measure_union_le _ _).trans ?_
    gcongr
    exact measure_union_le _ _
  have hn1 : (0 : ℝ) ≤ n := hn'.le
  have e4 : ((4 : ℝ) ^ c.p) ^ 2 = 16 ^ c.p := by
    rw [← pow_mul, mul_comm, pow_mul]
    norm_num
  rw [e4, show 2 * (2 * c.p) = 4 * c.p by ring] at h2
  refine (measure_mono hsub).trans (hu.trans ?_)
  refine (add_le_add (add_le_add (add_le_add h1 h2) h3) h4).trans ?_
  rw [← ENNReal.ofReal_add (by positivity) (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity),
    ← ENNReal.ofReal_add (by positivity) (by positivity)]
  refine ENNReal.ofReal_le_ofReal (le_of_eq ?_)
  simp only [rDiag, hκ2, hM]
  field_simp
  ring

end Diag

end TensorEngine.RatesGen
