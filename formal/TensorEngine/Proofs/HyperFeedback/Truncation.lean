import Mathlib.Analysis.SpecialFunctions.Exponential
import Mathlib.Analysis.Normed.Operator.Basic
import TensorEngine.Proofs.HyperFeedback.Expansion

/-!
# Certified truncation of the feedback expansion (p18 Theorem 11, Corollaries 3.1, 11.1)

With transport bounds `‖A_l‖ ≤ a_l` (`a_l ≥ 1`) and feedback bounds `‖B_l‖ ≤ b_l`, the coefficient of
`k` feedback passes is at most `S P λ^k / k!` (`S` the input and source sizes, `P = Π a_l`,
`λ = Σ b_l / a_l` the cumulative feedback gain), so keeping `r` passes errs by at most
`S P e^{zλ} (zλ)^{r+1}/(r+1)!`. A depth-free cutoff needs `λ` and `Σ (a_l − 1)` bounded uniformly in
depth; a fixed gate size does not give that. The RMS curve's coefficients `h_s` are determined by the
curve on any open interval of `z`.
-/

namespace TensorEngine.HyperFeedback

open Finset

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

private lemma pow_first_two_le (x y : ℝ) (hx : 0 ≤ x) (hy : 0 ≤ y) (n : ℕ) :
    x ^ n + (n : ℝ) * y * x ^ (n - 1) ≤ (x + y) ^ n := by
  cases n with
  | zero => simp
  | succ n =>
    induction n with
    | zero => simp
    | succ n ih =>
      have hxy : 0 ≤ x + y := add_nonneg hx hy
      have ih' : x ^ (n + 1) + ((n + 1 : ℕ) : ℝ) * y * x ^ n ≤ (x + y) ^ (n + 1) := by
        simpa using ih
      have hm := mul_le_mul_of_nonneg_right ih' hxy
      rw [pow_succ (x + y) (n + 1)]
      rw [pow_succ x (n + 1)]
      simp only [Nat.cast_add, Nat.cast_one, Nat.add_sub_cancel]
      rw [pow_succ x n] at hm
      have hextra : 0 ≤ (n + 1 : ℝ) * y ^ 2 * x ^ n := by positivity
      calc
        x ^ n * x * x + (↑n + 1 + 1) * y * (x ^ n * x) ≤
            (x ^ n * x + (↑n + 1) * y * x ^ n) * (x + y) := by
              nlinarith
        _ ≤ _ := by simpa using hm

private lemma one_le_prod_range (a : ℕ → ℝ) (ha : ∀ l, 1 ≤ a l) (L : ℕ) :
    1 ≤ ∏ l ∈ range L, a l := by
  induction L with
  | zero => simp
  | succ L ih =>
    rw [prod_range_succ]
    simpa using mul_le_mul ih (ha L) zero_le_one (zero_le_one.trans ih)

private lemma exponential_tail_finset (y : ℝ) (hy : 0 ≤ y) (r M : ℕ) :
    ∑ j ∈ range M, y ^ (r + 1 + j) / (r + 1 + j).factorial ≤
      Real.exp y * y ^ (r + 1) / (r + 1).factorial := by
  have hterm : ∀ j : ℕ, y ^ (r + 1 + j) / (r + 1 + j).factorial ≤
      (y ^ (r + 1) / (r + 1).factorial) * (y ^ j / j.factorial) := by
    intro j
    have hd := Nat.factorial_mul_factorial_dvd_factorial_add (r + 1) j
    have hn : (r + 1).factorial * j.factorial ≤ (r + 1 + j).factorial :=
      Nat.le_of_dvd (by positivity) hd
    rw [pow_add]
    rw [div_mul_div_comm]
    apply div_le_div_of_nonneg_left (by positivity) (by positivity)
    exact_mod_cast hn
  calc
    _ ≤ ∑ j ∈ range M,
        (y ^ (r + 1) / (r + 1).factorial) * (y ^ j / j.factorial) := by
          exact sum_le_sum fun j hj => hterm j
    _ = (y ^ (r + 1) / (r + 1).factorial) *
        ∑ j ∈ range M, y ^ j / j.factorial := by rw [mul_sum]
    _ ≤ (y ^ (r + 1) / (r + 1).factorial) * Real.exp y := by
          exact mul_le_mul_of_nonneg_left (Real.sum_le_exp_of_nonneg hy M) (by positivity)
    _ = _ := by ring

private lemma prod_le_exp_sum_sub_one (a : ℕ → ℝ) (ha : ∀ l, 1 ≤ a l) (L : ℕ) :
    ∏ l ∈ range L, a l ≤ Real.exp (∑ l ∈ range L, (a l - 1)) := by
  induction L with
  | zero => simp
  | succ L ih =>
    simp only [prod_range_succ, sum_range_succ]
    calc
      (∏ l ∈ range L, a l) * a L ≤
          Real.exp (∑ l ∈ range L, (a l - 1)) * Real.exp (a L - 1) := by
        apply mul_le_mul ih
        · simpa [sub_add_cancel] using Real.add_one_le_exp (a L - 1)
        · exact zero_le_one.trans (ha L)
        · exact (Real.exp_pos _).le
      _ = _ := by rw [← Real.exp_add]

/-- (32): the `k`-pass coefficient is at most `S P λ^k / k!`. -/
theorem feedbackCoeff_norm_le (A B : ℕ → E →L[ℝ] E) (f : ℕ → E) (x : E) (a b : ℕ → ℝ)
    (ha1 : ∀ l, 1 ≤ a l) (hA : ∀ l, ‖A l‖ ≤ a l) (hB : ∀ l, ‖B l‖ ≤ b l) (L k : ℕ) :
    ‖feedbackCoeff (fun l => (A l : E →ₗ[ℝ] E)) (fun l => (B l : E →ₗ[ℝ] E)) f x L k‖ ≤
      (‖x‖ + ∑ l ∈ range L, ‖f l‖) * (∏ l ∈ range L, a l) *
        (∑ l ∈ range L, b l / a l) ^ k / k.factorial := by
  induction L generalizing k with
  | zero =>
      cases k <;> simp [feedbackCoeff]
  | succ L ih =>
      have ha : 0 < a L := lt_of_lt_of_le zero_lt_one (ha1 L)
      have hb : 0 ≤ b L := (norm_nonneg (B L)).trans (hB L)
      let S := ‖x‖ + ∑ l ∈ range L, ‖f l‖
      let P := ∏ l ∈ range L, a l
      let q := ∑ l ∈ range L, b l / a l
      have hS : 0 ≤ S := by positivity
      have hP : 0 ≤ P := by
        apply prod_nonneg
        intro l hl
        exact zero_le_one.trans (ha1 l)
      have hq : 0 ≤ q := by
        apply sum_nonneg
        intro l hl
        exact div_nonneg ((norm_nonneg (B l)).trans (hB l)) (zero_le_one.trans (ha1 l))
      cases k with
      | zero =>
        simp only [feedbackCoeff]
        calc
          _ ≤ ‖A L‖ * ‖feedbackCoeff (fun l => (A l : E →ₗ[ℝ] E))
                (fun l => (B l : E →ₗ[ℝ] E)) f x L 0‖ + ‖f L‖ := by
              exact (norm_add_le _ _).trans
                (add_le_add (ContinuousLinearMap.le_opNorm _ _) le_rfl)
          _ ≤ a L * (S * P) + ‖f L‖ := by
              gcongr
              · exact hA L
              · simpa [S, P, q] using ih 0
          _ ≤ (‖x‖ + ∑ l ∈ range (L + 1), ‖f l‖) *
                (∏ l ∈ range (L + 1), a l) *
                (∑ l ∈ range (L + 1), b l / a l) ^ 0 / (0 : ℕ).factorial := by
              simp only [sum_range_succ, prod_range_succ, pow_zero, Nat.factorial_zero,
                Nat.cast_one, div_one]
              dsimp [S, P]
              have hP1 : 1 ≤ P := one_le_prod_range a ha1 L
              have hscale : 1 ≤ a L * P := by
                simpa using mul_le_mul (ha1 L) hP1 zero_le_one (zero_le_one.trans (ha1 L))
              have hfscale : 0 ≤ ‖f L‖ * (a L * P - 1) :=
                mul_nonneg (norm_nonneg _) (sub_nonneg.mpr hscale)
              nlinarith
      | succ k =>
        simp only [feedbackCoeff]
        have hp := pow_first_two_le q (b L / a L) hq (div_nonneg hb ha.le) (k + 1)
        have heq :
            a L * (S * P * q ^ (k + 1) / (k + 1).factorial) +
                b L * (S * P * q ^ k / k.factorial) =
              S * P * a L *
                (q ^ (k + 1) + (k + 1 : ℝ) * (b L / a L) * q ^ k) /
                (k + 1).factorial := by
          rw [Nat.factorial_succ]
          push_cast
          field_simp
        calc
          _ ≤ ‖A L‖ * ‖feedbackCoeff (fun l => (A l : E →ₗ[ℝ] E))
                  (fun l => (B l : E →ₗ[ℝ] E)) f x L (k + 1)‖ +
                ‖B L‖ * ‖feedbackCoeff (fun l => (A l : E →ₗ[ℝ] E))
                  (fun l => (B l : E →ₗ[ℝ] E)) f x L k‖ := by
              exact (norm_add_le _ _).trans
                (add_le_add (ContinuousLinearMap.le_opNorm _ _)
                  (ContinuousLinearMap.le_opNorm _ _))
          _ ≤ a L * (S * P * q ^ (k + 1) / (k + 1).factorial) +
                b L * (S * P * q ^ k / k.factorial) := by
              gcongr
              · exact hA L
              · simpa [S, P, q] using ih (k + 1)
              · exact hB L
              · simpa [S, P, q] using ih k
          _ ≤ (‖x‖ + ∑ l ∈ range (L + 1), ‖f l‖) *
                (∏ l ∈ range (L + 1), a l) *
                (∑ l ∈ range (L + 1), b l / a l) ^ (k + 1) /
                (k + 1).factorial := by
              rw [heq]
              simp only [sum_range_succ, prod_range_succ]
              rw [← add_assoc ‖x‖]
              change S * P * a L *
                    (q ^ (k + 1) + (k + 1 : ℝ) * (b L / a L) * q ^ k) /
                    (k + 1).factorial ≤
                (S + ‖f L‖) * (P * a L) * (q + b L / a L) ^ (k + 1) /
                  (k + 1).factorial
              have hPa : 0 ≤ P * a L := mul_nonneg hP ha.le
              have hpow : 0 ≤ (q + b L / a L) ^ (k + 1) := by positivity
              have hfac : 0 < ((k + 1).factorial : ℝ) := by positivity
              apply (div_le_div_iff_of_pos_right hfac).2
              calc
                S * P * a L *
                    (q ^ (k + 1) + (k + 1 : ℝ) * (b L / a L) * q ^ k)
                    ≤ (S * P * a L) * (q + b L / a L) ^ (k + 1) :=
                      mul_le_mul_of_nonneg_left (by simpa using hp)
                        (mul_nonneg (mul_nonneg hS hP) ha.le)
                _ = S * (P * a L) * (q + b L / a L) ^ (k + 1) := by ring
                _ ≤ (S + ‖f L‖) * (P * a L) * (q + b L / a L) ^ (k + 1) := by
                      apply mul_le_mul_of_nonneg_right
                      · apply mul_le_mul_of_nonneg_right
                        · exact le_add_of_nonneg_right (norm_nonneg _)
                        · exact hPa
                      · exact hpow

/-- (33): truncating after `r` feedback passes errs by at most `S P e^{zλ} (zλ)^{r+1}/(r+1)!`. -/
theorem feedback_truncation_le (A B : ℕ → E →L[ℝ] E) (f : ℕ → E) (x : E) (a b : ℕ → ℝ)
    (ha1 : ∀ l, 1 ≤ a l) (hA : ∀ l, ‖A l‖ ≤ a l) (hB : ∀ l, ‖B l‖ ≤ b l) (L r : ℕ) (z : ℝ)
    (hz : 0 ≤ z) :
    ‖feedbackState (fun l => (A l : E →ₗ[ℝ] E)) (fun l => (B l : E →ₗ[ℝ] E)) f x L z -
        ∑ k ∈ range (r + 1),
          z ^ k • feedbackCoeff (fun l => (A l : E →ₗ[ℝ] E)) (fun l => (B l : E →ₗ[ℝ] E)) f x L k‖ ≤
      (‖x‖ + ∑ l ∈ range L, ‖f l‖) * (∏ l ∈ range L, a l) *
        Real.exp (z * ∑ l ∈ range L, b l / a l) *
        (z * ∑ l ∈ range L, b l / a l) ^ (r + 1) / (r + 1).factorial := by
  let S := ‖x‖ + ∑ l ∈ range L, ‖f l‖
  let P := ∏ l ∈ range L, a l
  let q := ∑ l ∈ range L, b l / a l
  have hS : 0 ≤ S := by positivity
  have hP : 0 ≤ P := by
    exact zero_le_one.trans (one_le_prod_range a ha1 L)
  have hq : 0 ≤ q := by
    apply sum_nonneg
    intro l hl
    exact div_nonneg ((norm_nonneg (B l)).trans (hB l)) (zero_le_one.trans (ha1 l))
  have hy : 0 ≤ z * q := mul_nonneg hz hq
  by_cases hrL : r < L
  · have hle : r + 1 ≤ L + 1 := Nat.succ_le_succ hrL.le
    rw [feedbackState_eq_sum]
    rw [← sum_Ico_eq_sub _ hle]
    rw [sum_Ico_eq_sum_range]
    calc
      ‖∑ j ∈ range (L + 1 - (r + 1)),
          z ^ (r + 1 + j) • feedbackCoeff (fun l => (A l : E →ₗ[ℝ] E))
            (fun l => (B l : E →ₗ[ℝ] E)) f x L (r + 1 + j)‖
          ≤ ∑ j ∈ range (L + 1 - (r + 1)),
              z ^ (r + 1 + j) * ‖feedbackCoeff (fun l => (A l : E →ₗ[ℝ] E))
                (fun l => (B l : E →ₗ[ℝ] E)) f x L (r + 1 + j)‖ := by
            calc
              _ ≤ ∑ j ∈ range (L + 1 - (r + 1)),
                    ‖z ^ (r + 1 + j) • feedbackCoeff (fun l => (A l : E →ₗ[ℝ] E))
                      (fun l => (B l : E →ₗ[ℝ] E)) f x L (r + 1 + j)‖ :=
                  _root_.norm_sum_le _ _
              _ = _ := by simp [norm_smul, abs_of_nonneg hz]
      _ ≤ ∑ j ∈ range (L + 1 - (r + 1)),
            S * P * (z * q) ^ (r + 1 + j) / (r + 1 + j).factorial := by
          apply sum_le_sum
          intro j hj
          have hc := feedbackCoeff_norm_le A B f x a b ha1 hA hB L (r + 1 + j)
          change _ ≤ S * P * (z * q) ^ (r + 1 + j) / _
          rw [mul_pow]
          have hzpow : 0 ≤ z ^ (r + 1 + j) := pow_nonneg hz _
          convert mul_le_mul_of_nonneg_left hc hzpow using 1
          all_goals ring
      _ = S * P * ∑ j ∈ range (L + 1 - (r + 1)),
            (z * q) ^ (r + 1 + j) / (r + 1 + j).factorial := by
          calc
            _ = ∑ j ∈ range (L + 1 - (r + 1)),
                (S * P) * ((z * q) ^ (r + 1 + j) / (r + 1 + j).factorial) := by
                  apply sum_congr rfl
                  intro j hj
                  ring
            _ = _ := (mul_sum (range (L + 1 - (r + 1)))
              (fun j => (z * q) ^ (r + 1 + j) / (r + 1 + j).factorial) (S * P)).symm
      _ ≤ S * P * (Real.exp (z * q) * (z * q) ^ (r + 1) / (r + 1).factorial) := by
          exact mul_le_mul_of_nonneg_left
            (exponential_tail_finset (z * q) hy r (L + 1 - (r + 1))) (mul_nonneg hS hP)
      _ = _ := by simp [S, P, q]; ring
  · have hLr : L ≤ r := Nat.le_of_not_gt hrL
    have hsum :
        ∑ k ∈ range (r + 1), z ^ k • feedbackCoeff (fun l => (A l : E →ₗ[ℝ] E))
            (fun l => (B l : E →ₗ[ℝ] E)) f x L k =
          ∑ k ∈ range (L + 1), z ^ k • feedbackCoeff (fun l => (A l : E →ₗ[ℝ] E))
            (fun l => (B l : E →ₗ[ℝ] E)) f x L k := by
      symm
      apply sum_subset
      · exact range_mono (Nat.succ_le_succ hLr)
      · intro k hkr hkL
        have hk : L < k := by
          rw [mem_range] at hkr hkL
          omega
        simp [feedbackCoeff_eq_zero_of_lt _ _ _ _ hk]
    rw [hsum, ← feedbackState_eq_sum]
    simp only [sub_self, norm_zero]
    positivity

/-- Corollary 11.1: with `Σ (a_l − 1) ≤ A0`, `Σ b_l ≤ B0` and `S ≤ S0` the truncation error is at most
`S0 e^{A0 + z B0} (z B0)^{r+1}/(r+1)!`, uniformly in depth. -/
theorem feedback_truncation_uniform (A B : ℕ → E →L[ℝ] E) (f : ℕ → E) (x : E) (a b : ℕ → ℝ)
    (ha1 : ∀ l, 1 ≤ a l) (hA : ∀ l, ‖A l‖ ≤ a l) (hB : ∀ l, ‖B l‖ ≤ b l) (L r : ℕ) (z A0 B0 S0 : ℝ)
    (hz : 0 ≤ z) (hb0 : ∀ l, 0 ≤ b l) (hAs : ∑ l ∈ range L, (a l - 1) ≤ A0)
    (hBs : ∑ l ∈ range L, b l ≤ B0) (hS : ‖x‖ + ∑ l ∈ range L, ‖f l‖ ≤ S0) :
    ‖feedbackState (fun l => (A l : E →ₗ[ℝ] E)) (fun l => (B l : E →ₗ[ℝ] E)) f x L z -
        ∑ k ∈ range (r + 1),
          z ^ k • feedbackCoeff (fun l => (A l : E →ₗ[ℝ] E)) (fun l => (B l : E →ₗ[ℝ] E)) f x L k‖ ≤
      S0 * Real.exp (A0 + z * B0) * (z * B0) ^ (r + 1) / (r + 1).factorial := by
  let S := ‖x‖ + ∑ l ∈ range L, ‖f l‖
  let P := ∏ l ∈ range L, a l
  let q := ∑ l ∈ range L, b l / a l
  have hS0 : 0 ≤ S0 := (by positivity : 0 ≤ S).trans hS
  have hB0 : 0 ≤ B0 := by
    have : 0 ≤ ∑ l ∈ range L, b l := sum_nonneg fun l hl => hb0 l
    exact this.trans hBs
  have hq0 : 0 ≤ q := by
    apply sum_nonneg
    intro l hl
    exact div_nonneg (hb0 l) (zero_le_one.trans (ha1 l))
  have hqB : q ≤ B0 := by
    calc
      q ≤ ∑ l ∈ range L, b l := by
        apply sum_le_sum
        intro l hl
        exact div_le_self (hb0 l) (ha1 l)
      _ ≤ B0 := hBs
  have hP0 : 0 ≤ P := zero_le_one.trans (one_le_prod_range a ha1 L)
  have hPA : P ≤ Real.exp A0 := by
    calc
      P ≤ Real.exp (∑ l ∈ range L, (a l - 1)) :=
        prod_le_exp_sum_sub_one a ha1 L
      _ ≤ Real.exp A0 := Real.exp_le_exp.mpr hAs
  have hbase : 0 ≤ z * q := mul_nonneg hz hq0
  have hbase_le : z * q ≤ z * B0 := mul_le_mul_of_nonneg_left hqB hz
  calc
    _ ≤ S * P * Real.exp (z * q) * (z * q) ^ (r + 1) / (r + 1).factorial := by
      simpa [S, P, q] using feedback_truncation_le A B f x a b ha1 hA hB L r z hz
    _ ≤ S0 * Real.exp (A0 + z * B0) * (z * B0) ^ (r + 1) /
          (r + 1).factorial := by
      have hexp : P * Real.exp (z * q) ≤ Real.exp (A0 + z * B0) := by
        calc
          P * Real.exp (z * q) ≤ Real.exp A0 * Real.exp (z * B0) := by
            exact mul_le_mul hPA (Real.exp_le_exp.mpr hbase_le) (Real.exp_pos _).le
              (Real.exp_pos _).le
          _ = _ := by rw [← Real.exp_add]
      have hpow : (z * q) ^ (r + 1) ≤ (z * B0) ^ (r + 1) :=
        pow_le_pow_left₀ hbase hbase_le _
      have hfac : 0 < ((r + 1).factorial : ℝ) := by positivity
      apply (div_le_div_iff_of_pos_right hfac).2
      calc
        S * P * Real.exp (z * q) * (z * q) ^ (r + 1)
            = S * (P * Real.exp (z * q)) * (z * q) ^ (r + 1) := by ring
        _ ≤ S0 * Real.exp (A0 + z * B0) * (z * B0) ^ (r + 1) := by
          gcongr

/-- Corollary 3.1: the coefficients `h_s` of the squared RMS curve `Σ_s h_s z^s` are determined by the
curve on any nonempty open interval. -/
theorem curve_coeffs_unique (N : ℕ) (h h' : ℕ → ℝ) (lo hi : ℝ) (hlohi : lo < hi)
    (heq : ∀ z ∈ Set.Ioo lo hi, ∑ s ∈ range (N + 1), h s * z ^ s = ∑ s ∈ range (N + 1), h' s * z ^ s) :
    ∀ s ≤ N, h s = h' s := by
  let p : Polynomial ℝ := ∑ s ∈ range (N + 1), Polynomial.monomial s (h s - h' s)
  have hp_eval : ∀ z ∈ Set.Ioo lo hi, p.eval z = 0 := by
    intro z hz
    simp only [p, Polynomial.eval_finset_sum, Polynomial.eval_monomial]
    rw [sum_congr rfl]
    · rw [sum_sub_distrib]
      exact sub_eq_zero.mpr (heq z hz)
    · intro s hs
      ring
  have hp : p = 0 := by
    apply Polynomial.eq_zero_of_infinite_isRoot
    apply (Set.Ioo_infinite hlohi).mono
    intro z hz
    exact hp_eval z hz
  intro s hs
  have hc := congrArg (fun q : Polynomial ℝ => q.coeff s) hp
  have hc' : p.coeff s =
      ∑ t ∈ range (N + 1), (Polynomial.monomial t (h t - h' t)).coeff s := by
    simp [p]
  rw [hc', Polynomial.coeff_zero] at hc
  rw [sum_eq_single s] at hc
  · exact sub_eq_zero.mp (by simpa [Polynomial.coeff_monomial] using hc)
  · intro t ht hts
    simp [Polynomial.coeff_monomial, hts]
  · simp [hs]

end TensorEngine.HyperFeedback
