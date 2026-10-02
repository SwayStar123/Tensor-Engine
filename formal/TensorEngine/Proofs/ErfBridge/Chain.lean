/- The continued-fraction loop over ℝ as a Möbius iteration, and its truncation error.

   The loop (`cfFrom t N p n`, from the start value p) applies f ↦ t + c_i/f, c_i = (N − i)/2, i = 0, 1, ...: it is
   `Dq (n+1) / Dq n` for the three-term sequence D_0 = 1, D_1 = p, D_{j+2} = t D_{j+1} + c_j D_j (`cfFrom_eq`).
   For two start values p, q the determinant recursion gives
     cfFrom p n − cfFrom q n = (p − q) Π_{i<n} (−c_i) / (D_n(p) D_n(q))      (`cfFrom_sub`),
   with D_n monotone in p and (t ≥ 1) in t. The exact tail ρ_N started at p = t + ρ_N reproduces t + ρ_0
   (`cfFrom_rho`), and the algorithm starts at q = t, so with 0 ≤ ρ_N ≤ (N+1)/(2t) the algorithm's value V satisfies
     |t + ρ_0 − V| ≤ ((N+1)/2) Π_{i<N} c_i / D_N(1)²                           (`cf_error`),
   D_N(1) the sequence at t = p = 1 (`Eseq`). -/
import TensorEngine.Proofs.ErfBridge.Loops
import TensorEngine.Proofs.ErfBridge.Moments

namespace TensorEngine.ErfBridge

open TensorEngine.Ops

/-- c_j = (N − j)/2. -/
noncomputable def cc (N j : ℕ) : ℝ := ((N - j : ℕ) : ℝ) / 2

lemma cc_nonneg (N j : ℕ) : 0 ≤ cc N j := by unfold cc; positivity

/-- D_0 = 1, D_1 = p, D_{j+2} = t D_{j+1} + c_j D_j. -/
noncomputable def Dq (t p : ℝ) (N : ℕ) : ℕ → ℝ
  | 0 => 1
  | 1 => p
  | j + 2 => t * Dq t p N (j + 1) + cc N j * Dq t p N j

lemma Dq_pos {t p : ℝ} (ht : 0 < t) (hp : 0 < p) (N : ℕ) (j : ℕ) : 0 < Dq t p N j ∧ 0 < Dq t p N (j + 1) := by
  induction j with
  | zero => exact ⟨by simp [Dq], by simpa [Dq] using hp⟩
  | succ j ih =>
    refine ⟨ih.2, ?_⟩
    show 0 < t * Dq t p N (j + 1) + cc N j * Dq t p N j
    have := cc_nonneg N j
    have := ih.1
    have := ih.2
    positivity

lemma cfStep_real (t : ℝ) (N : ℕ) (f : ℝ) (i : ℕ) : cfStep t N f i = t + cc N i / f := by
  simp [cfStep, cc, div_div]

/-- The loop is a ratio of consecutive terms of D. -/
theorem cfFrom_eq {t p : ℝ} (ht : 0 < t) (hp : 0 < p) (N : ℕ) (j : ℕ) :
    cfFrom t N p j = Dq t p N (j + 1) / Dq t p N j := by
  induction j with
  | zero => simp [cfFrom_zero, Dq]
  | succ j ih =>
    rw [cfFrom_succ, ih, cfStep_real]
    have h0 := (Dq_pos ht hp N j).1.ne'
    have h1 := (Dq_pos ht hp N j).2.ne'
    show _ = (t * Dq t p N (j + 1) + cc N j * Dq t p N j) / Dq t p N (j + 1)
    field_simp
    try ring

/-- The determinant recursion: D_{j+1}(p) D_j(q) − D_{j+1}(q) D_j(p) = (p − q) Π_{i<j} (−c_i). -/
theorem Dq_det (t p q : ℝ) (N : ℕ) (j : ℕ) :
    Dq t p N (j + 1) * Dq t q N j - Dq t q N (j + 1) * Dq t p N j
      = (p - q) * ∏ i ∈ Finset.range j, (-cc N i) := by
  induction j with
  | zero => simp [Dq]
  | succ j ih =>
    rw [Finset.prod_range_succ]
    have e : Dq t p N (j + 2) = t * Dq t p N (j + 1) + cc N j * Dq t p N j := rfl
    have e' : Dq t q N (j + 2) = t * Dq t q N (j + 1) + cc N j * Dq t q N j := rfl
    rw [show j + 1 + 1 = j + 2 from rfl, e, e']
    linear_combination (-cc N j) * ih

theorem cfFrom_sub {t p q : ℝ} (ht : 0 < t) (hp : 0 < p) (hq : 0 < q) (N j : ℕ) :
    cfFrom t N p j - cfFrom t N q j
      = (p - q) * (∏ i ∈ Finset.range j, (-cc N i)) / (Dq t p N j * Dq t q N j) := by
  rw [cfFrom_eq ht hp, cfFrom_eq ht hq, ← Dq_det t p q N j]
  have h1 := (Dq_pos ht hp N j).1.ne'
  have h2 := (Dq_pos ht hq N j).1.ne'
  field_simp
  try ring

lemma abs_prod_cc (N j : ℕ) : |∏ i ∈ Finset.range j, (-cc N i)| = ∏ i ∈ Finset.range j, cc N i := by
  rw [Finset.abs_prod]
  exact Finset.prod_congr rfl fun i _ => by rw [abs_neg, abs_of_nonneg (cc_nonneg N i)]

/-- D_j is nondecreasing in the start value p (for t ≥ 0). -/
lemma Dq_mono {t : ℝ} (ht : 0 ≤ t) {p q : ℝ} (hpq : q ≤ p) (N : ℕ) (j : ℕ) :
    Dq t q N j ≤ Dq t p N j ∧ Dq t q N (j + 1) ≤ Dq t p N (j + 1) := by
  induction j with
  | zero => exact ⟨by simp [Dq], by simpa [Dq] using hpq⟩
  | succ j ih =>
    refine ⟨ih.2, ?_⟩
    show t * Dq t q N (j + 1) + cc N j * Dq t q N j ≤ t * Dq t p N (j + 1) + cc N j * Dq t p N j
    have := cc_nonneg N j
    exact add_le_add (mul_le_mul_of_nonneg_left ih.2 ht) (mul_le_mul_of_nonneg_left ih.1 this)

/-- D_j(t) at p = t. -/
noncomputable def Eseq (t : ℝ) (N : ℕ) (j : ℕ) : ℝ := Dq t t N j

/-- For t ≥ 1 the sequence at p = t dominates the one at t = p = 1. -/
lemma Eseq_mono {t : ℝ} (ht : 1 ≤ t) (N : ℕ) (j : ℕ) :
    Eseq 1 N j ≤ Eseq t N j ∧ Eseq 1 N (j + 1) ≤ Eseq t N (j + 1) := by
  induction j with
  | zero => exact ⟨by simp [Eseq, Dq], by simpa [Eseq, Dq] using ht⟩
  | succ j ih =>
    refine ⟨ih.2, ?_⟩
    have h1 : 0 ≤ Eseq 1 N (j + 1) := (Dq_pos one_pos one_pos N j).2.le
    show Eseq 1 N (j + 2) ≤ Eseq t N (j + 2)
    have e : Eseq t N (j + 2) = t * Eseq t N (j + 1) + cc N j * Eseq t N j := rfl
    have e' : Eseq 1 N (j + 2) = 1 * Eseq 1 N (j + 1) + cc N j * Eseq 1 N j := rfl
    rw [e, e']
    have := cc_nonneg N j
    have h3 : 1 * Eseq 1 N (j + 1) ≤ t * Eseq t N (j + 1) :=
      mul_le_mul ht ih.2 h1 (by linarith)
    exact add_le_add h3 (mul_le_mul_of_nonneg_left ih.1 this)

/-- The exact tail started at t + ρ_N: the loop reproduces t + ρ_{N−j}. -/
theorem cfFrom_rho {t : ℝ} (ht : 0 ≤ t) (N : ℕ) (j : ℕ) (hj : j ≤ N) :
    cfFrom t N (t + rho t N) j = t + rho t (N - j) := by
  induction j with
  | zero => simp [cfFrom_zero]
  | succ j ih =>
    rw [cfFrom_succ, ih (by omega), cfStep_real]
    have hn : N - j = (N - (j + 1)) + 1 := by omega
    have hr := rho_rec t ht (N - (j + 1))
    have hpos := rho_pos t ht (N - (j + 1) + 1)
    have hrp := rho_pos t ht (N - (j + 1))
    have hc : cc N j = ((N - (j + 1) : ℕ) + 1 : ℝ) / 2 := by
      unfold cc
      have : ((N - j : ℕ) : ℝ) = ((N - (j + 1) : ℕ) : ℝ) + 1 := by exact_mod_cast hn
      rw [this]
    rw [hc, hn]
    have hden : 0 < 2 * (t + rho t (N - (j + 1) + 1)) := by linarith
    congr 1
    rw [div_div, div_eq_iff hden.ne']
    linarith

/-- ρ_N ≤ (N+1)/(2t). -/
lemma rho_le {t : ℝ} (ht : 0 < t) (N : ℕ) : rho t N ≤ ((N : ℝ) + 1) / (2 * t) := by
  have hr := rho_rec t ht.le N
  have hpos := rho_pos t ht.le (N + 1)
  have hrp := rho_pos t ht.le N
  rw [le_div_iff₀ (by positivity)]
  nlinarith [mul_pos hrp hpos]

/-- **Truncation error of the continued-fraction loop**: for t ≥ 1 and any depth N,
    |t + ρ_0 − (loop value)| ≤ ((N+1)/2) Π_{i<N} c_i / D_N(1)². -/
theorem cf_error {t : ℝ} (ht : 1 ≤ t) (N : ℕ) :
    |(t + rho t 0) - cfSt t N N| ≤ (((N : ℝ) + 1) / 2) * (∏ i ∈ Finset.range N, cc N i) / (Eseq 1 N N) ^ 2 := by
  have ht0 : 0 < t := by linarith
  have hp : 0 < t + rho t N := by have := rho_pos t ht0.le N; linarith
  have hK : t + rho t 0 = cfFrom t N (t + rho t N) N := by
    rw [cfFrom_rho ht0.le N N le_rfl]; simp
  rw [hK, cfSt, cfFrom_sub ht0 hp ht0, abs_div, abs_mul ((t + rho t N) - t), abs_prod_cc]
  have hrho0 := rho_pos t ht0.le N
  have hrle : rho t N ≤ ((N : ℝ) + 1) / 2 := by
    refine (rho_le ht0 N).trans ?_
    rw [div_le_div_iff₀ (by positivity) (by norm_num)]
    have : (0 : ℝ) ≤ N := Nat.cast_nonneg N
    nlinarith
  have habs : |(t + rho t N) - t| ≤ ((N : ℝ) + 1) / 2 := by
    rw [add_sub_cancel_left, abs_of_pos hrho0]; exact hrle
  have hD1 : 0 < Dq t t N N := (Dq_pos ht0 ht0 N N).1
  have hDp : Dq t t N N ≤ Dq t (t + rho t N) N N := (Dq_mono ht0.le (p := t + rho t N) (q := t) (by linarith) N N).1
  have hE : Eseq 1 N N ≤ Dq t t N N := (Eseq_mono ht N N).1
  have hE0 : 0 < Eseq 1 N N := (Dq_pos one_pos one_pos N N).1
  have hDpos : 0 < Dq t (t + rho t N) N N := (Dq_pos ht0 hp N N).1
  rw [abs_of_pos (mul_pos hDpos hD1)]
  have hprod : 0 ≤ ∏ i ∈ Finset.range N, cc N i := Finset.prod_nonneg fun i _ => cc_nonneg N i
  rw [div_le_div_iff₀ (mul_pos hDpos hD1) (pow_pos hE0 2)]
  have hsq : Eseq 1 N N ^ 2 ≤ Dq t (t + rho t N) N N * Dq t t N N := by
    rw [sq]
    exact mul_le_mul (hE.trans hDp) hE hE0.le hDpos.le
  exact mul_le_mul (mul_le_mul_of_nonneg_right habs hprod) hsq (sq_nonneg _)
    (mul_nonneg (by positivity) hprod)

end TensorEngine.ErfBridge
