/- The executed ops' global inequalities behind the attention sublayer's four bounds (`AttnSub.lean`), deterministic and
   global in the input:
   * RMSNorm with ε > 0 is 1/√ε-Lipschitz in the mean-square norm (`ms_rmsnorm_lip`; the derivative's eigenvalues 1/r and
     ε/r³ are at most 1/√ε), so G/√ε with a gain bounded by G; a gain change moves the output by at most the change's
     entry bound (`ms_rmsnormGain_gain`);
   * the causal softmax row is ½-oscillation Lipschitz from the scores' sup to the weights' ℓ1 (`csr_l1_osc`: the mean
     value theorem on t ↦ Σ_k σ_k p_k(a + t d), the derivative being a mean absolute deviation, at most √Var ≤ osc/2);
   * a combination Σ_j c_j w_j of vectors is at most (Σ_j |c_j|)² times their largest squared norm (`sq_comb_le`), which
     gives both the value route (c a probability row) and the probability route (c a change of rows);
   * a dot product's change (`dot_change_sq`). -/
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Topology.Algebra.Module.ModuleTopology
import TensorEngine.Proofs.TrainedAttention.Det
import TensorEngine.Proofs.TrainedDeep.Basic

open Finset

namespace TensorEngine.Rules.TrainedDeep

open Ops

/-! ### RMSNorm -/

/-- On {ms + ε ≥ q} RMSNorm scales ms by at most 1/q: ms(N(x) − N(y)) ≤ ms(x − y) / q. -/
theorem ms_rmsnorm_sub_le (n : ℕ) (eps q : ℝ) (heps : 0 ≤ eps) (hq : 0 < q) (x y : Fin n → ℝ)
    (hx : q ≤ ms n x + eps) (hy : q ≤ ms n y + eps) :
    ms n (fun i => rmsnorm eps x i - rmsnorm eps y i) ≤ ms n (fun i => x i - y i) / q := by
  set mx := ms n x
  set my := ms n y
  set mxy := (∑ i, x i * y i) / n
  have hpx : 0 < mx + eps := by linarith
  have hpy : 0 < my + eps := by linarith
  set u := 1 / Real.sqrt (mx + eps)
  set w := 1 / Real.sqrt (my + eps)
  have hu : 0 < u := one_div_pos.2 (Real.sqrt_pos.2 hpx)
  have hw : 0 < w := one_div_pos.2 (Real.sqrt_pos.2 hpy)
  have e1 : u ^ 2 * (mx + eps) = 1 := by
    simp only [u, div_pow, one_pow, Real.sq_sqrt hpx.le]
    exact one_div_mul_cancel hpx.ne'
  have e2 : w ^ 2 * (my + eps) = 1 := by
    simp only [w, div_pow, one_pow, Real.sq_sqrt hpy.le]
    exact one_div_mul_cancel hpy.ne'
  have hlhs : ms n (fun i => rmsnorm eps x i - rmsnorm eps y i) = mx * u ^ 2 - 2 * mxy * (u * w) + my * w ^ 2 := by
    have e : (fun i => rmsnorm eps x i - rmsnorm eps y i) = fun i => x i * u - y i * w := by
      funext i; simp only [rmsnorm_apply, u, w]; ring
    rw [e]
    simp only [mx, my, mxy, ms, meanSquare_eq]
    have : ∑ i, (x i * u - y i * w) ^ 2 = u ^ 2 * ∑ i, x i ^ 2 - 2 * (u * w) * ∑ i, x i * y i + w ^ 2 * ∑ i, y i ^ 2 := by
      simp only [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun i _ => by ring
    rw [this]; ring
  have hrhs : ms n (fun i => x i - y i) = mx - 2 * mxy + my := by
    simp only [mx, my, mxy, ms, meanSquare_eq]
    have : ∑ i, (x i - y i) ^ 2 = ∑ i, x i ^ 2 - 2 * ∑ i, x i * y i + ∑ i, y i ^ 2 := by
      simp only [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun i _ => by ring
    rw [this]; ring
  -- mx u² + my w² ≤ (mx + my) u w: u w X = (u − w)² (1 + ε u w)
  have key : mx * u ^ 2 + my * w ^ 2 ≤ (mx + my) * (u * w) := by
    have hid : (u * w) * ((mx + my) * (u * w) - mx * u ^ 2 - my * w ^ 2) = (u - w) ^ 2 * (1 + eps * u * w) := by
      linear_combination (w ^ 2 - u * w) * e1 + (u ^ 2 - u * w) * e2
    have h0 : (u * w) * 0 ≤ (u * w) * ((mx + my) * (u * w) - mx * u ^ 2 - my * w ^ 2) := by
      rw [hid, mul_zero]
      exact mul_nonneg (sq_nonneg _) (by have := mul_nonneg (mul_nonneg heps hu.le) hw.le; linarith)
    have := le_of_mul_le_mul_left h0 (mul_pos hu hw)
    linarith
  have huw : u * w ≤ 1 / q := by
    have h1 : u ^ 2 ≤ 1 / q := by
      rw [le_div_iff₀ hq]; nlinarith [sq_nonneg u]
    have h2 : w ^ 2 ≤ 1 / q := by
      rw [le_div_iff₀ hq]; nlinarith [sq_nonneg w]
    nlinarith [sq_nonneg (u - w)]
  have hd : 0 ≤ mx - 2 * mxy + my := hrhs ▸ ms_nonneg n _
  rw [hlhs, hrhs, div_eq_mul_one_div]
  nlinarith [mul_le_mul_of_nonneg_left huw hd]

/-- **RMSNorm is 1/√ε-Lipschitz**, globally: ms(N(x) − N(y)) ≤ ms(x − y) / ε for ε > 0. -/
theorem ms_rmsnorm_lip (n : ℕ) (eps : ℝ) (heps : 0 < eps) (x y : Fin n → ℝ) :
    ms n (fun i => rmsnorm eps x i - rmsnorm eps y i) ≤ ms n (fun i => x i - y i) / eps :=
  ms_rmsnorm_sub_le n eps eps heps.le heps x y (by linarith [ms_nonneg n x]) (by linarith [ms_nonneg n y])

/-- With a gain bounded by G: ms(N_g(x) − N_g(y)) ≤ (G² / ε) ms(x − y). -/
theorem ms_rmsnormGain_lip (n : ℕ) (eps : ℝ) (heps : 0 < eps) (g x y : Fin n → ℝ) (G : ℝ) (hg : ∀ i, |g i| ≤ G) :
    ms n (fun i => rmsnormGain eps g x i - rmsnormGain eps g y i) ≤ G ^ 2 / eps * ms n (fun i => x i - y i) := by
  have e : (fun i => rmsnormGain eps g x i - rmsnormGain eps g y i)
      = fun i => (rmsnorm eps x i - rmsnorm eps y i) * g i := by
    funext i; simp only [rmsnormGain]; ring
  rw [e]
  calc _ ≤ G ^ 2 * ms n (fun i => rmsnorm eps x i - rmsnorm eps y i) := TrainedAttn.ms_mul_le n _ g G hg
    _ ≤ G ^ 2 * (ms n (fun i => x i - y i) / eps) :=
        mul_le_mul_of_nonneg_left (ms_rmsnorm_lip n eps heps x y) (sq_nonneg G)
    _ = _ := by ring

/-- A gain change with entries at most δ moves the output by at most δ²: ms(N_g'(x) − N_g(x)) ≤ δ². -/
theorem ms_rmsnormGain_gain (n : ℕ) (eps : ℝ) (heps : 0 ≤ eps) (g g' x : Fin n → ℝ) (δ : ℝ)
    (hg : ∀ i, |g' i - g i| ≤ δ) : ms n (fun i => rmsnormGain eps g' x i - rmsnormGain eps g x i) ≤ δ ^ 2 := by
  have e : (fun i => rmsnormGain eps g' x i - rmsnormGain eps g x i) = fun i => rmsnorm eps x i * (g' i - g i) := by
    funext i; simp only [rmsnormGain]; ring
  rw [e]
  calc _ ≤ δ ^ 2 * ms n (rmsnorm eps x) := TrainedAttn.ms_mul_le n _ _ δ hg
    _ ≤ δ ^ 2 * 1 := mul_le_mul_of_nonneg_left (ms_rmsnorm_le n eps heps x) (sq_nonneg δ)
    _ = δ ^ 2 := mul_one _

/-! ### the causal softmax row -/

/-- The mean absolute deviation of d under a probability vector P whose support has d in [m, M] is at most (M − m)/2:
    (Σ P |d − d̄|)² ≤ Σ P (d − d̄)² ≤ Σ P (d − c)² ≤ ((M − m)/2)², c the midpoint. -/
theorem mad_le_half_osc {T : ℕ} (P d : Fin T → ℝ) (h0 : ∀ j, 0 ≤ P j) (h1 : ∑ j, P j = 1) (m M : ℝ) (hmM : m ≤ M)
    (hd : ∀ j, P j ≠ 0 → m ≤ d j ∧ d j ≤ M) :
    ∑ j, P j * |d j - ∑ k, P k * d k| ≤ (M - m) / 2 := by
  set db := ∑ k, P k * d k
  set c := (m + M) / 2 with hc
  have hj := TrainedAttn.attend_jensen P (fun j => |d j - db|) h0 h1
  simp only [sq_abs] at hj
  have hvar : ∑ j, P j * (d j - db) ^ 2 ≤ ∑ j, P j * (d j - c) ^ 2 := by
    have hid : ∑ j, P j * (d j - c) ^ 2 = ∑ j, P j * (d j - db) ^ 2 + (db - c) ^ 2 := by
      have : ∀ j, P j * (d j - c) ^ 2 = P j * (d j - db) ^ 2 + 2 * (db - c) * (P j * d j) - 2 * (db - c) * db * P j
          + (db - c) ^ 2 * P j := fun j => by ring
      simp only [this, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, h1]
      ring
    rw [hid]; nlinarith [sq_nonneg (db - c)]
  have hbox : ∑ j, P j * (d j - c) ^ 2 ≤ ((M - m) / 2) ^ 2 := by
    calc _ ≤ ∑ j, P j * ((M - m) / 2) ^ 2 := Finset.sum_le_sum fun j _ => by
          by_cases hP : P j = 0
          · simp [hP]
          · obtain ⟨a, b⟩ := hd j hP
            exact mul_le_mul_of_nonneg_left (by rw [hc]; nlinarith [mul_nonneg (sub_nonneg.2 a) (sub_nonneg.2 b)])
              (h0 j)
      _ = _ := by rw [← Finset.sum_mul, h1, one_mul]
  have hs : 0 ≤ ∑ j, P j * |d j - db| := Finset.sum_nonneg fun j _ => mul_nonneg (h0 j) (abs_nonneg _)
  nlinarith

/-- The causal softmax row at scores a + t d, as exponentials over the unmasked keys. -/
noncomputable def csrE {T : ℕ} (i : Fin T) (a d : Fin T → ℝ) (t : ℝ) (j : Fin T) : ℝ :=
  if j ≤ i then Real.exp (a j + t * d j) else 0

theorem csrE_nonneg {T : ℕ} (i : Fin T) (a d : Fin T → ℝ) (t : ℝ) (j : Fin T) : 0 ≤ csrE i a d t j := by
  unfold csrE; split_ifs <;> positivity

theorem csrE_sum_pos {T : ℕ} (i : Fin T) (a d : Fin T → ℝ) (t : ℝ) : 0 < ∑ j, csrE i a d t j :=
  lt_of_lt_of_le (by simp [csrE]; exact Real.exp_pos _)
    (Finset.single_le_sum (fun j _ => csrE_nonneg i a d t j) (Finset.mem_univ i))

theorem csr_eq_csrE {T : ℕ} (i : Fin T) (a d : Fin T → ℝ) (t : ℝ) (j : Fin T) :
    causalSoftmaxRow i (fun k => a k + t * d k) j = csrE i a d t j / ∑ k, csrE i a d t k := by
  rw [causalSoftmaxRow_eq]; unfold csrE; split_ifs <;> simp

theorem hasDerivAt_csrE {T : ℕ} (i : Fin T) (a d : Fin T → ℝ) (t : ℝ) (j : Fin T) :
    HasDerivAt (fun t => csrE i a d t j) (d j * csrE i a d t j) t := by
  unfold csrE
  by_cases hj : j ≤ i
  · simp only [hj, ite_true]
    have := (((hasDerivAt_id t).mul_const (d j)).const_add (a j)).exp
    simp only [id, one_mul] at this
    convert this using 1; ring
  · simp only [hj, ite_false, mul_zero]; exact hasDerivAt_const t 0

/-- **The causal softmax row is ½-oscillation Lipschitz**, globally: if the score change d lies in [m, M] on the unmasked
    keys, Σ_k |softmax_i(a + d)_k − softmax_i(a)_k| ≤ (M − m)/2. Independent of the prefix length. -/
theorem csr_l1_osc {T : ℕ} (i : Fin T) (a d : Fin T → ℝ) (m M : ℝ) (hd : ∀ j ≤ i, m ≤ d j ∧ d j ≤ M) :
    ∑ j, |causalSoftmaxRow i (fun k => a k + d k) j - causalSoftmaxRow i a j| ≤ (M - m) / 2 := by
  have hmM : m ≤ M := (hd i le_rfl).1.trans (hd i le_rfl).2
  -- P t j = softmax_i(a + t d)_j as exponentials over the sum Z t
  have hZ : ∀ t, 0 < ∑ k, csrE i a d t k := csrE_sum_pos i a d
  let P : ℝ → Fin T → ℝ := fun t j => csrE i a d t j / ∑ k, csrE i a d t k
  have h1 : causalSoftmaxRow i (fun k => a k + d k) = P 1 := by
    funext j; have := csr_eq_csrE i a d 1 j; simp only [one_mul] at this; exact this
  have h0 : causalSoftmaxRow i a = P 0 := by
    funext j; have := csr_eq_csrE i a d 0 j; simp only [zero_mul, add_zero] at this; exact this
  rw [h1, h0]
  let σ : Fin T → ℝ := fun j => if 0 ≤ P 1 j - P 0 j then 1 else -1
  have hσ : ∀ j, σ j * (P 1 j - P 0 j) = |P 1 j - P 0 j| := fun j => by
    simp only [σ]; split_ifs with h
    · rw [one_mul, abs_of_nonneg h]
    · rw [abs_of_neg (not_le.1 h)]; ring
  have hσb : ∀ j, |σ j| = 1 := fun j => by simp only [σ]; split_ifs <;> simp
  -- d/dt P t j = P t j (d_j − d̄(t)), d̄(t) = Σ_k P t k d_k
  let db : ℝ → ℝ := fun t => ∑ k, P t k * d k
  have hdb : ∀ t, db t = (∑ k, d k * csrE i a d t k) / ∑ k, csrE i a d t k := fun t => by
    simp only [db, P, Finset.sum_div]
    exact Finset.sum_congr rfl fun k _ => by ring
  have hPd : ∀ t j, HasDerivAt (fun t => P t j) (P t j * (d j - db t)) t := fun t j => by
    have hZd : HasDerivAt (fun t => ∑ k, csrE i a d t k) (∑ k, d k * csrE i a d t k) t :=
      HasDerivAt.fun_sum fun k _ => hasDerivAt_csrE i a d t k
    have := (hasDerivAt_csrE i a d t j).div hZd (hZ t).ne'
    convert this using 1
    rw [hdb]
    have := (hZ t).ne'
    simp only [P]
    field_simp
  let φ : ℝ → ℝ := fun t => ∑ j, σ j * P t j
  let φ' : ℝ → ℝ := fun t => ∑ j, σ j * (P t j * (d j - db t))
  have hφ : ∀ t, HasDerivAt φ (φ' t) t := fun t => HasDerivAt.fun_sum fun j _ => (hPd t j).const_mul (σ j)
  obtain ⟨ξ, -, hξ⟩ := exists_hasDerivAt_eq_slope φ φ' zero_lt_one
    (fun t _ => (hφ t).continuousAt.continuousWithinAt) (fun t _ => hφ t)
  have hsum : ∑ j, |P 1 j - P 0 j| = φ 1 - φ 0 := by
    simp only [φ, ← Finset.sum_sub_distrib, ← hσ]
    exact Finset.sum_congr rfl fun j _ => by ring
  rw [hsum, show φ 1 - φ 0 = (φ 1 - φ 0) / (1 - 0) by ring, ← hξ]
  -- |φ'(ξ)| ≤ Σ P |d − d̄| ≤ (M − m)/2
  have hP0 : ∀ j, 0 ≤ P ξ j := fun j => div_nonneg (csrE_nonneg i a d ξ j) (hZ ξ).le
  have hP1 : ∑ j, P ξ j = 1 := by
    simp only [P, ← Finset.sum_div]; exact div_self (hZ ξ).ne'
  have hsupp : ∀ j, P ξ j ≠ 0 → m ≤ d j ∧ d j ≤ M := fun j hj => by
    by_cases hji : j ≤ i
    · exact hd j hji
    · exact absurd (by simp [P, csrE, hji]) hj
  calc φ' ξ ≤ |φ' ξ| := le_abs_self _
    _ ≤ ∑ j, |σ j * (P ξ j * (d j - db ξ))| := Finset.abs_sum_le_sum_abs _ _
    _ = ∑ j, P ξ j * |d j - db ξ| := Finset.sum_congr rfl fun j _ => by
        rw [abs_mul, hσb, one_mul, abs_mul, abs_of_nonneg (hP0 j)]
    _ ≤ (M - m) / 2 := mad_le_half_osc (P ξ) d hP0 hP1 m M hmM hsupp

/-- The sup form: score changes at most Δ in absolute value on the unmasked keys move the row by at most Δ in ℓ1. -/
theorem csr_l1_sup {T : ℕ} (i : Fin T) (a d : Fin T → ℝ) (Δ : ℝ) (hd : ∀ j ≤ i, |d j| ≤ Δ) :
    ∑ j, |causalSoftmaxRow i (fun k => a k + d k) j - causalSoftmaxRow i a j| ≤ Δ := by
  have := csr_l1_osc i a d (-Δ) Δ fun j hj => abs_le.1 (hd j hj)
  linarith

/-! ### combinations of vectors and dot products -/

/-- **Σ_o (Σ_j c_j w_j,o)² ≤ (Σ_j |c_j|)² B** when every w_j with c_j ≠ 0 has squared norm at most B. -/
theorem sq_comb_le {T D : ℕ} (c : Fin T → ℝ) (w : Fin T → Fin D → ℝ) (B : ℝ)
    (hB : ∀ j, c j ≠ 0 → ∑ o, w j o ^ 2 ≤ B) : ∑ o, (∑ j, c j * w j o) ^ 2 ≤ (∑ j, |c j|) ^ 2 * B := by
  have hc0 : 0 ≤ ∑ j, |c j| := Finset.sum_nonneg fun j _ => abs_nonneg _
  have hcs : ∀ o, (∑ j, c j * w j o) ^ 2 ≤ (∑ j, |c j|) * ∑ j, |c j| * w j o ^ 2 := fun o => by
    have h := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin T)) (fun j => Real.sqrt |c j|)
      (fun j => Real.sqrt |c j| * |w j o|)
    have e1 : ∀ j, Real.sqrt |c j| * (Real.sqrt |c j| * |w j o|) = |c j * w j o| := fun j => by
      rw [← mul_assoc, Real.mul_self_sqrt (abs_nonneg _), abs_mul]
    have e2 : ∀ j, Real.sqrt |c j| ^ 2 = |c j| := fun j => Real.sq_sqrt (abs_nonneg _)
    have e3 : ∀ j, (Real.sqrt |c j| * |w j o|) ^ 2 = |c j| * w j o ^ 2 := fun j => by rw [mul_pow, e2, sq_abs]
    simp only [e1, e2, e3] at h
    have habs : |∑ j, c j * w j o| ≤ ∑ j, |c j * w j o| := Finset.abs_sum_le_sum_abs _ _
    calc (∑ j, c j * w j o) ^ 2 = |∑ j, c j * w j o| ^ 2 := (sq_abs _).symm
      _ ≤ (∑ j, |c j * w j o|) ^ 2 := pow_le_pow_left₀ (abs_nonneg _) habs 2
      _ ≤ _ := h
  calc ∑ o, (∑ j, c j * w j o) ^ 2 ≤ ∑ o, (∑ j, |c j|) * ∑ j, |c j| * w j o ^ 2 := Finset.sum_le_sum fun o _ => hcs o
    _ = (∑ j, |c j|) * ∑ j, |c j| * ∑ o, w j o ^ 2 := by
        rw [← Finset.mul_sum, Finset.sum_comm]; simp only [Finset.mul_sum]
    _ ≤ (∑ j, |c j|) * ∑ j, |c j| * B := by
        refine mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun j _ => ?_) hc0
        by_cases h : c j = 0
        · simp [h]
        · exact mul_le_mul_of_nonneg_left (hB j h) (abs_nonneg _)
    _ = (∑ j, |c j|) ^ 2 * B := by rw [← Finset.sum_mul]; ring

/-- A dot product's change: (⟨a', b'⟩ − ⟨a, b⟩)² ≤ 2 |a' − a|² |b'|² + 2 |a|² |b' − b|². -/
theorem dot_change_sq {D : ℕ} (a a' b b' : Fin D → ℝ) :
    (∑ o, a' o * b' o - ∑ o, a o * b o) ^ 2
      ≤ 2 * ((∑ o, (a' o - a o) ^ 2) * ∑ o, b' o ^ 2) + 2 * ((∑ o, a o ^ 2) * ∑ o, (b' o - b o) ^ 2) := by
  have e : ∑ o, a' o * b' o - ∑ o, a o * b o = ∑ o, (a' o - a o) * b' o + ∑ o, a o * (b' o - b o) := by
    rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun o _ => by ring
  rw [e]
  have h1 := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun o => a' o - a o) b'
  have h2 := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ a (fun o => b' o - b o)
  nlinarith [sq_nonneg (∑ o, (a' o - a o) * b' o - ∑ o, a o * (b' o - b o))]

end TensorEngine.Rules.TrainedDeep
