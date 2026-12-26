/- The deterministic facts behind the power-counting checker (`experiments/power_counting/balance.py`, `check`):
   the duality gap of a pairing ("proved by pairing"), one-signed sums ("same sign"), the inductive invariant of
   `kept`, and the exponent bookkeeping `v + cot + count == pairing`; and the soundness of the rules by which the
   finder's search is checked (`certificate.py`, section 6). Mathlib only, outside the lake roots:
   check with `cd formal && lake env lean ../experiments/power_counting/PowerCounting.lean`. -/
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.Order.Chebyshev
import Mathlib.Algebra.Order.Field.Basic
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Basic.Real.Sign
import Mathlib.Data.Set.Lattice.Indexed
import Mathlib.Tactic.Linarith

open Finset

namespace TensorEngine.PowerCounting

/-! ### 1. The pairing bound (duality gap) -/

section Pairing

variable {W Y : Type*} [NormedAddCommGroup W] [InnerProductSpace ℝ W]
  [NormedAddCommGroup Y] [InnerProductSpace ℝ Y]

/-- The gradient g = A† δ of a linear cut A pairs with any change dW at most as |δ| |A dW|. -/
theorem pairing_le (A : W →ₗ[ℝ] Y) (δ : Y) (g : W) (hg : ∀ V, inner ℝ g V = inner ℝ δ (A V)) (dW : W) :
    |inner ℝ g dW| ≤ ‖δ‖ * ‖A dW‖ := by
  rw [hg]
  exact abs_real_inner_le_norm δ (A dW)

/-- The bilinear form: A = B(·, x), so g is the adjoint gradient of the cut V ↦ B(V, x). -/
theorem pairing_le_bilinear {X : Type*} [AddCommGroup X] [Module ℝ X] (B : W →ₗ[ℝ] X →ₗ[ℝ] Y) (x : X) (δ : Y)
    (g : W) (hg : ∀ V, inner ℝ g V = inner ℝ δ (B V x)) (dW : W) :
    |inner ℝ g dW| ≤ ‖δ‖ * ‖B dW x‖ :=
  pairing_le (B.flip x) δ g hg dW

/-- Attainment from a lower bound on the pairing: c ≤ |⟨g, dW⟩| and |δ| ≤ b give |A dW| ≥ c / b, and |A dW| ≤ a gives
    |δ| ≥ c / a. -/
theorem pairing_attains (A : W →ₗ[ℝ] Y) (δ : Y) (g : W) (hg : ∀ V, inner ℝ g V = inner ℝ δ (A V)) (dW : W)
    {a b c : ℝ} (hc : c ≤ |inner ℝ g dW|) (ha : ‖A dW‖ ≤ a) (hb : ‖δ‖ ≤ b) (ha0 : 0 < a) (hb0 : 0 < b) :
    c / b ≤ ‖A dW‖ ∧ c / a ≤ ‖δ‖ := by
  have h := hc.trans (pairing_le A δ g hg dW)
  constructor
  · rw [div_le_iff₀ hb0]
    nlinarith [norm_nonneg (A dW), norm_nonneg δ]
  · rw [div_le_iff₀ ha0]
    nlinarith [norm_nonneg (A dW), norm_nonneg δ]

/-- Zero duality gap: upper bounds a ≥ |A dW| and b ≥ |δ| with a b = |⟨g, dW⟩| are both attained. -/
theorem pairing_gap_zero (A : W →ₗ[ℝ] Y) (δ : Y) (g : W) (hg : ∀ V, inner ℝ g V = inner ℝ δ (A V)) (dW : W)
    {a b : ℝ} (ha : ‖A dW‖ ≤ a) (hb : ‖δ‖ ≤ b) (ha0 : 0 < a) (hb0 : 0 < b) (hab : a * b = |inner ℝ g dW|) :
    ‖A dW‖ = a ∧ ‖δ‖ = b := by
  obtain ⟨h1, h2⟩ := pairing_attains A δ g hg dW hab.le ha hb ha0 hb0
  rw [mul_div_assoc, div_self hb0.ne', mul_one] at h1
  rw [mul_comm, mul_div_assoc, div_self ha0.ne', mul_one] at h2
  exact ⟨le_antisymm ha h1, le_antisymm hb h2⟩

/-- The exponent reading: |⟨g, dW⟩| ≥ c N^p, |δ| ≤ C N^β and p = α + β give |A dW| ≥ (c / C) N^α. -/
theorem pairing_attains_rpow (A : W →ₗ[ℝ] Y) (δ : Y) (g : W) (hg : ∀ V, inner ℝ g V = inner ℝ δ (A V)) (dW : W)
    {N c C α β p : ℝ} (hN : 0 < N) (hC : 0 < C) (hp : p = α + β) (hc : c * N ^ p ≤ |inner ℝ g dW|)
    (hb : ‖δ‖ ≤ C * N ^ β) : c / C * N ^ α ≤ ‖A dW‖ := by
  have hNb : 0 < N ^ β := Real.rpow_pos_of_pos hN β
  have h := hc.trans (pairing_le A δ g hg dW)
  rw [hp, Real.rpow_add hN] at h
  have h' : c * N ^ α * N ^ β ≤ C * N ^ β * ‖A dW‖ := by nlinarith [norm_nonneg (A dW)]
  rw [div_mul_eq_mul_div, div_le_iff₀ hC]
  nlinarith

end Pairing

/-- The matrix case over positions: G = Σ_k δ_k x_kᵀ pairs with any D as ⟨G, D⟩² ≤ (Σ_k |δ_k|²) (Σ_k |D x_k|²). -/
theorem matrix_pairing_sq {m n K : ℕ} (δ : Fin K → Fin m → ℝ) (x : Fin K → Fin n → ℝ) (G D : Fin m → Fin n → ℝ)
    (hG : ∀ i j, G i j = ∑ k, δ k i * x k j) :
    (∑ i, ∑ j, G i j * D i j) ^ 2 ≤ (∑ k, ∑ i, δ k i ^ 2) * ∑ k, ∑ i, (∑ j, D i j * x k j) ^ 2 := by
  have e : ∑ i, ∑ j, G i j * D i j = ∑ q : Fin K × Fin m, δ q.1 q.2 * ∑ j, D q.2 j * x q.1 j := by
    rw [Fintype.sum_prod_type]
    simp_rw [hG, Finset.sum_mul, Finset.mul_sum]
    conv_rhs => rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun k _ => by ring
  rw [e]
  have h := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun q : Fin K × Fin m => δ q.1 q.2)
    (fun q => ∑ j, D q.2 j * x q.1 j)
  simpa [Fintype.sum_prod_type] using h

/-! ### 2. One-signed sums -/

/-- Summands of one sign cannot cancel: the sum's absolute value is the sum of absolute values. -/
theorem abs_sum_of_one_sign {ι : Type*} (s : Finset ι) (f : ι → ℝ) (h : (∀ i ∈ s, 0 ≤ f i) ∨ ∀ i ∈ s, f i ≤ 0) :
    |∑ i ∈ s, f i| = ∑ i ∈ s, |f i| := by
  rcases h with h | h
  · rw [abs_of_nonneg (Finset.sum_nonneg h)]
    exact Finset.sum_congr rfl fun i hi => (abs_of_nonneg (h i hi)).symm
  · rw [abs_of_nonpos (Finset.sum_nonpos h), ← Finset.sum_neg_distrib]
    exact Finset.sum_congr rfl fun i hi => (abs_of_nonpos (h i hi)).symm

/-- Products of one sign: |Σ u_i v_i| = Σ |u_i| |v_i|. -/
theorem abs_sum_mul_of_one_sign {ι : Type*} (s : Finset ι) (u v : ι → ℝ)
    (h : (∀ i ∈ s, 0 ≤ u i * v i) ∨ ∀ i ∈ s, u i * v i ≤ 0) :
    |∑ i ∈ s, u i * v i| = ∑ i ∈ s, |u i| * |v i| := by
  rw [abs_sum_of_one_sign s _ h]
  exact Finset.sum_congr rfl fun i _ => abs_mul _ _

/-- An update that is a nonnegative pointwise multiple of the gradient pairs as Σ c_i g_i² ≥ 0. -/
theorem pairing_pointwise_multiple {ι : Type*} (s : Finset ι) (g c : ι → ℝ) (hc : ∀ i ∈ s, 0 ≤ c i) :
    ∑ i ∈ s, g i * (c i * g i) = ∑ i ∈ s, c i * g i ^ 2 ∧ 0 ≤ ∑ i ∈ s, g i * (c i * g i) ∧
      |∑ i ∈ s, g i * (c i * g i)| = ∑ i ∈ s, |g i| * |c i * g i| := by
  have e : ∑ i ∈ s, g i * (c i * g i) = ∑ i ∈ s, c i * g i ^ 2 := Finset.sum_congr rfl fun i _ => by ring
  have h0 : ∀ i ∈ s, 0 ≤ g i * (c i * g i) := fun i hi => by nlinarith [hc i hi, sq_nonneg (g i)]
  exact ⟨e, Finset.sum_nonneg h0, abs_sum_mul_of_one_sign s g _ (Or.inl h0)⟩

/-- Gradient descent (c_i = c): ⟨g, c g⟩ = c |g|₂². -/
theorem pairing_gd {ι : Type*} (s : Finset ι) (g : ι → ℝ) (c : ℝ) :
    ∑ i ∈ s, g i * (c * g i) = c * ∑ i ∈ s, g i ^ 2 := by
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- Sign descent (u_i = c sign g_i, sign 0 = 0 as torch.sign): ⟨g, u⟩ = c |g|₁. -/
theorem pairing_sign {ι : Type*} (s : Finset ι) (g : ι → ℝ) (c : ℝ) :
    ∑ i ∈ s, g i * (c * Real.sign (g i)) = c * ∑ i ∈ s, |g i| := by
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rcases lt_trichotomy (g i) 0 with h | h | h
  · rw [Real.sign_of_neg h, abs_of_neg h]
    ring
  · simp [h]
  · rw [Real.sign_of_pos h, abs_of_pos h]
    ring

/-- The memoryless Adam step u_i = η g_i / (|g_i| + ε) (η, ε ≥ 0) is a nonnegative multiple of the gradient. -/
theorem pairing_adam {ι : Type*} (s : Finset ι) (g : ι → ℝ) {η ε : ℝ} (hη : 0 ≤ η) (hε : 0 ≤ ε) :
    0 ≤ ∑ i ∈ s, g i * (η * g i / (|g i| + ε)) ∧
      |∑ i ∈ s, g i * (η * g i / (|g i| + ε))| = ∑ i ∈ s, |g i| * |η * g i / (|g i| + ε)| := by
  have e : ∀ i, η * g i / (|g i| + ε) = η / (|g i| + ε) * g i := fun i => by ring
  simp_rw [e]
  obtain ⟨-, h0, h1⟩ := pairing_pointwise_multiple s g (fun i => η / (|g i| + ε))
    fun i _ => div_nonneg hη (add_nonneg (abs_nonneg _) hε)
  exact ⟨h0, h1⟩

/-! ### 3. The invariant behind `kept` -/

/-- A monotone bound map that keeps d (F d ≤ d) keeps every iterate started below d. -/
theorem iterate_le_of_monotone {α : Type*} [Preorder α] {F : α → α} (hF : Monotone F) {d : α} (hd : F d ≤ d)
    (x : ℕ → α) (h0 : x 0 ≤ d) (hx : ∀ t, x (t + 1) = F (x t)) : ∀ t, x t ≤ d := by
  intro t
  induction t with
  | zero => exact h0
  | succ t ih => exact (hx t).symm ▸ (hF ih).trans hd

/-- Steps of norm at most u accumulate to at most T u. -/
theorem accumulated_le {E : Type*} [SeminormedAddCommGroup E] (Δ : ℕ → E) {u : ℝ} (hu : ∀ t, ‖Δ t‖ ≤ u) (T : ℕ) :
    ‖∑ t ∈ range T, Δ t‖ ≤ T * u := by
  refine (norm_sum_le _ _).trans ?_
  simpa using Finset.sum_le_card_nsmul (range T) (fun t => ‖Δ t‖) u fun t _ => hu t

/-! ### 4. Exponent bookkeeping of the gap rule -/

/-- Entries of RMS at most n^a and n^b over K ≤ n^κ positions pair to at most n^(κ+a+b). -/
theorem abs_inner_le_rpow {K : ℕ} (x y : Fin K → ℝ) {n a b κ : ℝ} (hn : 0 < n) (hK : (K : ℝ) ≤ n ^ κ)
    (hx : ∑ i, x i ^ 2 ≤ K * (n ^ a) ^ 2) (hy : ∑ i, y i ^ 2 ≤ K * (n ^ b) ^ 2) :
    |∑ i, x i * y i| ≤ n ^ (κ + a + b) := by
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ x y
  have ha := Real.rpow_pos_of_pos hn a
  have hb := Real.rpow_pos_of_pos hn b
  have hK0 : (0 : ℝ) ≤ K := Nat.cast_nonneg K
  have hsq : |∑ i, x i * y i| ^ 2 ≤ (K * (n ^ a * n ^ b)) ^ 2 := by
    rw [sq_abs]
    refine hcs.trans ?_
    calc (∑ i, x i ^ 2) * ∑ i, y i ^ 2 ≤ (K * (n ^ a) ^ 2) * (K * (n ^ b) ^ 2) :=
          mul_le_mul hx hy (Finset.sum_nonneg fun i _ => sq_nonneg _) (by positivity)
      _ = (K * (n ^ a * n ^ b)) ^ 2 := by ring
  have h1 := abs_le_of_sq_le_sq' hsq (by positivity)
  rw [Real.rpow_add hn, Real.rpow_add hn, mul_assoc]
  exact h1.2.trans (mul_le_mul_of_nonneg_right hK (by positivity : (0 : ℝ) ≤ n ^ a * n ^ b))

/-- Equality at exponent level is attainment: a pairing of at least c n^(κ+a+b) with Σ y² ≤ n^κ n^(2b) forces
    Σ x² ≥ c² n^κ n^(2a), i.e. x has RMS at least c n^a over n^κ entries. -/
theorem sum_sq_ge_of_inner_ge {K : ℕ} (x y : Fin K → ℝ) {n a b κ c : ℝ} (hn : 0 < n) (hc : 0 ≤ c)
    (hxy : c * n ^ (κ + a + b) ≤ |∑ i, x i * y i|) (hy : ∑ i, y i ^ 2 ≤ n ^ κ * (n ^ b) ^ 2) :
    c ^ 2 * (n ^ κ * (n ^ a) ^ 2) ≤ ∑ i, x i ^ 2 := by
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ x y
  have hk := Real.rpow_pos_of_pos hn κ
  have ha := Real.rpow_pos_of_pos hn a
  have hb := Real.rpow_pos_of_pos hn b
  rw [Real.rpow_add hn, Real.rpow_add hn] at hxy
  have hsq : (c * (n ^ κ * n ^ a * n ^ b)) ^ 2 ≤ (∑ i, x i ^ 2) * (n ^ κ * (n ^ b) ^ 2) := by
    have h0 : 0 ≤ c * (n ^ κ * n ^ a * n ^ b) := by positivity
    calc (c * (n ^ κ * n ^ a * n ^ b)) ^ 2 ≤ |∑ i, x i * y i| ^ 2 := pow_le_pow_left₀ h0 hxy 2
      _ = (∑ i, x i * y i) ^ 2 := sq_abs _
      _ ≤ (∑ i, x i ^ 2) * ∑ i, y i ^ 2 := hcs
      _ ≤ _ := mul_le_mul_of_nonneg_left hy (Finset.sum_nonneg fun i _ => sq_nonneg _)
  have hpos : 0 < n ^ κ * (n ^ b) ^ 2 := by positivity
  have e : (c * (n ^ κ * n ^ a * n ^ b)) ^ 2 = c ^ 2 * (n ^ κ * (n ^ a) ^ 2) * (n ^ κ * (n ^ b) ^ 2) := by ring
  rw [e] at hsq
  exact le_of_mul_le_mul_right hsq hpos

/-! ### 5. Attention rules: signal pairing, spread, varies, the Adam onset, caps and floors -/

/-- x sign(x) = |x| (sign 0 = 0, as torch.sign). -/
theorem mul_sign_self (x : ℝ) : x * Real.sign x = |x| := by
  rcases lt_trichotomy x 0 with h | h | h
  · rw [Real.sign_of_neg h, abs_of_neg h]
    ring
  · simp [h]
  · rw [Real.sign_of_pos h, abs_of_pos h]
    ring

/-- A nonzero vector has a positive sum of squares. -/
theorem sum_sq_pos {κ : Type*} [Fintype κ] {c : κ → ℝ} (hc : c ≠ 0) : 0 < ∑ k, c k ^ 2 := by
  obtain ⟨k, hk⟩ := Function.ne_iff.1 hc
  have : c k ≠ 0 := by simpa using hk
  exact Finset.sum_pos' (fun k _ => sq_nonneg _) ⟨k, Finset.mem_univ _, by positivity⟩

/-- The sign step u = -lr sign(Jᵀc) of any cotangent c moves the cut by J u with ⟨-c, J u⟩ = lr |Jᵀc|₁. -/
-- justifies: `balance.check`, the signal loop, for the sign step and the linearised change: <seeded gradient,
-- update> is exact for any seed direction (other optimizers enter through the calculus's bound on the pairing)
theorem signal_pairing {κ ν : Type*} [Fintype κ] [Fintype ν] (J : κ → ν → ℝ) (c : κ → ℝ) (lr : ℝ) :
    lr * ∑ e, |∑ k, c k * J k e| = -∑ k, c k * ∑ e, J k e * (-lr * Real.sign (∑ k', c k' * J k' e)) ∧
      -∑ k, c k * ∑ e, J k e * (-lr * Real.sign (∑ k', c k' * J k' e))
        ≤ √(∑ k, c k ^ 2) * √(∑ k, (∑ e, J k e * (-lr * Real.sign (∑ k', c k' * J k' e))) ^ 2) := by
  constructor
  · simp_rw [Finset.mul_sum]
    rw [Finset.sum_comm, ← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun e _ => ?_
    rw [← mul_sign_self, Finset.sum_mul, Finset.mul_sum, ← Finset.sum_neg_distrib]
    exact Finset.sum_congr rfl fun k _ => by ring
  · have h := Real.sum_mul_le_sqrt_mul_sqrt Finset.univ (fun k => -c k)
      (fun k => ∑ e, J k e * (-lr * Real.sign (∑ k', c k' * J k' e)))
    simpa [neg_mul, Finset.sum_neg_distrib, neg_sq] using h

/-- Hence for c ≠ 0: |J u|₂ ≥ lr |Jᵀc|₁ / |c|₂. -/
-- justifies: `balance.check`, the signal loop, sign step (the change at a cut is at least the pairing over the seed)
theorem signal_pairing_lower {κ ν : Type*} [Fintype κ] [Fintype ν] (J : κ → ν → ℝ) {c : κ → ℝ} (hc : c ≠ 0)
    (lr : ℝ) :
    lr * (∑ e, |∑ k, c k * J k e|) / √(∑ k, c k ^ 2)
      ≤ √(∑ k, (∑ e, J k e * (-lr * Real.sign (∑ k', c k' * J k' e))) ^ 2) := by
  obtain ⟨h1, h2⟩ := signal_pairing J c lr
  rw [div_le_iff₀ (Real.sqrt_pos.2 (sum_sq_pos hc)), h1, mul_comm _ (√(∑ k, c k ^ 2))]
  exact h2

/-- Spread gives the kernel bound: |Jᵀc|₁ ≥ m |c|₂ for every c makes every sign step move the cut by ≥ lr m. -/
-- justifies: "spread" in `Env._lower` used by the signal loop (a seed in any direction still drives a change)
theorem spread_kernel_bound {κ ν : Type*} [Fintype κ] [Fintype ν] (J : κ → ν → ℝ) {m : ℝ} (hm : 0 ≤ m)
    (hJ : ∀ c : κ → ℝ, m * √(∑ k, c k ^ 2) ≤ ∑ e, |∑ k, c k * J k e|) {c : κ → ℝ} (hc : c ≠ 0) (lr : ℝ) :
    lr * m ≤ √(∑ k, (∑ e, J k e * (-lr * Real.sign (∑ k', c k' * J k' e))) ^ 2) := by
  rcases lt_or_ge lr 0 with hlr | hlr
  · exact (mul_nonpos_of_nonpos_of_nonneg hlr.le hm).trans (Real.sqrt_nonneg _)
  have hpos : 0 < √(∑ k, c k ^ 2) := Real.sqrt_pos.2 (sum_sq_pos hc)
  refine le_trans ?_ (signal_pairing_lower J hc lr)
  rw [mul_div_assoc]
  exact mul_le_mul_of_nonneg_left ((le_div_iff₀ hpos).2 (hJ c)) hlr

/-- A contraction over a spread axis: Σ_{r,e} |Σ_s a_{s,r} b_{s,e}| ≥ m Σ_r |a_{·,r}|₂, for ANY coefficients a. -/
-- justifies: "spread" in `Env._lower` (a contraction over s of a spread X with any Y has lo = lo(X) + lo(Y))
theorem spread_contraction {S ν R : Type*} [Fintype S] [Fintype ν] [Fintype R] (b : S → ν → ℝ) {m : ℝ}
    (hb : ∀ c : S → ℝ, m * √(∑ s, c s ^ 2) ≤ ∑ e, |∑ s, c s * b s e|) (a : S → R → ℝ) :
    m * ∑ r, √(∑ s, a s r ^ 2) ≤ ∑ r, ∑ e, |∑ s, a s r * b s e| := by
  rw [Finset.mul_sum]
  exact Finset.sum_le_sum fun r _ => hb fun s => a s r

/-- The same in mean absolute entries: ≥ m / √|S| Σ_{r,s} |a_{s,r}|. -/
-- justifies: "spread" in `Env._lower` read on mean absolute entries (the fixed |S| is a constant)
theorem spread_contraction_l1 {S ν R : Type*} [Fintype S] [Fintype ν] [Fintype R] (b : S → ν → ℝ) {m : ℝ}
    (hm : 0 ≤ m) (hb : ∀ c : S → ℝ, m * √(∑ s, c s ^ 2) ≤ ∑ e, |∑ s, c s * b s e|) (a : S → R → ℝ) :
    m / √(Fintype.card S) * ∑ r, ∑ s, |a s r| ≤ ∑ r, ∑ e, |∑ s, a s r * b s e| := by
  refine le_trans ?_ (spread_contraction b hb a)
  rw [Finset.mul_sum, Finset.mul_sum]
  refine Finset.sum_le_sum fun r _ => ?_
  have hcs := Real.sum_mul_le_sqrt_mul_sqrt Finset.univ (fun _ => (1 : ℝ)) (fun s => |a s r|)
  simp only [one_pow, one_mul, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_one, sq_abs] at hcs
  rcases (Real.sqrt_nonneg (Fintype.card S : ℝ)).eq_or_lt with h0 | hpos
  · rw [← h0, div_zero, zero_mul]
    positivity
  calc m / √(Fintype.card S) * ∑ s, |a s r| ≤ m / √(Fintype.card S) * (√(Fintype.card S) * √(∑ s, a s r ^ 2)) :=
        mul_le_mul_of_nonneg_left hcs (div_nonneg hm hpos.le)
    _ = m * √(∑ s, a s r ^ 2) := by field_simp

/-- A constant cannot cancel a varying pair: |x₁ - x₂| ≤ |x₁ + b| + |x₂ + b|. -/
-- behind "varies" in `Env._added`: a constant cancels no more than the slices' differences (that the differences
-- are large is the rule's premise: spread with c = e_s - e_t, or full rank along s)
theorem const_no_cancel (x₁ x₂ b : ℝ) : |x₁ - x₂| ≤ |x₁ + b| + |x₂ + b| := by
  refine abs_le.2 ⟨?_, ?_⟩
  · linarith [neg_abs_le (x₁ + b), le_abs_self (x₂ + b)]
  · linarith [le_abs_self (x₁ + b), neg_abs_le (x₂ + b)]

/-- Entrywise over slices: for s ≠ t, Σ_i |x_s i - x_t i| ≤ Σ_{s'} Σ_i |x_{s'} i + b i| for any b constant in s. -/
-- behind "varies" in `Env._added`: the same over all entries and slices
theorem const_no_cancel_slices {S ι : Type*} [Fintype S] [Fintype ι] [DecidableEq S] (x : S → ι → ℝ) (b : ι → ℝ)
    {s t : S} (hst : s ≠ t) : ∑ i, |x s i - x t i| ≤ ∑ s', ∑ i, |x s' i + b i| := by
  calc ∑ i, |x s i - x t i| ≤ ∑ i, |x s i + b i| + ∑ i, |x t i + b i| := by
        rw [← Finset.sum_add_distrib]
        exact Finset.sum_le_sum fun i _ => const_no_cancel _ _ _
    _ = ∑ s' ∈ {s, t}, ∑ i, |x s' i + b i| := (Finset.sum_pair (f := fun s' => ∑ i, |x s' i + b i|) hst).symm
    _ ≤ _ := Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _)
        fun _ _ _ => Finset.sum_nonneg fun _ _ => abs_nonneg _

/-- A term stands in a sum against terms of its sign and smaller ones: Σ |x_i| - Σ |s_i| ≤ Σ |x_i + y_i + s_i|
where x_i y_i ≥ 0. -/
-- behind "same sign" and "dominant" in `Env._added` (y: the terms with x's sign pattern; s: the smaller ones, whose
-- mean absolute entry is at most their root mean square; I: all entries, or those where x is large, a constant
-- fraction of them, over which the smaller terms then sum to less: which is why the sum is large wherever such a
-- term is)
theorem stands_in_sum {ι : Type*} (I : Finset ι) (x y s : ι → ℝ) (h : ∀ i ∈ I, 0 ≤ x i * y i) :
    ∑ i ∈ I, |x i| - ∑ i ∈ I, |s i| ≤ ∑ i ∈ I, |x i + y i + s i| := by
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_le_sum fun i hi => ?_
  have hxy : |x i + y i| = |x i| + |y i| := (abs_add_eq_add_abs_iff _ _).2 (mul_nonneg_iff.1 (h i hi))
  have hs := abs_sub_abs_le_abs_sub (x i + y i) (-(s i))
  rw [abs_neg, sub_neg_eq_add] at hs
  linarith [abs_nonneg (y i)]

/-- A bounded term takes at most its bound off each entry: Σ max(|a_i| - K, 0) ≤ Σ |a_i + y_i| where |y_i| ≤ K. -/
-- behind "tail" in `Env._added` (a: the Gaussian part with what is independent of it; that its excess over K keeps
-- the part's exponent, on a constant fraction of entries once its rows grow, is the rule's probabilistic half, not
-- proved here)
theorem tail_left {ι : Type*} (I : Finset ι) (a y : ι → ℝ) {K : ℝ} (hy : ∀ i ∈ I, |y i| ≤ K) :
    ∑ i ∈ I, max (|a i| - K) 0 ≤ ∑ i ∈ I, |a i + y i| := by
  refine Finset.sum_le_sum fun i hi => max_le ?_ (abs_nonneg _)
  have hs := abs_sub_abs_le_abs_sub (a i) (-(y i))
  rw [abs_neg, sub_neg_eq_add] at hs
  linarith [hy i hi]

/-- The entries of a region in slices that hold fewer than k of them number at most k - 1 a slice. -/
-- behind `inside` in `calculus.py`, a mark past a sum: the entries in all the marks of its core lie in the slices
-- that hold at least k of them, all but a share (k - 1) / |S| of all entries: none for k = 1 (a sum of fixed size:
-- the slices that hold any), as small a share as wanted for k a small fraction of |S|
theorem poor_slices_hold_little {L S : Type*} [Fintype L] [DecidableEq L] (G : Finset (L × S)) (k : ℕ) :
    (G.filter fun p => (G.filter fun q => q.1 = p.1).card < k).card ≤ (k - 1) * Fintype.card L := by
  refine (Finset.card_le_mul_card_image (f := Prod.fst) _ (k - 1) fun a ha => ?_).trans
    (Nat.mul_le_mul_left (k - 1) (Finset.card_le_univ _))
  obtain ⟨p, hp, rfl⟩ := Finset.mem_image.1 ha
  refine (Finset.card_le_card fun q hq => ?_).trans (Nat.le_sub_one_of_lt (Finset.mem_filter.1 hp).2)
  exact Finset.mem_filter.2 ⟨(Finset.mem_filter.1 (Finset.mem_filter.1 hq).1).1, (Finset.mem_filter.1 hq).2⟩

/-- So the slices that hold at least k are many: |G| ≤ (their number) |S| + (k - 1) |L|. -/
-- behind the mark `Env.mul` gives a sum: where the summands are large on a constant fraction of the entries, the
-- slices that hold a constant fraction of those are a constant fraction of the slices
theorem rich_slices_many {L S : Type*} [Fintype L] [Fintype S] [DecidableEq L] (G : Finset (L × S)) (k : ℕ) :
    G.card ≤ (Finset.univ.filter fun l : L => k ≤ (G.filter fun q => q.1 = l).card).card * Fintype.card S
      + (k - 1) * Fintype.card L := by
  rw [← Finset.card_filter_add_card_filter_not (s := G) fun p : L × S => k ≤ (G.filter fun q => q.1 = p.1).card]
  refine add_le_add ?_ ?_
  · rw [← Finset.card_univ (α := S), ← Finset.card_product]
    refine Finset.card_le_card fun p hp => ?_
    exact Finset.mem_product.2 ⟨Finset.mem_filter.2 ⟨Finset.mem_univ _, (Finset.mem_filter.1 hp).2⟩, Finset.mem_univ _⟩
  · simpa only [not_le] using poor_slices_hold_little G k

/-- A tensor times itself needs no overlap: (Σ |x_i|)² ≤ |I| Σ x_i². -/
-- behind the square in `Env._lower` (a factor times itself) and in `Env.hom` (the power 2): the mean of the squares
-- is at least the squared mean absolute entry
theorem square_mean {ι : Type*} (I : Finset ι) (x : ι → ℝ) : (∑ i ∈ I, |x i|) ^ 2 ≤ I.card * ∑ i ∈ I, x i ^ 2 := by
  simpa [sq_abs] using sq_sum_le_card_mul_sum_sq (s := I) (f := fun i => |x i|)

/-- Adam's first step u = g / (|g| + ε) pairs to at least |g|₁ m / (m + ε), m the mean |g_e| (Cauchy-Schwarz). -/
-- justifies: the pairing <g, u> of Adam as written, u = lr g / (|g| + eps), in `balance.check`: the lower bound the
-- calculus reads from "pointwise" and "same sign" (half of lr |g|_1 once eps is at most the mean |g|)
theorem adam_first_step_damping {ν : Type*} [Fintype ν] (g : ν → ℝ) {ε : ℝ} (hε : 0 < ε) :
    (∑ e, |g e|) * ((∑ e, |g e|) / Fintype.card ν) / ((∑ e, |g e|) / Fintype.card ν + ε)
      ≤ ∑ e, g e ^ 2 / (|g e| + ε) := by
  rcases (Nat.zero_le (Fintype.card ν)).eq_or_lt with h0 | hN
  · have : IsEmpty ν := Fintype.card_eq_zero_iff.1 h0.symm
    simp
  have hN' : (0 : ℝ) < Fintype.card ν := Nat.cast_pos.2 hN
  have h := Finset.sq_sum_div_le_sum_sq_div Finset.univ (fun e => |g e|)
    (g := fun e => |g e| + ε) fun e _ => by positivity
  simp only [sq_abs, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul] at h
  have hS : 0 ≤ ∑ e, |g e| := Finset.sum_nonneg fun e _ => abs_nonneg _
  have e : (∑ e, |g e|) * ((∑ e, |g e|) / Fintype.card ν) / ((∑ e, |g e|) / Fintype.card ν + ε)
      = (∑ e, |g e|) ^ 2 / (∑ e, |g e| + Fintype.card ν * ε) := by
    field_simp
  rw [e]
  exact h

/-- At ε ≤ m (the gradient at ε's scale or above) the damping costs at most half: Σ g² / (|g| + ε) ≥ |g|₁ / 2. -/
-- the same pairing, at eps at most the mean |g|
theorem adam_first_step_half {ν : Type*} [Fintype ν] (g : ν → ℝ) {ε : ℝ} (hε : 0 < ε)
    (hm : ε ≤ (∑ e, |g e|) / Fintype.card ν) : (∑ e, |g e|) / 2 ≤ ∑ e, g e ^ 2 / (|g e| + ε) := by
  refine le_trans ?_ (adam_first_step_damping g hε)
  have hS : 0 ≤ ∑ e, |g e| := Finset.sum_nonneg fun e _ => abs_nonneg _
  have hpos : 0 < (∑ e, |g e|) / Fintype.card ν + ε := by linarith
  rw [le_div_iff₀ hpos]
  nlinarith

/-- Caps through a summed product: |Σ_i a_i b_i| ≤ |I| A B. -/
-- justifies: the cap of a summed product in `Env.mul` (cap_A + cap_B + size)
theorem cap_sum_mul {I : Type*} [Fintype I] (a b : I → ℝ) {A B : ℝ} (ha : ∀ i, |a i| ≤ A) (hb : ∀ i, |b i| ≤ B) :
    |∑ i, a i * b i| ≤ Fintype.card I * A * B := by
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  have h := Finset.sum_le_card_nsmul Finset.univ (fun i => |a i * b i|) (A * B) fun i _ => by
    rw [abs_mul]
    exact mul_le_mul (ha i) (hb i) (abs_nonneg _) ((abs_nonneg _).trans (ha i))
  simpa [mul_assoc] using h

/-- Floors through a summed product: a_i ≥ A' ≥ 0 and b_i ≥ B' ≥ 0 give Σ_i a_i b_i ≥ |I| A' B'. -/
-- justifies: the floor of a summed product in `Env.mul` (floor_A + floor_B + size), for factors of one sign (the
-- only ones `Env` gives a floor), read on their absolute values
theorem floor_sum_mul {I : Type*} [Fintype I] (a b : I → ℝ) {A B : ℝ} (hA : 0 ≤ A) (hB : 0 ≤ B)
    (ha : ∀ i, A ≤ a i) (hb : ∀ i, B ≤ b i) : Fintype.card I * A * B ≤ ∑ i, a i * b i := by
  have h := Finset.card_nsmul_le_sum Finset.univ (fun i => a i * b i) (A * B) fun i _ =>
    mul_le_mul (ha i) (hb i) hB (hA.trans (ha i))
  simpa [mul_assoc] using h

/-! ### Noise: the deterministic steps of the "fresh" count for an image of independent draws -/

/-- A factor moves across the inner product: ⟨M ⊙ X, t⟩ = ⟨X, M ⊙ t⟩. -/
-- justifies: `Env.mul`, noise kept by a factor free of the draws (the vector M ⊙ t is then free of them too)
theorem noise_mask {I : Type*} [Fintype I] (M X t : I → ℝ) :
    ∑ i, (M i * X i) * t i = ∑ i, X i * (M i * t i) :=
  Finset.sum_congr rfl fun i _ => by ring

/-- The moved factor enlarges the vector by at most its cap: |M ⊙ t|² ≤ c² |t|². -/
-- justifies: the size in the same rule for a factor with an entrywise cap (the product's upper bound holds the cap);
-- a factor without one enters under the premise "delocalised", which the product's own count states
theorem noise_mask_norm {I : Type*} [Fintype I] (M t : I → ℝ) {c : ℝ} (hM : ∀ i, |M i| ≤ c) :
    ∑ i, (M i * t i) ^ 2 ≤ c ^ 2 * ∑ i, t i ^ 2 := by
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun i _ => ?_
  obtain ⟨h1, h2⟩ := abs_le.mp (hM i)
  have h := mul_nonneg (mul_nonneg (sub_nonneg.2 h2) (by linarith : (0 : ℝ) ≤ c + M i)) (sq_nonneg (t i))
  nlinarith [h]

/-- A contraction moves across: Σ_j (Σ_i X_i Y_ij) t_j = Σ_i X_i (Σ_j Y_ij t_j). -/
-- justifies: `Env.mul`, noise carried along the other factor's axes where X is noise along every summed axis (X
-- meets the vector Y t, free of X's draws, at its noise level, and |Y t|² is the sum over rows of the factor's own
-- pairings with t, bounded by its noise). Not proved here: the leaf's case (a Gaussian's inner product with an
-- independent vector, the "fresh" entry below)
theorem noise_carry {I J : Type*} [Fintype I] [Fintype J] (X : I → ℝ) (Y : I → J → ℝ) (t : J → ℝ) :
    ∑ j, (∑ i, X i * Y i j) * t j = ∑ i, X i * ∑ j, Y i j * t j := by
  simp_rw [Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring

/-- A sum pairs with a vector at most as its two parts do together. -/
-- justifies: `Env.add`, the noise of a sum: both operands are noise (from the union of their draws), or the other
-- operand's norm along the free axes is below the first's bound (`noise_small` then bounds its pairing)
theorem noise_add {I : Type*} [Fintype I] (X Y t : I → ℝ) {a b : ℝ}
    (hX : |∑ i, X i * t i| ≤ a) (hY : |∑ i, Y i * t i| ≤ b) : |∑ i, (X i + Y i) * t i| ≤ a + b := by
  have split : ∑ i, (X i + Y i) * t i = ∑ i, X i * t i + ∑ i, Y i * t i := by
    rw [← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [split]
  exact (abs_add_le _ _).trans (add_le_add hX hY)

/-- A small operand's pairing: (Σ Y t)² ≤ (Σ Y²) (Σ t²). -/
theorem noise_small {I : Type*} [Fintype I] (Y t : I → ℝ) :
    (∑ i, Y i * t i) ^ 2 ≤ (∑ i, Y i ^ 2) * ∑ i, t i ^ 2 :=
  Finset.sum_mul_sq_le_sq_mul_sq Finset.univ Y t

/-! ### Pooling: the deterministic steps of the rule "pooled" (`Env._pooled`)

A Gaussian W is read at W a, a = Σ_s p_s u_s. Given W a, the cotangent Wᵀ c is Gaussian only across a, so its
contraction with u_s is Gaussian with the size of u_s across a. Not proved here: the conditioning itself
(`gaussian_conditioning_one_sided_identity`), and that vectors with no small combination keep one across a. -/

section Pooling

variable {E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [NormedAddCommGroup F] [InnerProductSpace ℝ F]
  {S : Type*} [Fintype S]

/-- The part of x across a: x less its component along a. -/
noncomputable def across (a x : E) : E := x - (inner ℝ a x / inner ℝ a a) • a

theorem across_orthogonal {a : E} (ha : a ≠ 0) (x : E) : inner ℝ a (across a x) = 0 := by
  have h : inner ℝ a a ≠ 0 := fun h => ha (inner_self_eq_zero.mp h)
  rw [across, inner_sub_right, inner_smul_right, div_mul_cancel₀ _ h, sub_self]

/-- ⟨c, W u⟩ is the part W a fixes plus the pairing with W across a: only the second is Gaussian given W a. -/
theorem pooled_split (W : E →ₗ[ℝ] F) (c : F) (a u : E) :
    inner ℝ c (W u) = inner ℝ a u / inner ℝ a a * inner ℝ c (W a) + inner ℝ c (W (across a u)) := by
  rw [across, map_sub, map_smul, inner_sub_right, inner_smul_right]
  ring

/-- The combination that is lost is the weights': Σ_s p_s (u_s across a) = 0. -/
theorem pooled_lost (p : S → ℝ) (u : S → E) (ha : ∑ s, p s • u s ≠ 0) :
    ∑ s, p s • across (∑ s, p s • u s) (u s) = 0 := by
  have h : inner ℝ (∑ s, p s • u s) (∑ s, p s • u s) ≠ 0 := fun h => ha (inner_self_eq_zero.mp h)
  have one : ∑ s, p s * (inner ℝ (∑ s, p s • u s) (u s) / inner ℝ (∑ s, p s • u s) (∑ s, p s • u s)) = 1 := by
    simp only [← mul_div_assoc]
    rw [← Finset.sum_div, div_eq_one_iff_eq h, inner_sum]
    exact Finset.sum_congr rfl fun s _ => (inner_smul_right _ _ _).symm
  simp only [across, smul_sub, Finset.sum_sub_distrib, smul_smul]
  rw [← Finset.sum_smul, one, one_smul, sub_self]

/-- So what is left is constant along s only where it is zero, the weights being positive. -/
-- justifies: the mark "varies" on a pooled contraction (weights (1, -1) leave a constant: `selfcheck.py`)
theorem pooled_varies (p G : S → ℝ) (g : ℝ) (hp : 0 < ∑ s, p s) (lost : ∑ s, p s * G s = 0) (hG : ∀ s, G s = g) :
    g = 0 := by
  simp only [hG, ← Finset.sum_mul] at lost
  exact (mul_eq_zero.mp lost).resolve_left hp.ne'

/-- Nor with a fixed part added: where f + G is one constant along s, G is the one point f and the weights name
(which a Gaussian that is not a point misses: that last step is not proved here). -/
theorem pooled_point (p f G : S → ℝ) (t : ℝ) (hp : 0 < ∑ s, p s) (lost : ∑ s, p s * G s = 0)
    (same : ∀ s, f s + G s = t) (s : S) : G s = (∑ s, p s * f s) / (∑ s, p s) - f s := by
  have hG : ∀ s, G s = t - f s := fun s => by linarith [same s]
  simp only [hG, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul] at lost
  rw [hG s, eq_div_of_mul_eq hp.ne' (by linear_combination lost : t * ∑ s, p s = ∑ s, p s * f s)]

end Pooling

/-! ### 6. The search's proofs (`certificate.py`)

Every answer of the finder's search (`balance.best`) is accepted only with a check: a value with a point of the set
(`inside`) and a proof that `gaps` checks (`best_greatest`), "no point" with such a proof of 0 ≤ -1 (`gaps_empty`),
"unbounded" with a point and a ray (`climbs`, `climbs_sound`). The point and the ray are checked on the set as
given, the proofs on what `propagate` made of it: each of its steps is a proof with one description left open, in
which the set stays (`gaps_subset`). The rules are proved here on the semantic face (a set `F` of points, forms as
functions `X → K`). Not modelled: the substitution of the face's equations (`reduce`, `eliminate`), by which the
Python establishes each premise; and nothing generated ties `Checks` to `gaps`, of which it is a transcription by
hand. -/

section Certificate

variable {X K ι γ α : Type*} [Field K] [LinearOrder K] [IsStrictOrderedRing K]

/-- The set of a description: on the face, every row at most zero, each group in `Γ` with a live alternative at zero. -/
def Within (rows : ι → X → K) (alt : γ → α → X → K) (Γ : Set γ) (live : γ → Set α) (F : Set X) : Set X :=
  {x | x ∈ F ∧ (∀ k, rows k x ≤ 0) ∧ ∀ g ∈ Γ, ∃ i ∈ live g, alt g i x = 0}

/-- What `ceiling` checks when it returns `c`: on the face f is c plus the weighted rows, and a row is
    weighted below zero only where it is zero on the face. -/
def Ceiling (rows : ι → X → K) (F : Set X) (f : X → K) (s : Finset ι) (w : ι → K) (c : K) : Prop :=
  (∀ x ∈ F, f x = c + ∑ k ∈ s, w k * rows k x) ∧ ∀ k ∈ s, 0 ≤ w k ∨ ∀ x ∈ F, rows k x = 0

/-- `ceiling`: where the weighted rows are at most zero, f is at most the returned constant. -/
theorem ceiling_le {rows : ι → X → K} {F : Set X} {f : X → K} {s : Finset ι} {w : ι → K} {c : K}
    (h : Ceiling rows F f s w c) {x : X} (hx : x ∈ F) (hr : ∀ k ∈ s, rows k x ≤ 0) : f x ≤ c := by
  have hs : ∑ k ∈ s, w k * rows k x ≤ 0 := Finset.sum_nonpos fun k hk => by
    rcases h.2 k hk with hw | h0
    · exact mul_nonpos_of_nonneg_of_nonpos hw (hr k hk)
    · rw [h0 x hx, mul_zero]
  rw [h.1 x hx]
  linarith

variable {rows : ι → X → K} {alt : γ → α → X → K} {f : X → K} {v : K} {Γ : Set γ} {live : γ → Set α} {F : Set X}

/-- `gaps`, `("bound", weights)`: a ceiling at most v bounds f by v on the whole set. -/
theorem bound_sound {s : Finset ι} {w : ι → K} {c : K} (h : Ceiling rows F f s w c) (hv : c ≤ v) :
    ∀ x ∈ Within rows alt Γ live F, f x ≤ v :=
  fun _ hx => (ceiling_le h hx.1 fun k _ => hx.2.1 k).trans hv

omit [IsStrictOrderedRing K] in
/-- `gaps`, `("drop", g, i, j, weights, rest)`: alternative i is not needed once j, a row, is at least it. -/
theorem drop_sound [DecidableEq γ] {g : γ} {i j : α} (hij : i ≠ j) (hj : j ∈ live g) (hrow : ∃ k, alt g j = rows k)
    (hle : ∀ x ∈ F, (∀ k, rows k x ≤ 0) → alt g i x ≤ alt g j x) :
    Within rows alt Γ live F ⊆ Within rows alt Γ (Function.update live g (live g \ {i})) F := by
  rintro x ⟨hF, hr, hΓ⟩
  refine ⟨hF, hr, fun g' hg' => ?_⟩
  obtain ⟨i', hi', h0⟩ := hΓ g' hg'
  by_cases hg : g' = g
  · subst hg
    rw [Function.update_self]
    by_cases hii : i' = i
    · rw [hii] at h0
      obtain ⟨k, hk⟩ := hrow
      refine ⟨j, ⟨hj, fun h => hij (Set.mem_singleton_iff.1 h).symm⟩, le_antisymm ?_ ?_⟩
      · rw [hk]
        exact hr k
      · rw [← h0]
        exact hle x hF hr
    · exact ⟨i', ⟨hi', hii⟩, h0⟩
  · rw [Function.update_of_ne hg]
    exact ⟨i', hi', h0⟩

omit [IsStrictOrderedRing K] in
/-- `gaps`, `("split", g, branches)`: some live alternative of g is zero; each is never zero on the set or has
    f ≤ v where it is zero, with g gone. -/
theorem split_sound {g : γ} (hg : g ∈ Γ)
    (hbr : ∀ i ∈ live g, (∀ x ∈ F, (∀ k, rows k x ≤ 0) → alt g i x ≠ 0) ∨
      ∀ x ∈ Within rows alt (Γ \ {g}) live (F ∩ {x | alt g i x = 0}), f x ≤ v) :
    ∀ x ∈ Within rows alt Γ live F, f x ≤ v := by
  rintro x ⟨hF, hr, hΓ⟩
  obtain ⟨i, hi, h0⟩ := hΓ g hg
  rcases hbr i hi with hne | hsub
  · exact absurd h0 (hne x hF hr)
  · exact hsub x ⟨⟨hF, h0⟩, hr, fun g' hg' => hΓ g' hg'.1⟩

/-- The proof terms of `gaps`: `gap` is `("open",)`; `cut` stands only as a branch of a split. -/
inductive Proof (ι γ α K : Type*) where
  | gap
  | bound (s : Finset ι) (w : ι → K)
  | drop (g : γ) (i j : α) (s : Finset ι) (w : ι → K) (rest : Proof ι γ α K)
  | split (g : γ) (branch : α → Proof ι γ α K)
  | cut (s : Finset ι) (w : ι → K)

/-- A split's alternative that needs no proof: a constant other than zero on the face, or a cut. -/
def Settled (rows : ι → X → K) (alt : γ → α → X → K) (F : Set X) (g : γ) (i : α) (b : Proof ι γ α K) : Prop :=
  (∃ c ≠ 0, ∀ x ∈ F, alt g i x = c) ∨ ∃ s w c, b = .cut s w ∧ Ceiling rows F (alt g i) s w c ∧ c < 0

/-- A settled alternative is never zero on the set. -/
theorem settled_ne {g : γ} {i : α} {b : Proof ι γ α K} (h : Settled rows alt F g i b) :
    ∀ x ∈ F, (∀ k, rows k x ≤ 0) → alt g i x ≠ 0 := by
  rcases h with ⟨c, hc, he⟩ | ⟨s, w, c, -, hce, hc⟩
  · intro x hx _
    rw [he x hx]
    exact hc
  · intro x hx hr
    exact (lt_of_le_of_lt (ceiling_le hce hx fun k _ => hr k) hc).ne

/-- `gaps` as a relation: a proof checks on (Γ, live, F) and leaves the descriptions in the last index
    open; a split leaves the union over its alternatives outside `S` (the settled ones) of what their proofs leave. -/
inductive Checks [DecidableEq γ] (rows : ι → X → K) (alt : γ → α → X → K) (f : X → K) (v : K) :
    Proof ι γ α K → Set γ → (γ → Set α) → Set X → Set (Set γ × (γ → Set α) × Set X) → Prop
  | gap {Γ : Set γ} {live : γ → Set α} {F : Set X} : Checks rows alt f v .gap Γ live F {(Γ, live, F)}
  | bound {Γ : Set γ} {live : γ → Set α} {F : Set X} {s : Finset ι} {w : ι → K} (c : K) :
      Ceiling rows F f s w c → c ≤ v → Checks rows alt f v (.bound s w) Γ live F ∅
  | drop {Γ : Set γ} {live : γ → Set α} {F : Set X} {goals : Set (Set γ × (γ → Set α) × Set X)}
      {rest : Proof ι γ α K} (g : γ) (i j : α) (s : Finset ι) (w : ι → K) (c : K) :
      i ≠ j → j ∈ live g → (∃ k, alt g j = rows k) → Ceiling rows F (fun x => alt g i x - alt g j x) s w c → c ≤ 0 →
      Checks rows alt f v rest Γ (Function.update live g (live g \ {i})) F goals →
      Checks rows alt f v (.drop g i j s w rest) Γ live F goals
  | split {Γ : Set γ} {live : γ → Set α} {F : Set X} (g : γ) (branch : α → Proof ι γ α K) (S : Set α)
      (goals : α → Set (Set γ × (γ → Set α) × Set X)) : g ∈ Γ →
      (∀ i ∈ live g, i ∈ S → Settled rows alt F g i (branch i)) →
      (∀ i ∈ live g, i ∉ S → Checks rows alt f v (branch i) (Γ \ {g}) live (F ∩ {x | alt g i x = 0}) (goals i)) →
      Checks rows alt f v (.split g branch) Γ live F (⋃ i ∈ live g \ S, goals i)

/-- The docstring of `gaps`: f ≤ v on the set if it holds on the set of every description left open. -/
theorem gaps_sound [DecidableEq γ] {p : Proof ι γ α K} {goals : Set (Set γ × (γ → Set α) × Set X)}
    (h : Checks rows alt f v p Γ live F goals) :
    (∀ d ∈ goals, ∀ x ∈ Within rows alt d.1 d.2.1 d.2.2, f x ≤ v) → ∀ x ∈ Within rows alt Γ live F, f x ≤ v := by
  induction h with
  | gap => exact fun hd => hd _ rfl
  | bound c hc hv => exact fun _ => bound_sound hc hv
  | drop g i j s w c hij hj hrow hc hc0 _ ih =>
    intro hd x hx
    refine ih hd x (drop_sound hij hj hrow (fun y hy hr => ?_) hx)
    have := ceiling_le hc hy fun k _ => hr k
    linarith
  | split g branch S goals hg hS _ ih =>
    intro hd
    refine split_sound hg fun i hi => ?_
    by_cases hiS : i ∈ S
    · exact Or.inl (settled_ne (hS i hi hiS))
    · exact Or.inr (ih i hi hiS fun d hd' => hd d (Set.mem_biUnion ⟨hi, hiS⟩ hd'))

/-- A proof that leaves nothing open (`gaps` returns `[]`) bounds f by v on the whole set. -/
theorem gaps_closed [DecidableEq γ] {p : Proof ι γ α K} (h : Checks rows alt f v p Γ live F ∅) :
    ∀ x ∈ Within rows alt Γ live F, f x ≤ v :=
  gaps_sound h fun _ hd => hd.elim

/-- With f = 0 and v < 0, a proof that leaves nothing open shows the set empty. -/
theorem gaps_empty [DecidableEq γ] {p : Proof ι γ α K} (h : Checks rows alt (fun _ => 0) v p Γ live F ∅)
    (hv : v < 0) : Within rows alt Γ live F = ∅ :=
  Set.eq_empty_of_forall_notMem fun x hx => absurd (gaps_closed h x hx) (not_le.2 hv)

/-- A step of `propagate`: a proof that checks whatever f and v are and leaves one description open keeps the set
    inside that description's. Steps compose (`Set.Subset.trans`). -/
theorem gaps_subset [DecidableEq γ] {p : Proof ι γ α K} {Γ' : Set γ} {live' : γ → Set α} {F' : Set X}
    (h : ∀ (f : X → K) (v : K), Checks rows alt f v p Γ live F {(Γ', live', F')}) :
    Within rows alt Γ live F ⊆ Within rows alt Γ' live' F' := by
  classical
  intro x hx
  by_contra hne
  have hle : (if x ∈ Within rows alt Γ' live' F' then (0 : K) else 1) ≤ 0 :=
    gaps_sound (h (fun y => if y ∈ Within rows alt Γ' live' F' then 0 else 1) 0) (fun d hd y hy => by
      rw [Set.mem_singleton_iff.1 hd] at hy
      simp only [show y ∈ Within rows alt Γ' live' F' from hy, ↓reduceIte, le_refl]) x hx
  simp only [hne, ↓reduceIte] at hle
  exact absurd hle (not_le.2 zero_lt_one)

/-- A value of `best`: a point of the set as given with the value (`inside`), and a proof that leaves nothing open
    on a description the set is inside (`gaps_subset`), make it f's greatest value on the set. -/
theorem best_greatest [DecidableEq γ] {p : Proof ι γ α K} {Γ' : Set γ} {live' : γ → Set α} {F' : Set X}
    (hsub : Within rows alt Γ live F ⊆ Within rows alt Γ' live' F') (h : Checks rows alt f v p Γ' live' F' ∅)
    {x : X} (hx : x ∈ Within rows alt Γ live F) (hv : f x = v) : IsGreatest (f '' Within rows alt Γ live F) v :=
  ⟨⟨x, hx, hv⟩, fun _ ⟨y, hy, he⟩ => he ▸ gaps_closed h y (hsub hy)⟩

/-- g on the line from p along r: its value at p plus t times s (for a form, `slope` in `climbs`). -/
def Along [Add X] [SMul K X] (p r : X) (g : X → K) (s : K) : Prop :=
  ∀ t : K, g (p + t • r) = g p + t * s

/-- `climbs`: from a point where every row is at most zero, along a ray on which f grows, no row does and each
    group has an alternative that is zero and stays so, f is unbounded above on the set (no face). -/
theorem climbs_sound [Add X] [SMul K X] {p r : X} {sf : K} {sr : ι → K} (hf : Along p r f sf) (hsf : 0 < sf)
    (hr : ∀ k, rows k p ≤ 0 ∧ sr k ≤ 0 ∧ Along p r (rows k) (sr k))
    (hΓ : ∀ g ∈ Γ, ∃ i ∈ live g, alt g i p = 0 ∧ Along p r (alt g i) 0) (M : K) :
    ∃ x ∈ Within rows alt Γ live Set.univ, M < f x := by
  have ht : (0 : K) ≤ max 0 ((M - f p) / sf + 1) := le_max_left _ _
  have hM : (M - f p) / sf + 1 ≤ max 0 ((M - f p) / sf + 1) := le_max_right _ _
  refine ⟨p + max 0 ((M - f p) / sf + 1) • r, ⟨Set.mem_univ _, fun k => ?_, fun g hg => ?_⟩, ?_⟩
  · obtain ⟨h0, hs, ha⟩ := hr k
    rw [ha]
    linarith [mul_nonpos_of_nonneg_of_nonpos ht hs]
  · obtain ⟨i, hi, h0, ha⟩ := hΓ g hg
    exact ⟨i, hi, by rw [ha, h0, mul_zero, add_zero]⟩
  · rw [hf]
    have h1 : (M - f p) / sf * sf = M - f p := div_mul_cancel₀ _ hsf.ne'
    linarith [mul_le_mul_of_nonneg_right hM hsf.le]

end Certificate

/-! ### Probabilistic rules of `calculus.py`: what exists and what does not

"fresh" (`_lower`, rule "fresh": E[(W v)_i²] = σ² |v|² for W independent of v) is proved:
`linear_init_forward_identity_holds` (Proofs/Linear.lean; uncorrelated mean-zero rows independent of a random input)
and `linear_backward_random_identity_holds` (the transposed use), and the Gaussian law of W x for fixed x,
`GaussianCond.map_linear_law` (Proofs/Gaussian/Basic.lean).

"conditioned" (a matrix's first use on a side, after uses on the other side) has the exact Gaussian conditioning
lemmas `gaussian_conditioning_{one_sided,two_sided,projections,rank_one}_identity` and the adaptive forms
`adaptive_{gaussian,matrix_gaussian}_identity` (Generated/Gaussian.lean), the moment form
`fresh_weight_conditioning(_sum)_identity` (Generated/Positivity.lean; W independent of everything else), and the
first-transposed-use band `transpose_sandwich_identity` (Generated/TransposeBounds.lean: ρ|X|² ≤ |Z|² ≤ ρ(1+ρ)|X|²).
Not proved: the prototype's exact reading of it at finite size, stated here (NOT PROVED):

  theorem conditioned_first_side_lower (n m k : ℕ) (v : NNReal) (X : Matrix (Fin m) (Fin k) ℝ)
      (hX : IsUnit (Xᵀ * X).det) (φ : (Fin n → Fin k → ℝ) → Fin n → ℝ) (hφ : Measurable φ)
      (hL2 : Integrable (fun W => ∑ i, φ (fun i a => Ops.linear 1 W (Xᵀ a) i) i ^ 2) (GaussianCond.law n m v)) :
      let y := fun W => φ (fun i a => Ops.linear 1 W (Xᵀ a) i)   -- the transposed use's input, any function of W X
      v * ((m : ℝ) - k) * ∫ W, ∑ i, y W i ^ 2 ∂(GaussianCond.law n m v)
        ≤ ∫ W, ∑ j, (Ops.linearT 1 W (y W) j) ^ 2 ∂(GaussianCond.law n m v)

  Route: |Wᵀ y|² ≥ |P^⊥ Wᵀ y|² = |(W P^⊥)ᵀ y|²; W P^⊥ is independent of W X, hence of y, so the second moment is
  v |y|² trace P^⊥ = v (m - k) |y|² (`gaussian_conditioning_one_sided_identity`, then Fubini over the product law).

"gordon" (`_count`: |W v| ≤ (√fan_in + √fan_out) σ |v| for EVERY v, raw Gaussian W) has only constant-loose forms:
`VardimReal.gaussian_operator_event` (Proofs/VardimReal/Event.lean: |A u|² ≤ 64 (n_in + n_out) |u|² off an event of
probability ≤ (9 e^-8)^(n_in + n_out)), `Programs.Stability` `opNorm_bad_le` / `Rate.opNorm_fast` (square n × n,
|W/√n| ≤ 8). These give the exponent max(fan_in, fan_out)/2 the prototype charges for a non-fresh operand, with
constant 8 in place of Gordon's 1 + √(fan_out/fan_in): enough for exponents, not for constants. Not proved
(NOT PROVED, Gordon's inequality):

  theorem gordon_expected_opNorm (n m : ℕ) :
      ∫ W, ‖Matrix.toEuclideanLin (Matrix.of W)‖ ∂(GaussianCond.law n m 1) ≤ Real.sqrt n + Real.sqrt m
-/

end TensorEngine.PowerCounting
