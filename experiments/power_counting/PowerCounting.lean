/- The deterministic facts behind the power-counting checker (`experiments/power_counting/balance.py`, `check`):
   the duality gap of a pairing ("proved by pairing"), one-signed sums ("same sign"), the inductive invariant of
   `kept`, and the exponent bookkeeping `v + cot + count == pairing`. Mathlib only, outside the lake roots:
   check with `cd formal && lake env lean ../experiments/power_counting/PowerCounting.lean`. -/
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Algebra.Order.Chebyshev
import Mathlib.Basic.Real.Sign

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
