import Mathlib.Analysis.Real.Sqrt
import Mathlib.Basic.Real.Sign
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset

/-! Restricting pairings to sub-blocks, the damped LMOs and the max-norm witnesses. -/

open MeasureTheory ProbabilityTheory

namespace TensorEngine

open Matrix Polynomial

/-- `‖M x‖² ≤ ‖M‖_F² ‖x‖²` (Cauchy-Schwarz on each row). -/
lemma sum_sq_mulVec_le_frob {m n : ℕ} (M : Matrix (Fin m) (Fin n) ℝ) (x : Fin n → ℝ) :
    ∑ i, (M.mulVec x i) ^ 2 ≤ (∑ i, ∑ j, M i j ^ 2) * ∑ j, x j ^ 2 := by
  rw [Finset.sum_mul]
  exact Finset.sum_le_sum fun i _ => by
    simpa [Matrix.mulVec, dotProduct] using Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun j => M i j) x

/-- `∑ over k indices of a bound a²` is `(√k a)²`. -/
lemma sum_le_sqrt_mul_sq {k : ℕ} (f : Fin k → ℝ) (a : ℝ) (h : ∀ i, f i ≤ a ^ 2) :
    ∑ i, f i ≤ (Real.sqrt k * a) ^ 2 := by
  rw [mul_pow, Real.sq_sqrt (Nat.cast_nonneg k)]
  calc ∑ i, f i ≤ ∑ _i : Fin k, a ^ 2 := Finset.sum_le_sum fun i _ => h i
    _ = k * a ^ 2 := by simp [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]

/-- The pairing over the columns of a matrix supported on `e`'s range is the pairing of the restrictions. -/
lemma pair_restrict {m n w : ℕ} (e : Fin w → Fin n) (he : Function.Injective e)
    (G X : Matrix (Fin m) (Fin n) ℝ) (hG : ∀ i j, j ∉ Set.range e → G i j = 0) :
    ∑ i, ∑ j, G i j * X i j
      = ∑ i, ∑ j', (G.submatrix id e) i j' * (X.submatrix id e) i j' := by
  refine Finset.sum_congr rfl fun i _ => ?_
  symm
  exact Fintype.sum_of_injective e he _ _ (fun j hj => by rw [hG i j hj, zero_mul]) (fun j' => rfl)

lemma sum_parts {K m n : ℕ} (w : Fin K → ℕ) (e : ∀ k, Fin (w k) → Fin n)
    (he : ∀ k, Function.Injective (e k)) (G : Fin K → Matrix (Fin m) (Fin n) ℝ)
    (nrm : ∀ k, Matrix (Fin m) (Fin (w k)) ℝ → ℝ) (d : Fin K → ℝ) (X : Matrix (Fin m) (Fin n) ℝ)
    (hG : ∀ k i j, j ∉ Set.range (e k) → G k i j = 0)
    (hd : ∀ k (Z : Matrix (Fin m) (Fin (w k)) ℝ), nrm k Z ≤ 1 →
      ∑ i, ∑ j, ((G k).submatrix id (e k)) i j * Z i j ≤ d k)
    (hX : ∀ k, nrm k (X.submatrix id (e k)) ≤ 1) :
    ∑ i, ∑ j, (∑ k, G k i j) * X i j ≤ ∑ k, d k := by
  calc ∑ i, ∑ j, (∑ k, G k i j) * X i j = ∑ k, ∑ i, ∑ j, G k i j * X i j := by
        simp only [Finset.sum_mul]
        calc ∑ i, ∑ j, ∑ k, G k i j * X i j = ∑ i, ∑ k, ∑ j, G k i j * X i j :=
              Finset.sum_congr rfl fun i _ => Finset.sum_comm
          _ = _ := Finset.sum_comm
    _ ≤ ∑ k, d k := Finset.sum_le_sum fun k _ => by
        rw [pair_restrict (e k) (he k) (G k) X (hG k)]
        exact hd k _ (hX k)

/-- Cauchy-Schwarz at a scale: `a ‖d‖ ≤ 1` gives `⟨h, d⟩ ≤ ‖h‖ / a`. -/
lemma dot_le_scaled {k : ℕ} (h d : Fin k → ℝ) (a : ℝ) (ha : 0 < a) (hd : a ^ 2 * ∑ i, d i ^ 2 ≤ 1) :
    ∑ i, h i * d i ≤ Real.sqrt (∑ i, h i ^ 2) / a := by
  refine (Real.sum_mul_le_sqrt_mul_sqrt Finset.univ h d).trans ?_
  rw [le_div_iff₀ ha, mul_assoc, mul_comm _ a]
  refine mul_le_of_le_one_right (Real.sqrt_nonneg _) ?_
  rw [← Real.sqrt_sq ha.le, ← Real.sqrt_mul (sq_nonneg _), Real.sqrt_le_one]
  exact hd

lemma pair_le_cols {m n : ℕ} (H D : Matrix (Fin m) (Fin n) ℝ) (a : ℝ) (ha : 0 < a)
    (hD : ∀ j, a ^ 2 * ∑ i, D i j ^ 2 ≤ 1) :
    ∑ i, ∑ j, H i j * D i j ≤ (∑ j, Real.sqrt (∑ i, H i j ^ 2)) / a := by
  rw [Finset.sum_comm, Finset.sum_div]
  exact Finset.sum_le_sum fun j _ => dot_le_scaled (fun i => H i j) (fun i => D i j) a ha (hD j)

lemma pair_le_rows {m n : ℕ} (H D : Matrix (Fin m) (Fin n) ℝ) (a : ℝ) (ha : 0 < a)
    (hD : ∀ i, a ^ 2 * ∑ j, D i j ^ 2 ≤ 1) :
    ∑ i, ∑ j, H i j * D i j ≤ (∑ i, Real.sqrt (∑ j, H i j ^ 2)) / a := by
  rw [Finset.sum_div]
  exact Finset.sum_le_sum fun i _ => dot_le_scaled (fun j => H i j) (fun j => D i j) a ha (hD i)

/-- The rescaled step: in `P` (a set closed under nonnegative scaling: all matrices, or a tangent space), in every
ball, and, for `D` a `(1 - γ)`-maximiser over `P` in its own ball, within `max 1 C` of that (`C ≤ 1`: no loss). -/
lemma max_norm_rescale {K m n : ℕ} (nrm : Fin K → Matrix (Fin m) (Fin n) ℝ → ℝ) (k : Fin K) (C γ : ℝ)
    (G D : Matrix (Fin m) (Fin n) ℝ) (P : Matrix (Fin m) (Fin n) ℝ → Prop)
    (hP : ∀ (t : ℝ) X, P X → 0 ≤ t → P (t • X))
    (hhom : ∀ j (t : ℝ) X, 0 ≤ t → nrm j (t • X) = t * nrm j X) (hnn : ∀ j X, 0 ≤ nrm j X)
    (hPD : P D) (hk : nrm k D ≤ 1)
    (hopt : ∀ X, P X → nrm k X ≤ 1 → (1 - γ) * ∑ i, ∑ j, G i j * X i j ≤ ∑ i, ∑ j, G i j * D i j)
    (hC : ∀ j X, P X → nrm j X ≤ C * nrm k X) (s : ℝ)
    (hs : s = max 1 (Finset.univ.sup' ⟨k, Finset.mem_univ k⟩ fun j => nrm j D)) :
    P (s⁻¹ • D) ∧ (∀ j, nrm j (s⁻¹ • D) ≤ 1) ∧
    (∀ X, P X → (∀ j, nrm j X ≤ 1) →
      (1 - γ) * (∑ i, ∑ j, G i j * X i j) / max 1 C ≤ ∑ i, ∑ j, G i j * (s⁻¹ • D) i j) ∧
    (C ≤ 1 → s = 1 ∧ (∀ j, nrm j D ≤ 1) ∧
      ∀ X, P X → (∀ j, nrm j X ≤ 1) → (1 - γ) * ∑ i, ∑ j, G i j * X i j ≤ ∑ i, ∑ j, G i j * D i j) := by
  have hspos : 0 < s := by rw [hs]; exact lt_of_lt_of_le one_pos (le_max_left _ _)
  have hjD : ∀ j, nrm j D ≤ C * nrm k D := fun j => hC j D hPD
  have hCk : C * nrm k D ≤ max 1 C := by
    rcases le_or_gt 0 C with h | h
    · exact (mul_le_of_le_one_right h hk).trans (le_max_right _ _)
    · exact (mul_nonpos_of_nonpos_of_nonneg h.le (hnn k D) |>.trans (by norm_num)).trans (le_max_left _ _)
  have hsM : s ≤ max 1 C := by
    rw [hs]
    exact max_le (le_max_left _ _) (Finset.sup'_le _ _ fun j _ => (hjD j).trans hCk)
  have hsup : ∀ j, nrm j D ≤ s := fun j => by
    rw [hs]; exact (Finset.le_sup' (fun j => nrm j D) (Finset.mem_univ j)).trans (le_max_right _ _)
  refine ⟨hP _ D hPD (inv_nonneg.2 hspos.le), fun j => ?_, fun X hXP hX => ?_, fun hC1 => ?_⟩
  · rw [hhom j _ D (inv_nonneg.2 hspos.le)]
    calc s⁻¹ * nrm j D ≤ s⁻¹ * s := mul_le_mul_of_nonneg_left (hsup j) (inv_nonneg.2 hspos.le)
      _ = 1 := inv_mul_cancel₀ hspos.ne'
  · have hMpos : 0 < max 1 C := lt_of_lt_of_le one_pos (le_max_left _ _)
    have hv : 0 ≤ ∑ i, ∑ j, G i j * D i j := by
      have h0 := hopt 0 (by simpa using hP 0 D hPD le_rfl) (by
        have := hhom k 0 D le_rfl
        rw [zero_smul, zero_mul] at this
        rw [this]; exact zero_le_one)
      simpa using h0
    have hx := hopt X hXP (hX k)
    have e : ∑ i, ∑ j, G i j * (s⁻¹ • D) i j = s⁻¹ * ∑ i, ∑ j, G i j * D i j := by
      simp only [Matrix.smul_apply, smul_eq_mul, Finset.mul_sum]
      exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
    rw [e, ← div_eq_inv_mul]
    calc (1 - γ) * (∑ i, ∑ j, G i j * X i j) / max 1 C ≤ (∑ i, ∑ j, G i j * D i j) / max 1 C :=
          div_le_div_of_nonneg_right hx hMpos.le
      _ ≤ (∑ i, ∑ j, G i j * D i j) / s := div_le_div_of_nonneg_left hv hspos hsM
  · have hD1 : ∀ j, nrm j D ≤ 1 := fun j => by
      refine (hjD j).trans ?_
      rcases le_or_gt 0 C with h | h
      · exact (mul_le_of_le_one_right h hk).trans hC1
      · exact (mul_nonpos_of_nonpos_of_nonneg h.le (hnn k D)).trans zero_le_one
    refine ⟨?_, hD1, fun X hXP hX => hopt X hXP (hX k)⟩
    rw [hs]
    exact max_eq_left (Finset.sup'_le _ _ fun j _ => hD1 j)

/-- The case `P = True`, `γ = 0` of `max_norm_rescale`: the plain step of an exact maximiser. -/
example {K m n : ℕ} (nrm : Fin K → Matrix (Fin m) (Fin n) ℝ → ℝ) (k : Fin K) (C : ℝ) (G D : Matrix (Fin m) (Fin n) ℝ)
    (hhom : ∀ j (t : ℝ) X, 0 ≤ t → nrm j (t • X) = t * nrm j X) (hnn : ∀ j X, 0 ≤ nrm j X) (hk : nrm k D ≤ 1)
    (hopt : ∀ X, nrm k X ≤ 1 → ∑ i, ∑ j, G i j * X i j ≤ ∑ i, ∑ j, G i j * D i j)
    (hC : ∀ j X, nrm j X ≤ C * nrm k X) (s : ℝ)
    (hs : s = max 1 (Finset.univ.sup' ⟨k, Finset.mem_univ k⟩ fun j => nrm j D)) :
    (∀ j, nrm j (s⁻¹ • D) ≤ 1) ∧
    (∀ X, (∀ j, nrm j X ≤ 1) → (∑ i, ∑ j, G i j * X i j) / max 1 C ≤ ∑ i, ∑ j, G i j * (s⁻¹ • D) i j) ∧
    (C ≤ 1 → s = 1 ∧ (∀ j, nrm j D ≤ 1) ∧
      ∀ X, (∀ j, nrm j X ≤ 1) → ∑ i, ∑ j, G i j * X i j ≤ ∑ i, ∑ j, G i j * D i j) := by
  obtain ⟨_, h1, h2, h3⟩ := max_norm_rescale nrm k C 0 G D (fun _ => True) (fun _ _ _ _ => trivial) hhom hnn
    trivial hk (fun X _ hX => by simpa using hopt X hX) (fun j X _ => hC j X) s hs
  refine ⟨h1, fun X hX => by simpa using h2 X trivial hX, fun h => ?_⟩
  obtain ⟨e, d, o⟩ := h3 h
  exact ⟨e, d, fun X hX => by simpa using o X trivial hX⟩

lemma pair_le_rows_ball {m n : ℕ} (X B : Matrix (Fin m) (Fin n) ℝ) (r : ℝ) (hr : 0 ≤ r)
    (hB : ∀ i, ∑ j, B i j ^ 2 ≤ r ^ 2) :
    ∑ i, ∑ j, X i j * B i j ≤ r * ∑ i, Real.sqrt (∑ j, X i j ^ 2) := by
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun i _ => ?_
  have hX : 0 ≤ ∑ j, X i j ^ 2 := Finset.sum_nonneg fun j _ => sq_nonneg _
  have cs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun j => X i j) (fun j => B i j)
  calc ∑ j, X i j * B i j ≤ |∑ j, X i j * B i j| := le_abs_self _
    _ = Real.sqrt ((∑ j, X i j * B i j) ^ 2) := (Real.sqrt_sq_eq_abs _).symm
    _ ≤ Real.sqrt ((∑ j, X i j ^ 2) * r ^ 2) :=
        Real.sqrt_le_sqrt (cs.trans (mul_le_mul_of_nonneg_left (hB i) hX))
    _ = r * Real.sqrt (∑ j, X i j ^ 2) := by
        rw [Real.sqrt_mul hX, Real.sqrt_sq hr, mul_comm]

/-- A vector's damped normalisation: its pairing and its norm. -/
lemma damped_vec {k : ℕ} (f : Fin k → ℝ) (r eps : ℝ) (heps : 0 ≤ eps) :
    ∑ j, f j * (r * (f j / (Real.sqrt (∑ j', f j' ^ 2) + eps)))
        = r * (Real.sqrt (∑ j, f j ^ 2) ^ 2 / (Real.sqrt (∑ j, f j ^ 2) + eps)) ∧
      ∑ j, (r * (f j / (Real.sqrt (∑ j', f j' ^ 2) + eps))) ^ 2 ≤ r ^ 2 := by
  set N := Real.sqrt (∑ j, f j ^ 2)
  have hN0 : 0 ≤ N := Real.sqrt_nonneg _
  have hsq : N ^ 2 = ∑ j, f j ^ 2 := Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)
  constructor
  · have : ∑ j, f j * (r * (f j / (N + eps))) = r / (N + eps) * ∑ j, f j ^ 2 := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun j _ => by ring
    rw [this, ← hsq]
    ring
  · have : ∑ j, (r * (f j / (N + eps))) ^ 2 = r ^ 2 * (N ^ 2 / (N + eps) ^ 2) := by
      rw [hsq, Finset.sum_div, Finset.mul_sum]
      exact Finset.sum_congr rfl fun j _ => by rw [mul_pow, div_pow]
    rw [this]
    refine mul_le_of_le_one_right (sq_nonneg r) (div_le_one_of_le₀ ?_ (sq_nonneg _))
    exact pow_le_pow_left₀ hN0 (by linarith) 2

/-- A damped line's share: `N² / (N + eps) = N - eps · N / (N + eps)`, and `0 ≤ eps · N / (N + eps) ≤ N`. -/
lemma damped_share (N eps : ℝ) (hN : 0 ≤ N) (heps : 0 ≤ eps) :
    N ^ 2 / (N + eps) = N - eps * (N / (N + eps)) ∧ 0 ≤ eps * (N / (N + eps)) ∧ eps * (N / (N + eps)) ≤ N := by
  have e : N ^ 2 / (N + eps) = N - eps * (N / (N + eps)) := by
    rcases (add_nonneg hN heps).eq_or_lt with h | h
    · have hN0 : N = 0 := by linarith
      simp [hN0]
    · field_simp
      ring
  refine ⟨e, by positivity, ?_⟩
  have : 0 ≤ N ^ 2 / (N + eps) := by positivity
  linarith

/-- The own step of a row ball damped by `eps`: in the ball, `⟨X, L⟩ = (1 - γ) r Σ N_i` exactly, a
`(1 - γ)`-maximiser over the ball, `γ ≤ k eps / Σ N_i` (`k` nonzero rows) and `γ ≤ eps / (μ + eps)` when every
nonzero row has norm at least `μ`, with the maximiser at that bound too. -/
lemma damped_rows {m n : ℕ} (X L : Matrix (Fin m) (Fin n) ℝ) (r eps γ : ℝ) (hr : 0 ≤ r) (heps : 0 ≤ eps)
    (hL : ∀ i j, L i j = r * (X i j / (Real.sqrt (∑ j', X i j' ^ 2) + eps)))
    (hγ : γ = eps * (∑ i, Real.sqrt (∑ j, X i j ^ 2) / (Real.sqrt (∑ j, X i j ^ 2) + eps))
      / (∑ i, Real.sqrt (∑ j, X i j ^ 2))) :
    (∀ i, ∑ j, L i j ^ 2 ≤ r ^ 2) ∧
    ∑ i, ∑ j, X i j * L i j = (1 - γ) * (r * (∑ i, Real.sqrt (∑ j, X i j ^ 2))) ∧
    (∀ B : Matrix (Fin m) (Fin n) ℝ, (∀ i, ∑ j, B i j ^ 2 ≤ r ^ 2) →
      (1 - γ) * (∑ i, ∑ j, X i j * B i j) ≤ ∑ i, ∑ j, X i j * L i j) ∧
    γ ≤ eps * ((Finset.univ.filter (fun i => ∑ j, X i j ^ 2 ≠ 0)).card : ℝ) / (∑ i, Real.sqrt (∑ j, X i j ^ 2)) ∧
    ∀ μ : ℝ, 0 < μ → (∀ i, ∑ j, X i j ^ 2 = 0 ∨ μ ≤ Real.sqrt (∑ j, X i j ^ 2)) → γ ≤ eps / (μ + eps) ∧
      ∀ B : Matrix (Fin m) (Fin n) ℝ, (∀ i, ∑ j, B i j ^ 2 ≤ r ^ 2) →
        (1 - eps / (μ + eps)) * (∑ i, ∑ j, X i j * B i j) ≤ ∑ i, ∑ j, X i j * L i j := by
  have h : ∀ i, ∑ j, X i j * L i j = r * (Real.sqrt (∑ j, X i j ^ 2) ^ 2 / (Real.sqrt (∑ j, X i j ^ 2) + eps)) ∧
      ∑ j, L i j ^ 2 ≤ r ^ 2 := fun i => by
    simp only [hL]
    exact damped_vec (fun j => X i j) r eps heps
  have hN : ∀ i, 0 ≤ Real.sqrt (∑ j, X i j ^ 2) := fun i => Real.sqrt_nonneg _
  have hsh := fun i => damped_share _ eps (hN i) heps
  have hS : 0 ≤ ∑ i, Real.sqrt (∑ j, X i j ^ 2) := Finset.sum_nonneg fun i _ => hN i
  have hT : eps * (∑ i, Real.sqrt (∑ j, X i j ^ 2) / (Real.sqrt (∑ j, X i j ^ 2) + eps))
      = ∑ i, eps * (Real.sqrt (∑ j, X i j ^ 2) / (Real.sqrt (∑ j, X i j ^ 2) + eps)) := Finset.mul_sum _ _ _
  have hTS : eps * (∑ i, Real.sqrt (∑ j, X i j ^ 2) / (Real.sqrt (∑ j, X i j ^ 2) + eps))
      ≤ ∑ i, Real.sqrt (∑ j, X i j ^ 2) := by
    rw [hT]
    exact Finset.sum_le_sum fun i _ => (hsh i).2.2
  have hT0 : 0 ≤ eps * (∑ i, Real.sqrt (∑ j, X i j ^ 2) / (Real.sqrt (∑ j, X i j ^ 2) + eps)) := by
    rw [hT]
    exact Finset.sum_nonneg fun i _ => (hsh i).2.1
  have hpair : ∑ i, ∑ j, X i j * L i j = (1 - γ) * (r * (∑ i, Real.sqrt (∑ j, X i j ^ 2))) := by
    have e : ∑ i, ∑ j, X i j * L i j = r * (∑ i, Real.sqrt (∑ j, X i j ^ 2)
        - eps * (∑ i, Real.sqrt (∑ j, X i j ^ 2) / (Real.sqrt (∑ j, X i j ^ 2) + eps))) := by
      rw [hT, ← Finset.sum_sub_distrib, Finset.mul_sum]
      exact Finset.sum_congr rfl fun i _ => by rw [(h i).1, (hsh i).1]
    rw [e, hγ]
    rcases hS.eq_or_lt with h0 | h0
    · rw [← h0, div_zero, le_antisymm (h0 ▸ hTS) hT0]
      ring
    · field_simp
  have hγ1 : γ ≤ 1 := by
    rw [hγ]
    exact div_le_one_of_le₀ hTS hS
  have hmax : ∀ γ' : ℝ, γ' ≤ 1 → (1 - γ') * (r * (∑ i, Real.sqrt (∑ j, X i j ^ 2))) ≤ ∑ i, ∑ j, X i j * L i j →
      ∀ B : Matrix (Fin m) (Fin n) ℝ, (∀ i, ∑ j, B i j ^ 2 ≤ r ^ 2) →
        (1 - γ') * (∑ i, ∑ j, X i j * B i j) ≤ ∑ i, ∑ j, X i j * L i j := fun γ' h1 hle B hB =>
    (mul_le_mul_of_nonneg_left (pair_le_rows_ball X B r hr hB) (by linarith)).trans hle
  refine ⟨fun i => (h i).2, hpair, hmax γ hγ1 hpair.ge, ?_, fun μ hμ hX => ?_⟩
  · rw [hγ]
    refine div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left ?_ heps) hS
    rw [Finset.natCast_card_filter]
    refine Finset.sum_le_sum fun i _ => ?_
    split_ifs with hi
    · exact div_le_one_of_le₀ (by linarith) (add_nonneg (hN i) heps)
    · rw [not_not.1 hi, Real.sqrt_zero, zero_div]
  · have hb : γ ≤ eps / (μ + eps) := by
      rw [hγ]
      rcases hS.eq_or_lt with h0 | h0
      · rw [← h0, div_zero]
        positivity
      rw [div_le_iff₀ h0, div_mul_eq_mul_div, le_div_iff₀ (by positivity), hT, Finset.sum_mul, Finset.mul_sum]
      refine Finset.sum_le_sum fun i _ => ?_
      rcases hX i with hz | hle
      · rw [hz, Real.sqrt_zero]
        simp
      · have hNp : 0 < Real.sqrt (∑ j, X i j ^ 2) := hμ.trans_le hle
        rw [mul_div_assoc', div_mul_eq_mul_div, div_le_iff₀ (by positivity)]
        nlinarith [mul_le_mul_of_nonneg_left hle (mul_nonneg heps hNp.le)]
    refine ⟨hb, hmax _ (div_le_one_of_le₀ (by linarith) (by positivity)) ?_⟩
    rw [hpair]
    exact mul_le_mul_of_nonneg_right (by linarith) (mul_nonneg hr hS)

/-- The columns twin of `damped_rows`, on the transpose. -/
lemma damped_cols {m n : ℕ} (X L : Matrix (Fin m) (Fin n) ℝ) (r eps γ : ℝ) (hr : 0 ≤ r) (heps : 0 ≤ eps)
    (hL : ∀ i j, L i j = r * (X i j / (Real.sqrt (∑ i', X i' j ^ 2) + eps)))
    (hγ : γ = eps * (∑ j, Real.sqrt (∑ i, X i j ^ 2) / (Real.sqrt (∑ i, X i j ^ 2) + eps))
      / (∑ j, Real.sqrt (∑ i, X i j ^ 2))) :
    (∀ j, ∑ i, L i j ^ 2 ≤ r ^ 2) ∧
    ∑ i, ∑ j, X i j * L i j = (1 - γ) * (r * (∑ j, Real.sqrt (∑ i, X i j ^ 2))) ∧
    (∀ B : Matrix (Fin m) (Fin n) ℝ, (∀ j, ∑ i, B i j ^ 2 ≤ r ^ 2) →
      (1 - γ) * (∑ i, ∑ j, X i j * B i j) ≤ ∑ i, ∑ j, X i j * L i j) ∧
    γ ≤ eps * ((Finset.univ.filter (fun j => ∑ i, X i j ^ 2 ≠ 0)).card : ℝ) / (∑ j, Real.sqrt (∑ i, X i j ^ 2)) ∧
    ∀ μ : ℝ, 0 < μ → (∀ j, ∑ i, X i j ^ 2 = 0 ∨ μ ≤ Real.sqrt (∑ i, X i j ^ 2)) → γ ≤ eps / (μ + eps) ∧
      ∀ B : Matrix (Fin m) (Fin n) ℝ, (∀ j, ∑ i, B i j ^ 2 ≤ r ^ 2) →
        (1 - eps / (μ + eps)) * (∑ i, ∑ j, X i j * B i j) ≤ ∑ i, ∑ j, X i j * L i j := by
  have hp : ∀ Y : Matrix (Fin m) (Fin n) ℝ, ∑ j, ∑ i, Xᵀ j i * Yᵀ j i = ∑ i, ∑ j, X i j * Y i j := fun Y => by
    simp only [Matrix.transpose_apply]
    exact Finset.sum_comm
  obtain ⟨h1, h2, h3, h4, h5⟩ := damped_rows Xᵀ Lᵀ r eps γ hr heps (fun j i => hL i j) hγ
  rw [hp] at h2 h3 h5
  refine ⟨h1, h2, fun B hB => ?_, h4, fun μ hμ hX => ?_⟩
  · have := h3 Bᵀ hB
    rwa [hp] at this
  · obtain ⟨hb, hm⟩ := h5 μ hμ hX
    refine ⟨hb, fun B hB => ?_⟩
    have := hm Bᵀ hB
    rwa [hp] at this

/-- Restricting to columns `e` does not raise the operator norm. -/
lemma submatrix_op_le {m n w : ℕ} (e : Fin w → Fin n) (he : Function.Injective e)
    (M : Matrix (Fin m) (Fin n) ℝ) (c : ℝ) (hM : ∀ x : Fin n → ℝ, ∑ i, (M.mulVec x i) ^ 2 ≤ c ^ 2 * ∑ j, x j ^ 2)
    (x : Fin w → ℝ) :
    ∑ i, ((M.submatrix id e).mulVec x i) ^ 2 ≤ c ^ 2 * ∑ j, x j ^ 2 := by
  have hx : ∀ j ∉ Set.range e, Function.extend e x 0 j = 0 := fun j hj => by
    rw [Function.extend_apply' _ _ _ (by simpa [Set.mem_range] using hj)]; rfl
  have hv : ∀ i, (M.mulVec (Function.extend e x 0)) i = ((M.submatrix id e).mulVec x) i := fun i => by
    simp only [Matrix.mulVec, dotProduct]
    symm
    exact Fintype.sum_of_injective e he _ _ (fun j hj => by rw [hx j hj, mul_zero])
      (fun j' => by simp [he.extend_apply])
  have hn : ∑ j, x j ^ 2 = ∑ j, Function.extend e x 0 j ^ 2 :=
    Fintype.sum_of_injective e he _ _ (fun j hj => by rw [hx j hj]; ring) (fun j' => by simp [he.extend_apply])
  rw [hn]
  simpa only [hv] using hM (Function.extend e x 0)

lemma sum_comp_le {n w : ℕ} (e : Fin w → Fin n) (he : Function.Injective e) (f : Fin n → ℝ)
    (hf : ∀ j, 0 ≤ f j) : ∑ j', f (e j') ≤ ∑ j, f j := by
  rw [← Finset.sum_image (f := f) (fun a _ b _ h => he h)]
  exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) (fun j _ _ => hf j)

lemma submatrix_rows_le {m n w : ℕ} (e : Fin w → Fin n) (he : Function.Injective e)
    (M : Matrix (Fin m) (Fin n) ℝ) (b : ℝ) (hM : ∀ i, ∑ j, M i j ^ 2 ≤ b ^ 2) :
    ∀ i, ∑ j', (M.submatrix id e) i j' ^ 2 ≤ b ^ 2 := fun i =>
  (sum_comp_le e he (fun j => M i j ^ 2) fun _ => sq_nonneg _).trans (hM i)

/-- Zero-padding a part `e` back into all columns does not raise the operator norm, line norms or entries. -/
lemma pad_bounds {m n w : ℕ} (e : Fin w → Fin n) (he : Function.Injective e)
    (M : Matrix (Fin m) (Fin n) ℝ) (hM : ∀ i j, j ∉ Set.range e → M i j = 0) :
    (∀ c : ℝ, (∀ x : Fin w → ℝ, ∑ i, ((M.submatrix id e).mulVec x i) ^ 2 ≤ c ^ 2 * ∑ j, x j ^ 2) →
      ∀ x : Fin n → ℝ, ∑ i, (M.mulVec x i) ^ 2 ≤ c ^ 2 * ∑ j, x j ^ 2) ∧
    (∀ b : ℝ, (∀ i, ∑ j, (M.submatrix id e) i j ^ 2 ≤ b ^ 2) → ∀ i, ∑ j, M i j ^ 2 ≤ b ^ 2) ∧
    (∀ b : ℝ, (∀ j, ∑ i, (M.submatrix id e) i j ^ 2 ≤ b ^ 2) → ∀ j, ∑ i, M i j ^ 2 ≤ b ^ 2) ∧
    (∀ a : ℝ, (∀ i j, (M.submatrix id e) i j ^ 2 ≤ a ^ 2) → ∀ i j, M i j ^ 2 ≤ a ^ 2) := by
  refine ⟨fun c hc x => ?_, fun b hb i => ?_, fun b hb j => ?_, fun a ha i j => ?_⟩
  · have hv : ∀ i, M.mulVec x i = (M.submatrix id e).mulVec (fun j' => x (e j')) i := fun i => by
      simp only [Matrix.mulVec, dotProduct, Matrix.submatrix_apply, id_eq]
      exact (Fintype.sum_of_injective e he (fun j' => M i (e j') * x (e j')) (fun j => M i j * x j)
        (fun j hj => by simp [hM i j hj]) (fun j' => rfl)).symm
    simp only [hv]
    exact (hc _).trans (mul_le_mul_of_nonneg_left
      (sum_comp_le e he (fun j => x j ^ 2) fun _ => sq_nonneg _) (sq_nonneg c))
  · calc ∑ j, M i j ^ 2 = ∑ j', (M.submatrix id e) i j' ^ 2 :=
          (Fintype.sum_of_injective e he (fun j' => (M.submatrix id e) i j' ^ 2) (fun j => M i j ^ 2)
            (fun j hj => by simp [hM i j hj]) (fun j' => rfl)).symm
      _ ≤ b ^ 2 := hb i
  · by_cases hj : j ∈ Set.range e
    · obtain ⟨j', rfl⟩ := hj
      exact hb j'
    · calc ∑ i, M i j ^ 2 = 0 := Finset.sum_eq_zero fun i _ => by simp [hM i j hj]
        _ ≤ b ^ 2 := sq_nonneg b
  · by_cases hj : j ∈ Set.range e
    · obtain ⟨j', rfl⟩ := hj
      exact ha i j'
    · calc M i j ^ 2 = 0 := by simp [hM i j hj]
        _ ≤ a ^ 2 := sq_nonneg a

/-- The witnesses: equal columns attain `op = √n · column`. -/
lemma witness_columns (m n : ℕ) (b : ℝ) (hm : 0 < m) (hn : 0 < n) :
    ∃ (M : Matrix (Fin m) (Fin n) ℝ) (x : Fin n → ℝ), (∀ j, ∑ i, M i j ^ 2 = b ^ 2) ∧ x ≠ 0 ∧
      ∑ i, (M.mulVec x i) ^ 2 = (Real.sqrt n * b) ^ 2 * ∑ j, x j ^ 2 := by
  refine ⟨Matrix.of fun i _ => if i = ⟨0, hm⟩ then b else 0, fun _ => 1, fun j => ?_,
    fun h => absurd (congrFun h ⟨0, hn⟩) (by simp), ?_⟩
  · simp [Finset.sum_ite_eq']
  · simp [Matrix.mulVec, dotProduct, mul_pow, Real.sq_sqrt (Nat.cast_nonneg n)]
    ring

/-- Constant rows `b e₀ᵀ` attain `op = √m · row` and column `√m · row`. -/
lemma witness_rows (m n : ℕ) (b : ℝ) (hn : 0 < n) :
    ∃ (M : Matrix (Fin m) (Fin n) ℝ) (x : Fin n → ℝ), (∀ i, ∑ j, M i j ^ 2 = b ^ 2) ∧ x ≠ 0 ∧
      ∑ i, (M.mulVec x i) ^ 2 = (Real.sqrt m * b) ^ 2 * ∑ j, x j ^ 2 ∧
      ∃ j, ∑ i, M i j ^ 2 = (Real.sqrt m * b) ^ 2 := by
  refine ⟨Matrix.of fun _ j => if j = ⟨0, hn⟩ then b else 0, Pi.single ⟨0, hn⟩ 1, fun i => ?_,
    fun h => absurd (congrFun h ⟨0, hn⟩) (by simp), ?_, ⟨0, hn⟩, ?_⟩
  · simp [Finset.sum_ite_eq']
  · simp [Matrix.mulVec, dotProduct, mul_pow, Real.sq_sqrt (Nat.cast_nonneg m), Pi.single_apply]
  · simp [mul_pow, Real.sq_sqrt (Nat.cast_nonneg m)]

lemma witness_ones (m n : ℕ) (a : ℝ) (hn : 0 < n) :
    ∃ (M : Matrix (Fin m) (Fin n) ℝ) (x : Fin n → ℝ), (∀ i j, M i j = a) ∧ x ≠ 0 ∧
      (∀ j, ∑ i, M i j ^ 2 = (Real.sqrt m * a) ^ 2) ∧ (∀ i, ∑ j, M i j ^ 2 = (Real.sqrt n * a) ^ 2) ∧
      ∑ i, (M.mulVec x i) ^ 2 = (Real.sqrt ((m : ℝ) * n) * a) ^ 2 * ∑ j, x j ^ 2 := by
  refine ⟨Matrix.of fun _ _ => a, fun _ => 1, fun _ _ => rfl, fun h => absurd (congrFun h ⟨0, hn⟩) (by simp),
    fun j => ?_, fun i => ?_, ?_⟩
  · simp [mul_pow, Real.sq_sqrt (Nat.cast_nonneg m)]
  · simp [mul_pow, Real.sq_sqrt (Nat.cast_nonneg n)]
  · simp [Matrix.mulVec, dotProduct, mul_pow]
    ring

lemma witness_single (m n : ℕ) (i : Fin m) (j : Fin n) (a : ℝ) :
    ∃ (M : Matrix (Fin m) (Fin n) ℝ) (x : Fin n → ℝ), M i j = a ∧ (∀ i' j', M i' j' ^ 2 ≤ a ^ 2) ∧
      ∑ i', M i' j ^ 2 = a ^ 2 ∧ ∑ j', M i j' ^ 2 = a ^ 2 ∧ x ≠ 0 ∧
      ∑ i', (M.mulVec x i') ^ 2 = a ^ 2 * ∑ j', x j' ^ 2 := by
  refine ⟨Matrix.of fun i' j' => if i' = i ∧ j' = j then a else 0, Pi.single j 1, by simp, fun i' j' => ?_,
    ?_, ?_, fun h => absurd (congrFun h j) (by simp), ?_⟩
  · by_cases h : i' = i ∧ j' = j <;> simp [h, sq_nonneg]
  · simp [Finset.sum_ite_eq']
  · simp [Finset.sum_ite_eq']
  · simp [Matrix.mulVec, dotProduct, Pi.single_apply, Finset.sum_ite_eq']

end TensorEngine
