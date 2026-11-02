/- p8 Lemma 5: the history-dependent secant estimate (5.3)–(5.4), and the per-step update bounds (5.8). -/
import TensorEngine.Proofs.UniformInTime.Adam.Momentum

open Finset
open scoped Matrix.Norms.L2Operator

noncomputable section

namespace TensorEngine.UniformInTime.Adam

open TensorEngine.UniformInTime.Tanh

variable {n : ℕ} {η β₁ β₂ ε y : ℝ} {θ : ℕ → State n} {t : ℕ}

/-! ### Scalar facts: the tanh secant slope -/

private lemma D_fourth' (x x' : ℝ) : (D x - D x') ^ 4 ≤ 4 * (x - x') ^ 2 := by
  have h1 := D_interval x
  have h2 := D_interval x'
  have hs : (D x - D x') ^ 2 ≤ 1 := by nlinarith
  have hl : (D x - D x') ^ 2 ≤ 4 * (x - x') ^ 2 := by
    have := sq_le_sq' (abs_le.mp (D_sub_le x x')).1 (abs_le.mp (D_sub_le x x')).2
    nlinarith [sq_abs (x - x')]
  nlinarith [sq_nonneg (D x - D x')]

/-- The secant slope of tanh between w and v (D w when they coincide). -/
private def sl (v w : ℝ) : ℝ := if v = w then D w else (Real.tanh v - Real.tanh w) / (v - w)

private lemma sl_mul (v w : ℝ) : Real.tanh v - Real.tanh w = sl v w * (v - w) := by
  unfold sl
  split_ifs with h
  · simp [h]
  · exact (div_mul_cancel₀ _ (sub_ne_zero.mpr h)).symm

/-- Mean value theorem: the slope is D at a point no farther from w than v. -/
private lemma sl_eq (v w : ℝ) : ∃ ξ, |ξ - w| ≤ |v - w| ∧ sl v w = D ξ := by
  have hd : ∀ a b : ℝ, a < b → ∃ c ∈ Set.Ioo a b, D c = (Real.tanh b - Real.tanh a) / (b - a) :=
    fun a b hab => exists_hasDerivAt_eq_slope Real.tanh D hab
      (fun c _ => (tanh_deriv c).continuousAt.continuousWithinAt) fun c _ => tanh_deriv c
  unfold sl
  rcases lt_trichotomy v w with h | h | h
  · obtain ⟨c, hc, hD⟩ := hd v w h
    refine ⟨c, ?_, ?_⟩
    · rw [abs_of_neg (by linarith [hc.2]), abs_of_neg (by linarith)]
      linarith [hc.1]
    · simp only [h.ne, ↓reduceIte]
      rw [hD, ← neg_div_neg_eq]
      ring_nf
  · exact ⟨w, by simp, by simp [h]⟩
  · obtain ⟨c, hc, hD⟩ := hd w v h
    refine ⟨c, ?_, by simp only [h.ne', ↓reduceIte, hD]⟩
    rw [abs_of_pos (by linarith [hc.1]), abs_of_pos (by linarith)]
    linarith [hc.2]

private lemma sl_mem (v w : ℝ) : 0 ≤ sl v w ∧ sl v w ≤ 1 := by
  obtain ⟨ξ, -, h⟩ := sl_eq v w
  exact h ▸ D_interval ξ

private lemma sl_fourth (v w : ℝ) : (sl v w - D w) ^ 4 ≤ 4 * (v - w) ^ 2 := by
  obtain ⟨ξ, hξ, h⟩ := sl_eq v w
  rw [h]
  have := sq_le_sq' (abs_le.mp hξ).1 ((le_abs_self _).trans hξ)
  nlinarith [D_fourth' ξ w, sq_abs (v - w)]


/-! ### Normalized norms -/

private lemma norm₂_const' (hn : 0 < n) (c : ℝ) : norm₂ (fun _ : Fin n => c) = |c| := by
  have h := norm₂_sq (fun _ : Fin n => c)
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  simp [hn'] at h
  nlinarith [norm₂_nonneg (fun _ : Fin n => c), abs_nonneg c, sq_abs c]

private lemma norm₂_le_const (hn : 0 < n) {v : Fin n → ℝ} {K : ℝ} (h : ∀ i, |v i| ≤ K) :
    norm₂ v ≤ K := by
  have hK : 0 ≤ K := (abs_nonneg _).trans (h ⟨0, hn⟩)
  calc norm₂ v ≤ norm₂ (fun _ : Fin n => K) :=
        norm₂_le_of_sq _ _ fun i => sq_le_sq' (abs_le.mp (h i)).1 (abs_le.mp (h i)).2
    _ = K := by rw [norm₂_const' hn, abs_of_nonneg hK]

private lemma norm₂_smul (c : ℝ) (v : Fin n → ℝ) : norm₂ (fun i => c * v i) = |c| * norm₂ v := by
  apply (sq_eq_sq₀ (norm₂_nonneg _) (mul_nonneg (abs_nonneg c) (norm₂_nonneg v))).mp
  rw [norm₂_sq, mul_pow, sq_abs, norm₂_sq, mul_div_assoc', mul_sum]
  simp only [mul_pow]

private lemma norm₂_sum {ι : Type*} (S : Finset ι) (f : ι → Fin n → ℝ) :
    norm₂ (fun i => ∑ s ∈ S, f s i) ≤ ∑ s ∈ S, norm₂ (f s) := by
  have he : normalized (fun i => ∑ s ∈ S, f s i) = ∑ s ∈ S, normalized (f s) := by
    ext i
    simp [normalized, mul_sum]
  simpa only [norm₂, he] using norm_sum_le S (fun s => normalized (f s))

private lemma norm₂_sub_self (v : Fin n → ℝ) : norm₂ (v - v) = 0 := by
  simp [norm₂, normalized]

private lemma norm₂_sub_comm (v w : Fin n → ℝ) : norm₂ (v - w) = norm₂ (w - v) :=
  le_antisymm (norm₂_le_of_sq _ _ fun i => le_of_eq (by simp only [Pi.sub_apply]; ring))
    (norm₂_le_of_sq _ _ fun i => le_of_eq (by simp only [Pi.sub_apply]; ring))

/-- Normalized Cauchy–Schwarz in ℓ¹ form. -/
private lemma l1_le (v w : Fin n → ℝ) : (∑ i, |v i * w i|) / n ≤ norm₂ v * norm₂ w := by
  have hcs := sum_mul_sq_le_sq_mul_sq univ (fun i => |v i|) (fun i => |w i|)
  simp only [sq_abs, ← abs_mul] at hcs
  apply (pow_le_pow_iff_left₀ (by positivity) (mul_nonneg (norm₂_nonneg _) (norm₂_nonneg _))
    two_ne_zero).mp
  rw [mul_pow, norm₂_sq, norm₂_sq, div_pow, div_mul_div_comm, ← sq]
  exact div_le_div_of_nonneg_right hcs (by positivity)

private lemma l1_le_one (hn : 0 < n) (v : Fin n → ℝ) : (∑ i, |v i|) / n ≤ norm₂ v := by
  simpa [norm₂_const' hn] using l1_le v (fun _ => 1)

private lemma abs_inner_le {q : Fin n → ℝ} {K : ℝ} (hK : 0 ≤ K) (hq : ∀ i, |q i| ≤ K)
    (v w : Fin n → ℝ) : |(∑ i, q i * v i * w i) / n| ≤ K * (norm₂ v * norm₂ w) := by
  rw [abs_div, Nat.abs_cast]
  calc |∑ i, q i * v i * w i| / n ≤ (∑ i, K * |v i * w i|) / n := by
        refine div_le_div_of_nonneg_right ((abs_sum_le_sum_abs _ _).trans
          (sum_le_sum fun i _ => ?_)) (Nat.cast_nonneg n)
        rw [mul_assoc, abs_mul]
        exact mul_le_mul_of_nonneg_right (hq i) (abs_nonneg _)
    _ = K * ((∑ i, |v i * w i|) / n) := by rw [← mul_sum, mul_div_assoc]
    _ ≤ _ := mul_le_mul_of_nonneg_left (l1_le v w) hK

/-- Replacing v w by v' w' in a K-weighted inner product costs two Cauchy–Schwarz cross terms. -/
private lemma pair_lower {q : Fin n → ℝ} {K : ℝ} (hK : 0 ≤ K) (hq : ∀ i, |q i| ≤ K)
    (v w v' w' : Fin n → ℝ) :
    (∑ i, q i * v' i * w' i) / n - K * (norm₂ (v - v') * norm₂ w + norm₂ v' * norm₂ (w - w')) ≤
      (∑ i, q i * v i * w i) / n := by
  have he : (∑ i, q i * v i * w i) / n = (∑ i, q i * v' i * w' i) / n +
      (∑ i, q i * (v - v') i * w i) / n + (∑ i, q i * v' i * (w - w') i) / n := by
    rw [← add_div, ← add_div, ← sum_add_distrib, ← sum_add_distrib]
    exact congrArg (· / (n : ℝ)) (sum_congr rfl fun i _ => by simp only [Pi.sub_apply]; ring)
  have h1 := (abs_le.mp (abs_inner_le hK hq (v - v') w)).1
  have h2 := (abs_le.mp (abs_inner_le hK hq v' (w - w'))).1
  rw [he]
  linarith

/-- The matrix analogue: a nonnegative retained double sum plus the ℓ¹ costs of the replacements. -/
private lemma bilin_lower (hn : 0 < n) {Q : Fin n → Fin n → ℝ} {K : ℝ}
    (hQ : ∀ i j, 0 ≤ Q i j ∧ Q i j ≤ K) (α β α' β' : Fin n → ℝ) (hα' : ∀ i, 0 ≤ α' i)
    (hβ' : ∀ j, 0 ≤ β' j) (hβ : ∀ j, |β j| ≤ 1) :
    -(K * ((∑ i, |α i - α' i|) / n + (∑ i, α' i) / n * ((∑ j, |β j - β' j|) / n))) ≤
      (∑ i, ∑ j, Q i j * α i * β j) / n ^ 2 := by
  have hK : 0 ≤ K := (hQ ⟨0, hn⟩ ⟨0, hn⟩).1.trans (hQ ⟨0, hn⟩ ⟨0, hn⟩).2
  have hterm : ∀ i j, -(K * |α i - α' i| + K * α' i * |β j - β' j|) ≤ Q i j * α i * β j := by
    intro i j
    have h0 : 0 ≤ Q i j * α' i * β' j := mul_nonneg (mul_nonneg (hQ i j).1 (hα' i)) (hβ' j)
    have h1 : |Q i j * (α i - α' i) * β j| ≤ K * |α i - α' i| := by
      rw [abs_mul, abs_mul, abs_of_nonneg (hQ i j).1]
      calc _ ≤ K * |α i - α' i| * 1 :=
            mul_le_mul (mul_le_mul_of_nonneg_right (hQ i j).2 (abs_nonneg _)) (hβ j)
              (abs_nonneg _) (by positivity)
        _ = _ := mul_one _
    have h2 : |Q i j * α' i * (β j - β' j)| ≤ K * α' i * |β j - β' j| := by
      rw [abs_mul, abs_mul, abs_of_nonneg (hQ i j).1, abs_of_nonneg (hα' i)]
      exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (hQ i j).2 (hα' i))
        (abs_nonneg _)
    have he : Q i j * α i * β j = Q i j * α' i * β' j + Q i j * (α i - α' i) * β j +
      Q i j * α' i * (β j - β' j) := by ring
    linarith [(abs_le.mp h1).1, (abs_le.mp h2).1]
  have hsum := sum_le_sum fun i (_ : i ∈ univ) => sum_le_sum fun j (_ : j ∈ univ) => hterm i j
  simp only [sum_neg_distrib, sum_add_distrib, sum_const, card_univ, Fintype.card_fin,
    nsmul_eq_mul, ← mul_sum, ← sum_mul] at hsum
  have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  rw [le_div_iff₀ (by positivity)]
  calc _ = -(n * (K * ∑ i, |α i - α' i|) + K * (∑ i, α' i) * ∑ j, |β j - β' j|) := by
        field_simp
    _ ≤ _ := by linarith

/-- Fourth-power control of e by δ gives the normalized Hölder estimate (5.10). -/
private lemma holder (v e δ : Fin n → ℝ) (he : ∀ i, e i ^ 4 ≤ 4 * δ i ^ 2) :
    norm₂ (fun i => v i * e i) ≤ norm₄ v * Real.sqrt (2 * norm₂ δ) := by
  have hcs := sum_mul_sq_le_sq_mul_sq univ (fun i => v i ^ 2) (fun i => e i ^ 2)
  have he4 : ∑ i, (e i ^ 2) ^ 2 ≤ 4 * ∑ i, δ i ^ 2 := by
    rw [mul_sum]
    exact sum_le_sum fun i _ => by rw [← pow_mul]; exact he i
  have hN := norm₂_nonneg (fun i => v i ^ 2)
  have hδ := norm₂_nonneg δ
  rw [norm₄, ← Real.sqrt_mul hN, Real.le_sqrt (norm₂_nonneg _) (by positivity)]
  apply (pow_le_pow_iff_left₀ (sq_nonneg _) (by positivity) two_ne_zero).mp
  rw [mul_pow, mul_pow, norm₂_sq, norm₂_sq, norm₂_sq, div_pow]
  calc (∑ i, (v i * e i) ^ 2) ^ 2 / (n : ℝ) ^ 2
      ≤ (∑ i, (v i ^ 2) ^ 2) * (4 * ∑ i, δ i ^ 2) / (n : ℝ) ^ 2 := by
        refine div_le_div_of_nonneg_right ?_ (by positivity)
        simp only [mul_pow] at hcs ⊢
        exact hcs.trans (mul_le_mul_of_nonneg_left he4 (by positivity))
    _ = _ := by ring

private lemma mat_sub (M N : Matrix (Fin n) (Fin n) ℝ) (v w : Fin n → ℝ) :
    norm₂ (fun i => (∑ j, M i j * v j) - ∑ j, N i j * w j) ≤
      ‖M - N‖ * norm₂ v + ‖N‖ * norm₂ (v - w) := by
  have he : (fun i => (∑ j, M i j * v j) - ∑ j, N i j * w j) =
      (fun i => ∑ j, (M - N) i j * v j) + (fun i => ∑ j, N i j * (v - w) j) := by
    funext i
    simp only [Pi.add_apply, Pi.sub_apply, Matrix.sub_apply, ← sum_add_distrib, ← sum_sub_distrib]
    exact sum_congr rfl fun j _ => by ring
  rw [he]
  exact (norm₂_add _ _).trans (add_le_add (norm₂_mat _ _) (norm₂_mat _ _))

/-! ### Frobenius norm -/

private lemma frob_sq' (M : Matrix (Fin n) (Fin n) ℝ) : frob M ^ 2 = ∑ i, ∑ j, M i j ^ 2 := by
  simp [frob, EuclideanSpace.real_norm_sq_eq, Fintype.sum_prod_type]

private lemma frob_nonneg (M : Matrix (Fin n) (Fin n) ℝ) : 0 ≤ frob M := norm_nonneg _

private lemma frob_le_of_sq {M N : Matrix (Fin n) (Fin n) ℝ} (h : ∀ i j, M i j ^ 2 ≤ N i j ^ 2) :
    frob M ≤ frob N := by
  have hs : frob M ^ 2 ≤ frob N ^ 2 := by
    rw [frob_sq', frob_sq']
    exact sum_le_sum fun i _ => sum_le_sum fun j _ => h i j
  exact (pow_le_pow_iff_left₀ (frob_nonneg M) (frob_nonneg N) two_ne_zero).mp hs

private lemma frob_smul (c : ℝ) (M : Matrix (Fin n) (Fin n) ℝ) :
    frob (fun i j => c * M i j) = |c| * frob M := by
  apply (sq_eq_sq₀ (frob_nonneg _) (mul_nonneg (abs_nonneg c) (frob_nonneg M))).mp
  rw [frob_sq' (fun i j => c * M i j), mul_pow, sq_abs, frob_sq', mul_sum]
  simp only [mul_pow, mul_sum]

private lemma frob_sum {ι : Type*} (S : Finset ι) (M : ι → Matrix (Fin n) (Fin n) ℝ) :
    frob (fun i j => ∑ s ∈ S, M s i j) ≤ ∑ s ∈ S, frob (M s) := by
  have he : (WithLp.toLp 2 fun ij : Fin n × Fin n => ∑ s ∈ S, M s ij.1 ij.2 : EuclideanSpace ℝ _) =
      ∑ s ∈ S, WithLp.toLp 2 fun ij : Fin n × Fin n => M s ij.1 ij.2 := by
    ext ij
    simp
  simpa only [frob, he] using norm_sum_le S _

private lemma frob_sub_add (M N K : Matrix (Fin n) (Fin n) ℝ) :
    frob (M - K) ≤ frob (M - N) + frob (N - K) := by
  have he : (WithLp.toLp 2 fun ij : Fin n × Fin n => (M - K) ij.1 ij.2 : EuclideanSpace ℝ _) =
      (WithLp.toLp 2 fun ij : Fin n × Fin n => (M - N) ij.1 ij.2) +
        WithLp.toLp 2 fun ij : Fin n × Fin n => (N - K) ij.1 ij.2 := by
    ext ij
    simp
  simpa only [frob, he] using norm_add_le _ _

private lemma frob_sub_comm (M N : Matrix (Fin n) (Fin n) ℝ) : frob (M - N) = frob (N - M) :=
  le_antisymm (frob_le_of_sq fun i j => le_of_eq (by simp only [Matrix.sub_apply]; ring))
    (frob_le_of_sq fun i j => le_of_eq (by simp only [Matrix.sub_apply]; ring))


/-! ### Network quantities between two states -/

/-- The component distance ‖u − u'‖ₙ + ‖A − A'‖_F + ‖a − a'‖ₙ (in place of p8's Euclidean δ). -/
private def dd (θ θ' : State n) : ℝ := norm₂ (u θ - u θ') + frob (A θ - A θ') + norm₂ (a θ - a θ')

private lemma dd_nonneg (θ θ' : State n) : 0 ≤ dd θ θ' :=
  add_nonneg (add_nonneg (norm₂_nonneg _) (frob_nonneg _)) (norm₂_nonneg _)

private lemma dd_ge (θ θ' : State n) : norm₂ (u θ - u θ') ≤ dd θ θ' ∧
    frob (A θ - A θ') ≤ dd θ θ' ∧ norm₂ (a θ - a θ') ≤ dd θ θ' := by
  have := norm₂_nonneg (u θ - u θ')
  have := frob_nonneg (A θ - A θ')
  have := norm₂_nonneg (a θ - a θ')
  unfold dd
  exact ⟨by linarith, by linarith, by linarith⟩

private lemma dd_comm (θ θ' : State n) : dd θ θ' = dd θ' θ := by
  rw [dd, dd, norm₂_sub_comm, frob_sub_comm, norm₂_sub_comm (a θ)]

private lemma dd_triangle (θ θ' θ'' : State n) : dd θ θ'' ≤ dd θ θ' + dd θ' θ'' := by
  have hv : ∀ v v' v'' : Fin n → ℝ, norm₂ (v - v'') ≤ norm₂ (v - v') + norm₂ (v' - v'') :=
    fun v v' v'' => by simpa using norm₂_add (v - v') (v' - v'')
  unfold dd
  linarith [hv (u θ) (u θ') (u θ''), hv (a θ) (a θ') (a θ''), frob_sub_add (A θ) (A θ') (A θ'')]

private lemma x_sub (θ θ' : State n) : norm₂ (x θ' - x θ) ≤ norm₂ (u θ' - u θ) :=
  norm₂_tanh_sub _ _

private lemma z_sub (θ θ' : State n) : norm₂ (z θ' - z θ) ≤ norm₂ (h θ' - h θ) :=
  norm₂_tanh_sub _ _

private lemma h_sub (hn : 0 < n) {P : ℝ} (θ θ' : State n) (hP : ‖A θ‖ ≤ P) :
    norm₂ (h θ' - h θ) ≤ (P + 1) * dd θ' θ := by
  have hP0 : 0 ≤ P := (norm_nonneg _).trans hP
  calc norm₂ (h θ' - h θ) ≤ ‖A θ' - A θ‖ * norm₂ (x θ') + ‖A θ‖ * norm₂ (x θ' - x θ) :=
        mat_sub _ _ _ _
    _ ≤ frob (A θ' - A θ) * 1 + P * norm₂ (u θ' - u θ) :=
        add_le_add (mul_le_mul (op_le_frob _) (norm₂_tanh hn _) (norm₂_nonneg _) (frob_nonneg _))
          (mul_le_mul hP (x_sub θ θ') (norm₂_nonneg _) hP0)
    _ ≤ _ := by nlinarith [dd_ge θ' θ, norm₂_nonneg (u θ' - u θ)]

/-- Hölder control of a ⊙ (D h' − D h) through the hidden-preactivation distance. -/
private lemma holder_h (hn : 0 < n) {P L : ℝ} (θ θ' : State n) (hP : ‖A θ‖ ≤ P)
    (hL : norm₄ (a θ) ≤ L) {e : Fin n → ℝ} (he : ∀ i, e i ^ 4 ≤ 4 * (h θ' i - h θ i) ^ 2) :
    norm₂ (fun i => a θ i * e i) ≤ L * Real.sqrt (2 * ((P + 1) * dd θ' θ)) :=
  (holder (a θ) e (h θ' - h θ) he).trans (mul_le_mul hL (Real.sqrt_le_sqrt (by
    linarith [h_sub hn θ θ' hP])) (Real.sqrt_nonneg _) ((Real.sqrt_nonneg _).trans hL))

private lemma p_sub (hn : 0 < n) {P L : ℝ} (θ θ' : State n) (hP : ‖A θ‖ ≤ P)
    (hL : norm₄ (a θ) ≤ L) :
    norm₂ (p θ' - p θ) ≤ norm₂ (a θ' - a θ) + L * Real.sqrt (2 * ((P + 1) * dd θ' θ)) := by
  have he : p θ' - p θ =
      (fun i => (a θ' - a θ) i * D (h θ' i)) + fun i => a θ i * (D (h θ' i) - D (h θ i)) := by
    funext i
    simp only [p, Pi.add_apply, Pi.sub_apply]
    ring
  rw [he]
  exact (norm₂_add _ _).trans (add_le_add (norm₂_mul_D _ _)
    (holder_h hn θ θ' hP hL fun i => D_fourth' _ _))

private lemma norm_p (θ : State n) : norm₂ (p θ) ≤ norm₂ (a θ) := norm₂_mul_D _ _

private lemma norm_b (θ : State n) : norm₂ (b θ) ≤ ‖A θ‖ * norm₂ (a θ) := by
  have := norm₂_mat (A θ).transpose (p θ)
  rw [transpose_norm] at this
  exact this.trans (mul_le_mul_of_nonneg_left (norm_p θ) (norm_nonneg _))

private lemma b_sub (hn : 0 < n) {M P L : ℝ} (θ θ' : State n) (hP : ‖A θ‖ ≤ P)
    (hM : norm₂ (a θ') ≤ M) (hL : norm₄ (a θ) ≤ L) :
    norm₂ (b θ' - b θ) ≤ (M + P) * dd θ' θ + P * L * Real.sqrt (2 * ((P + 1) * dd θ' θ)) := by
  have hP0 : 0 ≤ P := (norm_nonneg _).trans hP
  have hs := mat_sub (A θ').transpose (A θ).transpose (p θ') (p θ)
  rw [← Matrix.transpose_sub, transpose_norm, transpose_norm] at hs
  have hp := p_sub hn θ θ' hP hL
  calc norm₂ (b θ' - b θ) ≤ ‖A θ' - A θ‖ * norm₂ (p θ') + ‖A θ‖ * norm₂ (p θ' - p θ) := hs
    _ ≤ frob (A θ' - A θ) * M + P * (norm₂ (a θ' - a θ) +
          L * Real.sqrt (2 * ((P + 1) * dd θ' θ))) :=
        add_le_add (mul_le_mul (op_le_frob _) ((norm_p θ').trans hM) (norm₂_nonneg _)
          (frob_nonneg _)) (mul_le_mul hP hp (norm₂_nonneg _) hP0)
    _ ≤ _ := by nlinarith [dd_ge θ' θ, (norm₂_nonneg _).trans hM, frob_nonneg (A θ' - A θ),
        norm₂_nonneg (a θ' - a θ)]

/-- The secant slopes D̄_h of h from θ to θ'. -/
private def Sh (θ θ' : State n) (i : Fin n) : ℝ := sl (h θ' i) (h θ i)

/-- b̄ = Aᵀ(a ⊙ D̄_h) at θ (p8 (5.13)). -/
private def bbar (θ θ' : State n) (j : Fin n) : ℝ := ∑ i, A θ i j * (a θ i * Sh θ θ' i)

private lemma norm_aSh (θ θ' : State n) :
    norm₂ (fun i => a θ i * Sh θ θ' i) ≤ norm₂ (a θ) :=
  norm₂_le_of_sq _ _ fun i => by
    have := sl_mem (h θ' i) (h θ i)
    rw [mul_pow]
    exact mul_le_of_le_one_right (sq_nonneg _) (by unfold Sh; nlinarith)

private lemma norm_bbar (θ θ' : State n) : norm₂ (bbar θ θ') ≤ ‖A θ‖ * norm₂ (a θ) := by
  have := norm₂_mat (A θ).transpose (fun i => a θ i * Sh θ θ' i)
  rw [transpose_norm] at this
  exact this.trans (mul_le_mul_of_nonneg_left (norm_aSh θ θ') (norm_nonneg _))

private lemma bbar_sub (hn : 0 < n) {P L : ℝ} (θ θ' : State n) (hP : ‖A θ‖ ≤ P)
    (hL : norm₄ (a θ) ≤ L) :
    norm₂ (bbar θ θ' - b θ) ≤ P * L * Real.sqrt (2 * ((P + 1) * dd θ' θ)) := by
  have hs := mat_sub (A θ).transpose (A θ).transpose (fun i => a θ i * Sh θ θ' i) (p θ)
  rw [sub_self, norm_zero, zero_mul, zero_add, transpose_norm] at hs
  have he : (fun i => a θ i * Sh θ θ' i) - p θ = fun i => a θ i * (Sh θ θ' i - D (h θ i)) := by
    funext i
    simp only [p, Pi.sub_apply]
    ring
  rw [he] at hs
  rw [mul_assoc]
  exact hs.trans (mul_le_mul hP (holder_h hn θ θ' hP hL fun i => sl_fourth _ _)
    (norm₂_nonneg _) ((norm_nonneg _).trans hP))

/-- p8 (5.12): the exact secant decomposition of the output increment. -/
private lemma secant_eq (θ θ' : State n) :
    out θ' - out θ = (∑ i, z θ' i * (a θ' i - a θ i)) / n +
      (∑ i, a θ i * Sh θ θ' i * ∑ j, (A θ' i j - A θ i j) * x θ' j) / n +
      (∑ j, bbar θ θ' j * sl (u θ' j) (u θ j) * (u θ' j - u θ j)) / n := by
  have h3 : ∑ j, bbar θ θ' j * sl (u θ' j) (u θ j) * (u θ' j - u θ j) =
      ∑ i, a θ i * Sh θ θ' i * ∑ j, A θ i j * (x θ' j - x θ j) := by
    simp only [x, sl_mul, bbar, sum_mul, mul_sum]
    rw [sum_comm]
    exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
  rw [h3, out, out, ← sub_div, ← add_div, ← add_div, ← sum_sub_distrib, ← sum_add_distrib,
    ← sum_add_distrib]
  refine congrArg (· / (n : ℝ)) (sum_congr rfl fun i _ => ?_)
  have hz : z θ' i - z θ i = Sh θ θ' i * ((∑ j, (A θ' i j - A θ i j) * x θ' j) +
      ∑ j, A θ i j * (x θ' j - x θ j)) := by
    rw [z, z, sl_mul, Sh, h, h, ← sum_add_distrib, ← sum_sub_distrib]
    exact congrArg _ (sum_congr rfl fun _ _ => by ring)
  linear_combination a θ i * hz


/-! ### Weighted sums and preconditioned entries -/

private lemma wsum_le {ι : Type*} {S : Finset ι} {c X : ι → ℝ} {K : ℝ} (hc : ∀ s ∈ S, 0 ≤ c s)
    (hX : ∀ s ∈ S, X s ≤ K) : ∑ s ∈ S, c s * X s ≤ (∑ s ∈ S, c s) * K := by
  rw [sum_mul]
  exact sum_le_sum fun s hs => mul_le_mul_of_nonneg_left (hX s hs) (hc s hs)

private lemma abs_wsum_le {ι : Type*} {S : Finset ι} {c F : ι → ℝ} {K : ℝ}
    (hc : ∀ s ∈ S, 0 ≤ c s) (hF : ∀ s ∈ S, |F s| ≤ K) : |∑ s ∈ S, c s * F s| ≤ (∑ s ∈ S, c s) * K :=
  (abs_sum_le_sum_abs _ _).trans ((sum_congr rfl fun s hs => by
    rw [abs_mul, abs_of_nonneg (hc s hs)]).trans_le (wsum_le hc hF))

private lemma norm₂_wsum {ι : Type*} {S : Finset ι} {c : ι → ℝ} (hc : ∀ s ∈ S, 0 ≤ c s)
    (f : ι → Fin n → ℝ) :
    norm₂ (fun i => ∑ s ∈ S, c s * f s i) ≤ ∑ s ∈ S, c s * norm₂ (f s) :=
  (norm₂_sum S fun s i => c s * f s i).trans_eq
    (sum_congr rfl fun s hs => by rw [norm₂_smul, abs_of_nonneg (hc s hs)])

private lemma frob_wsum {ι : Type*} {S : Finset ι} {c : ι → ℝ} (hc : ∀ s ∈ S, 0 ≤ c s)
    (M : ι → Matrix (Fin n) (Fin n) ℝ) :
    frob (fun i j => ∑ s ∈ S, c s * M s i j) ≤ ∑ s ∈ S, c s * frob (M s) :=
  (frob_sum S fun s i j => c s * M s i j).trans_eq
    (sum_congr rfl fun s hs => by rw [frob_smul, abs_of_nonneg (hc s hs)])

private lemma norm₂_prec {Q S : Fin n → ℝ} {K : ℝ} (hK : 0 ≤ K) (hQ : ∀ i, 0 ≤ Q i ∧ Q i ≤ K) :
    norm₂ (fun i => Q i * S i) ≤ K * norm₂ S :=
  (norm₂_le_of_sq _ (fun i => K * S i) fun i => by
    rw [mul_pow, mul_pow]
    exact mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (hQ i).1 (hQ i).2 2) (sq_nonneg _)).trans_eq
    (by rw [norm₂_smul, abs_of_nonneg hK])

private lemma frob_prec {Q S : Matrix (Fin n) (Fin n) ℝ} {K : ℝ} (hK : 0 ≤ K)
    (hQ : ∀ i j, 0 ≤ Q i j ∧ Q i j ≤ K) : frob (fun i j => Q i j * S i j) ≤ K * frob S :=
  (frob_le_of_sq (N := fun i j => K * S i j) fun i j => by
    rw [mul_pow, mul_pow]
    exact mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (hQ i j).1 (hQ i j).2 2)
      (sq_nonneg _)).trans_eq (by rw [frob_smul, abs_of_nonneg hK])

/-! ### The executed update in ω-form (p8 (5.5)–(5.6)) -/

/-- The oriented momentum weight π_{t,s}(β₁) R_s; these sum to H_t. -/
private def wt (β₁ y : ℝ) (θ : ℕ → State n) (t s : ℕ) : ℝ := piW β₁ t s * (y - out (θ s))

/-- Adam's entrywise preconditioner (ε + √v̂)⁻¹ for the gradient history G. -/
private def prec (β₂ ε y : ℝ) (θ : ℕ → State n) (t : ℕ) (G : ℕ → ℝ) : ℝ :=
  (ε + Real.sqrt (∑ s ∈ range (t + 1), piW β₂ t s * (res y θ s * G s) ^ 2))⁻¹

private lemma sum_wt (η : ℝ) : ∑ s ∈ range (t + 1), η * wt β₁ y θ t s =
    η * Hm β₁ (fun s => y - out (θ s)) t := by
  rw [← mul_sum]
  rfl

private lemma wt_nonneg (hβ₁ : 0 ≤ β₁) (hpos : ∀ s ≤ t, 0 < y - out (θ s)) {s : ℕ}
    (hs : s ∈ range (t + 1)) : 0 ≤ wt β₁ y θ t s :=
  mul_nonneg (piW_nonneg hβ₁) (hpos s (Nat.lt_succ_iff.mp (mem_range.mp hs))).le

private lemma neg_upd (G : ℕ → ℝ) : -(η * upd β₁ β₂ ε t (fun s => res y θ s * G s)) =
    prec β₂ ε y θ t G * ∑ s ∈ range (t + 1), η * wt β₁ y θ t s * G s := by
  have he : ∑ s ∈ range (t + 1), piW β₁ t s * (res y θ s * G s) =
      -∑ s ∈ range (t + 1), wt β₁ y θ t s * G s := by
    rw [← sum_neg_distrib]
    exact sum_congr rfl fun _ _ => by simp only [wt, res]; ring
  rw [upd, he, prec, div_eq_mul_inv]
  simp only [mul_assoc, ← mul_sum]
  ring

private lemma a_inc (hT : IsTraj η β₁ β₂ ε y θ) (i : Fin n) : a (θ (t + 1)) i - a (θ t) i =
    prec β₂ ε y θ t (fun s => z (θ s) i) *
      ∑ s ∈ range (t + 1), η * wt β₁ y θ t s * z (θ s) i := by
  rw [hT.a_step, ← neg_upd]
  ring

private lemma u_inc (hT : IsTraj η β₁ β₂ ε y θ) (j : Fin n) : u (θ (t + 1)) j - u (θ t) j =
    prec β₂ ε y θ t (fun s => c (θ s) j) *
      ∑ s ∈ range (t + 1), η * wt β₁ y θ t s * c (θ s) j := by
  rw [hT.u_step, ← neg_upd]
  ring

private lemma A_inc (hT : IsTraj η β₁ β₂ ε y θ) (i j : Fin n) :
    A (θ (t + 1)) i j - A (θ t) i j = prec β₂ ε y θ t (fun s => p (θ s) i * x (θ s) j) *
      ∑ s ∈ range (t + 1), η * wt β₁ y θ t s * (p (θ s) i * x (θ s) j / n) := by
  rw [hT.A_step]
  simp only [mul_div_assoc', ← sum_div, ← neg_upd]
  ring

private lemma prec_mem (hε : 0 < ε) (G : ℕ → ℝ) :
    0 ≤ prec β₂ ε y θ t G ∧ prec β₂ ε y θ t G ≤ ε⁻¹ := by
  have hs := Real.sqrt_nonneg (∑ s ∈ range (t + 1), piW β₂ t s * (res y θ s * G s) ^ 2)
  exact ⟨inv_nonneg.mpr (by linarith), inv_anti₀ hε (by linarith)⟩

/-- p8 (5.6): a history bounded by R̄ keeps the preconditioner above 1/(ε + R̄). -/
private lemma prec_ge (hε : 0 < ε) (hβ₂ : 0 ≤ β₂) {Rb : ℝ} {G : ℕ → ℝ}
    (hG : ∀ s ≤ t, |res y θ s * G s| ≤ Rb) : (ε + Rb)⁻¹ ≤ prec β₂ ε y θ t G := by
  have hRb : 0 ≤ Rb := (abs_nonneg _).trans (hG 0 (Nat.zero_le t))
  have hv : ∑ s ∈ range (t + 1), piW β₂ t s * (res y θ s * G s) ^ 2 ≤ Rb ^ 2 := by
    calc _ ≤ ∑ s ∈ range (t + 1), piW β₂ t s * Rb ^ 2 := sum_le_sum fun s hs =>
          mul_le_mul_of_nonneg_left (by
            rw [← sq_abs]
            exact pow_le_pow_left₀ (abs_nonneg _) (hG s (Nat.lt_succ_iff.mp (mem_range.mp hs))) 2)
            (piW_nonneg hβ₂)
      _ = Rb ^ 2 := by rw [← sum_mul, sum_piW hβ₂, one_mul]
  have hs := Real.sqrt_nonneg (∑ s ∈ range (t + 1), piW β₂ t s * (res y θ s * G s) ^ 2)
  exact inv_anti₀ (by linarith) (by linarith [Real.sqrt_le_iff.mpr ⟨hRb, hv⟩])

private lemma norm_c (θ : State n) : norm₂ (c θ) ≤ ‖A θ‖ * norm₂ (a θ) :=
  (norm₂_le_of_sq _ _ fun j => by
    have := D_interval (u θ j)
    rw [c, mul_pow]
    exact mul_le_of_le_one_left (sq_nonneg _) (by nlinarith)).trans (norm_b θ)

/-- p8 (5.8) with the actual envelopes: one step of the oriented trajectory (residuals y − f_s > 0 through t) moves
    each readout entry by at most ℓ/ε, the hidden matrix by ℓ Ma/ε in Frobenius norm and the first layer by
    ℓ Pa Ma/ε, ℓ = η H_t. -/
theorem step_bounds (hn : 0 < n) (hT : IsTraj η β₁ β₂ ε y θ) (hε : 0 < ε) (hη : 0 ≤ η) (hβ₁ : 0 ≤ β₁)
    (hβ₂ : 0 ≤ β₂) (hpos : ∀ s ≤ t, 0 < y - out (θ s)) {Ma Pa : ℝ}
    (ha : ∀ s ≤ t, norm₂ (a (θ s)) ≤ Ma) (hA : ∀ s ≤ t, ‖A (θ s)‖ ≤ Pa) :
    (∀ i, |a (θ (t + 1)) i - a (θ t) i| ≤ η * Hm β₁ (fun s => y - out (θ s)) t / ε) ∧
    frob (A (θ (t + 1)) - A (θ t)) ≤ η * Hm β₁ (fun s => y - out (θ s)) t / ε * Ma ∧
    norm₂ (u (θ (t + 1)) - u (θ t)) ≤ η * Hm β₁ (fun s => y - out (θ s)) t / ε * (Pa * Ma) := by
  have hc : ∀ s ∈ range (t + 1), 0 ≤ η * wt β₁ y θ t s :=
    fun s hs => mul_nonneg hη (wt_nonneg hβ₁ hpos hs)
  have hr : ∀ {s}, s ∈ range (t + 1) → s ≤ t := fun hs => Nat.lt_succ_iff.mp (mem_range.mp hs)
  have hε' : 0 ≤ ε⁻¹ := inv_nonneg.mpr hε.le
  refine ⟨fun i => ?_, ?_, ?_⟩
  · rw [a_inc hT, abs_mul, abs_of_nonneg (prec_mem hε _).1]
    calc _ ≤ ε⁻¹ * ((∑ s ∈ range (t + 1), η * wt β₁ y θ t s) * 1) :=
          mul_le_mul (prec_mem hε _).2 (abs_wsum_le hc fun s _ => (Real.abs_tanh_lt_one _).le)
            (abs_nonneg _) hε'
      _ = _ := by rw [sum_wt]; ring
  · have he : A (θ (t + 1)) - A (θ t) = fun i j =>
        prec β₂ ε y θ t (fun s => p (θ s) i * x (θ s) j) *
          ∑ s ∈ range (t + 1), η * wt β₁ y θ t s * (p (θ s) i * x (θ s) j / n) := by
      ext i j
      exact A_inc hT i j
    rw [he]
    calc _ ≤ ε⁻¹ * frob (fun i j => ∑ s ∈ range (t + 1),
            η * wt β₁ y θ t s * (p (θ s) i * x (θ s) j / n)) :=
          frob_prec hε' fun i j => prec_mem hε _
      _ ≤ ε⁻¹ * ∑ s ∈ range (t + 1),
            η * wt β₁ y θ t s * frob (fun i j => p (θ s) i * x (θ s) j / n) :=
          mul_le_mul_of_nonneg_left (frob_wsum hc _) hε'
      _ ≤ ε⁻¹ * ((∑ s ∈ range (t + 1), η * wt β₁ y θ t s) * Ma) :=
          mul_le_mul_of_nonneg_left (wsum_le hc fun s hs => by
            rw [rank_one_norm]
            exact (mul_le_of_le_one_right (norm₂_nonneg _) (norm₂_tanh hn (u (θ s)))).trans
              ((norm_p _).trans (ha s (hr hs)))) hε'
      _ = _ := by rw [sum_wt]; ring
  · have hPa : 0 ≤ Pa := (norm_nonneg _).trans (hA t le_rfl)
    rw [show u (θ (t + 1)) - u (θ t) = _ from funext (u_inc hT)]
    calc _ ≤ ε⁻¹ * norm₂ (fun j => ∑ s ∈ range (t + 1), η * wt β₁ y θ t s * c (θ s) j) :=
          norm₂_prec hε' fun j => prec_mem hε _
      _ ≤ ε⁻¹ * ∑ s ∈ range (t + 1), η * wt β₁ y θ t s * norm₂ (c (θ s)) :=
          mul_le_mul_of_nonneg_left (norm₂_wsum hc _) hε'
      _ ≤ ε⁻¹ * ((∑ s ∈ range (t + 1), η * wt β₁ y θ t s) * (Pa * Ma)) :=
          mul_le_mul_of_nonneg_left (wsum_le hc fun s hs => (norm_c _).trans
            (mul_le_mul (hA s (hr hs)) (ha s (hr hs)) (norm₂_nonneg _) hPa)) hε'
      _ = _ := by rw [sum_wt]; ring


/-! ### History distances (p8 (5.9)) -/

private lemma dd_self (θ : State n) : dd θ θ = 0 := by
  have h := frob_sq' (A θ - A θ)
  simp only [sub_self, Matrix.zero_apply, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow,
    sum_const_zero, pow_eq_zero_iff] at h
  rw [dd, norm₂_sub_self, norm₂_sub_self, sub_self, h, add_zero, add_zero]

/-- One step moves the component distance by at most ℓ_t (1 + M + PM)/ε ≤ η R̄ B/ε. -/
private lemma step_dd (hn : 0 < n) (hT : IsTraj η β₁ β₂ ε y θ) (hε : 0 < ε) (hη : 0 ≤ η)
    (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 ≤ β₂) {Rb M P : ℝ}
    (hpos : ∀ s ≤ t, 0 < y - out (θ s)) (hle : ∀ s ≤ t, y - out (θ s) ≤ Rb)
    (hratio : ∀ s < t, (1 - (1 - β₁) / 4) * (y - out (θ s)) ≤ y - out (θ (s + 1)) ∧
      y - out (θ (s + 1)) ≤ y - out (θ s))
    (ha : ∀ s ≤ t, norm₂ (a (θ s)) ≤ M) (hA : ∀ s ≤ t, ‖A (θ s)‖ ≤ P) :
    dd (θ (t + 1)) (θ t) ≤ η * Rb * Bf M P / ε := by
  obtain ⟨hRH, hHR, -, -⟩ := momentum_bounds hβ₁ hβ₁' hpos hle hratio
  obtain ⟨hδa, hδA, hδu⟩ := step_bounds hn hT hε hη hβ₁ hβ₂ hpos ha hA
  have hM : 0 ≤ M := (norm₂_nonneg _).trans (ha t le_rfl)
  have hP : 0 ≤ P := (norm_nonneg _).trans (hA t le_rfl)
  set H := Hm β₁ (fun s => y - out (θ s)) t
  have hℓ : 0 ≤ η * H / ε := by have : 0 ≤ H := (hpos t le_rfl).le.trans hRH; positivity
  have hℓ' : η * H / ε ≤ η * Rb / ε := by gcongr
  calc dd (θ (t + 1)) (θ t) ≤ η * H / ε * (P * M) + η * H / ε * M + η * H / ε :=
        add_le_add (add_le_add hδu hδA) (norm₂_le_const hn hδa)
    _ ≤ η * Rb / ε * ((P + 2) * (M + 1)) := by nlinarith [mul_nonneg hP hM]
    _ = _ := by rw [Bf]; ring

private lemma dd_telescope {K : ℝ} (hstep : ∀ j < t, dd (θ (j + 1)) (θ j) ≤ K) :
    ∀ s ≤ t, dd (θ s) (θ t) ≤ ((t - s : ℕ) : ℝ) * K := by
  suffices ∀ k s, s + k = t → dd (θ s) (θ t) ≤ k * K by
    intro s hs
    exact this (t - s) s (by omega)
  intro k
  induction k with
  | zero => intro s hs; simp [← hs, dd_self]
  | succ k ih =>
    intro s hs
    calc dd (θ s) (θ t) ≤ dd (θ s) (θ (s + 1)) + dd (θ (s + 1)) (θ t) := dd_triangle _ _ _
      _ ≤ K + k * K := add_le_add ((dd_comm _ _).trans_le (hstep s (by omega)))
          (ih (s + 1) (by omega))
      _ = _ := by push_cast; ring

/-- p8 (5.9) in ω-form: Σ ηw_s δ_s ≤ ℓ d_* and d ≤ d_*. -/
private lemma hist_dist (hn : 0 < n) (hT : IsTraj η β₁ β₂ ε y θ) (hε : 0 < ε) (hη : 0 ≤ η)
    (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 ≤ β₂) {Rb M P : ℝ}
    (hpos : ∀ s ≤ t, 0 < y - out (θ s)) (hle : ∀ s ≤ t, y - out (θ s) ≤ Rb)
    (hratio : ∀ s < t, (1 - (1 - β₁) / 4) * (y - out (θ s)) ≤ y - out (θ (s + 1)) ∧
      y - out (θ (s + 1)) ≤ y - out (θ s))
    (ha : ∀ s ≤ t, norm₂ (a (θ s)) ≤ M) (hA : ∀ s ≤ t, ‖A (θ s)‖ ≤ P) :
    ∑ s ∈ range (t + 1), η * wt β₁ y θ t s * dd (θ s) (θ t) ≤
      η * Hm β₁ (fun s => y - out (θ s)) t * (4 * η * Rb * Bf M P / (ε * (1 - β₁))) ∧
    dd (θ (t + 1)) (θ t) ≤ 4 * η * Rb * Bf M P / (ε * (1 - β₁)) := by
  have hstep : ∀ j ≤ t, dd (θ (j + 1)) (θ j) ≤ η * Rb * Bf M P / ε := fun j hj =>
    step_dd hn hT hε hη hβ₁ hβ₁' hβ₂ (fun s hs => hpos s (hs.trans hj))
      (fun s hs => hle s (hs.trans hj)) (fun s hs => hratio s (hs.trans_le hj))
      (fun s hs => ha s (hs.trans hj)) (fun s hs => hA s (hs.trans hj))
  obtain ⟨hRH, -, -, hage⟩ := momentum_bounds hβ₁ hβ₁' hpos hle hratio
  set H := Hm β₁ (fun s => y - out (θ s)) t
  have hH : 0 < H := (hpos t le_rfl).trans_le hRH
  have hb : 0 < 1 - β₁ := by linarith
  have hK : 0 ≤ η * Rb * Bf M P / ε :=
    (dd_nonneg _ _).trans (hstep t le_rfl)
  have hds : η * Rb * Bf M P / ε * (4 / (1 - β₁)) = 4 * η * Rb * Bf M P / (ε * (1 - β₁)) := by
    field_simp
  have hage' : ∑ s ∈ range (t + 1), wt β₁ y θ t s * ((t - s : ℕ) : ℝ) ≤ H * (2 / (1 - β₁)) := by
    rw [← div_le_iff₀' hH, sum_div]
    exact hage.trans_eq' (sum_congr rfl fun _ _ => by simp only [wt]; ring)
  refine ⟨?_, (hstep t le_rfl).trans ?_⟩
  · calc _ ≤ ∑ s ∈ range (t + 1), η * wt β₁ y θ t s * (((t - s : ℕ) : ℝ) * (η * Rb * Bf M P / ε)) :=
          sum_le_sum fun s hs => mul_le_mul_of_nonneg_left
            (dd_telescope (fun j hj => hstep j hj.le) s (Nat.lt_succ_iff.mp (mem_range.mp hs)))
            (mul_nonneg hη (wt_nonneg hβ₁ hpos hs))
      _ = η * (η * Rb * Bf M P / ε) * ∑ s ∈ range (t + 1), wt β₁ y θ t s * ((t - s : ℕ) : ℝ) := by
          rw [mul_sum]
          exact sum_congr rfl fun _ _ => by ring
      _ ≤ η * (η * Rb * Bf M P / ε) * (H * (2 / (1 - β₁))) := by gcongr
      _ ≤ η * H * (η * Rb * Bf M P / ε * (4 / (1 - β₁))) := by
          have : 2 / (1 - β₁) ≤ 4 / (1 - β₁) := by gcongr; norm_num
          nlinarith [mul_nonneg (mul_nonneg hη hH.le) hK]
      _ = _ := by rw [hds]
  · rw [← hds]
    refine le_mul_of_one_le_right hK ?_
    rw [le_div_iff₀ hb]
    linarith

/-- Weighted Cauchy–Schwarz: Σ c √δ ≤ √(Σ c · Σ c δ). -/
private lemma wsum_sqrt_le {ι : Type*} {S : Finset ι} {c δ : ι → ℝ} (hc : ∀ s ∈ S, 0 ≤ c s)
    (hδ : ∀ s ∈ S, 0 ≤ δ s) :
    ∑ s ∈ S, c s * Real.sqrt (δ s) ≤ Real.sqrt ((∑ s ∈ S, c s) * ∑ s ∈ S, c s * δ s) := by
  have h := sum_mul_sq_le_sq_mul_sq S (fun s => Real.sqrt (c s))
    (fun s => Real.sqrt (c s) * Real.sqrt (δ s))
  have e1 : ∑ s ∈ S, Real.sqrt (c s) * (Real.sqrt (c s) * Real.sqrt (δ s)) =
      ∑ s ∈ S, c s * Real.sqrt (δ s) :=
    sum_congr rfl fun s hs => by rw [← mul_assoc, Real.mul_self_sqrt (hc s hs)]
  have e2 : ∑ s ∈ S, Real.sqrt (c s) ^ 2 = ∑ s ∈ S, c s :=
    sum_congr rfl fun s hs => Real.sq_sqrt (hc s hs)
  have e3 : ∑ s ∈ S, (Real.sqrt (c s) * Real.sqrt (δ s)) ^ 2 = ∑ s ∈ S, c s * δ s :=
    sum_congr rfl fun s hs => by rw [mul_pow, Real.sq_sqrt (hc s hs), Real.sq_sqrt (hδ s hs)]
  rw [e1, e2, e3] at h
  exact Real.le_sqrt_of_sq_le h


/-! ### The three secant terms, one history at a time (p8 (5.14)–(5.18)) -/

private lemma pull_vec {ι : Type*} (S : Finset ι) (r Q : Fin n → ℝ) (c : ι → ℝ)
    (F : ι → Fin n → ℝ) : (∑ i, r i * (Q i * ∑ s ∈ S, c s * F s i)) / n =
      ∑ s ∈ S, c s * ((∑ i, Q i * F s i * r i) / n) := by
  simp only [mul_sum, sum_div]
  rw [sum_comm]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

private lemma pull_mat {ι : Type*} (S : Finset ι) (r q : Fin n → ℝ) (Q : Fin n → Fin n → ℝ)
    (c : ι → ℝ) (F : ι → Fin n → Fin n → ℝ) :
    (∑ i, r i * ∑ j, Q i j * (∑ s ∈ S, c s * F s i j) * q j) / n =
      ∑ s ∈ S, c s * ((∑ i, r i * ∑ j, Q i j * F s i j * q j) / n) := by
  simp only [mul_sum, sum_mul, sum_div]
  conv_rhs => rw [sum_comm]
  refine sum_congr rfl fun _ _ => ?_
  rw [sum_comm]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

/-- Readout term (5.14): retain ⟨P_a z_t, z_t⟩ₙ ≥ Z_t²/D_*. -/
private lemma X1_lower (hn : 0 < n) (hε : 0 < ε) {Rb P : ℝ} (hRb : 0 ≤ Rb) {Q : Fin n → ℝ}
    (hQ : ∀ i, (ε + Rb)⁻¹ ≤ Q i ∧ Q i ≤ ε⁻¹) (θs θ θ' : State n) (hP : ‖A θ‖ ≤ P) :
    norm₂ (z θ) ^ 2 / (ε + Rb) - ε⁻¹ * ((P + 1) * dd θs θ + (P + 1) * dd θ' θ) ≤
      (∑ i, Q i * z θs i * z θ' i) / n := by
  have hK : 0 ≤ ε⁻¹ := inv_nonneg.mpr hε.le
  have hD : 0 ≤ (ε + Rb)⁻¹ := inv_nonneg.mpr (by linarith)
  have hP1 : 0 ≤ P + 1 := by linarith [(norm_nonneg _).trans hP]
  have hl := pair_lower hK (fun i => abs_le.mpr ⟨by linarith [(hQ i).1], (hQ i).2⟩)
    (z θs) (z θ') (z θ) (z θ)
  have hbase : norm₂ (z θ) ^ 2 / (ε + Rb) ≤ (∑ i, Q i * z θ i * z θ i) / n := by
    calc _ = (∑ i, (ε + Rb)⁻¹ * z θ i ^ 2) / n := by rw [norm₂_sq, ← mul_sum]; ring
      _ ≤ _ := div_le_div_of_nonneg_right (sum_le_sum fun i _ => by
          nlinarith [(hQ i).1, sq_nonneg (z θ i)]) (Nat.cast_nonneg n)
  have e1 : norm₂ (z θs - z θ) * norm₂ (z θ') ≤ (P + 1) * dd θs θ :=
    (mul_le_mul ((z_sub θ θs).trans (h_sub hn θ θs hP)) (norm₂_tanh hn (h θ'))
      (norm₂_nonneg _) (mul_nonneg hP1 (dd_nonneg _ _))).trans_eq (mul_one _)
  have e2 : norm₂ (z θ) * norm₂ (z θ' - z θ) ≤ (P + 1) * dd θ' θ :=
    (mul_le_mul (norm₂_tanh hn (h θ)) ((z_sub θ θ').trans (h_sub hn θ θ' hP))
      (norm₂_nonneg _) zero_le_one).trans_eq (one_mul _)
  linarith [mul_le_mul_of_nonneg_left (add_le_add e1 e2) hK]

/-- Matrix term (5.15)–(5.16): retain a_i² D̄_h D(h_s) P_A x_j² ≥ 0. -/
private lemma X2_lower (hn : 0 < n) (hε : 0 < ε) {M : ℝ} {Q : Fin n → Fin n → ℝ}
    (hQ : ∀ i j, 0 ≤ Q i j ∧ Q i j ≤ ε⁻¹) (θs θ θ' : State n) (hM : norm₂ (a θ) ≤ M) :
    -(ε⁻¹ * ((M + M ^ 2) * dd θs θ + M ^ 2 * dd θ' θ)) ≤
      (∑ i, a θ i * Sh θ θ' i * ∑ j, Q i j * (p θs i * x θs j / n) * x θ' j) / n := by
  have hK : 0 ≤ ε⁻¹ := inv_nonneg.mpr hε.le
  have hM0 : 0 ≤ M := (norm₂_nonneg _).trans hM
  have he : (∑ i, a θ i * Sh θ θ' i * ∑ j, Q i j * (p θs i * x θs j / n) * x θ' j) / n =
      (∑ i, ∑ j, Q i j * (a θ i * Sh θ θ' i * p θs i) * (x θs j * x θ' j)) / n ^ 2 := by
    rw [sq, ← div_div]
    refine congrArg (· / (n : ℝ)) ?_
    rw [sum_div]
    exact sum_congr rfl fun i _ => by rw [mul_sum, sum_div]; exact sum_congr rfl fun j _ => by ring
  have hx : ∀ θ₀ : State n, ∀ j, |x θ₀ j| ≤ 1 := fun θ₀ j => (Real.abs_tanh_lt_one _).le
  have hS : ∀ i, 0 ≤ Sh θ θ' i * D (h θs i) ∧ Sh θ θ' i * D (h θs i) ≤ 1 := fun i =>
    ⟨mul_nonneg (sl_mem _ _).1 (D_interval _).1,
      (mul_le_of_le_one_right (sl_mem _ _).1 (D_interval _).2).trans (sl_mem _ _).2⟩
  have hb := bilin_lower hn hQ (fun i => a θ i * Sh θ θ' i * p θs i) (fun j => x θs j * x θ' j)
    (fun i => a θ i * a θ i * (Sh θ θ' i * D (h θs i))) (fun j => x θ j * x θ j)
    (fun i => mul_nonneg (mul_self_nonneg _) (hS i).1) (fun j => mul_self_nonneg _)
    (fun j => by
      rw [abs_mul]
      exact (mul_le_of_le_one_right (abs_nonneg _) (hx θ' j)).trans (hx θs j))
  -- the three ℓ¹ costs
  have c1 : (∑ i, |a θ i * Sh θ θ' i * p θs i - a θ i * a θ i * (Sh θ θ' i * D (h θs i))|) / n ≤
      M * dd θs θ := by
    calc _ ≤ (∑ i, |a θ i * (a θs - a θ) i|) / n :=
          div_le_div_of_nonneg_right (sum_le_sum fun i _ => by
            rw [show a θ i * Sh θ θ' i * p θs i - a θ i * a θ i * (Sh θ θ' i * D (h θs i)) =
                (Sh θ θ' i * D (h θs i)) * (a θ i * (a θs - a θ) i) by
                simp only [p, Pi.sub_apply]; ring,
              abs_mul, abs_of_nonneg (hS i).1]
            exact mul_le_of_le_one_left (abs_nonneg _) (hS i).2) (Nat.cast_nonneg n)
      _ ≤ norm₂ (a θ) * norm₂ (a θs - a θ) := l1_le _ _
      _ ≤ M * dd θs θ := mul_le_mul hM (dd_ge θs θ).2.2 (norm₂_nonneg _) hM0
  have c2 : (∑ i, a θ i * a θ i * (Sh θ θ' i * D (h θs i))) / n ≤ M ^ 2 := by
    calc _ ≤ (∑ i, a θ i ^ 2) / n := div_le_div_of_nonneg_right (sum_le_sum fun i _ => by
          rw [← sq]; exact mul_le_of_le_one_right (sq_nonneg _) (hS i).2) (Nat.cast_nonneg n)
      _ = norm₂ (a θ) ^ 2 := (norm₂_sq _).symm
      _ ≤ M ^ 2 := pow_le_pow_left₀ (norm₂_nonneg _) hM 2
  have c3 : (∑ j, |x θs j * x θ' j - x θ j * x θ j|) / n ≤ dd θs θ + dd θ' θ := by
    calc _ ≤ (∑ j, |(x θs - x θ) j|) / n + (∑ j, |(x θ' - x θ) j|) / n := by
          rw [← add_div, ← sum_add_distrib]
          refine div_le_div_of_nonneg_right (sum_le_sum fun j _ => ?_) (Nat.cast_nonneg n)
          rw [show x θs j * x θ' j - x θ j * x θ j =
            (x θs - x θ) j * x θ' j + x θ j * (x θ' - x θ) j by simp only [Pi.sub_apply]; ring]
          refine (abs_add_le _ _).trans (add_le_add ?_ ?_) <;> rw [abs_mul]
          · exact mul_le_of_le_one_right (abs_nonneg _) (hx θ' j)
          · exact mul_le_of_le_one_left (abs_nonneg _) (hx θ j)
      _ ≤ norm₂ (u θs - u θ) + norm₂ (u θ' - u θ) := add_le_add
          ((l1_le_one hn _).trans (x_sub θ θs)) ((l1_le_one hn _).trans (x_sub θ θ'))
      _ ≤ _ := add_le_add (dd_ge θs θ).1 (dd_ge θ' θ).1
  have c23 := mul_le_mul c2 c3 (div_nonneg (sum_nonneg fun j _ => abs_nonneg _) (Nat.cast_nonneg n))
    (sq_nonneg M)
  rw [he]
  refine hb.trans' (neg_le_neg (mul_le_mul_of_nonneg_left ?_ hK))
  linarith

/-- First-layer term (5.17)–(5.18): retain b_t² D̄_u D(u_s) P_u ≥ 0. -/
private lemma X3_lower (hn : 0 < n) (hε : 0 < ε) {M L P : ℝ} {Q : Fin n → ℝ}
    (hQ : ∀ j, 0 ≤ Q j ∧ Q j ≤ ε⁻¹) (θs θ θ' : State n) (hP : ‖A θ‖ ≤ P) (hPs : ‖A θs‖ ≤ P)
    (hM : norm₂ (a θ) ≤ M) (hMs : norm₂ (a θs) ≤ M) (hL : norm₄ (a θ) ≤ L) :
    -(ε⁻¹ * (P * M * (P * L * Real.sqrt (2 * ((P + 1) * dd θ' θ))) +
        P * M * ((M + P) * dd θs θ + P * L * Real.sqrt (2 * ((P + 1) * dd θs θ))))) ≤
      (∑ j, Q j * c θs j * (bbar θ θ' j * sl (u θ' j) (u θ j))) / n := by
  have hK : 0 ≤ ε⁻¹ := inv_nonneg.mpr hε.le
  have hM0 : 0 ≤ M := (norm₂_nonneg _).trans hM
  have hP0 : 0 ≤ P := (norm_nonneg _).trans hP
  have hL0 : 0 ≤ L := (Real.sqrt_nonneg _).trans hL
  set q : Fin n → ℝ := fun j => Q j * D (u θs j) * sl (u θ' j) (u θ j)
  have hq : ∀ j, 0 ≤ q j ∧ q j ≤ ε⁻¹ := fun j =>
    ⟨mul_nonneg (mul_nonneg (hQ j).1 (D_interval _).1) (sl_mem _ _).1,
      (mul_le_of_le_one_right (mul_nonneg (hQ j).1 (D_interval _).1) (sl_mem _ _).2).trans
        ((mul_le_of_le_one_right (hQ j).1 (D_interval _).2).trans (hQ j).2)⟩
  have he : (∑ j, Q j * c θs j * (bbar θ θ' j * sl (u θ' j) (u θ j))) / n =
      (∑ j, q j * bbar θ θ' j * b θs j) / n :=
    congrArg (· / (n : ℝ)) (sum_congr rfl fun j _ => by simp only [q, c]; ring)
  have hl := pair_lower hK (fun j => abs_le.mpr ⟨by linarith [(hq j).1], (hq j).2⟩)
    (bbar θ θ') (b θs) (b θ) (b θ)
  have h0 : 0 ≤ (∑ j, q j * b θ j * b θ j) / n :=
    div_nonneg (sum_nonneg fun j _ => by
      rw [mul_assoc]
      exact mul_nonneg (hq j).1 (mul_self_nonneg _)) (Nat.cast_nonneg n)
  have hbs : norm₂ (b θs) ≤ P * M :=
    (norm_b θs).trans (mul_le_mul hPs hMs (norm₂_nonneg _) hP0)
  have e1 := mul_le_mul (bbar_sub hn θ θ' hP hL) hbs (norm₂_nonneg _)
    (mul_nonneg (mul_nonneg hP0 hL0) (Real.sqrt_nonneg _))
  have e2 := mul_le_mul ((norm_b θ).trans (mul_le_mul hP hM (norm₂_nonneg _) hP0))
    (b_sub hn θ θs hP hMs hL) (norm₂_nonneg _) (mul_nonneg hP0 hM0)
  rw [he]
  nlinarith [mul_le_mul_of_nonneg_left (add_le_add e1 e2) hK]


/-! ### Assembly -/

/-- The per-history error of (5.14) + (5.16) + (5.18), for δ = δ_s and d the current step. -/
private def err (M L P δ d : ℝ) : ℝ :=
  (P + 1) * δ + (P + 1) * d + ((M + M ^ 2) * δ + M ^ 2 * d) +
    (P * M * (P * L * Real.sqrt (2 * ((P + 1) * d))) +
      P * M * ((M + P) * δ + P * L * Real.sqrt (2 * ((P + 1) * δ))))

/-- Inserting (5.9) and d_* ≤ √d_*, √(P+1) ≤ P+1 bounds the averaged error by C √d_*. -/
private lemma err_sum {ι : Type*} {S : Finset ι} {c δ : ι → ℝ} {M L P d ds ℓ : ℝ} (hM : 0 ≤ M)
    (hL : 0 ≤ L) (hP : 0 ≤ P) (hc : ∀ s ∈ S, 0 ≤ c s) (hδ : ∀ s ∈ S, 0 ≤ δ s)
    (hℓ : ∑ s ∈ S, c s = ℓ) (h1 : ∑ s ∈ S, c s * δ s ≤ ℓ * ds)
    (h2 : ∑ s ∈ S, c s * Real.sqrt (δ s) ≤ ℓ * Real.sqrt ds) (hd : 0 ≤ d) (hdd : d ≤ ds)
    (hds : ds ≤ 1) : ∑ s ∈ S, c s * err M L P (δ s) d ≤ ℓ * (Cf M L P * Real.sqrt ds) := by
  set κ := Real.sqrt (2 * (P + 1))
  have hsq : ∀ v, 0 ≤ v → Real.sqrt (2 * ((P + 1) * v)) = κ * Real.sqrt v := fun v hv => by
    rw [← mul_assoc, Real.sqrt_mul (by positivity)]
  set α := P + 1 + M + M ^ 2 + P * M * (M + P)
  set γ := P ^ 2 * M * L
  have he : ∑ s ∈ S, c s * err M L P (δ s) d = α * ∑ s ∈ S, c s * δ s +
      ((P + 1 + M ^ 2) * d + γ * κ * Real.sqrt d) * ∑ s ∈ S, c s +
        γ * κ * ∑ s ∈ S, c s * Real.sqrt (δ s) := by
    rw [mul_sum, mul_sum, mul_sum, ← sum_add_distrib, ← sum_add_distrib]
    exact sum_congr rfl fun s hs => by rw [err, hsq _ (hδ s hs), hsq d hd]; ring
  have hℓ0 : 0 ≤ ℓ := hℓ ▸ sum_nonneg hc
  have hds0 : 0 ≤ ds := hd.trans hdd
  have hsd : ds ≤ Real.sqrt ds := (Real.le_sqrt hds0 hds0).mpr (by nlinarith)
  have hκ : κ ≤ 2 * (P + 1) := Real.sqrt_le_iff.mpr ⟨by positivity, by nlinarith⟩
  have hγκ : 0 ≤ γ * κ := by positivity
  rw [he, hℓ]
  calc _ ≤ α * (ℓ * ds) + ((P + 1 + M ^ 2) * ds + γ * κ * Real.sqrt ds) * ℓ +
        γ * κ * (ℓ * Real.sqrt ds) := by
        gcongr
    _ ≤ ℓ * (Cf M L P * Real.sqrt ds) := by
        have h3 := mul_le_mul_of_nonneg_left hsd (by positivity : 0 ≤ ℓ * (α + (P + 1 + M ^ 2)))
        have h4 := mul_le_mul_of_nonneg_left hκ
          (by positivity : 0 ≤ 2 * γ * ℓ * Real.sqrt ds)
        unfold Cf
        nlinarith

/-- The lower half of (5.3) before averaging the errors. -/
private lemma secant_lower (hn : 0 < n) (hT : IsTraj η β₁ β₂ ε y θ) (hε : 0 < ε) (hη : 0 ≤ η)
    (hβ₁ : 0 ≤ β₁) (hβ₂ : 0 ≤ β₂) {Rb M L P : ℝ}
    (hpos : ∀ s ≤ t, 0 < y - out (θ s)) (hle : ∀ s ≤ t, y - out (θ s) ≤ Rb)
    (ha : ∀ s ≤ t, norm₂ (a (θ s)) ≤ M) (ha4 : ∀ s ≤ t, norm₄ (a (θ s)) ≤ L)
    (hA : ∀ s ≤ t, ‖A (θ s)‖ ≤ P) :
    η * Hm β₁ (fun s => y - out (θ s)) t * (norm₂ (z (θ t)) ^ 2 / (ε + Rb)) -
        ε⁻¹ * ∑ s ∈ range (t + 1),
          η * wt β₁ y θ t s * err M L P (dd (θ s) (θ t)) (dd (θ (t + 1)) (θ t)) ≤
      out (θ (t + 1)) - out (θ t) := by
  have hRb : 0 ≤ Rb := (hpos t le_rfl).le.trans (hle t le_rfl)
  have hz : ∀ i, ∀ s ≤ t, |res y θ s * z (θ s) i| ≤ Rb := fun _ s hs => by
    rw [abs_mul, res, abs_sub_comm, abs_of_pos (hpos s hs)]
    exact (mul_le_of_le_one_right (hpos s hs).le (Real.abs_tanh_lt_one _).le).trans (hle s hs)
  rw [secant_eq]
  simp only [a_inc hT, u_inc hT, A_inc hT]
  rw [pull_vec, pull_mat, pull_vec, ← sum_add_distrib, ← sum_add_distrib, ← sum_wt, sum_mul,
    mul_sum, ← sum_sub_distrib]
  refine sum_le_sum fun s hs => ?_
  have hst : s ≤ t := Nat.lt_succ_iff.mp (mem_range.mp hs)
  have h1 := X1_lower hn hε hRb (fun i => ⟨prec_ge hε hβ₂ (hz i), (prec_mem hε _).2⟩)
    (θ s) (θ t) (θ (t + 1)) (hA t le_rfl)
  have h2 := X2_lower hn hε (Q := fun i j => prec β₂ ε y θ t fun s => p (θ s) i * x (θ s) j)
    (fun i j => prec_mem hε _) (θ s) (θ t) (θ (t + 1)) (ha t le_rfl)
  have h3 := X3_lower hn hε (Q := fun j => prec β₂ ε y θ t fun s => c (θ s) j)
    (fun j => prec_mem hε _) (θ s) (θ t) (θ (t + 1)) (hA t le_rfl)
    (hA s hst) (ha t le_rfl) (ha s hst) (ha4 t le_rfl)
  have hc := mul_nonneg hη (wt_nonneg hβ₁ hpos hs)
  calc _ = η * wt β₁ y θ t s * (norm₂ (z (θ t)) ^ 2 / (ε + Rb) -
        ε⁻¹ * err M L P (dd (θ s) (θ t)) (dd (θ (t + 1)) (θ t))) := by ring
    _ ≤ _ := by
        rw [← mul_add, ← mul_add]
        exact mul_le_mul_of_nonneg_left (by unfold err; linarith) hc

private lemma inner_le (v w : Fin n → ℝ) : (∑ i, v i * w i) / n ≤ norm₂ v * norm₂ w :=
  (div_le_div_of_nonneg_right (sum_le_sum fun _ _ => le_abs_self _) (Nat.cast_nonneg n)).trans
    (l1_le v w)

/-- The upper half of (5.3), p8 (5.19). -/
private lemma secant_upper (hn : 0 < n) (hT : IsTraj η β₁ β₂ ε y θ) (hε : 0 < ε) (hη : 0 ≤ η)
    (hβ₁ : 0 ≤ β₁) (hβ₂ : 0 ≤ β₂) {M P : ℝ} (hpos : ∀ s ≤ t, 0 < y - out (θ s))
    (hRH : 0 ≤ Hm β₁ (fun s => y - out (θ s)) t)
    (ha : ∀ s ≤ t, norm₂ (a (θ s)) ≤ M) (hA : ∀ s ≤ t, ‖A (θ s)‖ ≤ P) :
    out (θ (t + 1)) - out (θ t) ≤ η * Hm β₁ (fun s => y - out (θ s)) t * Bf M P ^ 2 / ε := by
  obtain ⟨hδa, hδA, hδu⟩ := step_bounds hn hT hε hη hβ₁ hβ₂ hpos ha hA
  set ℓ := η * Hm β₁ (fun s => y - out (θ s)) t / ε
  have hℓ : 0 ≤ ℓ := by positivity
  have hM : 0 ≤ M := (norm₂_nonneg _).trans (ha t le_rfl)
  have hP : 0 ≤ P := (norm_nonneg _).trans (hA t le_rfl)
  have hx := norm₂_tanh hn (u (θ (t + 1)))
  have t1 : (∑ i, z (θ (t + 1)) i * (a (θ (t + 1)) i - a (θ t) i)) / n ≤ 1 * ℓ :=
    (inner_le _ (a (θ (t + 1)) - a (θ t))).trans (mul_le_mul (norm₂_tanh hn _)
      (norm₂_le_const hn hδa) (norm₂_nonneg _) zero_le_one)
  have t2 : (∑ i, a (θ t) i * Sh (θ t) (θ (t + 1)) i *
      ∑ j, (A (θ (t + 1)) i j - A (θ t) i j) * x (θ (t + 1)) j) / n ≤ M * (ℓ * M) :=
    (inner_le _ _).trans (mul_le_mul ((norm_aSh _ _).trans (ha t le_rfl))
      ((norm₂_mat (A (θ (t + 1)) - A (θ t)) _).trans ((mul_le_mul (op_le_frob _) hx
        (norm₂_nonneg _) (frob_nonneg _)).trans (by rw [mul_one]; exact hδA)))
      (norm₂_nonneg _) hM)
  have hbS : norm₂ (fun j => bbar (θ t) (θ (t + 1)) j * sl (u (θ (t + 1)) j) (u (θ t) j)) ≤
      P * M :=
    (norm₂_le_of_sq _ (bbar (θ t) (θ (t + 1))) fun j => by
      have := sl_mem (u (θ (t + 1)) j) (u (θ t) j)
      rw [mul_pow]
      exact mul_le_of_le_one_right (sq_nonneg _) (by nlinarith)).trans
      ((norm_bbar _ _).trans (mul_le_mul (hA t le_rfl) (ha t le_rfl) (norm₂_nonneg _) hP))
  have t3 : (∑ j, bbar (θ t) (θ (t + 1)) j * sl (u (θ (t + 1)) j) (u (θ t) j) *
      (u (θ (t + 1)) j - u (θ t) j)) / n ≤ P * M * (ℓ * (P * M)) :=
    (inner_le _ (u (θ (t + 1)) - u (θ t))).trans
      (mul_le_mul hbS hδu (norm₂_nonneg _) (mul_nonneg hP hM))
  rw [secant_eq]
  calc _ ≤ ℓ * (1 + M ^ 2 + P ^ 2 * M ^ 2) := by nlinarith
    _ ≤ ℓ * Bf M P ^ 2 := mul_le_mul_of_nonneg_left (by
        unfold Bf
        nlinarith [mul_nonneg hP hM, mul_nonneg (mul_nonneg hP hM) hM, mul_nonneg hP hP]) hℓ
    _ = _ := by ring


/-- p8 (5.4) before inserting the distance bound: ‖δa‖ₙ ≤ ε⁻¹ (ℓ Z_t + Σ ηw_s ‖z_s − z_t‖ₙ). -/
private lemma readout_step (hT : IsTraj η β₁ β₂ ε y θ) (hε : 0 < ε) (hη : 0 ≤ η) (hβ₁ : 0 ≤ β₁)
    (hpos : ∀ s ≤ t, 0 < y - out (θ s)) :
    norm₂ (a (θ (t + 1)) - a (θ t)) ≤ ε⁻¹ * (η * Hm β₁ (fun s => y - out (θ s)) t *
      norm₂ (z (θ t)) + ∑ s ∈ range (t + 1), η * wt β₁ y θ t s * norm₂ (z (θ s) - z (θ t))) := by
  have hc : ∀ s ∈ range (t + 1), 0 ≤ η * wt β₁ y θ t s :=
    fun s hs => mul_nonneg hη (wt_nonneg hβ₁ hpos hs)
  have he : (fun i => ∑ s ∈ range (t + 1), η * wt β₁ y θ t s * z (θ s) i) =
      (fun i => η * Hm β₁ (fun s => y - out (θ s)) t * z (θ t) i) +
        fun i => ∑ s ∈ range (t + 1), η * wt β₁ y θ t s * (z (θ s) - z (θ t)) i := by
    funext i
    rw [Pi.add_apply, ← sum_wt, sum_mul, ← sum_add_distrib]
    exact sum_congr rfl fun _ _ => by simp only [Pi.sub_apply]; ring
  rw [show a (θ (t + 1)) - a (θ t) = _ from funext (a_inc hT)]
  refine (norm₂_prec (inv_nonneg.mpr hε.le) fun i => prec_mem hε _).trans
    (mul_le_mul_of_nonneg_left ?_ (inv_nonneg.mpr hε.le))
  rw [he]
  refine (norm₂_add _ _).trans (add_le_add (le_of_eq ?_) (norm₂_wsum hc _))
  rw [norm₂_smul, abs_of_nonneg (by rw [← sum_wt]; exact sum_nonneg hc)]

/-- p8 Lemma 5, (5.3)–(5.4): with D_* = ε + R̄ and d_* = 4 η R̄ B / (ε (1 − β₁)) ≤ 1. -/
theorem secant (hn : 0 < n) (hT : IsTraj η β₁ β₂ ε y θ) (hε : 0 < ε) (hη : 0 < η) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1)
    (hβ₂ : 0 ≤ β₂) {Rb M L P : ℝ}
    (hpos : ∀ s ≤ t, 0 < y - out (θ s)) (hle : ∀ s ≤ t, y - out (θ s) ≤ Rb)
    (hratio : ∀ s < t, (1 - (1 - β₁) / 4) * (y - out (θ s)) ≤ y - out (θ (s + 1)) ∧
      y - out (θ (s + 1)) ≤ y - out (θ s))
    (ha : ∀ s ≤ t, norm₂ (a (θ s)) ≤ M) (ha4 : ∀ s ≤ t, norm₄ (a (θ s)) ≤ L) (hA : ∀ s ≤ t, ‖A (θ s)‖ ≤ P)
    (hd : 4 * η * Rb * Bf M P / (ε * (1 - β₁)) ≤ 1) :
    η * Hm β₁ (fun s => y - out (θ s)) t * (norm₂ (z (θ t)) ^ 2 / (ε + Rb)
        - Cf M L P / ε * Real.sqrt (4 * η * Rb * Bf M P / (ε * (1 - β₁)))) ≤ out (θ (t + 1)) - out (θ t) ∧
    out (θ (t + 1)) - out (θ t) ≤ η * Hm β₁ (fun s => y - out (θ s)) t * Bf M P ^ 2 / ε ∧
    norm₂ (a (θ (t + 1)) - a (θ t)) ≤ η * Hm β₁ (fun s => y - out (θ s)) t / ε *
      (norm₂ (z (θ t)) + (P + 1) * (4 * η * Rb * Bf M P / (ε * (1 - β₁)))) := by
  have hM : 0 ≤ M := (norm₂_nonneg _).trans (ha t le_rfl)
  have hP : 0 ≤ P := (norm_nonneg _).trans (hA t le_rfl)
  have hL : 0 ≤ L := (Real.sqrt_nonneg _).trans (ha4 t le_rfl)
  obtain ⟨hRH, -, -, -⟩ := momentum_bounds hβ₁ hβ₁' hpos hle hratio
  obtain ⟨hS1, hdd⟩ := hist_dist hn hT hε hη.le hβ₁ hβ₁' hβ₂ hpos hle hratio ha hA
  set H := Hm β₁ (fun s => y - out (θ s)) t
  set ds := 4 * η * Rb * Bf M P / (ε * (1 - β₁))
  have hH : 0 ≤ η * H := mul_nonneg hη.le ((hpos t le_rfl).le.trans hRH)
  have hc : ∀ s ∈ range (t + 1), 0 ≤ η * wt β₁ y θ t s :=
    fun s hs => mul_nonneg hη.le (wt_nonneg hβ₁ hpos hs)
  have hds : 0 ≤ ds := (dd_nonneg _ _).trans hdd
  have hS2 : ∑ s ∈ range (t + 1), η * wt β₁ y θ t s * Real.sqrt (dd (θ s) (θ t)) ≤
      η * H * Real.sqrt ds := by
    refine (wsum_sqrt_le hc fun s _ => dd_nonneg _ _).trans ?_
    rw [sum_wt]
    calc _ ≤ Real.sqrt (η * H * (η * H * ds)) :=
          Real.sqrt_le_sqrt (mul_le_mul_of_nonneg_left hS1 hH)
      _ = _ := by rw [← mul_assoc, Real.sqrt_mul (mul_self_nonneg _), Real.sqrt_mul_self hH]
  refine ⟨?_, secant_upper hn hT hε hη.le hβ₁ hβ₂ hpos ((hpos t le_rfl).le.trans hRH) ha hA, ?_⟩
  · have herr := err_sum hM hL hP hc (fun s _ => dd_nonneg _ _) (sum_wt η) hS1 hS2
      (dd_nonneg _ _) hdd hd
    have hlow := secant_lower hn hT hε hη.le hβ₁ hβ₂ hpos hle ha ha4 hA
    calc _ = η * H * (norm₂ (z (θ t)) ^ 2 / (ε + Rb)) -
          ε⁻¹ * (η * H * (Cf M L P * Real.sqrt ds)) := by ring
      _ ≤ _ := hlow.trans' (by linarith [mul_le_mul_of_nonneg_left herr (inv_nonneg.mpr hε.le)])
  · have hz : ∑ s ∈ range (t + 1), η * wt β₁ y θ t s * norm₂ (z (θ s) - z (θ t)) ≤
        (P + 1) * (η * H * ds) := by
      calc _ ≤ ∑ s ∈ range (t + 1), η * wt β₁ y θ t s * ((P + 1) * dd (θ s) (θ t)) :=
            sum_le_sum fun s hs => mul_le_mul_of_nonneg_left
              ((z_sub _ _).trans (h_sub hn _ _ (hA t le_rfl))) (hc s hs)
        _ = (P + 1) * ∑ s ∈ range (t + 1), η * wt β₁ y θ t s * dd (θ s) (θ t) := by
            rw [mul_sum]
            exact sum_congr rfl fun _ _ => by ring
        _ ≤ _ := mul_le_mul_of_nonneg_left hS1 (by linarith)
    calc _ ≤ ε⁻¹ * (η * H * norm₂ (z (θ t)) + (P + 1) * (η * H * ds)) :=
          (readout_step hT hε hη.le hβ₁ hpos).trans
            (mul_le_mul_of_nonneg_left (by linarith) (inv_nonneg.mpr hε.le))
      _ = _ := by ring

end TensorEngine.UniformInTime.Adam
