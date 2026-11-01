import TensorEngine.Proofs.UniformInTime.Tanh

/-! Readout tails and discrete invariants for the engine's executed order-one-target steps. -/

open scoped BigOperators Matrix.Norms.L2Operator

namespace TensorEngine.UniformInTime.Tanh

noncomputable section

variable {n : ℕ}

/-- The normalized pairing is the empirical dot product already used by `out`. -/
lemma inner_normalized (v w : Fin n → ℝ) :
    inner ℝ (normalized v) (normalized w) = (∑ i, v i * w i) / n := by
  simp [normalized, inner_smul_left, inner_smul_right, PiLp.inner_apply,
    ← mul_assoc, ← pow_two, Real.sq_sqrt (Nat.cast_nonneg n), div_eq_mul_inv, mul_comm]

private lemma normalized_add (v w : Fin n → ℝ) : normalized (v + w) = normalized v + normalized w := by
  ext i
  simp [normalized]

private lemma normalized_smul (s : ℝ) (v : Fin n → ℝ) : normalized (s • v) = s • normalized v := by
  ext i
  simp [normalized, mul_left_comm]

private lemma norm₂_smul (s : ℝ) (v : Fin n → ℝ) : norm₂ (s • v) = |s| * norm₂ v := by
  simp only [norm₂, normalized_smul, norm_smul, Real.norm_eq_abs]

private lemma tanh_monotone : Monotone Real.tanh :=
  monotone_of_hasDerivAt_nonneg tanh_deriv (fun t => (D_interval t).1)

/-- Tanh's first-order remainder has both a quadratic and a linear envelope. -/
theorem tanh_remainder (v d : ℝ) :
    |Real.tanh (v + d) - Real.tanh v - D v * d| ≤ d ^ 2 ∧
    |Real.tanh (v + d) - Real.tanh v - D v * d| ≤ 2 * |d| := by
  have hd (t : ℝ) : HasDerivAt (fun t : ℝ => Real.tanh (v + t * d) - Real.tanh v - D v * (t * d))
      ((D (v + t * d) - D v) * d) t := by
    convert ((tanh_deriv _).comp t ((hasDerivAt_id t).mul_const d |>.const_add v)).sub_const
      (Real.tanh v) |>.sub (((hasDerivAt_id t).mul_const d).const_mul (D v)) using 1
    · ext t
      simp only [Function.comp_apply, Pi.sub_apply, id_eq]
    · simp only [id_eq]
      ring
  have hder (t : ℝ) (ht : t ∈ Set.Icc (0 : ℝ) 1) :
      |(D (v + t * d) - D v) * d| ≤ 2 * t * d ^ 2 := by
    rw [abs_mul]
    have hh := mul_le_mul_of_nonneg_right (D_sub_le (v + t * d) v) (abs_nonneg d)
    simp only [add_sub_cancel_left, abs_mul, abs_of_nonneg ht.1] at hh
    calc
      _ ≤ 2 * (t * |d|) * |d| := hh
      _ = 2 * t * d ^ 2 := by rw [show 2 * (t * |d|) * |d| = 2 * t * |d| ^ 2 by ring, sq_abs]
  have hquad (e : ℝ) (he : |e| = 1) :
      0 ≤ d ^ 2 - e * (Real.tanh (v + d) - Real.tanh v - D v * d) := by
    let F (t : ℝ) := t ^ 2 * d ^ 2 - e * (Real.tanh (v + t * d) - Real.tanh v - D v * (t * d))
    have hF (t : ℝ) : HasDerivAt F
        (2 * t * d ^ 2 - e * ((D (v + t * d) - D v) * d)) t := by
      convert (((hasDerivAt_id t).pow 2).mul_const (d ^ 2)).sub ((hd t).const_mul e) using 1
      · ext t
        simp only [F, Pi.sub_apply, Pi.pow_apply, id_eq]
      · simp
    have hm : MonotoneOn F (Set.Icc 0 1) := by
      apply monotoneOn_of_hasDerivWithinAt_nonneg (convex_Icc _ _)
        (fun t _ => (hF t).continuousAt.continuousWithinAt)
        (fun t _ => (hF t).hasDerivWithinAt)
      intro t ht
      have hh := hder t (interior_subset ht)
      have hb : e * ((D (v + t * d) - D v) * d) ≤ 2 * t * d ^ 2 := by
        calc
          _ ≤ |e * ((D (v + t * d) - D v) * d)| := le_abs_self _
          _ = |(D (v + t * d) - D v) * d| := by rw [abs_mul, he, one_mul]
          _ ≤ _ := hh
      linarith
    have hh := hm (by norm_num : (0 : ℝ) ∈ Set.Icc 0 1)
      (by norm_num : (1 : ℝ) ∈ Set.Icc 0 1) zero_le_one
    simpa [F] using hh
  constructor
  · exact abs_le.mpr ⟨by linarith [hquad (-1) (by norm_num)], by linarith [hquad 1 (by norm_num)]⟩
  · calc
      _ ≤ |Real.tanh (v + d) - Real.tanh v| + |D v * d| := by
        simpa using abs_sub_le (Real.tanh (v + d) - Real.tanh v) 0 (D v * d)
      _ ≤ |d| + |d| := by
        apply add_le_add
        · simpa using tanh_sub_le (v + d) v
        · rw [abs_mul]
          exact mul_le_of_le_one_left (abs_nonneg d) (D_bounds v)
      _ = _ := by ring

private lemma empirical_abs_mul_le (v w : Fin n → ℝ) :
    (∑ i, |v i| * |w i|) / n ≤ norm₂ v * norm₂ w := by
  have hab (v : Fin n → ℝ) : norm₂ (fun i => |v i|) = norm₂ v := by
    apply le_antisymm <;> apply norm₂_le_of_sq <;> intro i <;> simp
  have hh := real_inner_le_norm (normalized (fun i => |v i|)) (normalized (fun i => |w i|))
  rw [inner_normalized] at hh
  change (∑ i, |v i| * |w i|) / n ≤ norm₂ (fun i => |v i|) * norm₂ (fun i => |w i|) at hh
  simpa only [hab] using hh

private lemma empirical_remainder (a₀ d R : Fin n → ℝ) {L τ : ℝ} (hL : 0 ≤ L)
    (hτ : norm₂ (fun i => if L < |a₀ i| then a₀ i else 0) ≤ τ)
    (hR₂ : ∀ i, |R i| ≤ d i ^ 2) (hR₁ : ∀ i, |R i| ≤ 2 * |d i|) :
    |(∑ i, a₀ i * R i) / n| ≤ L * norm₂ d ^ 2 + 2 * τ * norm₂ d := by
  let T (i : Fin n) := if L < |a₀ i| then a₀ i else 0
  have hp (i : Fin n) : |a₀ i * R i| ≤ L * d i ^ 2 + 2 * |T i| * |d i| := by
    rw [abs_mul]
    by_cases hi : L < |a₀ i|
    · simp only [T, ite_eq_left hi]
      have := mul_le_mul_of_nonneg_left (hR₁ i) (abs_nonneg (a₀ i))
      nlinarith [mul_nonneg hL (sq_nonneg (d i))]
    · simp only [T, ite_eq_right hi, abs_zero, mul_zero, zero_mul, add_zero]
      exact mul_le_mul (not_lt.mp hi) (hR₂ i) (abs_nonneg _) hL
  calc
    _ ≤ (∑ i, |a₀ i * R i|) / n := by
      rw [abs_div, abs_of_nonneg (show (0 : ℝ) ≤ n from Nat.cast_nonneg n)]
      exact div_le_div_of_nonneg_right (Finset.abs_sum_le_sum_abs _ _) (Nat.cast_nonneg n)
    _ ≤ (∑ i, (L * d i ^ 2 + 2 * (|T i| * |d i|))) / n :=
      div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => by simpa only [mul_assoc] using hp i)
        (Nat.cast_nonneg n)
    _ = L * norm₂ d ^ 2 + 2 * ((∑ i, |T i| * |d i|) / n) := by
      rw [norm₂_sq]
      simp only [Finset.sum_add_distrib, ← Finset.mul_sum]
      ring
    _ ≤ L * norm₂ d ^ 2 + 2 * (norm₂ T * norm₂ d) := by
      gcongr
      exact empirical_abs_mul_le T d
    _ ≤ _ := by
      have := mul_le_mul_of_nonneg_right hτ (norm₂_nonneg d)
      dsimp [T] at *
      linarith

/-- The signed gradient step has the source's exact three coordinate updates. -/
theorem signed_step_coordinates (hn : 0 < n) (θ : State n) (s : ℝ) :
    (∀ i, u (θ + s • G θ) i = u θ i + s * c θ i) ∧
    (∀ i j, A (θ + s • G θ) i j = A θ i j + s * (p θ i * x θ j / n)) ∧
    (∀ i, a (θ + s • G θ) i = a θ i + s * z θ i) := by
  have hs : Real.sqrt n ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr (Nat.cast_pos.mpr hn))
  constructor
  · intro i
    simp [u, G, pack, mul_add]
    field_simp [hs]
  constructor
  · intro i j
    rfl
  · intro i
    simp [a, G, pack, mul_add]
    field_simp [hs]

private lemma signed_activation_alignment (hn : 0 < n) (θ : State n) {s : ℝ} (hs : s ≠ 0) :
    0 ≤ (∑ i, b θ i * (x (θ + s • G θ) i - x θ i)) / n / s := by
  have hp (i : Fin n) : 0 ≤ b θ i * (x (θ + s • G θ) i - x θ i) / s := by
    have hx : x (θ + s • G θ) i = Real.tanh (u θ i + D (u θ i) * (s * b θ i)) := by
      rw [x, (signed_step_coordinates hn θ s).1, c]
      congr 1
      ring
    have halign : 0 ≤ (s * b θ i) * (x (θ + s • G θ) i - x θ i) := by
      rw [hx, x]
      by_cases hi : 0 ≤ s * b θ i
      · exact mul_nonneg hi (sub_nonneg.mpr (tanh_monotone (by
          nlinarith [mul_nonneg (D_interval (u θ i)).1 hi])))
      · apply mul_nonneg_of_nonpos_of_nonpos (not_le.mp hi).le
        apply sub_nonpos.mpr
        apply tanh_monotone
        nlinarith [mul_nonpos_of_nonneg_of_nonpos (D_interval (u θ i)).1 (not_le.mp hi).le]
    have he : b θ i * (x (θ + s • G θ) i - x θ i) / s =
        ((s * b θ i) * (x (θ + s • G θ) i - x θ i)) / s ^ 2 := by
      field_simp [hs]
    rw [he]
    exact div_nonneg halign (sq_nonneg s)
  rw [div_right_comm, Finset.sum_div]
  exact div_nonneg (Finset.sum_nonneg fun i _ => hp i) (Nat.cast_nonneg n)

private lemma signed_feature_change (hn : 0 < n) (θ : State n) (s B M : ℝ)
    (hB : ‖A θ‖ ≤ B) (hM : norm₂ (a θ) ≤ M) :
    norm₂ (x (θ + s • G θ) - x θ) ≤ |s| * B * M := by
  have hp : norm₂ (p θ) ≤ norm₂ (a θ) := norm₂_mul_D _ _
  have hb : norm₂ (b θ) ≤ ‖A θ‖ * norm₂ (a θ) := by
    have hh := norm₂_mat (A θ).transpose (p θ)
    rw [transpose_norm] at hh
    exact hh.trans (mul_le_mul_of_nonneg_left hp (norm_nonneg _))
  have hc : norm₂ (c θ) ≤ norm₂ (b θ) := by
    change norm₂ (fun i => D (u θ i) * b θ i) ≤ _
    simpa only [mul_comm] using norm₂_mul_D (b θ) (u θ)
  have hdx := norm₂_tanh_sub (u (θ + s • G θ)) (u θ)
  have he : u (θ + s • G θ) - u θ = s • c θ := by
    ext i
    simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul, (signed_step_coordinates hn θ s).1]
    ring
  change norm₂ (x (θ + s • G θ) - x θ) ≤ _ at hdx
  rw [he, norm₂_smul] at hdx
  have hBM : norm₂ (c θ) ≤ B * M := hc.trans (hb.trans
    (mul_le_mul hB hM (norm₂_nonneg _) ((norm_nonneg _).trans hB)))
  exact hdx.trans (by nlinarith [mul_le_mul_of_nonneg_left hBM (abs_nonneg s)])

private lemma signed_preactivation (hn : 0 < n) (θ : State n) (s : ℝ) (i : Fin n) :
    h (θ + s • G θ) i - h θ i =
      (∑ j, A θ i j * (x (θ + s • G θ) j - x θ j)) +
        (s * inner ℝ (normalized (x θ)) (normalized (x (θ + s • G θ)))) * p θ i := by
  rw [inner_normalized]
  simp only [h, (signed_step_coordinates hn θ s).2.1]
  rw [← Finset.sum_sub_distrib]
  simp only [Finset.mul_sum, Finset.sum_mul, Finset.sum_div]
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro j _
  ring

private lemma signed_preactivation_bound (hn : 0 < n) (θ : State n) (s B M C : ℝ)
    (hB : ‖A θ‖ ≤ B) (hM : norm₂ (a θ) ≤ M) (hC : M * (B ^ 2 + 1) ≤ C) :
    norm₂ (h (θ + s • G θ) - h θ) ≤ |s| * C := by
  have hBn : 0 ≤ B := (norm_nonneg _).trans hB
  have hMn : 0 ≤ M := (norm₂_nonneg _).trans hM
  have hp : norm₂ (p θ) ≤ M := (norm₂_mul_D _ _).trans hM
  have hcross : |inner ℝ (normalized (x θ)) (normalized (x (θ + s • G θ)))| ≤ 1 := by
    exact (abs_real_inner_le_norm _ _).trans
      ((mul_le_of_le_one_left (norm₂_nonneg _) (norm₂_tanh hn _)).trans (norm₂_tanh hn _))
  have he : h (θ + s • G θ) - h θ =
      (fun i => ∑ j, A θ i j * (x (θ + s • G θ) j - x θ j)) +
        (s * inner ℝ (normalized (x θ)) (normalized (x (θ + s • G θ)))) • p θ := by
    ext i
    exact signed_preactivation hn θ s i
  rw [he]
  calc
    _ ≤ norm₂ (fun i => ∑ j, A θ i j * (x (θ + s • G θ) j - x θ j)) +
        norm₂ ((s * inner ℝ (normalized (x θ)) (normalized (x (θ + s • G θ)))) • p θ) := norm₂_add _ _
    _ ≤ B * (|s| * B * M) + |s| * M := by
      apply add_le_add
      · exact (norm₂_mat _ _).trans (mul_le_mul hB (signed_feature_change hn θ s B M hB hM)
          (norm₂_nonneg _) hBn)
      · rw [norm₂_smul, abs_mul]
        exact mul_le_mul (mul_le_of_le_one_right (abs_nonneg s) hcross) hp (norm₂_nonneg _) (abs_nonneg s)
    _ = |s| * (M * (B ^ 2 + 1)) := by ring
    _ ≤ _ := mul_le_mul_of_nonneg_left hC (abs_nonneg s)

private lemma signed_feature_pairing_nonneg (hn : 0 < n) (θ : State n) (s B M k : ℝ)
    (hB : ‖A θ‖ ≤ B) (hM : norm₂ (a θ) ≤ M) (hk : 0 < k)
    (hq : k ≤ norm₂ (z θ) ^ 2) (hstep : |s| * B ^ 2 * M ≤ Real.sqrt k) :
    0 ≤ inner ℝ (normalized (x θ)) (normalized (x (θ + s • G θ))) := by
  have hBn : 0 ≤ B := (norm_nonneg _).trans hB
  have hMn : 0 ≤ M := (norm₂_nonneg _).trans hM
  have hz : norm₂ (z θ) ≤ norm₂ (h θ) := by
    apply norm₂_le_of_sq
    intro i
    have hh := tanh_sub_le (h θ i) 0
    simp only [Real.tanh_zero, sub_zero] at hh
    simpa only [z, sq_abs] using (sq_le_sq₀ (abs_nonneg _) (abs_nonneg _)).mpr hh
  have hv : norm₂ (h θ) ≤ B * norm₂ (x θ) :=
    (norm₂_mat _ _).trans (mul_le_mul_of_nonneg_right hB (norm₂_nonneg _))
  have hsqrt : Real.sqrt k ≤ B * norm₂ (x θ) := by
    have hh := hz.trans hv
    have hk2 := Real.sq_sqrt hk.le
    nlinarith [norm₂_nonneg (z θ), norm₂_nonneg (x θ), Real.sqrt_nonneg k]
  have hBp : 0 < B := by
    have := Real.sqrt_pos.mpr hk
    nlinarith [norm₂_nonneg (x θ)]
  have hsmall : |s| * B * M ≤ norm₂ (x θ) := by
    have := hstep.trans hsqrt
    nlinarith
  have hdx := (signed_feature_change hn θ s B M hB hM).trans hsmall
  have he : inner ℝ (normalized (x θ)) (normalized (x (θ + s • G θ))) =
      norm₂ (x θ) ^ 2 + inner ℝ (normalized (x θ)) (normalized (x (θ + s • G θ) - x θ)) := by
    rw [inner_normalized, inner_normalized, norm₂_sq]
    simp only [Pi.sub_apply, mul_sub, Finset.sum_sub_distrib, pow_two]
    ring
  have hab := (abs_le.mp (abs_real_inner_le_norm (normalized (x θ))
    (normalized (x (θ + s • G θ) - x θ)))).1
  have hh := mul_le_mul_of_nonneg_left hdx (norm₂_nonneg (x θ))
  rw [he]
  change -(norm₂ (x θ) * norm₂ (x (θ + s • G θ) - x θ)) ≤ _ at hab
  nlinarith

private lemma signed_preactivation_alignment (hn : 0 < n) (θ : State n) {s : ℝ} (hs : s ≠ 0)
    (hcross : 0 ≤ inner ℝ (normalized (x θ)) (normalized (x (θ + s • G θ)))) :
    0 ≤ inner ℝ (normalized (p θ)) (normalized (h (θ + s • G θ) - h θ)) / s := by
  let dx := x (θ + s • G θ) - x θ
  let J := inner ℝ (normalized (x θ)) (normalized (x (θ + s • G θ)))
  have he : h (θ + s • G θ) - h θ =
      (fun i => ∑ j, A θ i j * dx j) + (s * J) • p θ := by
    ext i
    exact signed_preactivation hn θ s i
  have hadj : inner ℝ (normalized (p θ)) (normalized (fun i => ∑ j, A θ i j * dx j)) =
      inner ℝ (normalized (b θ)) (normalized dx) := by
    simp only [inner_normalized, b, Finset.mul_sum, Finset.sum_mul]
    rw [Finset.sum_comm]
    congr 1
    apply Finset.sum_congr rfl
    intro i _
    apply Finset.sum_congr rfl
    intro j _
    ring
  rw [he, normalized_add, inner_add_right, normalized_smul, inner_smul_right, hadj,
    real_inner_self_eq_norm_sq, add_div]
  have hpos := signed_activation_alignment hn θ hs
  rw [← inner_normalized] at hpos
  have hlast : (s * J) * ‖normalized (p θ)‖ ^ 2 / s = J * norm₂ (p θ) ^ 2 := by
    dsimp [norm₂]
    field_simp [hs]
  rw [hlast]
  exact add_nonneg hpos (mul_nonneg hcross (sq_nonneg _))

/-- A readout tail suffices for the signed executed-step secant estimate (1.12). -/
theorem signed_step_secant (hn : 0 < n) (θ : State n) (s B M C L τ k : ℝ)
    (hs : s ≠ 0) (hB : ‖A θ‖ ≤ B) (hM : norm₂ (a θ) ≤ M)
    (hk : 0 < k) (hq : k ≤ norm₂ (z θ) ^ 2) (hC : M * (B ^ 2 + 1) ≤ C)
    (hL : 0 ≤ L) (hτ : norm₂ (fun i => if L < |a θ i| then a θ i else 0) ≤ τ)
    (hstep : |s| * B ^ 2 * M ≤ Real.sqrt k) :
    norm₂ (z θ) ^ 2 - |s| * (C + L * C ^ 2) - 2 * C * τ ≤
        (out (θ + s • G θ) - out θ) / s ∧
      (out (θ + s • G θ) - out θ) / s ≤ M * C + 1 := by
  let θ' := θ + s • G θ
  let dv := h θ' - h θ
  let dz := z θ' - z θ
  let R (i : Fin n) := dz i - D (h θ i) * dv i
  have hMn : 0 ≤ M := (norm₂_nonneg _).trans hM
  have hCn : 0 ≤ C := (by positivity : 0 ≤ M * (B ^ 2 + 1)).trans hC
  have hτn : 0 ≤ τ := (norm₂_nonneg _).trans hτ
  have hdv : norm₂ dv ≤ |s| * C := signed_preactivation_bound hn θ s B M C hB hM hC
  have hdz : norm₂ dz ≤ norm₂ dv := norm₂_tanh_sub _ _
  have hdvn : 0 ≤ norm₂ dv := norm₂_nonneg _
  have hdzn : 0 ≤ norm₂ dz := norm₂_nonneg _
  have hdzC : norm₂ dz ≤ |s| * C := hdz.trans hdv
  have hz : norm₂ (z θ) ≤ 1 := norm₂_tanh hn _
  have hz' : norm₂ (z θ') ≤ 1 := norm₂_tanh hn _
  have hz'n : 0 ≤ norm₂ (z θ') := norm₂_nonneg _
  have hlin : 0 ≤ inner ℝ (normalized (p θ)) (normalized dv) / s :=
    signed_preactivation_alignment hn θ hs (signed_feature_pairing_nonneg hn θ s B M k hB hM hk hq hstep)
  have hR : |inner ℝ (normalized (a θ)) (normalized R)| ≤
      L * norm₂ dv ^ 2 + 2 * τ * norm₂ dv := by
    rw [inner_normalized]
    apply empirical_remainder _ _ _ hL hτ
    · intro i
      simpa [R, dz, dv, z] using (tanh_remainder (h θ i) (dv i)).1
    · intro i
      simpa [R, dz, dv, z] using (tanh_remainder (h θ i) (dv i)).2
  have hR' : |inner ℝ (normalized (a θ)) (normalized R) / s| ≤ |s| * L * C ^ 2 + 2 * τ * C := by
    rw [abs_div]
    apply (div_le_iff₀ (abs_pos.mpr hs)).mpr
    calc
      _ ≤ L * norm₂ dv ^ 2 + 2 * τ * norm₂ dv := hR
      _ ≤ L * (|s| * C) ^ 2 + 2 * τ * (|s| * C) := by gcongr
      _ = _ := by ring
  have hcross : norm₂ (z θ) ^ 2 - |s| * C ≤ inner ℝ (normalized (z θ)) (normalized (z θ')) := by
    have he : inner ℝ (normalized (z θ)) (normalized (z θ')) = norm₂ (z θ) ^ 2 +
        inner ℝ (normalized (z θ)) (normalized dz) := by
      rw [inner_normalized, inner_normalized, norm₂_sq]
      simp only [dz, Pi.sub_apply, mul_sub, Finset.sum_sub_distrib, pow_two]
      ring
    have ha := (abs_le.mp (abs_real_inner_le_norm (normalized (z θ)) (normalized dz))).1
    have hb : norm₂ (z θ) * norm₂ dz ≤ |s| * C := by
      exact (mul_le_of_le_one_left (norm₂_nonneg dz) hz).trans (hdz.trans hdv)
    rw [he]
    change -(norm₂ (z θ) * norm₂ dz) ≤ _ at ha
    linarith
  have hout : out θ' - out θ = inner ℝ (normalized (a θ)) (normalized dz) +
      s * inner ℝ (normalized (z θ)) (normalized (z θ')) := by
    simp only [out, θ', inner_normalized, (signed_step_coordinates hn θ s).2.2, dz,
      Pi.sub_apply, add_mul, mul_sub, Finset.sum_add_distrib, Finset.sum_sub_distrib,
      mul_assoc, ← Finset.mul_sum]
    ring
  have hsplit : inner ℝ (normalized (a θ)) (normalized dz) =
      inner ℝ (normalized (p θ)) (normalized dv) + inner ℝ (normalized (a θ)) (normalized R) := by
    simp only [inner_normalized, p, R]
    rw [← add_div, ← Finset.sum_add_distrib]
    congr 1
    apply Finset.sum_congr rfl
    intro i _
    ring
  constructor
  · rw [hout, hsplit, add_div, add_div, mul_div_cancel_left₀ _ hs]
    have := (abs_le.mp hR').1
    nlinarith only [this, hcross, hlin]
  · have hab : |out θ' - out θ| ≤ |s| * (M * C + 1) := by
      rw [hout]
      calc
        _ ≤ |inner ℝ (normalized (a θ)) (normalized dz)| +
            |s * inner ℝ (normalized (z θ)) (normalized (z θ'))| := abs_add_le _ _
        _ ≤ norm₂ (a θ) * norm₂ dz + |s| * (norm₂ (z θ) * norm₂ (z θ')) := by
          apply add_le_add (abs_real_inner_le_norm _ _)
          rw [abs_mul]
          exact mul_le_mul_of_nonneg_left (abs_real_inner_le_norm _ _) (abs_nonneg s)
        _ ≤ M * (|s| * C) + |s| * (1 * 1) := by gcongr
        _ = _ := by ring
    exact (le_abs_self _).trans (by
      rw [abs_div]
      exact (div_le_iff₀ (abs_pos.mpr hs)).mpr (by nlinarith [hab]))

/-- The secant estimate concerns the shipped MLP step through `executed_step`. -/
theorem executed_step_secant (hn : 0 < n) (w : Weights n) (η y B M C L τ k : ℝ)
    (hs : η * (y - out (coordinates w)) ≠ 0)
    (hB : ‖A (coordinates w)‖ ≤ B) (hM : norm₂ (a (coordinates w)) ≤ M)
    (hk : 0 < k) (hq : k ≤ norm₂ (z (coordinates w)) ^ 2) (hC : M * (B ^ 2 + 1) ≤ C)
    (hL : 0 ≤ L) (hτ : norm₂ (fun i => if L < |a (coordinates w) i| then a (coordinates w) i else 0) ≤ τ)
    (hstep : |η * (y - out (coordinates w))| * B ^ 2 * M ≤ Real.sqrt k) :
    norm₂ (z (coordinates w)) ^ 2 - |η * (y - out (coordinates w))| * (C + L * C ^ 2) - 2 * C * τ ≤
        (out (coordinates (step η y w)) - out (coordinates w)) / (η * (y - out (coordinates w))) ∧
      (out (coordinates (step η y w)) - out (coordinates w)) / (η * (y - out (coordinates w))) ≤ M * C + 1 := by
  have he : coordinates (step η y w) = coordinates w +
      (η * (y - out (coordinates w))) • G (coordinates w) := by
    rw [executed_step hn]
    module
  rw [he]
  exact signed_step_secant hn _ _ B M C L τ k hs hB hM hk hq hC hL hτ hstep

/-- Readout energy evolves exactly, with the signed executed scalar step. -/
theorem readout_energy_step (hn : 0 < n) (θ : State n) (s : ℝ) :
    norm₂ (a (θ + s • G θ)) ^ 2 =
      norm₂ (a θ) ^ 2 + 2 * s * out θ + s ^ 2 * norm₂ (z θ) ^ 2 := by
  simp only [norm₂_sq, (signed_step_coordinates hn θ s).2.2, out]
  simp only [add_sq, mul_pow, Finset.sum_add_distrib]
  simp_rw [show ∀ i, 2 * a θ i * (s * z θ i) = (2 * s) * (a θ i * z θ i) by
    intros
    ring]
  simp only [← Finset.mul_sum]
  ring

/-- Cauchy--Schwarz relates the actual output to readout and feature energy. -/
theorem output_sq_le (θ : State n) :
    out θ ^ 2 ≤ norm₂ (a θ) ^ 2 * norm₂ (z θ) ^ 2 := by
  rw [out, div_pow, norm₂_sq, norm₂_sq, ← mul_div_mul_comm]
  simpa only [pow_two] using div_le_div_of_nonneg_right
    (Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (a θ) (z θ)) (sq_nonneg (n : ℝ))

/-- The cubic readout invariant is an algebraic consequence of the secant lower bound. -/
theorem cubic_invariant {Q q f s I : ℝ} (hQ : 0 ≤ Q) (hq : 0 ≤ q)
    (hf : 0 < f) (hs : 0 ≤ s) (hcs : f ^ 2 ≤ Q * q) (hI : 2 / 3 * q ≤ I) :
    (Q + 2 * s * f + s ^ 2 * q) / (f + s * I) ^ 3 ≤ Q / f ^ 3 := by
  have hIn : 0 ≤ I := le_trans (by positivity) hI
  have hnext : 0 < f + s * I := by positivity
  have hlin : 2 * f ^ 2 ≤ 3 * Q * I := by
    have := mul_le_mul_of_nonneg_left hI hQ
    nlinarith
  have hI2 : (2 / 3 * q) ^ 2 ≤ I ^ 2 :=
    (sq_le_sq₀ (by positivity) hIn).mpr hI
  have hquad : f ^ 2 * q ≤ 3 * Q * I ^ 2 := by
    have := mul_le_mul_of_nonneg_left hI2 hQ
    have := mul_le_mul_of_nonneg_right hcs hq
    nlinarith [mul_nonneg hQ (sq_nonneg q)]
  apply (div_le_div_iff₀ (pow_pos hnext 3) (pow_pos hf 3)).mpr
  have h1 := mul_nonneg (by positivity : 0 ≤ s * f ^ 2) (sub_nonneg.mpr hlin)
  have h2 := mul_nonneg (by positivity : 0 ≤ s ^ 2 * f) (sub_nonneg.mpr hquad)
  have h3 : 0 ≤ Q * s ^ 3 * I ^ 3 := by positivity
  nlinarith only [h1, h2, h3]

/-- The cubic invariant applies to the existing concrete gradient step. -/
theorem readout_cubic_step (hn : 0 < n) (θ : State n) (s I : ℝ)
    (hf : 0 < out θ) (hs : 0 ≤ s)
    (hsec : out (θ + s • G θ) = out θ + s * I)
    (hI : 2 / 3 * norm₂ (z θ) ^ 2 ≤ I) :
    norm₂ (a (θ + s • G θ)) ^ 2 / out (θ + s • G θ) ^ 3 ≤
      norm₂ (a θ) ^ 2 / out θ ^ 3 := by
  rw [readout_energy_step hn, hsec]
  exact cubic_invariant (sq_nonneg _) (sq_nonneg _) hf hs (output_sq_le θ) hI

/-- Accumulated scalar steps bound every executed readout coordinate displacement. -/
theorem readout_displacement (hn : 0 < n) (η y : ℝ) (w : Weights n) (t : ℕ) (i : Fin n) :
    |a (coordinates (run η y w t)) i - a (coordinates w) i| ≤
      ∑ j ∈ Finset.range t, |η * (y - out (coordinates (run η y w j)))| := by
  induction t with
  | zero => simp [run]
  | succ t ih =>
    have he : coordinates (run η y w (t + 1)) = coordinates (run η y w t) +
        (η * (y - out (coordinates (run η y w t)))) • G (coordinates (run η y w t)) := by
      rw [run, Function.iterate_succ_apply', ← run, executed_step hn]
      module
    rw [he, (signed_step_coordinates hn _ _).2.2, Finset.sum_range_succ]
    calc
      _ ≤ |a (coordinates (run η y w t)) i - a (coordinates w) i| +
          |η * (y - out (coordinates (run η y w t))) * z (coordinates (run η y w t)) i| := by
        rw [show a (coordinates (run η y w t)) i +
            η * (y - out (coordinates (run η y w t))) * z (coordinates (run η y w t)) i - a (coordinates w) i =
            (a (coordinates (run η y w t)) i - a (coordinates w) i) +
            η * (y - out (coordinates (run η y w t))) * z (coordinates (run η y w t)) i by ring]
        exact abs_add_le _ _
      _ ≤ _ := add_le_add ih (by
        rw [abs_mul]
        exact mul_le_of_le_one_right (abs_nonneg _) (Real.abs_tanh_lt_one _).le)

private lemma exp_tail_point {v v₀ S L₀ : ℝ} (hS : 0 ≤ S) (hL : S ≤ L₀)
    (hd : |v - v₀| ≤ S) (ht : S + L₀ < |v|) :
    v ^ 2 ≤ 64 * Real.exp (-(L₀ ^ 2) / 16) * Real.exp (v₀ ^ 2 / 8) := by
  have hv : |v| ≤ |v₀| + S := by
    have := abs_add_le v₀ (v - v₀)
    rw [add_sub_cancel] at this
    linarith
  have h0 : L₀ < |v₀| := by linarith
  have hv2 : v ^ 2 ≤ 4 * v₀ ^ 2 := by
    have : |v| ≤ 2 * |v₀| := by linarith
    nlinarith [sq_abs v, sq_abs v₀]
  have hsq : L₀ ^ 2 ≤ v₀ ^ 2 := by
    have : 0 ≤ L₀ := hS.trans hL
    nlinarith [sq_abs v₀]
  have hexp : v₀ ^ 2 / 16 ≤ Real.exp (v₀ ^ 2 / 16) := Real.add_one_le_exp _ |>.trans' (by linarith)
  have hmono : Real.exp (v₀ ^ 2 / 16) ≤ Real.exp (-(L₀ ^ 2) / 16) * Real.exp (v₀ ^ 2 / 8) := by
    rw [← Real.exp_add]
    exact Real.exp_le_exp.mpr (by linarith)
  linarith

/-- The source's exponential initialization moment controls a displaced readout tail. -/
theorem readout_tail {v v₀ : Fin n → ℝ} {S L₀ : ℝ}
    (hS : 0 ≤ S) (hL : S ≤ L₀) (hd : ∀ i, |v i - v₀ i| ≤ S)
    (hm : (∑ i, Real.exp (v₀ i ^ 2 / 8)) / n ≤ 2) :
    norm₂ (fun i => if S + L₀ < |v i| then v i else 0) ^ 2 ≤
      128 * Real.exp (-(L₀ ^ 2) / 16) := by
  rw [norm₂_sq]
  calc
    _ ≤ (∑ i, 64 * Real.exp (-(L₀ ^ 2) / 16) * Real.exp (v₀ i ^ 2 / 8)) / n := by
      apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg n)
      apply Finset.sum_le_sum
      intro i _
      split_ifs with ht
      · exact exp_tail_point hS hL (hd i) ht
      · simpa only [zero_pow (by decide : 2 ≠ 0)] using
          (by positivity : 0 ≤ 64 * Real.exp (-(L₀ ^ 2) / 16) * Real.exp (v₀ i ^ 2 / 8))
    _ = 64 * Real.exp (-(L₀ ^ 2) / 16) * ((∑ i, Real.exp (v₀ i ^ 2 / 8)) / n) := by
      rw [← Finset.mul_sum]
      ring
    _ ≤ _ := by
      have hh := mul_le_mul_of_nonneg_left hm
        (by positivity : 0 ≤ 64 * Real.exp (-(L₀ ^ 2) / 16))
      linarith

/-- The readout-tail bound holds along the executed network, without hidden-vector moments. -/
theorem executed_readout_tail (hn : 0 < n) (η y : ℝ) (w : Weights n) (t : ℕ) {S L₀ : ℝ}
    (hS : 0 ≤ S) (hL : S ≤ L₀)
    (hbudget : (∑ j ∈ Finset.range t, |η * (y - out (coordinates (run η y w j)))|) ≤ S)
    (hm : (∑ i, Real.exp (a (coordinates w) i ^ 2 / 8)) / n ≤ 2) :
    norm₂ (fun i => if S + L₀ < |a (coordinates (run η y w t)) i|
      then a (coordinates (run η y w t)) i else 0) ^ 2 ≤
      128 * Real.exp (-(L₀ ^ 2) / 16) :=
  readout_tail hS hL (fun i => (readout_displacement hn η y w t i).trans hbudget) hm

/-- Accumulated absolute scalar steps of the executed engine trajectory. -/
def accumulatedStep (η y : ℝ) (w : Weights n) (t : ℕ) : ℝ :=
  ∑ j ∈ Finset.range t, |η * (y - out (coordinates (run η y w j)))|

lemma accumulatedStep_nonneg (η y : ℝ) (w : Weights n) (t : ℕ) : 0 ≤ accumulatedStep η y w t :=
  Finset.sum_nonneg fun _ _ => abs_nonneg _

lemma accumulatedStep_mono (η y : ℝ) (w : Weights n) : Monotone (accumulatedStep η y w) := by
  apply monotone_nat_of_le_succ
  intro t
  simp only [accumulatedStep, Finset.sum_range_succ]
  exact le_add_of_nonneg_right (abs_nonneg _)

lemma trajectory_signed_step (hn : 0 < n) (η y : ℝ) (w : Weights n) (t : ℕ) :
    coordinates (run η y w (t + 1)) = coordinates (run η y w t) +
      (η * (y - out (coordinates (run η y w t)))) • G (coordinates (run η y w t)) := by
  rw [run, Function.iterate_succ_apply', ← run, executed_step hn]
  module

lemma signed_readout_growth (hn : 0 < n) (θ : State n) (s : ℝ) :
    norm₂ (a (θ + s • G θ)) ≤ norm₂ (a θ) + |s| := by
  have he : a (θ + s • G θ) = a θ + s • z θ := by
    ext i
    exact (signed_step_coordinates hn θ s).2.2 i
  rw [he]
  have hb : norm₂ (s • z θ) ≤ |s| := by
    rw [norm₂_smul]
    exact mul_le_of_le_one_right (abs_nonneg _) (norm₂_tanh hn _)
  exact (norm₂_add _ _).trans (add_le_add le_rfl hb)

lemma signed_operator_growth (hn : 0 < n) (θ : State n) (s : ℝ) :
    ‖A (θ + s • G θ)‖ ≤ ‖A θ‖ + |s| * norm₂ (a θ) := by
  let R : Matrix (Fin n) (Fin n) ℝ := fun i j => p θ i * x θ j / n
  have he : A (θ + s • G θ) = A θ + s • R := by
    ext i j
    exact (signed_step_coordinates hn θ s).2.1 i j
  have hR : ‖R‖ ≤ norm₂ (a θ) := by
    calc
      _ ≤ frob R := op_le_frob _
      _ = norm₂ (p θ) * norm₂ (x θ) := rank_one_norm _ _
      _ ≤ norm₂ (p θ) := mul_le_of_le_one_right (norm₂_nonneg _) (norm₂_tanh hn _)
      _ ≤ _ := norm₂_mul_D _ _
  rw [he]
  have hb : ‖s • R‖ ≤ |s| * norm₂ (a θ) := by
    rw [norm_smul, Real.norm_eq_abs]
    exact mul_le_mul_of_nonneg_left hR (abs_nonneg s)
  exact (norm_add_le _ _).trans (add_le_add le_rfl hb)

/-- Every finite executed prefix has the direct readout path-length bound. -/
lemma readout_budget_bound (hn : 0 < n) (η y : ℝ) (w : Weights n) (t : ℕ) :
    norm₂ (a (coordinates (run η y w t))) ≤ norm₂ (a (coordinates w)) + accumulatedStep η y w t := by
  induction t with
  | zero => simp [run, accumulatedStep]
  | succ t ih =>
    rw [trajectory_signed_step hn]
    have hh := signed_readout_growth hn (coordinates (run η y w t))
      (η * (y - out (coordinates (run η y w t))))
    simp only [accumulatedStep, Finset.sum_range_succ] at ih ⊢
    linarith

/-- The operator path length uses only earlier readout norms. -/
lemma operator_budget_bound (hn : 0 < n) (η y : ℝ) (w : Weights n) (t : ℕ) (M : ℝ)
    (hM : ∀ j < t, norm₂ (a (coordinates (run η y w j))) ≤ M) :
    ‖A (coordinates (run η y w t))‖ ≤ ‖A (coordinates w)‖ + M * accumulatedStep η y w t := by
  induction t with
  | zero => simp [run, accumulatedStep]
  | succ t ih =>
    rw [trajectory_signed_step hn]
    have hh := signed_operator_growth hn (coordinates (run η y w t))
      (η * (y - out (coordinates (run η y w t))))
    have hprev := ih (fun j hj => hM j (by omega))
    have hcur := mul_le_mul_of_nonneg_left (hM t (by omega))
      (abs_nonneg (η * (y - out (coordinates (run η y w t)))))
    simp only [accumulatedStep, Finset.sum_range_succ] at hprev ⊢
    nlinarith only [hh, hprev, hcur]

/-- Earlier coefficient bounds control the entire executed feature displacement. -/
lemma feature_budget_bound (hn : 0 < n) (η y : ℝ) (w : Weights n) (t : ℕ) (B M C : ℝ)
    (hB : ∀ j < t, ‖A (coordinates (run η y w j))‖ ≤ B)
    (hM : ∀ j < t, norm₂ (a (coordinates (run η y w j))) ≤ M)
    (hC : M * (B ^ 2 + 1) ≤ C) :
    norm₂ (z (coordinates (run η y w t)) - z (coordinates w)) ≤ C * accumulatedStep η y w t := by
  induction t with
  | zero => simp [run, accumulatedStep, norm₂, normalized]
  | succ t ih =>
    have hprev := ih (fun j hj => hB j (by omega)) (fun j hj => hM j (by omega))
    have hp := signed_preactivation_bound hn (coordinates (run η y w t))
      (η * (y - out (coordinates (run η y w t)))) B M C (hB t (by omega)) (hM t (by omega)) hC
    have hz := norm₂_tanh_sub
      (h (coordinates (run η y w t) + (η * (y - out (coordinates (run η y w t)))) •
        G (coordinates (run η y w t)))) (h (coordinates (run η y w t)))
    change norm₂ (z (coordinates (run η y w t) + (η * (y - out (coordinates (run η y w t)))) •
      G (coordinates (run η y w t))) - z (coordinates (run η y w t))) ≤ _ at hz
    rw [← trajectory_signed_step hn η y w t] at hz hp
    have htri := norm₂_add
      (z (coordinates (run η y w (t + 1))) - z (coordinates (run η y w t)))
      (z (coordinates (run η y w t)) - z (coordinates w))
    rw [sub_add_sub_cancel] at htri
    simp only [accumulatedStep, Finset.sum_range_succ] at hprev ⊢
    have hsum := add_le_add (hz.trans hp) hprev
    exact htri.trans (hsum.trans_eq (by ring))

/-- Lower feature envelope while accumulated scalar steps remain small. -/
def initialEnvelope (S : ℝ) : ℝ := ((2 ^ 7 : ℝ)⁻¹ - 85 * S) ^ 2

/-- Polynomial primitive of the initial-phase feature envelope, including the secant factor. -/
def initialPotential (S : ℝ) : ℝ :=
  (15 / 16) * (S / 16384 - (85 / 128) * S ^ 2 + (7225 / 3) * S ^ 3)

/-- The decreasing-envelope left sum dominates its polynomial primitive, including a crossing step. -/
lemma initial_potential_step {S d : ℝ} (hd : 0 ≤ d)
    (hend : S + d ≤ 1 / 10880) :
    initialPotential (S + d) - initialPotential S ≤ (15 / 16) * d * initialEnvelope S := by
  have he : initialPotential (S + d) - initialPotential S -
      (15 / 16) * d * initialEnvelope S =
      (15 / 16) * 85 * d ^ 2 * (85 * S + (85 / 3) * d - 1 / 128) := by
    unfold initialPotential initialEnvelope
    ring
  have hlast : 85 * S + (85 / 3) * d - 1 / 128 ≤ 0 := by linarith
  have hh := mul_nonpos_of_nonneg_of_nonpos
    (by positivity : 0 ≤ (15 / 16 : ℝ) * 85 * d ^ 2) hlast
  linarith

/-- Initial-phase constants with operator bound eight leave room for both target cases. -/
theorem initial_phase_constants :
    (41 / 32 : ℝ) * ((129 / 16) ^ 2 + 1) ≤ 85 ∧
    (2 ^ 16 : ℝ)⁻¹ ≤ initialEnvelope ((2 ^ 15 : ℝ)⁻¹) ∧
    2 * (2 ^ 32 : ℝ)⁻¹ < initialPotential ((2 ^ 15 : ℝ)⁻¹) ∧
    (5 / 4) * (2 ^ 32 : ℝ)⁻¹ < initialPotential ((2 ^ 16 : ℝ)⁻¹) ∧
    (9 / 8) * (2 ^ 15 : ℝ)⁻¹ < 1 / 10880 := by
  norm_num [initialEnvelope, initialPotential]

/-- The initial-phase primitive is increasing throughout the feature-envelope interval. -/
lemma initial_potential_mono {S T : ℝ} (hST : S ≤ T) (hT : T ≤ 1 / 10880) :
    initialPotential S ≤ initialPotential T := by
  have hn : 0 ≤ (1 / 128 : ℝ) - 85 * T := by linarith
  have hh := pow_le_pow_left₀ hn (show (1 / 128 : ℝ) - 85 * T ≤ 1 / 128 - 85 * S by linarith) 3
  have he : initialPotential T - initialPotential S =
      ((15 / 16) / 255) * (((1 / 128 : ℝ) - 85 * S) ^ 3 - (1 / 128 - 85 * T) ^ 3) := by
    unfold initialPotential
    ring
  linarith

/-- The initial phase has a feature floor far above the post-anchor floor. -/
lemma initial_envelope_floor {S : ℝ} (hS : S ≤ (2 ^ 15 : ℝ)⁻¹) :
    (2 ^ 16 : ℝ)⁻¹ ≤ initialEnvelope S := by
  have hh : (2 ^ 8 : ℝ)⁻¹ ≤ (2 ^ 7 : ℝ)⁻¹ - 85 * S := by
    norm_num at hS ⊢
    linarith
  have hp := pow_le_pow_left₀ (by positivity : 0 ≤ (2 ^ 8 : ℝ)⁻¹) hh 2
  norm_num [initialEnvelope] at hp ⊢
  exact hp

/-- The polynomial progress bound forces the smaller budget before the anchor. -/
lemma pre_anchor_budget {S F : ℝ} (hS : S ≤ (9 / 8) * (2 ^ 15 : ℝ)⁻¹)
    (hF : F < (5 / 4) * (2 ^ 32 : ℝ)⁻¹) (hH : initialPotential S ≤ F) :
    S < (2 ^ 16 : ℝ)⁻¹ := by
  by_contra hc
  have hm := initial_potential_mono (not_lt.mp hc)
    (hS.trans initial_phase_constants.2.2.2.2.le)
  have hh := initial_phase_constants.2.2.2.1
  linarith

/-- Readout sign reversal preserves the cubic invariant for the actual signed gradient update. -/
theorem oriented_readout_cubic_step (hn : 0 < n) (θ : State n) (s I d : ℝ) (hd : d ^ 2 = 1)
    (hf : 0 < d * out θ) (hs : 0 ≤ d * s)
    (hsec : out (θ + s • G θ) = out θ + s * I) (hI : (2 / 3) * norm₂ (z θ) ^ 2 ≤ I) :
    norm₂ (a (θ + s • G θ)) ^ 2 / (d * out (θ + s • G θ)) ^ 3 ≤
      norm₂ (a θ) ^ 2 / (d * out θ) ^ 3 := by
  have hcs : (d * out θ) ^ 2 ≤ norm₂ (a θ) ^ 2 * norm₂ (z θ) ^ 2 := by
    simpa only [mul_pow, hd, one_mul] using output_sq_le θ
  have he : norm₂ (a (θ + s • G θ)) ^ 2 =
      norm₂ (a θ) ^ 2 + 2 * (d * s) * (d * out θ) + (d * s) ^ 2 * norm₂ (z θ) ^ 2 := by
    rw [readout_energy_step hn]
    have hprod : (d * s) * (d * out θ) = s * out θ := by
      calc
        _ = d ^ 2 * (s * out θ) := by ring
        _ = _ := by rw [hd, one_mul]
    simp only [mul_pow, hd, one_mul]
    nlinarith only [hprod]
  have hout : d * out (θ + s • G θ) = d * out θ + (d * s) * I := by
    rw [hsec]
    ring
  rw [he, hout]
  exact cubic_invariant (sq_nonneg _) (sq_nonneg _) hf hs hcs hI

set_option maxRecDepth 2048 in
set_option exponentiation.threshold 2048 in
/-- A positive anchored cubic invariant supplies the revised readout and feature bounds. -/
lemma post_anchor_bounds {Q q f : ℝ} (hq : 0 ≤ q) (hf : 0 < f) (hf1 : f ≤ 1)
    (hCS : f ^ 2 ≤ Q * q) (hinv : Q ≤ (2 ^ 103 : ℝ) * f ^ 3) :
    Q ≤ 2 ^ 103 ∧ (2 ^ 103 : ℝ)⁻¹ ≤ q := by
  have hf3 : f ^ 3 ≤ 1 := by nlinarith [sq_nonneg (f - 1)]
  constructor
  · exact hinv.trans (by nlinarith)
  · have hh := hCS.trans (mul_le_mul_of_nonneg_right hinv hq)
    have he : (2 ^ 103 : ℝ) * f ^ 3 * q = f ^ 2 * ((2 ^ 103 : ℝ) * f * q) := by ring
    rw [he] at hh
    have hc : 1 ≤ (2 ^ 103 : ℝ) * f * q := by
      apply (mul_le_mul_iff_right₀ (sq_pos_of_pos hf)).mp
      nlinarith only [hh]
    have hle := mul_le_mul_of_nonneg_right hf1 (by positivity : 0 ≤ (2 ^ 103 : ℝ) * q)
    norm_num at hc hle ⊢
    nlinarith

/-- Initialization assumptions for the net-compatible order-one execution estimates. -/
structure OrderOneEvent (θ₀ : State n) : Prop where
  operator : ‖A θ₀‖ ≤ 8
  readout : norm₂ (a θ₀) ≤ 5 / 4
  feature : (2 ^ 14 : ℝ)⁻¹ ≤ norm₂ (z θ₀) ^ 2
  exponential : (∑ i, Real.exp (a θ₀ i ^ 2 / 8)) / n ≤ 2
  output : |out θ₀| ≤ (2 ^ 32 : ℝ)⁻¹

/-- The initial phase controls actual engine states using only accumulated steps and initialization. -/
theorem initial_phase_state_bounds (hn : 0 < n) (η y : ℝ) (w : Weights n) (t : ℕ)
    (hE : OrderOneEvent (coordinates w))
    (hbudget : accumulatedStep η y w t ≤ (9 / 8) * (2 ^ 15 : ℝ)⁻¹) :
    norm₂ (a (coordinates (run η y w t))) ≤ 41 / 32 ∧
    ‖A (coordinates (run η y w t))‖ ≤ 129 / 16 ∧
    norm₂ (z (coordinates (run η y w t)) - z (coordinates w)) ≤ 85 * accumulatedStep η y w t ∧
    initialEnvelope (accumulatedStep η y w t) ≤ norm₂ (z (coordinates (run η y w t))) ^ 2 := by
  have hS (j : ℕ) (hj : j ≤ t) : accumulatedStep η y w j ≤ (9 / 8) * (2 ^ 15 : ℝ)⁻¹ :=
    (accumulatedStep_mono η y w hj).trans hbudget
  have hM (j : ℕ) (hj : j ≤ t) : norm₂ (a (coordinates (run η y w j))) ≤ 41 / 32 := by
    have hh := readout_budget_bound hn η y w j
    have hs := hS j hj
    have hm := hE.readout
    norm_num at hs
    linarith
  have hB (j : ℕ) (hj : j ≤ t) : ‖A (coordinates (run η y w j))‖ ≤ 129 / 16 := by
    have hh := operator_budget_bound hn η y w j (41 / 32) (fun k hk => hM k (by omega))
    have hs := hS j hj
    have hb := hE.operator
    norm_num at hs
    linarith
  have hz := feature_budget_bound hn η y w t (129 / 16) (41 / 32) 85
    (fun j hj => hB j (by omega)) (fun j hj => hM j (by omega)) initial_phase_constants.1
  refine ⟨hM t le_rfl, hB t le_rfl, hz, ?_⟩
  have hroot : (2 ^ 7 : ℝ)⁻¹ ≤ norm₂ (z (coordinates w)) := by
    have hh := hE.feature
    norm_num at hh ⊢
    nlinarith [norm₂_nonneg (z (coordinates w))]
  have hrev : norm₂ (z (coordinates w) - z (coordinates (run η y w t))) ≤
      norm₂ (z (coordinates (run η y w t)) - z (coordinates w)) := by
    apply norm₂_le_of_sq
    intro i
    simp only [Pi.sub_apply]
    nlinarith
  have htri := norm₂_add (z (coordinates w) - z (coordinates (run η y w t)))
    (z (coordinates (run η y w t)))
  rw [sub_add_cancel] at htri
  have hlinear : (2 ^ 7 : ℝ)⁻¹ - 85 * accumulatedStep η y w t ≤
      norm₂ (z (coordinates (run η y w t))) := by linarith
  have hnonneg : 0 ≤ (2 ^ 7 : ℝ)⁻¹ - 85 * accumulatedStep η y w t := by
    norm_num at hbudget ⊢
    linarith
  unfold initialEnvelope
  exact pow_le_pow_left₀ hnonneg hlinear 2

set_option exponentiation.threshold 2048 in
private lemma order_one_tail_constant :
    128 * Real.exp (-((2 ^ 105 : ℝ) ^ 2) / 16) ≤ ((2 ^ 478 : ℝ)⁻¹) ^ 2 := by
  have he := Real.pow_div_factorial_le_exp (2 ^ 206) (by positivity) 5
  have hbig : (2 ^ 963 : ℝ) ≤ Real.exp (2 ^ 206) := (by norm_num :
    (2 ^ 963 : ℝ) ≤ (2 ^ 206 : ℝ) ^ 5 / (5 : ℕ).factorial).trans he
  rw [show -((2 ^ 105 : ℝ) ^ 2) / 16 = -(2 ^ 206 : ℝ) by norm_num, Real.exp_neg, ← div_eq_mul_inv]
  apply (div_le_iff₀ (Real.exp_pos _)).mpr
  norm_num at hbig ⊢
  linarith

set_option exponentiation.threshold 2048 in
/-- Net-compatible global bounds give a positive secant and prevent executed overshoot. -/
theorem order_one_trajectory_secant (hn : 0 < n) (η y : ℝ) (w : Weights n) (t : ℕ)
    (hη : 0 < η) (hηmax : η ≤ (2 ^ 960 : ℝ)⁻¹)
    (hm : (∑ i, Real.exp (a (coordinates w) i ^ 2 / 8)) / n ≤ 2)
    (hbudget : (∑ j ∈ Finset.range t, |η * (y - out (coordinates (run η y w j)))|) ≤ 2 ^ 105)
    (hB : ‖A (coordinates (run η y w t))‖ ≤ 2 ^ 158)
    (hM : norm₂ (a (coordinates (run η y w t))) ≤ 2 ^ 52)
    (hq : (2 ^ 103 : ℝ)⁻¹ ≤ norm₂ (z (coordinates (run η y w t))) ^ 2)
    (hr : |y - out (coordinates (run η y w t))| ≤ 2) :
    ∃ I : ℝ, out (coordinates (run η y w (t + 1))) =
      out (coordinates (run η y w t)) + η * (y - out (coordinates (run η y w t))) * I ∧
      (15 / 16) * norm₂ (z (coordinates (run η y w t))) ^ 2 ≤ I ∧ η * I ≤ 1 := by
  let wt := run η y w t
  let θ := coordinates wt
  let s := η * (y - out θ)
  have hrun : run η y w (t + 1) = step η y wt := by
    exact Function.iterate_succ_apply' _ _ _
  rw [hrun]
  have hsabs : |s| ≤ (2 ^ 959 : ℝ)⁻¹ := by
    dsimp [s]
    rw [abs_mul, abs_of_pos hη]
    have hh := mul_le_mul hηmax hr (abs_nonneg _) (by positivity : 0 ≤ (2 ^ 960 : ℝ)⁻¹)
    norm_num at hh ⊢
    exact hh
  by_cases hs : s = 0
  · have he : out θ = y := by
      dsimp [s] at hs
      rcases mul_eq_zero.mp hs with hh | hh
      · exact (hη.ne' hh).elim
      · linarith
    have hcoord : coordinates (step η y wt) = θ := by
      rw [executed_step hn]
      change θ - (η * (out θ - y)) • G θ = θ
      simp [he]
    refine ⟨(15 / 16) * norm₂ (z θ) ^ 2, ?_, le_rfl, ?_⟩
    · rw [hcoord]
      change out θ = out θ + η * (y - out θ) * _
      simp [he]
    · have hz := norm₂_tanh hn (h θ)
      have hzn := norm₂_nonneg (z θ)
      change norm₂ (z θ) ≤ 1 at hz
      have hh : norm₂ (z θ) ^ 2 ≤ 1 := by nlinarith
      have hη1 : η ≤ 1 := hηmax.trans (by norm_num)
      nlinarith [mul_le_mul_of_nonneg_left hh hη.le]
  have htail := executed_readout_tail hn η y w t (S := 2 ^ 105) (L₀ := 2 ^ 105)
    (by positivity) le_rfl hbudget hm
  have htail' : norm₂ (fun i => if (2 ^ 106 : ℝ) < |a θ i| then a θ i else 0) ≤ (2 ^ 478 : ℝ)⁻¹ := by
    have he : (2 ^ 105 : ℝ) + 2 ^ 105 = 2 ^ 106 := by norm_num
    rw [he] at htail
    have hh := htail.trans order_one_tail_constant
    change norm₂ (fun i => if (2 ^ 106 : ℝ) < |a θ i| then a θ i else 0) ^ 2 ≤ _ at hh
    nlinarith [norm₂_nonneg (fun i => if (2 ^ 106 : ℝ) < |a θ i| then a θ i else 0)]
  have hstep : |s| * (2 ^ 158 : ℝ) ^ 2 * 2 ^ 52 ≤ Real.sqrt ((2 ^ 103 : ℝ)⁻¹) := by
    have hsmall : |s| * (2 ^ 158 : ℝ) ^ 2 * 2 ^ 52 ≤ (2 ^ 103 : ℝ)⁻¹ := by
      norm_num at hsabs ⊢
      linarith
    apply hsmall.trans
    have hh := Real.sq_sqrt (by positivity : (0 : ℝ) ≤ (2 ^ 103 : ℝ)⁻¹)
    have hh' := Real.sqrt_nonneg ((2 ^ 103 : ℝ)⁻¹)
    nlinarith
  have hsec := executed_step_secant hn wt η y (2 ^ 158) (2 ^ 52) (2 ^ 369) (2 ^ 106)
    ((2 ^ 478)⁻¹) ((2 ^ 103)⁻¹) hs hB hM (by positivity) hq (by norm_num) (by positivity) htail' hstep
  let I := (out (coordinates (step η y wt)) - out θ) / s
  have hI : (15 / 16) * norm₂ (z θ) ^ 2 ≤ I := by
    have he : |s| * ((2 ^ 369 : ℝ) + 2 ^ 106 * (2 ^ 369 : ℝ) ^ 2) +
        2 * (2 ^ 369 : ℝ) * (2 ^ 478 : ℝ)⁻¹ ≤ (2 ^ 103 : ℝ)⁻¹ / 16 := by
      norm_num at hsabs ⊢
      linarith
    have hlo := hsec.1
    change norm₂ (z θ) ^ 2 - |s| * _ - _ ≤ I at hlo
    nlinarith [hq]
  have hIk : (15 / 16) * (2 ^ 103 : ℝ)⁻¹ ≤ I := by nlinarith [hq]
  have hIn : 0 ≤ I := by linarith
  have hfac : 0 ≤ 1 - η * I := by
    have hh := mul_le_mul hηmax hsec.2 hIn (by positivity : 0 ≤ (2 ^ 960 : ℝ)⁻¹)
    change η * I ≤ _ at hh
    norm_num at hh
    linarith
  refine ⟨I, ?_, hI, by linarith⟩
  have hh : out (coordinates (step η y wt)) - out θ = s * I := by
    dsimp [I]
    field_simp [hs]
  change out (coordinates (step η y wt)) = out θ + s * I
  linarith

set_option exponentiation.threshold 2048 in
/-- Net-compatible current-state bounds imply next-step residual contraction. -/
theorem order_one_trajectory_step (hn : 0 < n) (η y : ℝ) (w : Weights n) (t : ℕ)
    (hη : 0 < η) (hηmax : η ≤ (2 ^ 960 : ℝ)⁻¹)
    (hm : (∑ i, Real.exp (a (coordinates w) i ^ 2 / 8)) / n ≤ 2)
    (hbudget : (∑ j ∈ Finset.range t, |η * (y - out (coordinates (run η y w j)))|) ≤ 2 ^ 105)
    (hB : ‖A (coordinates (run η y w t))‖ ≤ 2 ^ 158)
    (hM : norm₂ (a (coordinates (run η y w t))) ≤ 2 ^ 52)
    (hq : (2 ^ 103 : ℝ)⁻¹ ≤ norm₂ (z (coordinates (run η y w t))) ^ 2)
    (hr : |y - out (coordinates (run η y w t))| ≤ 2) :
    |out (coordinates (run η y w (t + 1))) - y| ≤
      |out (coordinates (run η y w t)) - y| * (1 - η * (15 / 16) * (2 ^ 103 : ℝ)⁻¹) := by
  obtain ⟨I, he, hI, hfac⟩ := order_one_trajectory_secant hn η y w t hη hηmax hm hbudget hB hM hq hr
  have hIk : (15 / 16) * (2 ^ 103 : ℝ)⁻¹ ≤ I := by nlinarith [hq]
  have he' : out (coordinates (run η y w (t + 1))) - y =
      (out (coordinates (run η y w t)) - y) * (1 - η * I) := by nlinarith only [he]
  rw [he', abs_mul, abs_of_nonneg (by linarith : 0 ≤ 1 - η * I)]
  apply mul_le_mul_of_nonneg_left _ (abs_nonneg _)
  nlinarith [mul_le_mul_of_nonneg_left hIk hη.le]

end

end TensorEngine.UniformInTime.Tanh
