import TensorEngine.Proofs.UniformInTime.Event
import TensorEngine.Proofs.UniformInTime.OrderOne

/-! Width-independent first-layer activation movement for the executed Gaussian-initialized network. -/

open TensorEngine.Programs.GenX
open scoped BigOperators Matrix.Norms.L2Operator

namespace TensorEngine.UniformInTime.Tanh

noncomputable section

/-- The covariance energy retained after discarding large initial input coordinates. -/
def featureEnergyFloor : ℝ := 1 / 2500

/-- The backward-coordinate truncation used in the explicit movement bound. -/
def featureBackwardCutoff : ℝ := 32768

/-- A positive width-independent coefficient for the first executed feature movement. -/
def featureMovementConstant : ℝ :=
  1 / 164025000000

theorem featureMovementConstant_pos : 0 < featureMovementConstant := by
  unfold featureMovementConstant
  positivity

theorem featureMovementConstant_lower : (2 ^ 38 : ℝ)⁻¹ ≤ featureMovementConstant := by
  norm_num [featureMovementConstant]

private lemma D_lower_of_cosh_le {v C : ℝ} (hC : 0 < C) (hv : Real.cosh v ≤ C) :
    1 / C ^ 2 ≤ D v := by
  have hid : D v * Real.cosh v ^ 2 = 1 := by
    dsimp [D]
    rw [Real.tanh_eq_sinh_div_cosh, div_pow]
    field_simp [ne_of_gt (Real.cosh_pos v)]
    nlinarith [Real.cosh_sq_sub_sinh_sq v]
  apply (div_le_iff₀ (sq_pos_of_pos hC)).mpr
  nlinarith [mul_le_mul_of_nonneg_left
    ((sq_le_sq₀ (Real.cosh_pos v).le hC.le).mpr hv) (D_interval v).1]

private lemma exp_one_le_three : Real.exp (1 : ℝ) ≤ 3 := by
  have hh := Real.exp_bound' (x := 1) (by norm_num) (by norm_num) (n := 3) (by norm_num)
  norm_num [Finset.sum_range_succ] at hh
  linarith

private lemma cosh_le_nine {v : ℝ} (hv : |v| ≤ 5 / 2) : Real.cosh v ≤ 9 := by
  have he : Real.exp (5 / 2 : ℝ) ≤ 16 := by
    have h3 : Real.exp (1 : ℝ) ≤ 3 := exp_one_le_three
    have h5 : Real.exp (5 / 2 : ℝ) ^ 2 ≤ 243 := by
      calc
        _ = Real.exp (1 : ℝ) ^ 5 := by
          rw [← Real.exp_nat_mul, ← Real.exp_nat_mul]
          norm_num
        _ ≤ 3 ^ 5 := pow_le_pow_left₀ (Real.exp_pos _).le h3 5
        _ = _ := by norm_num
    nlinarith [Real.exp_pos (5 / 2 : ℝ)]
  rw [← Real.cosh_abs, Real.cosh_eq]
  have hp := (Real.exp_le_exp.mpr hv).trans he
  have hm : Real.exp (-|v|) ≤ 1 := Real.exp_le_one_iff.mpr (neg_nonpos.mpr (abs_nonneg v))
  linarith

private lemma cosh_le_five {v : ℝ} (hv : |v| ≤ 2) : Real.cosh v ≤ 5 := by
  have he : Real.exp (2 : ℝ) ≤ 9 := by
    calc
      _ = Real.exp (1 : ℝ) ^ 2 := by
        rw [← Real.exp_nat_mul]
        norm_num
      _ ≤ 3 ^ 2 := pow_le_pow_left₀ (Real.exp_pos _).le (exp_one_le_three) 2
      _ = _ := by norm_num
  rw [← Real.cosh_abs, Real.cosh_eq]
  have hp := (Real.exp_le_exp.mpr hv).trans he
  have hm : Real.exp (-|v|) ≤ 1 := Real.exp_le_one_iff.mpr (neg_nonpos.mpr (abs_nonneg v))
  linarith

private lemma tanh_lower_on_interval {v w R : ℝ} (hv : |v| ≤ R) (hw : |w| ≤ R)
    (hR : R ≤ 5 / 2) :
    (1 / 81 : ℝ) * |v - w| ≤ |Real.tanh v - Real.tanh w| := by
  let k : ℝ := 1 / 81
  have hm : MonotoneOn (fun t => Real.tanh t - k * t) (Set.Icc (-R) R) := by
    apply monotoneOn_of_hasDerivWithinAt_nonneg (convex_Icc _ _)
      (fun t _ => ((tanh_deriv t).sub ((hasDerivAt_id t).const_mul k)).continuousAt.continuousWithinAt)
      (fun t _ => ((tanh_deriv t).sub ((hasDerivAt_id t).const_mul k)).hasDerivWithinAt)
    intro t ht
    have hb : |t| ≤ R := abs_le.mpr (show t ∈ Set.Icc (-R) R from interior_subset ht)
    simpa only [mul_one, sub_nonneg, k, show (9 : ℝ) ^ 2 = 81 by norm_num] using
      D_lower_of_cosh_le (by norm_num : (0 : ℝ) < 9) (cosh_le_nine (hb.trans hR))
  rcases le_total v w with h | h
  · have hh := hm (abs_le.mp hv) (abs_le.mp hw) h
    rw [abs_of_nonpos (sub_nonpos.mpr h)]
    have ht : Real.tanh v ≤ Real.tanh w := by
      have := mul_nonneg (by norm_num : (0 : ℝ) ≤ 1 / 81) (sub_nonneg.mpr h)
      dsimp [k] at hh
      nlinarith
    rw [abs_of_nonpos (sub_nonpos.mpr ht)]
    dsimp [k] at hh
    linarith
  · have hh := hm (abs_le.mp hw) (abs_le.mp hv) h
    rw [abs_of_nonneg (sub_nonneg.mpr h)]
    have ht : Real.tanh w ≤ Real.tanh v := by
      have := mul_nonneg (by norm_num : (0 : ℝ) ≤ 1 / 81) (sub_nonneg.mpr h)
      dsimp [k] at hh
      nlinarith
    rw [abs_of_nonneg (sub_nonneg.mpr ht)]
    dsimp [k] at hh
    linarith

def localizedCoeff (u₀ : Fin n → ℝ) (W₀ : Fin n × Fin n → ℝ) (j i : Fin n) : ℝ :=
  if |u₀ j| ≤ 2 then backwardCoeff u₀ W₀ j i else 0

lemma localized_covariance_bound (u₀ : Fin n → ℝ) (W₀ : Fin n × Fin n → ℝ)
    (hA : ‖Matrix.of (fun i j => W₀ (i, j) / Real.sqrt n)‖ ≤ 8) (v : Fin n → ℝ) :
    (∑ i, (∑ j, localizedCoeff u₀ W₀ j i * v j) ^ 2) ≤ 64 * ∑ j, v j ^ 2 := by
  let v' (j : Fin n) := if |u₀ j| ≤ 2 then v j else 0
  have he (i : Fin n) : (∑ j, localizedCoeff u₀ W₀ j i * v j) =
      ∑ j, backwardCoeff u₀ W₀ j i * v' j := by
    apply Finset.sum_congr rfl
    intro j _
    simp only [localizedCoeff, v']
    split_ifs <;> simp
  simp only [he]
  apply (backward_covariance_bound u₀ W₀ hA v').trans
  apply mul_le_mul_of_nonneg_left _ (by norm_num : (0 : ℝ) ≤ 64)
  apply Finset.sum_le_sum
  intro j _
  dsimp [v']
  split_ifs
  · exact le_rfl
  · simpa only [zero_pow (by norm_num : (2 : ℕ) ≠ 0)] using sq_nonneg (v j)

lemma localized_matrix_trace_lower (n : ℕ) (u₀ : Fin n → ℝ)
    (M : Matrix (Fin n) (Fin n) ℝ)
    (hF : (7 / 8 : ℝ) * n ≤ ∑ i, ∑ j, M i j ^ 2)
    (hU : (∑ j, u₀ j ^ 2 * ∑ i, M i j ^ 2) ≤ (9 / 8 : ℝ) * n)
    (hV : (∑ i, (∑ k, M i k * Real.tanh (u₀ k)) ^ 2 * ∑ j, M i j ^ 2) ≤ (9 / 8 : ℝ) * n) :
    featureEnergyFloor * n ≤ ∑ j, ∑ i,
      (if |u₀ j| ≤ 2 then M i j * D (∑ k, M i k * Real.tanh (u₀ k)) else 0) ^ 2 := by
  let v (i : Fin n) := ∑ j, M i j * Real.tanh (u₀ j)
  let good (i j : Fin n) := if |u₀ j| ≤ 2 ∧ |v i| ≤ 2 then M i j ^ 2 else 0
  have hp (i j : Fin n) : M i j ^ 2 ≤ good i j +
      (u₀ j ^ 2 / 4) * M i j ^ 2 + (v i ^ 2 / 4) * M i j ^ 2 := by
    dsimp [good]
    split_ifs with hg
    · have h₁ : 0 ≤ (u₀ j ^ 2 / 4) * M i j ^ 2 := by positivity
      have h₂ : 0 ≤ (v i ^ 2 / 4) * M i j ^ 2 := by positivity
      linarith
    · by_cases huj : |u₀ j| ≤ 2
      · have hvj : 2 < |v i| := lt_of_not_ge (fun hh => hg ⟨huj, hh⟩)
        have hh : 1 ≤ v i ^ 2 / 4 := by nlinarith [sq_abs (v i)]
        have hm := mul_le_mul_of_nonneg_right hh (sq_nonneg (M i j))
        nlinarith [mul_nonneg (sq_nonneg (u₀ j)) (sq_nonneg (M i j))]
      · have hh : 1 ≤ u₀ j ^ 2 / 4 := by
          have := lt_of_not_ge huj
          nlinarith [sq_abs (u₀ j)]
        have hm := mul_le_mul_of_nonneg_right hh (sq_nonneg (M i j))
        nlinarith [mul_nonneg (sq_nonneg (v i)) (sq_nonneg (M i j))]
  have hU' : (∑ i, ∑ j, (u₀ j ^ 2 / 4) * M i j ^ 2) ≤ (9 / 32 : ℝ) * n := by
    rw [Finset.sum_comm]
    simp_rw [div_mul_eq_mul_div, ← Finset.sum_div, ← Finset.mul_sum]
    linarith
  have hV' : (∑ i, ∑ j, (v i ^ 2 / 4) * M i j ^ 2) ≤ (9 / 32 : ℝ) * n := by
    simp_rw [div_mul_eq_mul_div, ← Finset.sum_div, ← Finset.mul_sum]
    change (∑ i, v i ^ 2 * ∑ j, M i j ^ 2) ≤ (9 / 8 : ℝ) * n at hV
    linarith
  have hpoint (i j : Fin n) : (1 / 625 : ℝ) * good i j ≤
      (if |u₀ j| ≤ 2 then M i j * D (v i) else 0) ^ 2 := by
    by_cases huj : |u₀ j| ≤ 2
    · simp only [huj, ↓reduceIte]
      dsimp [good]
      by_cases hvi : |v i| ≤ 2
      · simp only [huj, hvi, and_self, ↓reduceIte]
        have hd := D_lower_of_cosh_le (by norm_num : (0 : ℝ) < 5) (cosh_le_five hvi)
        have hs : (1 / 625 : ℝ) ≤ D (v i) ^ 2 := by nlinarith [sq_nonneg (D (v i) - 1 / 25)]
        simpa only [mul_pow, mul_comm] using mul_le_mul_of_nonneg_right hs (sq_nonneg (M i j))
      · simp only [hvi, and_false, ↓reduceIte, mul_zero]
        positivity
    · simp [huj, good]
  have hgood : (n : ℝ) / 4 ≤ ∑ i, ∑ j, good i j := by
    have hh := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) =>
      Finset.sum_le_sum fun j (_ : j ∈ Finset.univ) => hp i j
    simp only [Finset.sum_add_distrib] at hh
    linarith
  calc
    _ ≤ (1 / 625 : ℝ) * (∑ i, ∑ j, good i j) := by
      dsimp [featureEnergyFloor]
      linarith
    _ = ∑ j, ∑ i, (1 / 625 : ℝ) * good i j := by
      rw [Finset.sum_comm]
      simp only [Finset.mul_sum]
    _ ≤ _ := Finset.sum_le_sum fun j _ => Finset.sum_le_sum fun i _ => hpoint i j

/-- Initial backward energy restricted to input preactivations of magnitude at most two. -/
def localizedBackwardEnergy (θ : State n) : ℝ :=
  (∑ j, if |u θ j| ≤ 2 then b θ j ^ 2 else 0) / n

lemma featureEnergyFloor_bounds : 0 < featureEnergyFloor ∧ featureEnergyFloor ≤ 1 := by
  constructor
  · unfold featureEnergyFloor
    positivity
  · norm_num [featureEnergyFloor]

private lemma retained_backward_energy (_hn : 0 < n) (θ : State n)
    (hE : featureEnergyFloor / 2 ≤ localizedBackwardEnergy θ) (h₄ : norm₄ (b θ) ≤ 16) :
    featureEnergyFloor / 4 ≤
      (∑ j, if |u θ j| ≤ 2 ∧ |b θ j| ≤ featureBackwardCutoff then b θ j ^ 2 else 0) / n := by
  let B := featureBackwardCutoff
  have hB : 0 < B := by
    norm_num [B, featureBackwardCutoff]
  have hp (j : Fin n) : (if |u θ j| ≤ 2 then b θ j ^ 2 else 0) ≤
      (if |u θ j| ≤ 2 ∧ |b θ j| ≤ B then b θ j ^ 2 else 0) + b θ j ^ 4 / B ^ 2 := by
    by_cases hu : |u θ j| ≤ 2
    · simp only [hu, true_and, ↓reduceIte]
      split_ifs with hb
      · exact le_add_of_nonneg_right (by positivity)
      · have hs : B ^ 2 ≤ b θ j ^ 2 := by
          have hh := lt_of_not_ge hb
          nlinarith [sq_abs (b θ j)]
        have hh := mul_le_mul_of_nonneg_right hs (sq_nonneg (b θ j))
        simp only [zero_add]
        apply (le_div_iff₀ (sq_pos_of_pos hB)).mpr
        nlinarith only [hh]
    · simp only [hu, false_and, ↓reduceIte, zero_add]
      positivity
  have hf : (∑ j, b θ j ^ 4) / n ≤ (16 : ℝ) ^ 4 := by
    rw [← norm₄_fourth]
    exact pow_le_pow_left₀ (Real.sqrt_nonneg _) h₄ 4
  have ht : (∑ j, b θ j ^ 4) / n / B ^ 2 ≤ featureEnergyFloor / 4 := by
    calc
      _ ≤ 65536 / B ^ 2 := div_le_div_of_nonneg_right (by
        norm_num at hf
        exact hf) (sq_nonneg B)
      _ ≤ _ := by norm_num [B, featureBackwardCutoff, featureEnergyFloor]
  have hh : localizedBackwardEnergy θ ≤
      (∑ j, if |u θ j| ≤ 2 ∧ |b θ j| ≤ B then b θ j ^ 2 else 0) / n +
        (∑ j, b θ j ^ 4) / n / B ^ 2 := by
    calc
      _ ≤ (∑ j, ((if |u θ j| ≤ 2 ∧ |b θ j| ≤ B then b θ j ^ 2 else 0) +
          b θ j ^ 4 / B ^ 2)) / n :=
        div_le_div_of_nonneg_right (Finset.sum_le_sum fun j _ => hp j) (Nat.cast_nonneg n)
      _ = _ := by
        rw [Finset.sum_add_distrib, add_div, ← Finset.sum_div]
        ring
  dsimp [B] at hh ht
  linarith


private lemma feature_step_point (θ : State n) (s : ℝ) (hs : |s| ≤ 1 / (2 * featureBackwardCutoff))
    (j : Fin n) (hu : |u θ j| ≤ 2) (hb : |b θ j| ≤ featureBackwardCutoff) :
    (1 / 4100625 : ℝ) * s ^ 2 * b θ j ^ 2 ≤
      (Real.tanh (u θ j + s * c θ j) - Real.tanh (u θ j)) ^ 2 := by
  have hd : |s * c θ j| ≤ 1 / 2 := by
    simp only [c, abs_mul, abs_of_nonneg (D_interval _).1]
    have hh := mul_le_mul hs (mul_le_mul (D_interval (u θ j)).2 hb (abs_nonneg _) (by norm_num))
      (mul_nonneg (D_interval (u θ j)).1 (abs_nonneg _)) (by norm_num [featureBackwardCutoff])
    norm_num [featureBackwardCutoff] at hh
    linarith
  have hnew : |u θ j + s * c θ j| ≤ 5 / 2 := (abs_add_le _ _).trans (by linarith)
  have hl := tanh_lower_on_interval hnew (hu.trans (by norm_num)) (le_refl (5 / 2 : ℝ))
  simp only [add_sub_cancel_left, abs_mul, c, abs_of_nonneg (D_interval _).1] at hl
  have huD := D_lower_of_cosh_le (by norm_num : (0 : ℝ) < 5) (cosh_le_five hu)
  have hlow : (1 / 2025 : ℝ) * |s| * |b θ j| ≤
      |Real.tanh (u θ j + s * c θ j) - Real.tanh (u θ j)| := by
    have hh := mul_le_mul_of_nonneg_left huD (show 0 ≤ |s| * |b θ j| by positivity)
    norm_num at hh
    change (1 / 81 : ℝ) * (|s| * (D (u θ j) * |b θ j|)) ≤
      |Real.tanh (u θ j + s * c θ j) - Real.tanh (u θ j)| at hl
    nlinarith only [hl, hh]
  have hh := (sq_le_sq₀ (by positivity) (abs_nonneg _)).mpr hlow
  norm_num only [mul_pow, sq_abs] at hh
  exact hh

/-- Positive localized backward energy forces a width-independent change in the next hidden activation. -/
theorem feature_movement_of_energy (hn : 0 < n) (θ : State n) (s : ℝ) (hs : |s| ≤ 1 / (2 * featureBackwardCutoff))
    (hE : featureEnergyFloor / 2 ≤ localizedBackwardEnergy θ) (h₄ : norm₄ (b θ) ≤ 16) :
    (1 / 4100625 : ℝ) *
      (featureEnergyFloor / 4) * s ^ 2 ≤ norm₂ (x (θ + s • G θ) - x θ) ^ 2 := by
  have hret := retained_backward_energy hn θ hE h₄
  let K := (1 / 4100625 : ℝ)
  have hp (j : Fin n) : K * s ^ 2 *
      (if |u θ j| ≤ 2 ∧ |b θ j| ≤ featureBackwardCutoff then b θ j ^ 2 else 0) ≤
        (x (θ + s • G θ) j - x θ j) ^ 2 := by
    rw [x, (signed_step_coordinates hn θ s).1, x]
    split_ifs with hj
    · exact feature_step_point θ s hs j hj.1 hj.2
    · simp only [mul_zero]
      positivity
  rw [norm₂_sq]
  calc
    _ ≤ K * s ^ 2 * ((∑ j, if |u θ j| ≤ 2 ∧ |b θ j| ≤ featureBackwardCutoff
        then b θ j ^ 2 else 0) / n) := by
      dsimp [K]
      have hK : 0 ≤ K * s ^ 2 := by
        dsimp [K]
        positivity
      nlinarith only [mul_le_mul_of_nonneg_left hret hK]
    _ = (∑ j, K * s ^ 2 *
        (if |u θ j| ≤ 2 ∧ |b θ j| ≤ featureBackwardCutoff then b θ j ^ 2 else 0)) / n := by
      rw [← Finset.mul_sum]
      ring
    _ ≤ _ := div_le_div_of_nonneg_right (Finset.sum_le_sum fun j _ => hp j) (Nat.cast_nonneg n)

/-- The first executed step moves hidden features by at least a fixed multiple of `η² y²`. -/
theorem executed_feature_movement_lower (hn : 0 < n) (η y : ℝ) (w : Weights n)
    (hη : 0 < η) (hprod : η * |y| ≤ 1 / (3 * featureBackwardCutoff))
    (hE : featureEnergyFloor / 2 ≤ localizedBackwardEnergy (coordinates w))
    (h₄ : norm₄ (b (coordinates w)) ≤ 16) (hout : |out (coordinates w)| ≤ |y| / 2) :
    featureMovementConstant * η ^ 2 * y ^ 2 ≤
      norm₂ (x (coordinates (step η y w)) - x (coordinates w)) ^ 2 := by
  let θ := coordinates w
  let s := η * (y - out θ)
  have htri : |y| ≤ |y - out θ| + |out θ| := by
    simpa only [sub_add_cancel] using abs_add_le (y - out θ) (out θ)
  have hreslo : |y| / 2 ≤ |y - out θ| := by
    change |out θ| ≤ |y| / 2 at hout
    linarith
  have hreshi : |y - out θ| ≤ 3 / 2 * |y| :=
    (abs_sub _ _).trans (by
      change |out θ| ≤ |y| / 2 at hout
      linarith)
  have hsabs : |s| = η * |y - out θ| := by simp only [s, abs_mul, abs_of_pos hη]
  have hs : |s| ≤ 1 / (2 * featureBackwardCutoff) := by
    rw [hsabs]
    have hh := mul_le_mul_of_nonneg_left hreshi hη.le
    norm_num [featureBackwardCutoff] at hprod ⊢
    linarith
  have hslo : η * |y| / 2 ≤ |s| := by
    rw [hsabs]
    nlinarith only [mul_le_mul_of_nonneg_left hreslo hη.le]
  have hs2 : η ^ 2 * y ^ 2 / 4 ≤ s ^ 2 := by
    have hh := (sq_le_sq₀ (by positivity) (abs_nonneg s)).mpr hslo
    simpa only [div_pow, mul_pow, sq_abs, show (2 : ℝ) ^ 2 = 4 by norm_num] using hh
  have he : coordinates (step η y w) = θ + s • G θ := by
    rw [executed_step hn]
    dsimp [θ, s]
    module
  rw [he]
  calc
    _ = ((1 / 4100625 : ℝ) *
        (featureEnergyFloor / 4)) * (η ^ 2 * y ^ 2 / 4) := by
      norm_num [featureMovementConstant, featureEnergyFloor]
      ring
    _ ≤ ((1 / 4100625 : ℝ) *
        (featureEnergyFloor / 4)) * s ^ 2 :=
      mul_le_mul_of_nonneg_left hs2 (by
        have := featureEnergyFloor_bounds.1
        positivity)
    _ ≤ _ := feature_movement_of_energy hn θ s hs hE h₄

/-- Bounded tanh activations give a width-independent upper bound on executed feature movement. -/
theorem feature_movement_le_four (hn : 0 < n) (η y : ℝ) (w : Weights n) :
    norm₂ (x (coordinates (step η y w)) - x (coordinates w)) ^ 2 ≤ 4 := by
  rw [norm₂_sq]
  apply (div_le_iff₀ (Nat.cast_pos.mpr hn)).mpr
  calc
    _ ≤ ∑ _ : Fin n, (4 : ℝ) := by
      apply Finset.sum_le_sum
      intro j _
      have hh := abs_sub (x (coordinates (step η y w)) j) (x (coordinates w) j)
      have h₁ := Real.abs_tanh_lt_one (u (coordinates (step η y w)) j)
      have h₂ := Real.abs_tanh_lt_one (u (coordinates w) j)
      change |Real.tanh _ - Real.tanh _| ≤ |Real.tanh _| + |Real.tanh _| at hh
      simp only [Pi.sub_apply, x]
      have ha := abs_nonneg (Real.tanh (u (coordinates (step η y w)) j) - Real.tanh (u (coordinates w) j))
      nlinarith [sq_abs (Real.tanh (u (coordinates (step η y w)) j) - Real.tanh (u (coordinates w) j))]
    _ = _ := by
      simp
      ring

end

end TensorEngine.UniformInTime.Tanh
