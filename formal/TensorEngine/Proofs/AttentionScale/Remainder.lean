/- The attention remainder bound on the executed ops: at scores s0 + z the executed attention output differs from its
   linearisation `attend w v + attend (causalSoftmaxBackRow t0 s0 z) v` (w = causalSoftmaxRow t0 s0) by at most
   2 e^{2M} M² Σ_s w_s |v_s|, M bounding |z| on the attended keys. Proof: the output weights are w_s ψ_s(1),
   ψ_s(t) = e^{t z_s} / Σ_r w_r e^{t z_r}, and |ψ_s''| ≤ 4 M² e^{2M} on [0, 1]; integrate twice. -/
import Mathlib.Analysis.Calculus.MeanValue
import TensorEngine.Proofs.AttentionBasic

open Finset Set

noncomputable section

namespace TensorEngine.AttentionScale

open TensorEngine.Ops

section Tilt

variable {T : ℕ} (w z : Fin T → ℝ)

/-- `D_k(t) = Σ_r w_r z_r^k e^{t z_r}`. -/
def tilt (k : ℕ) (t : ℝ) : ℝ := ∑ r, w r * (z r ^ k * Real.exp (t * z r))

lemma tilt_hasDerivAt (k : ℕ) (t : ℝ) : HasDerivAt (tilt w z k) (tilt w z (k + 1) t) t := by
  refine (HasDerivAt.fun_sum (u := univ) fun r _ =>
    (((hasDerivAt_mul_const (z r) (x := t)).exp).const_mul (z r ^ k)).const_mul (w r)).congr_deriv ?_
  unfold tilt
  exact sum_congr rfl fun r _ => by ring

/-- `ψ_a(t) = e^{t a} / D_0(t)`: the tilted weight of a key with score change `a`, relative to its base weight. -/
def tiltRatio (a t : ℝ) : ℝ := Real.exp (t * a) / tilt w z 0 t

/-- `ψ_a'(t) = e^{t a} (a D_0 − D_1) / D_0²`. -/
def tiltRatio' (a t : ℝ) : ℝ := Real.exp (t * a) * (a * tilt w z 0 t - tilt w z 1 t) / tilt w z 0 t ^ 2

/-- `ψ_a''(t) = e^{t a} ((a D_0 − D_1)² − (D_2 D_0 − D_1²)) / D_0³`. -/
def tiltRatio'' (a t : ℝ) : ℝ :=
  Real.exp (t * a) * ((a * tilt w z 0 t - tilt w z 1 t) ^ 2 - (tilt w z 2 t * tilt w z 0 t - tilt w z 1 t ^ 2))
    / tilt w z 0 t ^ 3

variable {w z}

lemma tilt_zero_pos (hw : ∀ r, 0 ≤ w r) (h1 : ∑ r, w r = 1) (t : ℝ) : 0 < tilt w z 0 t := by
  obtain ⟨r, -, hr⟩ := exists_lt_of_sum_lt (s := univ) (f := fun _ => (0 : ℝ)) (g := w) (by simp [h1])
  exact sum_pos' (fun q _ => by simp only [pow_zero, one_mul]; exact mul_nonneg (hw q) (Real.exp_pos _).le)
    ⟨r, mem_univ r, by simp only [pow_zero, one_mul]; exact mul_pos hr (Real.exp_pos _)⟩

lemma tiltRatio_hasDerivAt (hw : ∀ r, 0 ≤ w r) (h1 : ∑ r, w r = 1) (a t : ℝ) :
    HasDerivAt (tiltRatio w z a) (tiltRatio' w z a t) t := by
  have hD := tilt_zero_pos (z := z) hw h1 t
  refine (((hasDerivAt_mul_const a (x := t)).exp).div (tilt_hasDerivAt w z 0 t) hD.ne').congr_deriv ?_
  simp only [tiltRatio', Nat.reduceAdd]
  ring

lemma tiltRatio'_hasDerivAt (hw : ∀ r, 0 ≤ w r) (h1 : ∑ r, w r = 1) (a t : ℝ) :
    HasDerivAt (tiltRatio' w z a) (tiltRatio'' w z a t) t := by
  have hD := tilt_zero_pos (z := z) hw h1 t
  have hN := ((hasDerivAt_mul_const a (x := t)).exp).fun_mul
    (((tilt_hasDerivAt w z 0 t).const_mul a).fun_sub (tilt_hasDerivAt w z 1 t))
  refine (hN.div ((tilt_hasDerivAt w z 0 t).fun_pow 2) (pow_pos hD 2).ne').congr_deriv ?_
  simp only [tiltRatio'', Nat.reduceAdd]
  field_simp
  ring

variable {M : ℝ}

/-- `Σ_r w_r (α z_r − β)² e^{t z_r} = α² D_2 − 2αβ D_1 + β² D_0`. -/
lemma tilt_sq (α β t : ℝ) : ∑ r, w r * ((α * z r - β) ^ 2 * Real.exp (t * z r))
    = α ^ 2 * tilt w z 2 t - 2 * α * β * tilt w z 1 t + β ^ 2 * tilt w z 0 t := by
  simp only [tilt, mul_sum, ← sum_sub_distrib, ← sum_add_distrib]
  exact sum_congr rfl fun r _ => by ring

/-- `|ψ_a''(t)| ≤ 4 M² e^{2M}` for `|t| ≤ 1`, `|a| ≤ M` and `|z_r| ≤ M` on the keys of nonzero weight. -/
lemma tiltRatio''_bound (hw : ∀ r, 0 ≤ w r) (h1 : ∑ r, w r = 1) (hz : ∀ r, w r ≠ 0 → |z r| ≤ M) {a : ℝ}
    (ha : |a| ≤ M) {t : ℝ} (ht : |t| ≤ 1) : |tiltRatio'' w z a t| ≤ 4 * M ^ 2 * Real.exp (2 * M) := by
  have hD := tilt_zero_pos (z := z) hw h1 t
  have htz : ∀ x, |x| ≤ M → |t * x| ≤ M := fun x hx => by
    rw [abs_mul]
    nlinarith [abs_nonneg t, abs_nonneg x]
  -- termwise bounds on the keys of nonzero weight
  have key : ∀ F G : Fin T → ℝ, (∀ r, |z r| ≤ M → F r ≤ G r) → ∑ r, w r * F r ≤ ∑ r, w r * G r :=
    fun F G hFG => sum_le_sum fun r _ => by
      by_cases hr : w r = 0
      · simp [hr]
      · exact mul_le_mul_of_nonneg_left (hFG r (hz r hr)) (hw r)
  have hsumM : ∀ c : ℝ, ∑ r, w r * (c * (z r ^ 0 * Real.exp (t * z r))) = c * tilt w z 0 t := fun c => by
    simp only [tilt, mul_sum]
    exact sum_congr rfl fun r _ => by ring
  have hlo : Real.exp (-M) ≤ tilt w z 0 t := by
    have h := key (fun _ => Real.exp (-M)) (fun r => z r ^ 0 * Real.exp (t * z r)) fun r hr => by
      rw [pow_zero, one_mul]
      exact Real.exp_le_exp.2 (neg_le_of_abs_le (htz _ hr))
    rwa [← sum_mul, h1, one_mul] at h
  have hdiff : a * tilt w z 0 t - tilt w z 1 t = ∑ r, w r * ((a - z r) * (z r ^ 0 * Real.exp (t * z r))) := by
    simp only [tilt, mul_sum, ← sum_sub_distrib]
    exact sum_congr rfl fun r _ => by ring
  have hX : |a * tilt w z 0 t - tilt w z 1 t| ≤ 2 * M * tilt w z 0 t := by
    have hab : ∀ r, |z r| ≤ M → |a - z r| ≤ 2 * M := fun r hr => (abs_sub _ _).trans (by linarith)
    have he : ∀ r, 0 ≤ z r ^ 0 * Real.exp (t * z r) := fun r => by positivity
    rw [hdiff, abs_le, ← neg_mul, ← hsumM, ← hsumM]
    exact ⟨key _ _ fun r hr => mul_le_mul_of_nonneg_right (abs_le.1 (hab r hr)).1 (he r),
      key _ _ fun r hr => mul_le_mul_of_nonneg_right (abs_le.1 (hab r hr)).2 (he r)⟩
  have hD2 : tilt w z 2 t ≤ M ^ 2 * tilt w z 0 t := by
    rw [← hsumM]
    refine key (fun r => z r ^ 2 * Real.exp (t * z r)) _ fun r hr => ?_
    rw [pow_zero, one_mul]
    exact mul_le_mul_of_nonneg_right (sq_le_sq' (abs_le.1 hr).1 (abs_le.1 hr).2) (Real.exp_pos _).le
  have hY : 0 ≤ tilt w z 2 t * tilt w z 0 t - tilt w z 1 t ^ 2 := by
    have h := tilt_sq (w := w) (z := z) (tilt w z 0 t) (tilt w z 1 t) t
    have h0 : 0 ≤ ∑ r, w r * ((tilt w z 0 t * z r - tilt w z 1 t) ^ 2 * Real.exp (t * z r)) :=
      sum_nonneg fun r _ => by have := hw r; positivity
    nlinarith
  set X := (a * tilt w z 0 t - tilt w z 1 t) ^ 2
  set Y := tilt w z 2 t * tilt w z 0 t - tilt w z 1 t ^ 2
  have hX2 : X ≤ 4 * M ^ 2 * tilt w z 0 t ^ 2 := by
    have := sq_le_sq' (abs_le.1 hX).1 (abs_le.1 hX).2
    nlinarith
  have hXY : |X - Y| ≤ 4 * M ^ 2 * tilt w z 0 t ^ 2 := by
    rw [abs_le]
    constructor <;> nlinarith [sq_nonneg (a * tilt w z 0 t - tilt w z 1 t), sq_nonneg (tilt w z 1 t)]
  have hE : Real.exp (t * a) / tilt w z 0 t ≤ Real.exp (2 * M) := by
    rw [div_le_iff₀ hD]
    calc Real.exp (t * a) ≤ Real.exp (2 * M) * Real.exp (-M) := by
          rw [← Real.exp_add]
          exact Real.exp_le_exp.2 (by linarith [le_of_abs_le (htz a ha)])
      _ ≤ Real.exp (2 * M) * tilt w z 0 t := mul_le_mul_of_nonneg_left hlo (Real.exp_pos _).le
  have hform : tiltRatio'' w z a t = Real.exp (t * a) / tilt w z 0 t * ((X - Y) / tilt w z 0 t ^ 2) := by
    simp only [tiltRatio'', X, Y]
    field_simp
  rw [hform, abs_mul, abs_of_pos (div_pos (Real.exp_pos _) hD), abs_div, abs_of_pos (pow_pos hD 2)]
  have hq : |X - Y| / tilt w z 0 t ^ 2 ≤ 4 * M ^ 2 := by
    rw [div_le_iff₀ (pow_pos hD 2)]
    exact hXY
  calc Real.exp (t * a) / tilt w z 0 t * (|X - Y| / tilt w z 0 t ^ 2)
      ≤ Real.exp (2 * M) * (4 * M ^ 2) :=
        mul_le_mul hE hq (by positivity) (Real.exp_pos _).le
    _ = 4 * M ^ 2 * Real.exp (2 * M) := by ring

/-- `|ψ_a(1) − 1 − (a − Σ_r w_r z_r)| ≤ 2 M² e^{2M}`: the tilted weight's second-order Taylor remainder. -/
theorem tiltRatio_remainder (hw : ∀ r, 0 ≤ w r) (h1 : ∑ r, w r = 1) (hz : ∀ r, w r ≠ 0 → |z r| ≤ M) {a : ℝ}
    (ha : |a| ≤ M) : |tiltRatio w z a 1 - 1 - (a - ∑ r, w r * z r)| ≤ 2 * M ^ 2 * Real.exp (2 * M) := by
  set K := 4 * M ^ 2 * Real.exp (2 * M)
  have hψ := tiltRatio_hasDerivAt (z := z) hw h1 a
  have hφ := tiltRatio'_hasDerivAt (z := z) hw h1 a
  have hIcc : ∀ x ∈ Ico (0 : ℝ) 1, |x| ≤ 1 := fun x hx => abs_le.2 ⟨by linarith [hx.1], hx.2.le⟩
  -- |ψ'(t) − ψ'(0)| ≤ K t
  have step1 : ∀ x ∈ Icc (0 : ℝ) 1, ‖tiltRatio' w z a x - tiltRatio' w z a 0‖ ≤ K * x :=
    image_norm_le_of_norm_deriv_right_le_deriv_boundary (f' := tiltRatio'' w z a)
      (fun x _ => ((hφ x).sub_const _).continuousAt.continuousWithinAt)
      (fun x _ => ((hφ x).sub_const _).hasDerivWithinAt) (by simp)
      (fun x => by simpa using (hasDerivAt_id x).const_mul K)
      fun x hx => tiltRatio''_bound hw h1 hz ha (hIcc x hx)
  -- |ψ(t) − ψ(0) − t ψ'(0)| ≤ K t² / 2
  have step2 := image_norm_le_of_norm_deriv_right_le_deriv_boundary
    (f := fun t => tiltRatio w z a t - tiltRatio w z a 0 - t * tiltRatio' w z a 0)
    (f' := fun t => tiltRatio' w z a t - tiltRatio' w z a 0) (B := fun t => K * t ^ 2 / 2) (B' := fun t => K * t)
    (fun x _ => (((hψ x).sub_const _).fun_sub ((hasDerivAt_id x).mul_const _)).continuousAt.continuousWithinAt)
    (fun x _ => by simpa using (((hψ x).sub_const _).fun_sub ((hasDerivAt_id x).mul_const _)).hasDerivWithinAt)
    (by simp) (fun x => (show HasDerivAt (fun t => K * t ^ 2 / 2) (K * (2 * x) / 2) x by
      simpa using (((hasDerivAt_id x).pow 2).const_mul K).div_const 2).congr_deriv (by ring))
    (fun x hx => step1 x (Ico_subset_Icc_self hx)) (right_mem_Icc.2 zero_le_one)
  have h0 : tilt w z 0 0 = 1 := by simp [tilt, h1]
  have hψ0 : tiltRatio w z a 0 = 1 := by simp [tiltRatio, h0]
  have hφ0 : tiltRatio' w z a 0 = a - ∑ r, w r * z r := by simp [tiltRatio', tilt, h1]
  rw [hψ0, hφ0] at step2
  simpa [K] using step2.trans_eq (by ring)

end Tilt

/-- The executed softmax at scores `s0 + z` reweights the base weights `w = causalSoftmaxRow t0 s0` by `ψ_{z_k}(1)`. -/
lemma causalSoftmaxRow_tilt {T : ℕ} (t0 : Fin T) (s0 z : Fin T → ℝ) (k : Fin T) :
    causalSoftmaxRow t0 (fun j => s0 j + z j) k
      = causalSoftmaxRow t0 s0 k * tiltRatio (causalSoftmaxRow t0 s0) z (z k) 1 := by
  have hS0 := expW_sum_pos t0 s0 z 0
  have hS1 := expW_sum_pos t0 s0 z 1
  have h1 : ∀ j, expW t0 s0 z j 1 = expW t0 s0 z j 0 * Real.exp (z j) := fun j => by
    unfold expW
    split_ifs <;> simp [Real.exp_add]
  have hD : tilt (causalSoftmaxRow t0 s0) z 0 1 = (∑ j, expW t0 s0 z j 1) / ∑ j, expW t0 s0 z j 0 := by
    simp only [tilt, causalSoftmaxRow_expW t0 s0 z, h1, sum_div, pow_zero, one_mul]
    exact sum_congr rfl fun j _ => by ring
  have hL := causalSoftmaxRow_line t0 s0 z 1 k
  simp only [one_mul] at hL
  rw [hL, tiltRatio, hD, causalSoftmaxRow_expW t0 s0 z k, h1, one_mul]
  field_simp

/-- **The attention remainder bound on the executed ops.** If `|z_k| ≤ M` on the attended keys `k ≤ t0`, the executed
    output at scores `s0 + z` is within `2 e^{2M} M² Σ_k w_k |v_k|` of its linearisation
    `attend w v + attend (back z) v`, `w = causalSoftmaxRow t0 s0`, `back = causalSoftmaxBackRow t0 s0`. -/
theorem attend_softmax_remainder {T : ℕ} (t0 : Fin T) (s0 z v : Fin T → ℝ) {M : ℝ}
    (hz : ∀ k, k ≤ t0 → |z k| ≤ M) :
    |attend (causalSoftmaxRow t0 (fun k => s0 k + z k)) v - attend (causalSoftmaxRow t0 s0) v
        - attend (causalSoftmaxBackRow t0 s0 z) v|
      ≤ 2 * Real.exp (2 * M) * M ^ 2 * ∑ k, causalSoftmaxRow t0 s0 k * |v k| := by
  set w := causalSoftmaxRow t0 s0 with hwdef
  have hw : ∀ k, 0 ≤ w k := causalSoftmaxRow_nonneg t0 s0
  have h1 : ∑ k, w k = 1 := causalSoftmaxRow_sum t0 s0
  have hzw : ∀ k, w k ≠ 0 → |z k| ≤ M := fun k hk =>
    hz k (by_contra fun hlt => hk (causalSoftmaxRow_masked t0 s0 k hlt))
  have hmean : ∑ j, z j * w j = ∑ j, w j * z j := sum_congr rfl fun j _ => mul_comm _ _
  have hR : attend (causalSoftmaxRow t0 (fun k => s0 k + z k)) v - attend w v - attend (causalSoftmaxBackRow t0 s0 z) v
      = ∑ k, w k * (tiltRatio w z (z k) 1 - 1 - (z k - ∑ j, w j * z j)) * v k := by
    simp only [attend_eq, causalSoftmaxRow_tilt, causalSoftmaxBackRow_apply, ← hwdef, ← sum_sub_distrib, hmean]
    exact sum_congr rfl fun k _ => by ring
  rw [hR, mul_sum]
  refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun k _ => ?_)
  by_cases hk : w k = 0
  · simp [hk]
  rw [abs_mul, abs_mul, abs_of_nonneg (hw k)]
  have hb := tiltRatio_remainder hw h1 hzw (hzw k hk)
  calc w k * |tiltRatio w z (z k) 1 - 1 - (z k - ∑ j, w j * z j)| * |v k|
      ≤ w k * (2 * M ^ 2 * Real.exp (2 * M)) * |v k| :=
        mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hb (hw k)) (abs_nonneg _)
    _ = 2 * Real.exp (2 * M) * M ^ 2 * (w k * |v k|) := by ring

end TensorEngine.AttentionScale
