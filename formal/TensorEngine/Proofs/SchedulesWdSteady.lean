/- Proof of the claim `weight_decay_steady_state` (area Schedules, `tensor_engine/claims/schedules.py`): what coupled
   decay `W' = a W - η u` fixes with no orthogonality or correlation premise. It verifies that at a live norm-steady
   step (`u ≠ 0`) `assumptions.DECAY_EQUILIBRIUM`'s `K = Θ(1)` follows from `lr wd = Θ(1)` (`steady`, the reading
   `calculus.Optimizer.weight_decay` takes under radius "update"), and states the radius "init" reading on the step
   share and the radial share (`share`: `K = 1` exactly at a tangent step), both gauge-invariant (`gauge`). Both ends
   of the band and `share`'s window are attained (`weight_decay_steady_state_attained`). Imported by
   `Proofs/Schedules.lean`. -/
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.Complex.Basic
import TensorEngine.Generated.Schedules

namespace TensorEngine
namespace SchedWdSteady

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- (a) Pathwise band of the recursion under two-sided step bounds. -/
theorem path (a η lo U : ℝ) (W u : ℕ → E) (ha0 : 0 < a) (ha1 : a < 1) (hη : 0 ≤ η)
    (hW : ∀ t, W (t + 1) = a • W t - η • u t) (hlo : ∀ t, lo ≤ ‖u t‖) (hU : ∀ t, ‖u t‖ ≤ U) (t : ℕ) :
    η * lo / (1 + a) ≤ max ‖W t‖ ‖W (t + 1)‖ ∧ ‖W t‖ ≤ η * U / (1 - a) + a ^ t * ‖W 0‖ := by
  have hU0 : 0 ≤ U := (norm_nonneg (u 0)).trans (hU 0)
  have h1a : (0 : ℝ) < 1 - a := by linarith
  constructor
  · have h1 : η * lo ≤ ‖W (t + 1)‖ + a * ‖W t‖ := by
      have e : η • u t = a • W t - W (t + 1) := by
        rw [hW t]
        abel
      have h : ‖η • u t‖ ≤ ‖a • W t‖ + ‖W (t + 1)‖ := by
        rw [e]
        exact norm_sub_le _ _
      rw [norm_smul, norm_smul, Real.norm_of_nonneg hη, Real.norm_of_nonneg ha0.le] at h
      linarith [mul_le_mul_of_nonneg_left (hlo t) hη]
    rw [div_le_iff₀ (by linarith)]
    rcases le_total ‖W t‖ ‖W (t + 1)‖ with h | h
    · rw [max_eq_right h]
      linarith [mul_le_mul_of_nonneg_left h ha0.le]
    · rw [max_eq_left h]
      nlinarith [mul_le_mul_of_nonneg_left h ha0.le, norm_nonneg (W (t + 1)), norm_nonneg (W t)]
  · have hb : ∀ s, ‖W s‖ ≤ η * U * (1 - a ^ s) / (1 - a) + a ^ s * ‖W 0‖ := by
      intro s
      induction s with
      | zero => simp
      | succ k ih =>
        have hstep : ‖W (k + 1)‖ ≤ a * ‖W k‖ + η * U := by
          rw [hW k]
          calc ‖a • W k - η • u k‖ ≤ ‖a • W k‖ + ‖η • u k‖ := norm_sub_le _ _
            _ = a * ‖W k‖ + η * ‖u k‖ := by
              rw [norm_smul, norm_smul, Real.norm_of_nonneg hη, Real.norm_of_nonneg ha0.le]
            _ ≤ a * ‖W k‖ + η * U := by linarith [mul_le_mul_of_nonneg_left (hU k) hη]
        have e : a * (η * U * (1 - a ^ k) / (1 - a) + a ^ k * ‖W 0‖) + η * U
            = η * U * (1 - a ^ (k + 1)) / (1 - a) + a ^ (k + 1) * ‖W 0‖ := by
          field_simp
          ring
        linarith [mul_le_mul_of_nonneg_left ih ha0.le]
    have h : η * U * (1 - a ^ t) / (1 - a) ≤ η * U / (1 - a) := by
      rw [div_eq_mul_inv, div_eq_mul_inv]
      refine mul_le_mul_of_nonneg_right ?_ (inv_nonneg.mpr h1a.le)
      nlinarith [mul_nonneg hη hU0, pow_nonneg ha0.le t]
    linarith [hb t]

/-- A live norm-steady step's radius, and its coherence `K`, lie in the band of the decay rate alone
    (`decay_coherence_certificate` (b) in vector form); the claim's (b) is the last conjunct. -/
theorem steady (a η : ℝ) (W u : E) (ha0 : 0 < a) (ha1 : a < 1) (hη : 0 < η) (hu : u ≠ 0)
    (hs : ‖a • W - η • u‖ = ‖W‖) :
    η * ‖u‖ / (1 + a) ≤ ‖W‖ ∧ ‖W‖ ≤ η * ‖u‖ / (1 - a) ∧
    (1 - a) / (1 + a) ≤ (1 - a ^ 2) * ‖W‖ ^ 2 / (η * ‖u‖) ^ 2 ∧
    (1 - a ^ 2) * ‖W‖ ^ 2 / (η * ‖u‖) ^ 2 ≤ (1 + a) / (1 - a) ∧
    ∀ δ : ℝ, 0 < δ → δ ≤ 1 - a →
      δ / 2 ≤ (1 - a ^ 2) * ‖W‖ ^ 2 / (η * ‖u‖) ^ 2 ∧ (1 - a ^ 2) * ‖W‖ ^ 2 / (η * ‖u‖) ^ 2 ≤ 2 / δ := by
  have h1a : (0 : ℝ) < 1 - a := by linarith
  have hy : 0 < η * ‖u‖ := mul_pos hη (norm_pos_iff.mpr hu)
  have hlo : η * ‖u‖ ≤ (1 + a) * ‖W‖ := by
    have e : η • u = a • W - (a • W - η • u) := by abel
    have h : ‖η • u‖ ≤ ‖a • W‖ + ‖a • W - η • u‖ := by
      conv_lhs => rw [e]
      exact norm_sub_le _ _
    rw [norm_smul, norm_smul, Real.norm_of_nonneg hη.le, Real.norm_of_nonneg ha0.le, hs] at h
    linarith
  have hhi : (1 - a) * ‖W‖ ≤ η * ‖u‖ := by
    have h : ‖a • W - η • u‖ ≤ ‖a • W‖ + ‖η • u‖ := norm_sub_le _ _
    rw [norm_smul, norm_smul, Real.norm_of_nonneg hη.le, Real.norm_of_nonneg ha0.le, hs] at h
    linarith
  have hx : 0 ≤ ‖W‖ := norm_nonneg W
  have hlo2 : (η * ‖u‖) ^ 2 ≤ ((1 + a) * ‖W‖) ^ 2 := pow_le_pow_left₀ hy.le hlo 2
  have hhi2 : ((1 - a) * ‖W‖) ^ 2 ≤ (η * ‖u‖) ^ 2 := pow_le_pow_left₀ (mul_nonneg h1a.le hx) hhi 2
  have hKlo : (1 - a) / (1 + a) ≤ (1 - a ^ 2) * ‖W‖ ^ 2 / (η * ‖u‖) ^ 2 := by
    rw [div_le_div_iff₀ (by linarith) (by positivity)]
    nlinarith [mul_le_mul_of_nonneg_left hlo2 h1a.le]
  have hKhi : (1 - a ^ 2) * ‖W‖ ^ 2 / (η * ‖u‖) ^ 2 ≤ (1 + a) / (1 - a) := by
    rw [div_le_div_iff₀ (by positivity) h1a]
    nlinarith [mul_le_mul_of_nonneg_left hhi2 (by linarith : (0 : ℝ) ≤ 1 + a)]
  refine ⟨(div_le_iff₀ (by linarith)).mpr (by linarith), (le_div_iff₀ h1a).mpr (by linarith), hKlo, hKhi,
    fun δ hδ hδa => ⟨le_trans ?_ hKlo, le_trans hKhi ?_⟩⟩
  · rw [div_le_div_iff₀ (by norm_num) (by linarith)]
    nlinarith
  · rw [div_le_div_iff₀ h1a hδ]
    nlinarith

/-- (c) The steady point is where decay balances the update. -/
theorem balance (η wd : ℝ) (W u : E) (hη : η ≠ 0) :
    (W = (1 - η * wd) • W - η • u ↔ wd • W = -u) ∧ (wd • W = -u → |wd| * ‖W‖ = ‖u‖) := by
  have key : (1 - η * wd) • W - η • u = W - η • (wd • W + u) := by
    rw [sub_smul, one_smul, smul_add, smul_smul]
    abel
  refine ⟨⟨fun h => ?_, fun h => ?_⟩, fun h => ?_⟩
  · rw [key] at h
    exact eq_neg_of_add_eq_zero_left ((smul_eq_zero.mp (sub_eq_self.mp h.symm)).resolve_left hη)
  · rw [key, h, neg_add_cancel, smul_zero, sub_zero]
  · rw [← norm_neg u, ← h, norm_smul, Real.norm_eq_abs]

/-- The real arithmetic of (d): step share `s`, radial share `c`, balance `1 - a² = s² - 2 a c s`. -/
lemma share_real (a s c : ℝ) (ha0 : 0 < a) (ha1 : a < 1) (hs0 : 0 < s) (H : 1 - a ^ 2 = s ^ 2 - 2 * a * c * s) :
    c < s / (2 * a) ∧ a * -c * s ≤ 1 - a ∧
      ∀ C : ℝ, 0 ≤ C → -(C * s) ≤ c → c ≤ s / 4 → s ^ 2 / 4 ≤ 1 - a ∧ 1 - a ≤ (1 + 2 * C) * s ^ 2 := by
  have h1a : (0 : ℝ) < 1 - a := by linarith
  refine ⟨?_, ?_, fun C hC hlo hhi => ⟨?_, ?_⟩⟩
  · rw [lt_div_iff₀ (by linarith)]
    by_contra hcon
    nlinarith [mul_le_mul_of_nonneg_right (not_lt.mp hcon) hs0.le, mul_pos h1a ha0]
  · nlinarith [sq_nonneg s, mul_pos h1a h1a]
  · have h1 : c * s ≤ s / 4 * s := mul_le_mul_of_nonneg_right hhi hs0.le
    have h2 : s ^ 2 / 2 ≤ 1 - a ^ 2 := by
      nlinarith [mul_le_mul_of_nonneg_left h1 ha0.le, mul_nonneg h1a.le (sq_nonneg s)]
    nlinarith [sq_nonneg (1 - a)]
  · have h3 : -(C * s) * s ≤ c * s := mul_le_mul_of_nonneg_right hlo hs0.le
    have hCs : 0 ≤ C * s ^ 2 := mul_nonneg hC (sq_nonneg s)
    have h4 : -(a * (c * s)) ≤ C * s ^ 2 := by
      nlinarith [mul_le_mul_of_nonneg_left h3 ha0.le, mul_nonneg hCs h1a.le]
    nlinarith [mul_pos ha0 h1a]

/-- (d) A live norm-steady step on its step share and radial share. -/
theorem share (a η : ℝ) (W u : E) (ha0 : 0 < a) (ha1 : a < 1) (hη : 0 < η) (hW : W ≠ 0) (hu : u ≠ 0)
    (hs : ‖a • W - η • u‖ = ‖W‖) :
    1 - a ^ 2 = (η * ‖u‖ / ‖W‖) ^ 2 - 2 * a * (inner ℝ W u / (‖W‖ * ‖u‖)) * (η * ‖u‖ / ‖W‖) ∧
    (inner ℝ W u / (‖W‖ * ‖u‖)) < (η * ‖u‖ / ‖W‖) / (2 * a) ∧
    a * -(inner ℝ W u / (‖W‖ * ‖u‖)) * (η * ‖u‖ / ‖W‖) ≤ 1 - a ∧
    (inner ℝ W u = 0 → (1 - a ^ 2) * ‖W‖ ^ 2 = (η * ‖u‖) ^ 2) ∧
    ∀ C : ℝ, 0 ≤ C → -(C * (η * ‖u‖ / ‖W‖)) ≤ (inner ℝ W u / (‖W‖ * ‖u‖)) →
      (inner ℝ W u / (‖W‖ * ‖u‖)) ≤ (η * ‖u‖ / ‖W‖) / 4 →
      (η * ‖u‖ / ‖W‖) ^ 2 / 4 ≤ 1 - a ∧ 1 - a ≤ (1 + 2 * C) * (η * ‖u‖ / ‖W‖) ^ 2 := by
  have hx : 0 < ‖W‖ := norm_pos_iff.mpr hW
  have hy : 0 < ‖u‖ := norm_pos_iff.mpr hu
  have hsq : ‖a • W - η • u‖ ^ 2 = a ^ 2 * ‖W‖ ^ 2 - 2 * a * η * inner ℝ W u + η ^ 2 * ‖u‖ ^ 2 := by
    rw [norm_sub_sq_real, real_inner_smul_left, real_inner_smul_right, norm_smul, norm_smul,
      Real.norm_eq_abs, Real.norm_eq_abs, mul_pow, mul_pow, sq_abs, sq_abs]
    ring
  rw [hs] at hsq
  have e : (η * ‖u‖ / ‖W‖) ^ 2 - 2 * a * (inner ℝ W u / (‖W‖ * ‖u‖)) * (η * ‖u‖ / ‖W‖)
      = (η ^ 2 * ‖u‖ ^ 2 - 2 * a * η * inner ℝ W u) / ‖W‖ ^ 2 := by
    field_simp
  have H : 1 - a ^ 2 = (η * ‖u‖ / ‖W‖) ^ 2 - 2 * a * (inner ℝ W u / (‖W‖ * ‖u‖)) * (η * ‖u‖ / ‖W‖) := by
    rw [e, eq_div_iff (by positivity)]
    linarith
  obtain ⟨h1, h2, h3⟩ := share_real a _ _ ha0 ha1 (by positivity) H
  exact ⟨H, h1, h2, fun hin => by linear_combination hsq - 2 * a * η * hin, h3⟩

/-- (e) The recursion, the step share and the radial share are unchanged between stored and effective weights. -/
theorem gauge (κ a η : ℝ) (W u : E) (hκ : κ ≠ 0) :
    κ • (a • W - η • u) = a • (κ • W) - η • (κ • u) ∧
    η * ‖κ • u‖ / ‖κ • W‖ = η * ‖u‖ / ‖W‖ ∧
    inner ℝ (κ • W) (κ • u) / (‖κ • W‖ * ‖κ • u‖) = inner ℝ W u / (‖W‖ * ‖u‖) := by
  have hk : 0 < |κ| := abs_pos.mpr hκ
  refine ⟨?_, ?_, ?_⟩
  · rw [smul_sub, smul_comm κ a W, smul_comm κ η u]
  · rw [norm_smul, norm_smul, Real.norm_eq_abs, ← mul_assoc, mul_comm η |κ|, mul_assoc,
      mul_div_mul_left _ _ hk.ne']
  · rw [real_inner_smul_left, real_inner_smul_right, norm_smul, norm_smul, Real.norm_eq_abs]
    have h : κ * (κ * inner ℝ W u) = |κ| * |κ| * inner ℝ W u := by
      rw [abs_mul_abs_self]
      ring
    rw [h, show |κ| * ‖W‖ * (|κ| * ‖u‖) = |κ| * |κ| * (‖W‖ * ‖u‖) by ring,
      mul_div_mul_left _ _ (mul_pos hk hk).ne']

theorem identity : weight_decay_steady_state_identity :=
  ⟨fun a η lo U W u ha0 ha1 hη hW hlo hU t => path a η lo U W u ha0 ha1 hη hW hlo hU t,
    fun a η W u ha0 ha1 hη hu hs δ hδ hδa => (steady a η W u ha0 ha1 hη hu hs).2.2.2.2 δ hδ hδa,
    fun η wd W u hη => balance η wd W u hη,
    fun a η W u ha0 ha1 hη hW hu hs => share a η W u ha0 ha1 hη hW hu hs,
    fun κ a η W u hκ => gauge κ a η W u hκ⟩

end SchedWdSteady

/-- Both ends of `SchedWdSteady.steady`'s band are norm-steady steps: the fixed point `W = a W - η u` (top) and the
sign flip `-W = a W - η u` (bottom), at `a = 1/2`; an orthogonal one in `ℂ` (`W = 5`, `u = 4 i`, `a = 3/5`) lies in
`SchedWdSteady.share`'s window (`c = 0`). -/
theorem weight_decay_steady_state_attained :
    (∃ a η W u : ℝ, 0 < a ∧ a < 1 ∧ 0 < η ∧ W ≠ 0 ∧ u ≠ 0 ∧ ‖a • W - η • u‖ = ‖W‖ ∧
      ‖W‖ = η * ‖u‖ / (1 - a)) ∧
    (∃ a η W u : ℝ, 0 < a ∧ a < 1 ∧ 0 < η ∧ W ≠ 0 ∧ u ≠ 0 ∧ ‖a • W - η • u‖ = ‖W‖ ∧
      ‖W‖ = η * ‖u‖ / (1 + a)) ∧
    (∃ (a η : ℝ) (W u : ℂ), 0 < a ∧ a < 1 ∧ 0 < η ∧ W ≠ 0 ∧ u ≠ 0 ∧ ‖a • W - η • u‖ = ‖W‖ ∧
      |inner ℝ W u / (‖W‖ * ‖u‖)| ≤ η * ‖u‖ / ‖W‖ / 4) := by
  refine ⟨⟨1 / 2, 1, 2, -1, ?_⟩, ⟨1 / 2, 1, 2, 3, ?_⟩, ⟨3 / 5, 1, 5, 4 * Complex.I, ?_⟩⟩
  · norm_num [Real.norm_eq_abs, abs_of_pos, abs_of_neg]
  · norm_num [Real.norm_eq_abs, abs_of_pos, abs_of_neg]
  · have hn : ‖((3 / 5 : ℝ) • (5 : ℂ) - (1 : ℝ) • (4 * Complex.I))‖ = ‖(5 : ℂ)‖ := by
      have h : ‖((3 / 5 : ℝ) • (5 : ℂ) - (1 : ℝ) • (4 * Complex.I))‖ ^ 2 = ‖(5 : ℂ)‖ ^ 2 := by
        rw [Complex.sq_norm, Complex.sq_norm, Complex.normSq_apply, Complex.normSq_apply]
        norm_num
      exact (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).mp h
    have hi : inner ℝ (5 : ℂ) (4 * Complex.I) = 0 := by
      rw [Complex.inner]
      norm_num
    refine ⟨by norm_num, by norm_num, by norm_num, by norm_num, by simp, hn, ?_⟩
    rw [hi, zero_div, abs_zero]
    positivity

end TensorEngine
