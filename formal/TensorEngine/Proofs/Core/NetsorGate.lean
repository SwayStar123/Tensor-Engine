/- A Gaussian row that is affine in one coordinate times a nonvanishing VJP gate has a positive second moment: the
   positivity step of a backward G-var's pivot (`Proofs/Core/NetsorBackward.lean`). -/
import TensorEngine.Proofs.Core.NetsorRowGrowth
import TensorEngine.Proofs.Programs.NonSmooth.NoAtom

open MeasureTheory

noncomputable section

namespace TensorEngine.Core.Netsor

open TensorEngine.Programs TensorEngine.Programs.GenX.NonSmooth

theorem Kernel.vjp_mul (k : Kernel) (dy x : ℝ) : k.vjp dy x = dy * k.vjp 1 x := by
  cases k
  · simp only [Kernel.vjp, Ops.reluVjp_real]
    split_ifs <;> simp
  · simp only [Kernel.vjp, Ops.tanhVjp_real]
    ring
  · simp only [Kernel.vjp, Ops.siluVjp_real]
    ring

/-- Each VJP's derivative factor is nonzero on an open set holding 1. -/
theorem Kernel.gate_open (k : Kernel) : ∃ U : Set ℝ, IsOpen U ∧ (1 : ℝ) ∈ U ∧ ∀ x ∈ U, k.vjp 1 x ≠ 0 := by
  cases k
  · refine ⟨Set.Ioi 0, isOpen_Ioi, by simp, fun x hx => ?_⟩
    simp only [Kernel.vjp, Ops.reluVjp_real]
    rw [ite_eq_left_iff.2 (fun h => absurd (show 0 < x from hx) h)]
    exact one_ne_zero
  · refine ⟨Set.univ, isOpen_univ, trivial, fun x _ => ?_⟩
    simp only [Kernel.vjp, Ops.tanhVjp_real]
    have := Real.tanh_sq_lt_one x
    nlinarith
  · have hc : Continuous fun x : ℝ => (Kernel.silu).vjp 1 x := by
      simp only [Kernel.vjp, Ops.siluVjp_real]
      exact (((continuous_const.mul _root_.continuous_sigmoid).mul
        (continuous_const.add (continuous_id.mul (continuous_const.sub _root_.continuous_sigmoid)))))
    refine ⟨{x | (Kernel.silu).vjp 1 x ≠ 0}, isOpen_ne_fun hc continuous_const, ?_, fun x hx => hx⟩
    simp only [Kernel.vjp, Ops.siluVjp_real, Set.mem_ofPred_eq]
    have h0 := Real.sigmoid_pos 1
    have h1 := Real.sigmoid_lt_one 1
    have : 0 < 1 * Real.sigmoid 1 * (1 + 1 * (1 - Real.sigmoid 1)) := by nlinarith
    exact this.ne'

/-- A nonzero linear form of the row lies in an open set holding 1 with positive probability. -/
theorem stdPi_lin_mem_pos {a : ℕ} {w : Fin a → ℝ} (hw : ∃ j, w j ≠ 0) {U : Set ℝ} (hU : IsOpen U) (h1 : (1 : ℝ) ∈ U) :
    0 < stdPi a {ξ | ∑ j, w j * ξ j ∈ U} := by
  obtain ⟨k0, hk0⟩ := hw
  have hX : Continuous fun ξ : Fin a → ℝ => ∑ k, w k * ξ k :=
    continuous_finsetSum _ fun k _ => continuous_const.mul (continuous_apply k)
  have := isOpenPosMeasure_stdPi a
  refine (hU.preimage hX).measure_pos _ ⟨Pi.single k0 (w k0)⁻¹, ?_⟩
  have : ∑ k, w k * (Pi.single k0 (w k0)⁻¹ : Fin a → ℝ) k = 1 := by
    simp [Pi.single_apply, hk0]
  simpa [Set.mem_preimage, this] using h1

/-- **A row that is affine in a coordinate, times a gate that is not a.e. zero, has a positive second moment.** -/
theorem integral_sq_lead_mul_pos {a : ℕ} (t : Fin a) {dy g : (Fin a → ℝ) → ℝ} (hdy : PB dy) (hg : PB g)
    (hlead : ∀ ξ, ∃ α β : ℝ, α ≠ 0 ∧ ∀ x, dy (Function.update ξ t x) = α * x + β)
    (hgpos : 0 < stdPi a {ξ | g ξ ≠ 0}) {c : ℝ} (hc : c ≠ 0) :
    0 < ∫ ξ, (c * (dy ξ * g ξ)) * (c * (dy ξ * g ξ)) ∂(stdPi a) := by
  have hf : PB fun ξ => c * (dy ξ * g ξ) := (PB.const c).mul (hdy.mul hg)
  rw [integral_pos_iff_support_of_nonneg (fun ξ => mul_self_nonneg _) (hf.integrable_mul hf)]
  have hnull := stdPi_zero_null_of_affine t hdy.1 hlead
  refine lt_of_lt_of_le ?_ (measure_mono (t := Function.support fun ξ => (c * (dy ξ * g ξ)) * (c * (dy ξ * g ξ)))
    (s := {ξ | g ξ ≠ 0} \ {ξ | dy ξ = 0}) fun ξ hξ => ?_)
  · rwa [measure_sdiff_null hnull]
  · obtain ⟨h1, h2⟩ := hξ
    simp only [Function.mem_support, ne_eq, mul_self_eq_zero, mul_eq_zero, not_or]
    exact ⟨hc, h2, h1⟩

/-- A VJP of a row that is affine in a coordinate, at a nonzero linear form of the row. -/
theorem integral_sq_lead_vjp_pos {a : ℕ} (t : Fin a) {dy : (Fin a → ℝ) → ℝ} (hdy : PB dy)
    (hlead : ∀ ξ, ∃ α β : ℝ, α ≠ 0 ∧ ∀ x, dy (Function.update ξ t x) = α * x + β) (k : Kernel) {w : Fin a → ℝ}
    (hw : ∃ j, w j ≠ 0) {c : ℝ} (hc : c ≠ 0) :
    0 < ∫ ξ, (c * k.vjp (dy ξ) (∑ j, w j * ξ j)) * (c * k.vjp (dy ξ) (∑ j, w j * ξ j)) ∂(stdPi a) := by
  have hX : Continuous fun ξ : Fin a → ℝ => ∑ j, w j * ξ j :=
    continuous_finsetSum _ fun j _ => continuous_const.mul (continuous_apply j)
  have hgm : Measurable fun ξ : Fin a → ℝ => k.vjp 1 (∑ j, w j * ξ j) :=
    (Kernel.vjp_measurable k).comp (measurable_const.prodMk hX.measurable)
  have hgb : PB fun ξ : Fin a → ℝ => k.vjp 1 (∑ j, w j * ξ j) := by
    refine ⟨hgm, 1 + ∑ j, |w j|, 1, by positivity, fun ξ => ?_⟩
    have h1 := Kernel.vjp_abs k 1 (∑ j, w j * ξ j)
    have hξ := norm_nonneg ξ
    have hW : 0 ≤ ∑ j, |w j| := Finset.sum_nonneg fun j _ => abs_nonneg _
    have hXb : |∑ j, w j * ξ j| ≤ (∑ j, |w j|) * ‖ξ‖ := by
      calc |∑ j, w j * ξ j| ≤ ∑ j, |w j * ξ j| := Finset.abs_sum_le_sum_abs _ _
        _ ≤ ∑ j, |w j| * ‖ξ‖ := Finset.sum_le_sum fun j _ => by
            rw [abs_mul]
            exact mul_le_mul_of_nonneg_left (by simpa using norm_le_pi_norm ξ j) (abs_nonneg _)
        _ = (∑ j, |w j|) * ‖ξ‖ := (Finset.sum_mul _ _ _).symm
    rw [abs_one, one_mul] at h1
    rw [pow_one]
    nlinarith [mul_nonneg hW hξ]
  have hpos : 0 < stdPi a {ξ | k.vjp 1 (∑ j, w j * ξ j) ≠ 0} := by
    obtain ⟨U, hU, h1, hne⟩ := Kernel.gate_open k
    exact lt_of_lt_of_le (stdPi_lin_mem_pos hw hU h1) (measure_mono fun ξ hξ => hne _ hξ)
  have := integral_sq_lead_mul_pos t hdy hgb hlead hpos hc
  simp_rw [Kernel.vjp_mul k (dy _)]
  exact this

theorem Lead.sq_pos {a : ℕ} {t : Fin a} {f : (Fin a → ℝ) → ℝ} (h : Lead t f) {c : ℝ} (hc : c ≠ 0) :
    0 < ∫ ξ, (c * f ξ) * (c * f ξ) ∂(stdPi a) := by
  have := integral_sq_lead_mul_pos t h.1 (PB.const 1) h.2 (g := fun _ => 1) (by simp) hc
  simpa using this

theorem Lead.vjp_pos {a : ℕ} {t : Fin a} {f : (Fin a → ℝ) → ℝ} (h : Lead t f) (k : Kernel) {w : Fin a → ℝ}
    (hw : ∃ j, w j ≠ 0) {c : ℝ} (hc : c ≠ 0) :
    0 < ∫ ξ, (c * k.vjp (f ξ) (∑ j, w j * ξ j)) * (c * k.vjp (f ξ) (∑ j, w j * ξ j)) ∂(stdPi a) :=
  integral_sq_lead_vjp_pos t h.1 h.2 k hw hc

end TensorEngine.Core.Netsor
