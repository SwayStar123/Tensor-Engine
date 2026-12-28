/- A polynomial gate span can be tested on a fixed cube without paying for the Gaussian
   probability of landing there. -/
import TensorEngine.Proofs.DyckTracking.ReuseDensity
import TensorEngine.Proofs.DyckTracking.ReuseInnovate
import TensorEngine.Proofs.DyckTracking.ReusePolyEnergy

open MeasureTheory Finset Real
open scoped Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k : ℕ} {U : Usage C M 0}
  {n : PosProfile C}

omit [Fintype C] [Nonempty C] in
/-- Invert the triangular transitions on the gate cube. -/
private lemma innovation_preimage {r Y : ℝ} (hr : 0 ≤ r) (hY : 0 ≤ Y) (hp : ∀ j < k, 0 < pivot U n j)
    (hy : ∀ j < k, ∀ u, ‖u‖ ≤ r → |rowMean U n j u| ≤ Y) :
    ∀ j ≤ k, ∀ u : Row j, ‖u‖ ≤ r →
      ∃ z, innovate U n j z = u ∧ ‖z‖ ≤ (r + Y) * size U k n := by
  have hs := zero_le_one.trans (one_le_size (U := U) (k := k) (n := n))
  intro j hj
  induction j with
  | zero =>
    exact fun u _ => ⟨0, Subsingleton.elim _ _, by
      rw [norm_zero]
      positivity⟩
  | succ j ih =>
    intro u hu
    have hj' : j < k := hj
    have hu' := (Programs.norm_init_le u).trans hu
    obtain ⟨z, he, hz⟩ := ih hj'.le (Fin.init u) hu'
    let s := √(pivot U n j)
    let y := (u (Fin.last j) - rowMean U n j (Fin.init u)) / s
    have hs0 : 0 < s := sqrt_pos.mpr (hp j hj')
    have hsi : s⁻¹ ≤ size U k n :=
      (inv_anti₀ (sqrt_pos.mpr pivotFloor_pos)
        (sqrt_le_sqrt (pivotFloor_le_pivot hj' (hp j hj')))).trans inv_sqrt_pivotFloor_le_size
    have hy' : |y| ≤ (r + Y) * size U k n := by
      unfold y
      rw [div_eq_mul_inv, abs_mul, abs_of_pos (inv_pos.mpr hs0)]
      exact mul_le_mul ((abs_sub _ _).trans
        (add_le_add ((norm_le_pi_norm u _).trans hu) (hy j hj' _ hu'))) hsi (by positivity) (by positivity)
    refine ⟨append z y, ?_, ?_⟩
    · simp only [innovate, append, Fin.init_snoc, Fin.snoc_last, he, extend]
      have hlast : rowMean U n j (Fin.init u) + s * y = u (Fin.last j) := by
        unfold y
        rw [mul_div_cancel₀ _ hs0.ne']
        ring
      rw [hlast, Fin.snoc_init_self]
    · refine (pi_norm_le_iff_of_nonneg (by positivity)).mpr fun i => ?_
      induction i using Fin.lastCases with
      | last => simpa [append] using hy'
      | cast i => simpa [append] using (norm_le_pi_norm z i).trans hz

/-- At every profile the inverse Gram floor of a polynomial gate block costs at most a
polynomial in the size of the preceding prefix. -/
theorem polynomial_gate_floor (h : FreeReusable U K) (hp : ∀ n : PosProfile C, ∀ j < K, 0 < pivot U n j)
    (hg : RowPolynomial U K) (hk : k < K) :
    ∃ (B : ℝ) (a : ℕ), 0 < B ∧ ∀ n : PosProfile C, GateFloor U k (lawAt U n k) (B * size U k n ^ a)⁻¹ := by
  let n₀ : PosProfile C := ⟨fun _ => 1, fun _ => Nat.one_pos⟩
  obtain ⟨r, b, hr, hb, hbox⟩ := gateFloor_box h (gateIndep_of_pivot h (hp n₀)) hk
  obtain ⟨S, c, hS, hs⟩ := kernel_envelope h hp hk.le hr
  obtain ⟨D, hD⟩ := block_polynomial hg hk
  obtain ⟨A, hA, hev⟩ := polynomial_eval_energy k D
  let d := D * 2
  let μ : Measure (Row k) := volume.restrict (Metric.closedBall 0 r)
  have : IsFiniteMeasure μ := isFiniteMeasure_restrict.mpr measure_closedBall_lt_top.ne
  let ρ := size U k
  let Y (n) := S * ρ n ^ c * ρ n
  let Z (n) := (r + Y n) * ρ n
  have h1 : ∀ n, 1 ≤ ρ n := fun _ => one_le_size
  have hi := Ctl.size ρ fun n => zero_le_one.trans (h1 n)
  have hy : Ctl ρ Y := ((Ctl.const ρ S).mul h1 (hi.pow h1 c)).mul h1 hi
  have hz : Ctl ρ Z := ((Ctl.const ρ r).add h1 hy).mul h1 hi
  obtain ⟨B, a, hB, hcost⟩ := (Ctl.const ρ (μ.real Set.univ * A / b)).mul h1
    (((Ctl.const ρ 1).add h1 hz).pow h1 d)
  refine ⟨1+B, a, by positivity, fun n w v => ?_⟩
  have hρ := zero_lt_one.trans_le (h1 n)
  have hYn : 0 ≤ Y n := by
    unfold Y
    positivity
  have hy' (j : ℕ) (hj : j < k) (u : Row j) (hu : ‖u‖ ≤ r) : |rowMean U n j u| ≤ Y n := by
    have hle : priorSize U k n ≤ ρ n :=
      div_le_div_of_nonneg_right (refocusMass_mono (Nat.sub_le k 1)) pivotFloor_pos.le
    have h0 := zero_le_one.trans (one_le_priorSize (U := U) (k := k) n)
    exact ((hs n j hj).2 u hu).trans (mul_le_mul
      (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ h0 hle c) hS) refocusMass_le_size
      (zero_le_one.trans one_le_refocusMass) (by positivity))
  let F (u : Row k) := ∑ t ∈ classBlock U k w, v t * xg U k t u
  let E := ∫ u, F u ^ 2 ∂lawAt U n k
  have hE : 0 ≤ E := integral_nonneg fun _ => sq_nonneg _
  have hp' : ∀ j < k, 0 < pivot U n j := fun j hj => hp n j (hj.trans hk)
  obtain ⟨p, hdeg, he⟩ := hD n v w
  have hid : E = ∫ z, (MvPolynomial.eval z p) ^ 2 ∂stdPi k := by
    have hint (i j) : Integrable (fun u => xg U k i u * xg U k j u) (lawAt U n k) := by
      simpa only [inpAt_eq_xg] using integrable_inp_mul h hk i j
    have hf : Integrable (fun u => F u ^ 2) (lawAt U n k) :=
      integrable_sq_sum (F := xg U k) (s := classBlock U k w) (fun i _ j _ => hint i j) v
    unfold E
    rw [lawAt_innovate h hk.le hp'] at hf ⊢
    rw [integral_map (measurable_innovate h _ hk.le).aemeasurable hf.aestronglyMeasurable]
    simp only [F, he]
  have hpt (u : Row k) (hu : ‖u‖ ≤ r) : F u ^ 2 ≤ A * (1 + Z n) ^ d * E := by
    obtain ⟨z, rfl, hz'⟩ := innovation_preimage (zero_le_one.trans hr) hYn hp' hy' k le_rfl u hu
    unfold F
    rw [he]
    have hle := hev p hdeg z
    rw [← hid] at hle
    exact hle.trans (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left
      (pow_le_pow_left₀ (by positivity) (add_le_add le_rfl hz') d) hA.le) hE)
  have hh : b * ∑ t ∈ classBlock U k w, v t ^ 2 ≤ μ.real Set.univ * (A * (1 + Z n) ^ d * E) := by
    refine (hbox w v).trans ?_
    have hle : (∫ u, F u ^ 2 ∂μ) ≤ ∫ _ : Row k, A * (1 + Z n) ^ d * E ∂μ := by
      apply integral_mono_of_nonneg (ae_of_all _ fun _ => sq_nonneg _) (integrable_const _)
      filter_upwards [ae_restrict_mem measurableSet_closedBall] with u hu
      exact hpt u (mem_closedBall_zero_iff.mp hu)
    rwa [integral_const, smul_eq_mul] at hle
  have hcost' : μ.real Set.univ * A / b * (1 + Z n) ^ d ≤ (1+B) * ρ n ^ a :=
    ((le_abs_self _).trans (hcost n)).trans (mul_le_mul_of_nonneg_right
      (le_add_of_nonneg_left zero_le_one) (by positivity))
  rw [inv_mul_le_iff₀ (show 0 < (1+B) * ρ n ^ a by positivity)]
  refine le_trans ?_ (mul_le_mul_of_nonneg_right hcost' hE)
  rw [← mul_le_mul_iff_right₀ hb]
  refine hh.trans_eq ?_
  field_simp
  rfl

end TensorEngine.DyckTracking
