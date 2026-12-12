import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic

/-! Left Riemann sums for the integrated speed of a marked path. -/

open Filter MeasureTheory Set Topology

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

/-- Left mesh sums of the continuous speed majorant exceed its integral by arbitrarily little. -/
lemma mesh_left_sum_le {T ε : ℝ} (hT : 0 < T) (hε : 0 < ε) {f : ℝ → ℝ}
    (hf : ContinuousOn f (Icc 0 T)) :
    ∀ᶠ m : ℕ in atTop,
      (∑ k ∈ Finset.range m, (T / (m : ℝ)) * f ((k : ℝ) * (T / (m : ℝ)))) ≤
        (∫ x in (0 : ℝ)..T, f x) + ε := by
  obtain ⟨δ, hδ, hmod⟩ := Metric.uniformContinuousOn_iff.1
    (isCompact_Icc.uniformContinuousOn_of_continuous hf) (ε / T) (div_pos hε hT)
  obtain ⟨N, hN⟩ := exists_nat_gt (T / δ)
  filter_upwards [eventually_gt_atTop N] with m hm
  have hm₀ : 0 < (m : ℝ) := by exact_mod_cast (Nat.zero_le N).trans_lt hm
  have hm' : T / δ < (m : ℝ) := hN.trans (by exact_mod_cast hm)
  let h := T / (m : ℝ)
  let t := fun k : ℕ => (k : ℝ) * h
  have hh : 0 < h := div_pos hT hm₀
  have hsmall : h < δ := by
    apply (div_lt_iff₀ hm₀).2
    simpa only [mul_comm] using (div_lt_iff₀ hδ).1 hm'
  have htm : t m = T := by
    dsimp [t, h]
    field_simp
  have ht0 : t 0 = 0 := by simp [t]
  have htmono : Monotone t := fun i j hij => mul_le_mul_of_nonneg_right (by exact_mod_cast hij) hh.le
  have htmem {k : ℕ} (hk : k ≤ m) : t k ∈ Icc 0 T :=
    ⟨by rw [← ht0]; exact htmono (Nat.zero_le k), by rw [← htm]; exact htmono hk⟩
  have hstep (k : ℕ) : t (k + 1) - t k = h := by
    simp only [t, Nat.cast_add, Nat.cast_one]
    ring
  have hindex {k : ℕ} (hk : k < m) : Icc (t k) (t (k + 1)) ⊆ Icc 0 T :=
    Icc_subset_Icc (htmem hk.le).1 (htmem hk).2
  have hint (k : ℕ) (hk : k < m) : IntervalIntegrable f volume (t k) (t (k + 1)) := by
    apply ContinuousOn.intervalIntegrable
    rw [uIcc_of_le (htmono (Nat.le_succ _))]
    exact hf.mono (hindex hk)
  have hbalance : (m : ℝ) * (h * (ε / T)) = ε := by
    rw [← mul_assoc]
    change t m * (ε / T) = ε
    rw [htm]
    field_simp
  calc
    _ ≤ ∑ k ∈ Finset.range m, ((∫ x in t k..t (k + 1), f x) + h * (ε / T)) := by
      refine Finset.sum_le_sum fun k hk => ?_
      have hk' := Finset.mem_range.1 hk
      have hle := htmono (Nat.le_succ k)
      have hadd : IntervalIntegrable (fun x => f x + ε / T) volume (t k) (t (k + 1)) :=
        (hint k hk').add intervalIntegrable_const
      have hi := intervalIntegral.integral_mono_on hle intervalIntegrable_const hadd
        (f := fun _ => f (t k)) fun x hx => by
          have hd : dist (t k) x < δ := by
            rw [Real.dist_eq, abs_of_nonpos (sub_nonpos.2 hx.1)]
            exact (by linarith [hx.2, hstep k] : -(t k - x) ≤ h).trans_lt hsmall
          have hy := hmod (t k) (htmem hk'.le) x (hindex hk' hx) hd
          rw [Real.dist_eq] at hy
          linarith [le_abs_self (f (t k) - f x)]
      simpa only [intervalIntegral.integral_add (hint k hk') intervalIntegrable_const,
        intervalIntegral.integral_const, smul_eq_mul, hstep] using hi
    _ = _ := by
      rw [Finset.sum_add_distrib, intervalIntegral.sum_integral_adjacent_intervals hint,
        ht0, htm, Finset.sum_const, Finset.card_range, nsmul_eq_mul, hbalance]

end TensorEngine.Programs.OuterNG.Transcript
