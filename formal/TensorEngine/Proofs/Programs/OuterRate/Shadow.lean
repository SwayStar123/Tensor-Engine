import TensorEngine.Proofs.Programs.OuterRate.Sampling
import TensorEngine.Proofs.Programs.Degenerate.Rank
import TensorEngine.Proofs.Programs.Rate.Master

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.OuterRate

private lemma gaussian_mean_rootRate_of_growth {k : ℕ} {f : (Fin k → ℝ) → ℝ}
    (hf : Continuous f) {C : ℝ} {q : ℕ} (hg : ∀ u, |f u| ≤ C * (1 + ‖u‖) ^ q) :
    RootRate (fun n => Limits.weightLaw n k) fun n E =>
      (∑ i, f (E i)) / n - ∫ u, f u ∂(stdPi k) := by
  apply rootRate_of_even_moments
  intro p hp
  -- Raising the growth bound to the requested even power preserves Gaussian integrability.
  have hp' : 2 * p ≠ 0 := by omega
  have hmem : MemLp f (2 * p : ℕ) (stdPi k) := by
    apply (integrable_norm_rpow_iff hf.aestronglyMeasurable (Nat.cast_ne_zero.mpr hp') (by simp)).1
    simp only [ENNReal.toReal_natCast, Real.rpow_natCast, Real.norm_eq_abs]
    refine integrable_stdPi_of_growth (hf.abs.pow (2 * p)).aestronglyMeasurable
      (C := C ^ (2 * p)) (r := q * (2 * p)) fun u => ?_
    rw [abs_of_nonneg (pow_nonneg (abs_nonneg (f u)) _), pow_mul (1 + ‖u‖) q (2 * p),
      ← mul_pow C ((1 + ‖u‖) ^ q) (2 * p)]
    exact pow_le_pow_left₀ (abs_nonneg (f u)) (hg u) _
  -- The iid estimate supplies integrability and the same numerator at every positive width.
  exact ⟨(2 * p : ℝ) ^ (2 * p) * (∫ u, |f u - ∫ v, f v ∂(stdPi k)| ^ (2 * p) ∂(stdPi k)),
    fun n hn => iid_mean_even_moment (stdPi k) hp hn hmem⟩

/-- P74 (1), a locally PL Gaussian row average can read its own root-rate parameter. -/
theorem locPL_mean_rootRate {T : Type*} [SeminormedAddCommGroup T] {k : ℕ}
    {F : T → (Fin k → ℝ) → ℝ} {t : T} (hF : LocPL F t)
    {θ : ∀ n, Rows n k → T}
    (hθ : RootRate (fun n => Limits.weightLaw n k) fun n E => ‖θ n E - t‖) :
    RootRate (fun n => Limits.weightLaw n k) fun n E =>
      (∑ i, F (θ n E) (E i)) / n - ∫ ξ, F t ξ ∂(stdPi k) := by
  classical
  let avg (f : (Fin k → ℝ) → ℝ) (n : ℕ) (E : Rows n k) := (∑ i, f (E i)) / n
  let c := ∫ u, F t u ∂(stdPi k)
  obtain ⟨_, _, hfixed⟩ := hF.pl_at
  have hfrozen : RootRate (fun n => Limits.weightLaw n k) (fun n E => avg (F t) n E - c) :=
    gaussian_mean_rootRate_of_growth hfixed.continuous hfixed.growth
  -- At the same row, the local PL multiplier has a polynomial bound of its own.
  obtain ⟨L, p, hL, hloc⟩ := hF.abs
  let W (u : Fin k → ℝ) := L * (1 + ‖u‖ + ‖u‖) ^ p
  let mW := ∫ u, W u ∂(stdPi k)
  let B (n : ℕ) (E : Rows n k) := avg W n E - mW
  have hW : RootRate (fun n => Limits.weightLaw n k) B := by
    apply gaussian_mean_rootRate_of_growth (f := W) (C := L * 2 ^ p) (q := p)
      (by
        dsimp only [W]
        fun_prop)
    intro u
    dsimp only [W]
    rw [abs_of_nonneg (by positivity)]
    calc L * (1 + ‖u‖ + ‖u‖) ^ p ≤ L * (2 * (1 + ‖u‖)) ^ p :=
          mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (by linarith) p) hL
      _ = (L * 2 ^ p) * (1 + ‖u‖) ^ p := by rw [mul_pow, mul_assoc]
  -- Shifting the allowance by one half gives order zero for the centered multiplier.
  have hB : CompleteOrder (fun n => Limits.weightLaw n k) 0 B := by
    intro ε hε δ hδ
    simpa only [show -(1 / 2 : ℝ) + (1 / 2 + ε) = 0 + ε by ring] using
      hW (1 / 2 + ε) (by positivity) δ hδ
  -- At allowance one half the parameter tail has fixed radius. Width zero adds a finite term.
  let bad (n : ℕ) : Set (Rows n k) := {E | 1 ≤ ‖θ n E - t‖}
  have hbad : Rate.SummableRate (fun n => Limits.weightLaw n k (bad n)) := by
    have hs : Rate.SummableRate (fun m => Limits.weightLaw (m + 1) k (bad (m + 1))) := by
      simpa only [bad, neg_add_cancel, Real.rpow_zero, one_mul, abs_norm] using
        hθ (1 / 2) (by norm_num) 1 one_pos
    unfold Rate.SummableRate
    rw [tsum_eq_zero_add' ENNReal.summable]
    exact ENNReal.add_ne_top.mpr ⟨measure_ne_top _ _, hs⟩
  let errors : Fin 2 → ∀ n, Rows n k → ℝ :=
    ![fun n E => ‖θ n E - t‖, fun n E => avg (F t) n E - c]
  have herr (j : Fin 2) : RootRate (fun n => Limits.weightLaw n k) (errors j) := by
    fin_cases j
    · exact hθ
    · exact hfrozen
  apply rootRate_of_polynomial_bound (C := 1 + |mW|) (q := 1) hbad hB herr
  intro n hn E hgood
  have ht : ‖θ n E - t‖ ≤ 1 := (lt_of_not_ge hgood).le
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  -- Average the local inequality pathwise, keeping the shared parameter outside the row sum.
  have hdiff : |avg (F (θ n E)) n E - avg (F t) n E| ≤ avg W n E * ‖θ n E - t‖ := by
    dsimp only [avg]
    rw [← sub_div, abs_div, abs_of_pos hn', ← Finset.sum_sub_distrib,
      div_mul_eq_mul_div, Finset.sum_mul]
    refine div_le_div_of_nonneg_right ?_ hn'.le
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i _ => ?_)
    simpa only [W, sub_self, norm_zero, add_zero] using hloc (θ n E) t (E i) (E i) ht (by simp)
  -- This factor bounds both the empirical multiplier and the coefficient of the frozen error.
  let A := (1 + |mW|) * (1 + |B n E|)
  have hA : 1 ≤ A := one_le_mul_of_one_le_of_one_le
    (le_add_of_nonneg_right (abs_nonneg mW)) (le_add_of_nonneg_right (abs_nonneg (B n E)))
  have hWA : avg W n E ≤ A := by
    have hdev : avg W n E - mW ≤ |B n E| := le_abs_self _
    dsimp only [A]
    nlinarith [le_abs_self mW, mul_nonneg (abs_nonneg mW) (abs_nonneg (B n E))]
  simp only [Fin.sum_univ_two, pow_one]
  change |avg (F (θ n E)) n E - c| ≤ A * (|‖θ n E - t‖| + |avg (F t) n E - c|)
  rw [abs_norm]
  calc |avg (F (θ n E)) n E - c| ≤ |avg (F (θ n E)) n E - avg (F t) n E| +
        |avg (F t) n E - c| := abs_sub_le _ _ _
    _ ≤ A * ‖θ n E - t‖ + A * |avg (F t) n E - c| := add_le_add
        (hdiff.trans (mul_le_mul_of_nonneg_right hWA (norm_nonneg _)))
        (le_mul_of_one_le_left (abs_nonneg _) hA)
    _ = _ := (mul_add _ _ _).symm

/-- P74 (7)–(8) in Gram–Schmidt coordinates, including the diagonal of the last use. -/
theorem cholesky_row_rootRate {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    (μ : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (μ n)] {m : ℕ} (c : ℕ → Fin m)
    (G : ∀ n, Ω n → ℕ → ℕ → ℝ) (S : ℕ → ℕ → ℝ) (k : ℕ)
    (hg : ∀ a ≤ k, ∀ b ≤ k, RootRate μ fun n ω => G n ω a b - S a b)
    (hz : ∀ u ≤ k, c u = c k → cholRec c S u u = 0 →
      Rate.SummableRate fun n => μ n {ω | cholRec c (G n ω) u u ≠ 0}) :
    ∀ t, RootRate μ fun n ω => cholRec c (G n ω) k t - cholRec c S k t := by
  sorry

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    (φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

abbrev parameterRate (K k : ℕ) :=
  RootRate (fun n => Limits.weightLaw n k) fun _ E =>
    ‖GenX.thetaHatG mat tr σ φ Outer.psi0 K k E - GenX.thetaStarG mat tr σ φ Outer.psi0 K k‖

/-- A single slot of the new row in the exact conditional Gaussian simulation. -/
abbrev newSlotRate (K k : ℕ) (t : Fin (k + 1)) (q : Fin 5) :=
  RootRate (fun n => Limits.weightLaw n (k + 1)) fun _ E =>
    GenX.newRowHat mat tr σ φ Outer.psi0 K k
      (GenX.thetaHatG mat tr σ φ Outer.psi0 K k (initCol E)) E t q -
    GenX.newRowStar mat tr σ φ Outer.psi0 K k
      (GenX.thetaStarG mat tr σ φ Outer.psi0 K k) t q

/-- The empirical Cholesky slots of the new resampling row use only moment-free pivots. -/
theorem momentFree_cholesky_slots (hφ : GenX.JointPL φ) (hm : GenX.MomentFree φ)
    {K k : ℕ} (hk : k < K) (ih : parameterRate mat tr σ φ K k) :
    ∀ t, newSlotRate mat tr σ φ K k t 0 := by
  sorry

/-- P74 (4)–(7), the projected innovation and the transpose correction in empirical row coordinates. -/
theorem opposite_class_slots_rate (hφ : GenX.JointPL φ) {K k : ℕ}
    (ih : parameterRate mat tr σ φ K k) (hc : ∀ t, newSlotRate mat tr σ φ K k t 0) :
    ∀ t q, q = 1 ∨ q = 2 → newSlotRate mat tr σ φ K k t q := by
  sorry

/-- P74 (7)–(8), append the parameter row including the reciprocal on reused pivots. -/
theorem momentFree_parameters_succ (hφ : GenX.JointPL φ) (hm : GenX.MomentFree φ)
    {K k : ℕ} (hk : k < K) (ih : parameterRate mat tr σ φ K k)
    (hc : ∀ t, newSlotRate mat tr σ φ K k t 0)
    (ho : ∀ t q, q = 1 ∨ q = 2 → newSlotRate mat tr σ φ K k t q) :
    parameterRate mat tr σ φ K (k + 1) := by
  sorry

/-- P74 §4, empirical parameters and their deterministic counterparts on the same innovations. -/
theorem momentFree_parameters_rate (hφ : GenX.JointPL φ) (hm : GenX.MomentFree φ) (K : ℕ) :
    ∀ k, k ≤ K → parameterRate mat tr σ φ K k := by
  intro k
  induction k with
  | zero =>
    intro hk
    simpa only [parameterRate, GenX.thetaHatG, GenX.thetaStarG, sub_self, norm_zero] using
      (rootRate_zero (fun n => Limits.weightLaw n 0))
  | succ k ih =>
    intro hk
    have h := ih (Nat.le_of_succ_le hk)
    have hc := momentFree_cholesky_slots mat tr σ φ hφ hm hk h
    exact momentFree_parameters_succ mat tr σ φ hφ hm hk h hc
      (opposite_class_slots_rate mat tr σ φ hφ h hc)

/-- P74 §4.5, the empirical and limiting row maps use the very same Gaussian row. -/
theorem resampled_trace_of_parameterRate (hφ : GenX.JointPL φ) (K : ℕ)
    (hθ : parameterRate mat tr σ φ K K) :
    TraceRate (fun n => Limits.weightLaw n K)
      (fun _ E => GenX.resGen mat tr (GenX.xM σ φ Outer.psi0) K E)
      (fun _ E i => GenX.zG mat tr σ φ K (GenX.thetaStarG mat tr σ φ Outer.psi0 K K) (E i)) := by
  sorry

/-- P74 Prop 5.2 and Lem 4.3 give the shadow coupling for TP4b Thm 4.7.2 (`thm:scalarless_vMT`). -/
theorem momentFree_resampled_trace_rate (hφ : GenX.JointPL φ) (hm : GenX.MomentFree φ) (K : ℕ) :
    TraceRate (fun n => Limits.weightLaw n K)
      (fun _ E => GenX.resGen mat tr (GenX.xM σ φ Outer.psi0) K E)
      (fun _ E i => GenX.zG mat tr σ φ K (GenX.thetaStarG mat tr σ φ Outer.psi0 K K) (E i)) :=
  resampled_trace_of_parameterRate mat tr σ φ hφ K
    (momentFree_parameters_rate mat tr σ φ hφ hm K K le_rfl)

end TensorEngine.Programs.OuterRate
