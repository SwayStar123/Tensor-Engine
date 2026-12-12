import TensorEngine.Proofs.Programs.GaussianGrowth
import TensorEngine.Proofs.Programs.NonSmooth.Reg
import TensorEngine.Proofs.Programs.Rate.Fast
import TensorEngine.Proofs.Programs.Rate.IID

open MeasureTheory Finset Filter Topology
open scoped ENNReal

namespace TensorEngine.Rate

open Programs (stdPi integrable_one_add_norm_pow_stdPi memLp_stdPi_of_growth)
open Programs.GenX.NonSmooth (LocReg)

/-- Averages of a Borel polynomially bounded function of iid Gaussian rows concentrate at every polynomial rate. -/
theorem avg_tail_pow {k : ℕ} {f : (Fin k → ℝ) → ℝ} (hf : Measurable f) {C : ℝ} {p : ℕ}
    (h : ∀ e, |f e| ≤ C * (1 + ‖e‖) ^ p) (s : ℕ) {ε : ℝ} (hε : 0 < ε) :
    ∃ D : ℝ≥0∞, D ≠ ∞ ∧ ∀ n : ℕ, 1 ≤ n →
      Limits.weightLaw n k {E | ε ≤ |(∑ i, f (E i)) / n - ∫ ξ, f ξ ∂(stdPi k)|} ≤ D / (n : ℝ≥0∞) ^ s := by
  rcases Nat.eq_zero_or_pos s with rfl | hs
  · refine ⟨1, ENNReal.one_ne_top, fun n _ => ?_⟩
    rw [pow_zero, div_one]
    exact prob_le_one
  have hL : MemLp f (2 * (s : ℝ≥0∞)) (stdPi k) := by
    simpa only [Nat.cast_mul, Nat.cast_ofNat] using memLp_stdPi_of_growth (by positivity : 0 < 2 * s) hf h
  refine ⟨ENNReal.ofReal ((4 * (s : ℝ)) ^ (2 * s) * (∫ y, |f y| ^ (2 * s) ∂stdPi k) / ε ^ (2 * s)),
    ENNReal.ofReal_ne_top, fun n hn => ?_⟩
  rw [← ofReal_div_pow _ (by omega), div_div]
  exact iid_average_tail_even (stdPi k) f hs hL hε hn

/-- Uniform form: one radius δ and one constant serve every parameter sequence and every exceptional event. -/
theorem lln_param_reg_tail {Θ : Type*} [SeminormedAddCommGroup Θ] {k : ℕ} {F : Θ → (Fin k → ℝ) → ℝ} {θ₀ : Θ}
    (hF : LocReg F θ₀) (s : ℕ) {ε : ℝ} (hε : 0 < ε) :
    ∃ δ > 0, ∃ D : ℝ≥0∞, D ≠ ∞ ∧ ∀ (θ : ∀ n, (Fin n → Fin k → ℝ) → Θ) (R : ∀ n, Set (Fin n → Fin k → ℝ)), ∀ n ≥ 1,
      Limits.weightLaw n k ({E | ε ≤ |(∑ i, F (θ n E) (E i)) / n - ∫ ξ, F θ₀ ξ ∂(stdPi k)|} \ R n) ≤
        Limits.weightLaw n k ({E | δ ≤ ‖θ n E - θ₀‖} \ R n) + D / (n : ℝ≥0∞) ^ s := by
  obtain ⟨hm, C, p, D, -, hgr, hDm, hDb, hD, hlim⟩ := hF
  set c := ∫ ξ, F θ₀ ξ ∂(stdPi k)
  -- the expected envelope tends to 0
  have hint : Tendsto (fun j => ∫ e, |D j e| ∂(stdPi k)) atTop (𝓝 0) := by
    have := tendsto_integral_of_dominated_convergence (μ := stdPi k) (F := fun j e => |D j e|) (f := fun _ => 0)
      (fun e => C * (1 + ‖e‖) ^ p) (fun j => (hDm j).abs.aestronglyMeasurable)
      ((integrable_one_add_norm_pow_stdPi k p).const_mul C)
      (fun j => Eventually.of_forall fun e => by simpa only [Real.norm_eq_abs, abs_abs] using hDb j e)
      (hlim.mono fun e he => by simpa using he.abs)
    simpa using this
  obtain ⟨j, hj⟩ := (hint.eventually (gt_mem_nhds (by linarith : (0 : ℝ) < ε / 4))).exists
  set mD := ∫ e, |D j e| ∂(stdPi k)
  have hδ : (0 : ℝ) < 1 / ((j : ℝ) + 1) := by positivity
  obtain ⟨A, hA, ha⟩ := avg_tail_pow (hDm j).abs (C := C) (p := p)
    (fun e => by simpa using hDb j e) s (by positivity : 0 < ε / 4)
  obtain ⟨B, hB, hb⟩ := avg_tail_pow hm (C := C) (p := p)
    (fun e => hgr θ₀ e (by simp)) s (half_pos hε)
  refine ⟨_, hδ, A + B, ENNReal.add_ne_top.2 ⟨hA, hB⟩, fun θ R n hn => ?_⟩
  rw [ENNReal.add_div]
  refine le_trans ?_ (add_le_add le_rfl (add_le_add (ha n hn) (hb n hn)))
  refine (measure_mono ?_).trans ((measure_union_le _ _).trans
    (add_le_add le_rfl (measure_union_le _ _)))
  rintro E ⟨hE, hR⟩
  by_cases h1 : ‖θ n E - θ₀‖ < 1 / ((j : ℝ) + 1)
  · right
    by_contra hc
    simp only [Set.mem_union, not_or, Set.mem_ofPred_eq, not_le] at hc
    obtain ⟨h2, h3⟩ := hc
    simp only [Set.mem_ofPred_eq] at hE
    have hnR : (0 : ℝ) ≤ n := Nat.cast_nonneg n
    have hdiff : |(∑ i, F (θ n E) (E i)) / n - (∑ i, F θ₀ (E i)) / n| ≤ (∑ i, |D j (E i)|) / n := by
      rw [← sub_div, abs_div, abs_of_nonneg hnR, ← sum_sub_distrib]
      exact div_le_div_of_nonneg_right ((abs_sum_le_sum_abs _ _).trans
        (sum_le_sum fun i _ => (hD j (θ n E) (E i) h1.le).trans (le_abs_self _))) hnR
    have hDavg : (∑ i, |D j (E i)|) / n < mD + ε / 4 := by
      have := (abs_lt.mp h2).2
      linarith
    have := abs_sub_le ((∑ i, F (θ n E) (E i)) / n) ((∑ i, F θ₀ (E i)) / n) c
    linarith
  · exact Or.inl ⟨le_of_not_gt h1, hR⟩

/-- **LLN with a random parameter** for locally regular functions, bad events in any rate ideal of any order. -/
theorem lln_param_reg_I {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s) {Θ : Type*} [SeminormedAddCommGroup Θ]
    {k : ℕ} {F : Θ → (Fin k → ℝ) → ℝ} {θ₀ : Θ} (hF : LocReg F θ₀) (θ : ∀ n, (Fin n → Fin k → ℝ) → Θ)
    (hθ : ∀ δ > 0, I fun n => Limits.weightLaw n k {E | δ ≤ ‖θ n E - θ₀‖}) :
    CvI I (fun n => Limits.weightLaw n k) (fun n E => (∑ i, F (θ n E) (E i)) / n) (∫ ξ, F θ₀ ξ ∂(stdPi k)) := by
  intro ε hε
  obtain ⟨δ, hδ, D, hD, htail⟩ := lln_param_reg_tail hF s hε
  have herr : I fun n => min 1 (D / (n : ℝ≥0∞) ^ s) :=
    hI.of_le_div_pow (fun _ => min_le_left _ _) hD fun _ _ => min_le_right _ _
  refine hI.mono_eventually (fun _ => prob_le_one) ?_ (hI.add (hθ δ hδ) herr)
  filter_upwards [eventually_ge_atTop 1] with n hn
  rw [Pi.add_apply, min_def]
  split
  · exact prob_le_one.trans le_add_self
  · simpa only [Set.sdiff_empty] using htail θ (fun _ => ∅) n hn

end TensorEngine.Rate
